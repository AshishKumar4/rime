//! Real offline `ptxas` + ELF64 `.nv.info` zero-spill certification across ALL Stage 4 PTX
//! codegen families (`reduction`, `gemm`, `attention` fwd & bwd, `recurrence`) and ALL supported
//! NVIDIA GPU architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`).
//!
//! Resolves `ptxas` strictly from `DEW_PTXAS` or `PATH` (zero hardcoded fleet paths). When
//! `DEW_REQUIRE_PTXAS=1` is set (standard on remote CPU fleet runs), missing `ptxas` fails loudly.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionMask, AttentionPlanRequest, BackwardMakes, GRADIENTS_MADE,
    AttentionScheduleKind, AttentionSurface, Bias, Carried, CodeKind, CodeScales, Codes, DecodeMergeSpec, Dropout, FlashDecodeSpec, KeyCache, KeySpans, Pages,
    Gate, GateAct, QueryPrologue, Rope, RopePullback, Sinks,
    Rounds, derive_attention_plan, emit_attention_ptx, two_passes,
    emit_decode_merge_ptx, emit_flash_decode_split_kv_ptx,
};
use rime_ptx::codegen::gemm::{
    BatchedGemmSpec, ChainedGemmSpec, SyrkSpec, emit_batched_gemm_pair_with_facts,
    emit_batched_gemm_ptx, emit_chained_gemm_ptx, emit_syrk_ptx,
    BilinearBasisMode, BilinearGemmSpec, GemmCodegenSpec, GemmEpilogue, GemmEpilogueScales,
    GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest, GemmScaleMode,
    GroupedGemmSpec, LinearCeSpec, SplitKGemvSpec, Stage4GemmSpec, emit_bilinear_gemm_kernels,
    emit_gemm_ptx, emit_grouped_gmm_ptx, emit_grouped_gmm_ptx_called,
    emit_grouped_gmm_ptx_with_facts, emit_grouped_tgmm_ptx,
    emit_grouped_tgmm_ptx_called, GroupedCall,
    emit_stage4_gemm_pair_for, emit_stage4_gemm_ptx_hooked, emit_stage4_gemm_residual2_with_facts,
    Hooks,
    emit_linear_ce_fwd_ptx, emit_linear_ce_merge_ptx, emit_splitk_gemv_merge_ptx,
    emit_splitk_gemv_ptx, emit_stage4_gemm_ptx, plan_bilinear_gemm,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::loops::{
    self, Binary, Buffer, Compare, Fold, Index, Loops, Node, Part, Sort, Store, Ty, Unary, has_binary, has_reduction,
    has_unary,
};
use rime_ptx::codegen::recurrence::chunk_fwd::{
    derive_chunk_wu_bwd_layout, emit_recurrence_chunk_fwd_h_ptx, emit_recurrence_chunk_fwd_o_ptx,
    emit_recurrence_chunk_fwd_wu_ptx, emit_recurrence_chunk_wu_bwd_ptx,
};
use rime_ptx::codegen::recurrence::walk::{
    ChannelWalkSpec, WalkKind, WalkSlots, emit_channel_walk_with_facts,
};
use rime_ptx::codegen::recurrence::{
    ChunkReadout, ChunkRecurrenceBwdSpec, ChunkSlots, DecayKind, DepthwiseConv1dSpec, RecurrenceKernelKind,
    RecurrencePlanRequest, RecurrenceStepSpec, emit_depthwise_conv1d_bwd_ptx, emit_depthwise_conv1d_fwd_ptx,
    emit_recurrence_bwd_ptx, emit_recurrence_chunk_bwd_dq_dh_ptx, emit_recurrence_chunk_bwd_wy_key_ptx,
    emit_recurrence_step_pool_ptx, emit_recurrence_step_ptx,
};
use rime_ptx::codegen::reduction::{
    ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
};
use rime_ptx::codegen::rows::scan::{ScanTerms, emit_channel_scan_with_terms};
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeOptions, BlockQuantizeSpec, ChunkedPrefixScanSpec,
    CollapsedHookOut, CollapsedHooks, GateActivation, GateForm, GatedReadHooks, GatedReadSpec,
    GatherRowKind, GatherRowSpec, MhcCollapsedNormSpec, MhcStreamMixOptions, MhcStreamMixSpec,
    MixedSourcesKind, MixedSourcesOptions, MixedSourcesSpec, PrefixScanOp, ResidualMode,
    RouterSpec, RowChainOp, RowChainReduce, RowChainSpec, RowNormEpilogue, RowNormKind,
    RowNormOperands, RowNormSpec, SinkhornOptions, SinkhornSpec, StreamMixKind, SwigluLayout,
    SwigluSpec, TopKMaskSpec, emit_block_quantize_ptx, emit_block_quantize_ptx_with_options,
    emit_chunked_prefix_scan_ptx, emit_gated_read_ptx_with_facts, emit_gather_row_ptx,
    emit_mhc_collapsed_norm_ptx, emit_mhc_collapsed_norm_ptx_hooked,
    emit_mhc_stream_mix_ptx_with_options, emit_mixed_sources_ptx_with_options, emit_router_ptx,
    emit_row_chain_ptx, emit_row_norm_bwd_ptx, emit_row_norm_bwd_ptx_with_operands,
    emit_row_norm_fwd_ptx, emit_row_norm_fwd_ptx_with_operands, emit_sinkhorn_ptx_with_options,
    emit_swiglu_ptx, emit_top_k_mask_ptx,
};
use rime_ptx::cubin::audit_sass;
use rime_ptx::ptxas::{
    assemble_ptx, fingerprint_ptxas, ptxas_scratch_dir, ptxas_supports_mma_throughput,
    ptxas_supports_target, require_blackwell_ptxas_if_enforced, resolve_nvdisasm_beside,
    resolve_ptxas_from_env,
};

fn resolve_ptxas() -> Option<PathBuf> {
    resolve_ptxas_from_env().expect("resolve ptxas from env")
}

static NVDISASM: OnceLock<Option<PathBuf>> = OnceLock::new();

fn resolve_nvdisasm(ptxas: &Path) -> Option<&'static Path> {
    NVDISASM
        .get_or_init(|| resolve_nvdisasm_beside(ptxas).expect("resolve nvdisasm"))
        .as_deref()
}

fn require_blackwell_targets_if_enforced(version: (u32, u32, u32)) {
    require_blackwell_ptxas_if_enforced(version).expect("blackwell ptxas version check");
}

fn scratch_root() -> PathBuf {
    ptxas_scratch_dir(Path::new(env!("CARGO_TARGET_TMPDIR"))).expect("create ptxas scratch dir")
}

type Version = (u32, u32, u32);

/// What the kernels of one family showed.
#[derive(Default)]
struct Report {
    failures: Vec<String>,
}

impl Report {
    /// Adds what `certify` finds of each of `cases`, of which each core takes the next.
    fn each<T: Sync>(&mut self, cases: &[T], certify: impl Fn(&T) -> Report + Sync) {
        let next = AtomicUsize::new(0);
        let of_a_core = || {
            let mut failures = Vec::new();
            while let Some(case) = cases.get(next.fetch_add(1, Ordering::Relaxed)) {
                failures.extend(certify(case).failures);
            }
            failures
        };
        thread::scope(|scope| {
            let cores = thread::available_parallelism().expect("the cores").get().min(cases.len());
            let running: Vec<_> = (0..cores).map(|_| scope.spawn(of_a_core)).collect();
            self.failures.extend(running.into_iter().flat_map(|core| core.join().expect("a core's cases")));
        });
    }
}

/// A target of each family of processors that kernels are emitted for apart.
const TARGETS: [TargetSm; 6] =
    [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a];

/// Certify one kernel family against `ptxas`.
fn accepted(certify: fn(&Path, Version) -> Report) {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let _ = resolve_nvdisasm(&ptxas);
    let version = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas").version;
    require_blackwell_targets_if_enforced(version);
    let failures = certify(&ptxas, version).failures;
    assert!(failures.is_empty(), "ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_accepts_reduction() {
    accepted(certify_reduction);
}

#[test]
fn ptxas_accepts_gemm() {
    accepted(certify_gemm);
}

#[test]
fn ptxas_accepts_specialized_gemm() {
    accepted(certify_specialized_gemm);
}

#[test]
fn ptxas_accepts_attention() {
    accepted(certify_attention);
}

#[test]
fn ptxas_accepts_recurrence() {
    accepted(certify_recurrence);
}

#[test]
fn ptxas_accepts_rows() {
    accepted(certify_rows);
}

#[test]
fn ptxas_accepts_stage4_gemm() {
    accepted(certify_stage4_gemm);
}

#[test]
fn ptxas_accepts_decode() {
    accepted(certify_decode);
}

#[test]
fn ptxas_accepts_recurrence_steps() {
    accepted(certify_recurrence_steps);
}

#[test]
fn ptxas_accepts_loops() {
    accepted(certify_loops);
}

#[test]
fn ptxas_accepts_cute() {
    accepted(certify_cute);
}

fn check_clean_cubin_with_mma_tput(
    label: &str,
    kernel: GeneratedKernel,
    sm: TargetSm,
    version: Version,
    ptxas: &Path,
    scratch: &Path,
    report: &mut Report,
) {
    let sym = kernel.symbol.clone();
    check_clean_cubin(label, &kernel, sm, &sym, ptxas, scratch, report);
    if kernel.prefers_mma_throughput && ptxas_supports_mma_throughput(version) {
        let tuned = kernel
            .with_mma_throughput()
            .unwrap_or_else(|e| panic!("mma_throughput {label}: {e}"));
        check_clean_cubin(&format!("{label}_mma_tput"), &tuned, sm, &sym, ptxas, scratch, report);
    }
}

fn check_clean_cubin(
    label: &str,
    kernel: &GeneratedKernel,
    sm: TargetSm,
    expected_symbol: &str,
    ptxas: &Path,
    scratch: &Path,
    report: &mut Report,
) -> Option<u32> {
    check_clean_cubin_ptx(label, &kernel.ptx_text, sm, expected_symbol, ptxas, scratch, report)
}

fn check_clean_cubin_ptx(
    label: &str,
    ptx_text: &str,
    sm: TargetSm,
    expected_symbol: &str,
    ptxas: &Path,
    scratch: &Path,
    report: &mut Report,
) -> Option<u32> {
    let assembled = match assemble_ptx(ptx_text, sm, ptxas, scratch, &[]) {
        Ok(a) => a,
        Err(err) => {
            let short = err.to_string();
            let first_lines: String = short.lines().take(6).collect::<Vec<_>>().join("\n  ");
            eprintln!("[PTXAS FAIL] {label} ({sm}): {first_lines}");
            report.failures.push(format!("{label} ({sm}): {first_lines}"));
            return None;
        }
    };
    if !assembled.info.is_executable() {
        report.failures.push(format!(
            "{label} ({sm}): CUBIN is not ET_EXEC (e_type={})",
            assembled.info.elf_type
        ));
        return None;
    }
    let Some(entry) = assembled
        .info
        .kernels
        .iter()
        .find(|k| k.name == expected_symbol)
    else {
        report.failures.push(format!(
            "{label} ({sm}): missing kernel entry `{expected_symbol}` in CUBIN ({:?})",
            assembled.info.kernels
        ));
        return None;
    };
    if !entry.is_kernel_entry || !entry.has_text {
        report.failures.push(format!(
            "{label} ({sm}): symbol `{expected_symbol}` is not an executable kernel entry"
        ));
        return None;
    }
    if !entry.has_regcount || entry.registers == 0 {
        report.failures.push(format!("{label} ({sm}): missing EIATTR_REGCOUNT ({entry:?})"));
        return None;
    }
    if entry.frame_bytes != 0 || entry.min_stack_bytes != 0 {
        report.failures.push(format!(
            "{label} ({sm}): register spill frame_bytes={} min_stack_bytes={} (regs={}) notes={:?}",
            entry.frame_bytes, entry.min_stack_bytes, entry.registers, assembled.notes
        ));
        return None;
    }
    let bad_notes: Vec<_> = assembled
        .notes
        .iter()
        .filter(|n| n.is_disallowed())
        .collect();
    if !bad_notes.is_empty() {
        report.failures.push(format!(
            "{label} ({sm}): ptxas emitted disallowed advisory note(s): {bad_notes:?}"
        ));
        return None;
    }
    let sass = if let Some(nvdisasm) = resolve_nvdisasm(ptxas) {
        let audited = match audit_sass(&assembled.cubin, nvdisasm, scratch) {
            Ok(s) => s,
            Err(err) => {
                report
                    .failures
                    .push(format!("{label} ({sm}): nvdisasm audit failed: {err}"));
                return None;
            }
        };
        if audited.has_spills() {
            report.failures.push(format!(
                "{label} ({sm}): SASS local spills ldl={} stl={} (regs={})",
                audited.local_loads, audited.local_stores, entry.registers
            ));
            return None;
        }
        if audited.is_wgmma_serialized() {
            report.failures.push(format!(
                "{label} ({sm}): serialized WGMMA pipeline wgmma_mma={} depbars={} depbar_zero={} single_drains={} max_run={} notes={:?}",
                audited.wgmma_mma_ops,
                audited.warpgroup_depbars,
                audited.warpgroup_depbar_zero,
                audited.wgmma_single_drains,
                audited.max_serialized_wgmma_run,
                assembled.notes
            ));
            return None;
        }
        if audited.has_uniform_spills() {
            report.failures.push(format!(
                "{label} ({sm}): SASS uniform-register spills mov_spill={} r2ur_fill={} (regs={})",
                audited.uniform_spills, audited.uniform_fills, entry.registers
            ));
            return None;
        }
        Some(audited)
    } else {
        None
    };
    if let Some(s) = sass {
        eprintln!(
            "[PTXAS OK] {:<36} sm={:<7} sym={:<34} regs={:>3} frame={}B smem_static={}B notes={} wgmma={}/dep0={} ur_spill={}/{}",
            label,
            sm,
            entry.name,
            entry.registers,
            entry.frame_bytes,
            entry.static_smem_bytes,
            assembled.notes.len(),
            s.wgmma_mma_ops,
            s.warpgroup_depbar_zero,
            s.uniform_spills,
            s.uniform_fills,
        );
    } else {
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
    Some(entry.registers)
}

fn certify_reduction(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm86,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(version, sm) {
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
            check_clean_cubin(tag, &generated, sm, sym, ptxas, &scratch, &mut report);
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
                &fp8,
                sm,
                sym,
                ptxas,
                &scratch,
                &mut report,
            );
        }
    }
    report
}

fn certify_gemm(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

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
        if !ptxas_supports_target(version, spec.target_sm) {
            continue;
        }
        let generated = emit_gemm_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        assert_eq!(generated.symbol, spec.symbol);
        check_clean_cubin_with_mma_tput(
            label,
            generated,
            spec.target_sm,
            version,
            ptxas,
            &scratch,
            &mut report,
        );
    }
    report
}

fn certify_specialized_gemm(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();
    for target_sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(version, target_sm) {
            continue;
        }
        let (dtype, output_dtype) = (MmaDType::Bf16, GemmOutputDType::F32);
        let mut kernels = Vec::new();
        for accumulate in [false, true] {
            let syrk = SyrkSpec {
                target_sm,
                dtype,
                output_dtype,
                batch: None,
                m: 256,
                k: 256,
                a_km: false,
                accumulate,
                uses_pdl: false,
                requested_tile: 0,
            };
            kernels.push(("syrk", emit_syrk_ptx(syrk).expect("syrk")));
            let syrk_batched_km = SyrkSpec {
                target_sm,
                dtype,
                output_dtype,
                batch: Some(3),
                m: 256,
                k: 256,
                a_km: true,
                accumulate,
                uses_pdl: false,
                requested_tile: 0,
            };
            kernels.push(("syrk_batched_km", emit_syrk_ptx(syrk_batched_km).expect("syrk_batched_km")));
            let batched = BatchedGemmSpec {
                target_sm,
                dtype,
                output_dtype,
                epilogue: GemmEpilogue::Bias,
                batch: 3,
                b_batch: 0,
                m: 256,
                n: 256,
                k: 256,
                a_km: false,
                b_kn: false,
                accumulate,
                uses_pdl: false,
                accurate: false,
                deterministic: false,
            };
            kernels.push(("batched", emit_batched_gemm_ptx(batched).expect("batched")));
            if matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a)
                && matches!(dtype, MmaDType::Bf16)
                && !accumulate
                && matches!(output_dtype, GemmOutputDType::F32)
            {
                let syrk_2cta = SyrkSpec { batch: Some(3328), m: 512, k: 2048, ..syrk };
                kernels.push(("syrk_2cta_coalesced", emit_syrk_ptx(syrk_2cta).expect("syrk_2cta")));
                let bg_2cta = BatchedGemmSpec {
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::Plain,
                    batch: 3328,
                    m: 512,
                    n: 2048,
                    k: 512,
                    b_kn: true,
                    ..batched
                };
                kernels.push(("batched_2cta_128x256_bkn", emit_batched_gemm_ptx(bg_2cta).expect("bg_2cta")));
            }
        }
        if matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            let facts = NvidiaTargetFacts::for_sm(target_sm).expect("facts");
            for (tag, out_dt) in [("bf16", GemmOutputDType::Bf16), ("f32", GemmOutputDType::F32)] {
                let ord_spec = BatchedGemmSpec {
                    target_sm,
                    dtype,
                    output_dtype: out_dt,
                    epilogue: GemmEpilogue::Plain,
                    batch: 12,
                    b_batch: 0,
                    m: 64,
                    n: 64,
                    k: 1024,
                    a_km: false,
                    b_kn: false,
                    accumulate: false,
                    uses_pdl: false,
                    accurate: false,
                    deterministic: true,
                };
                let pair = emit_batched_gemm_pair_with_facts(ord_spec, facts)
                    .expect("batched ordered split pair")
                    .expect("batched ordered split pair active");
                kernels.push((if tag == "bf16" { "batched_ord_split_sums_bf16" } else { "batched_ord_split_sums_f32" }, pair.sums));
                kernels.push((if tag == "bf16" { "batched_ord_split_finish_bf16" } else { "batched_ord_split_finish_f32" }, pair.finish));
            }
        }
        for (num_outputs, n_dims) in [(2, vec![256, 256]), (3, vec![128, 256, 128]), (4, vec![64, 128, 64, 256])] {
            let chained = ChainedGemmSpec {
                target_sm,
                dtype,
                output_dtype,
                num_outputs,
                m: 256,
                k: 256,
                n_dims,
                has_bias: num_outputs == 3,
                uses_pdl: false,
            };
            kernels.push(("chained", emit_chained_gemm_ptx(chained).expect("chained")));
        }
        for (label, kernel) in &kernels {
            check_clean_cubin(label, kernel, target_sm, &kernel.symbol, ptxas, &scratch, &mut report);
        }
    }
    report
}

fn certify_attention(
ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    let fwd_cases = [
        ("attn_fwd_sm80", TargetSm::Sm80, 64, 64, 64, 2, 1, false, SwizzleMode::None),
        ("attn_fwd_fa2_d64_sm80", TargetSm::Sm80, 128, 128, 64, 1, 1, false, SwizzleMode::None),
        ("attn_fwd_fa2_d128_sm80", TargetSm::Sm80, 128, 64, 128, 1, 1, false, SwizzleMode::None),
        // Orin: `mma.sync` without `fp8`, whose caches of codes convert by their bits.
        ("attn_fwd_sm87", TargetSm::Sm87, 64, 64, 64, 2, 1, false, SwizzleMode::None),
        ("attn_fwd_sm90a", TargetSm::Sm90a, 64, 64, 128, 2, 1, false, SwizzleMode::B128),
        ("attn_fwd_1cta_sm100a", TargetSm::Sm100a, 128, 64, 128, 2, 1, false, SwizzleMode::B128),
        ("attn_fwd_2cta_sm100a", TargetSm::Sm100a, 256, 64, 128, 2, 2, true, SwizzleMode::B128),
        ("attn_fwd_1cta_sm103a", TargetSm::Sm103a, 128, 64, 128, 2, 1, false, SwizzleMode::B128),
        ("attn_fwd_sm120a", TargetSm::Sm120a, 64, 64, 64, 2, 1, false, SwizzleMode::B128),
    ];
    report.each(&fwd_cases, |&(label, sm, bq, bkv, hd, stages, cluster, g2, swz)| {
        let mut report = Report::default();
        if !ptxas_supports_target(version, sm) {
            return report;
        }
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: bq,
            block_kv: bkv,
            head_dim: hd,
            value_dim: hd,
            stages,
            cluster_ctas: cluster,
            allow_nonportable_cluster: false,
            uses_cta_group_2: g2,
            uses_pdl: matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a),
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 4,
            swizzle: swz,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(
            label,
            &generated,
            sm,
            &spec.symbol,
            ptxas,
            &scratch,
            &mut report,
        );
        // Each form a call states beside its tiles: tokens' heads, spans of runs, ids and bits, a start of sinks or a
        // carried state, narrower values, IEEE division, a quantized call's scales and codes.
        for (form, surface) in [
            (
                "surface",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    spans: Some(KeySpans { runs: 2, ids: true, bits: true }),
                    sinks: Some(Sinks::Query),
                    accurate: true,
                    ..AttentionSurface::default()
                },
            ),
            // A gated output kept ungated too, over queries normed then turned in their trailing half, kept as well; a
            // gate of each head over queries turned in pairs.
            (
                "gated_prologue",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    gate: Some(Gate { act: GateAct::Sigmoid, per_head: false, scale: 0.5f32.to_bits(), keeps_ungated: true, dtype: ReductionIoDType::Bf16 }),
                    query_prologue: Some(QueryPrologue {
                        norm_eps: Some(1e-6f32.to_bits()),
                        rope: Some(Rope { rotary_dim: hd / 2, interleaved: false, trailing: true, rows: true }),
                        rope_first: false,
                        keeps: true,
                    }),
                    ..AttentionSurface::default()
                },
            ),
            (
                "gated_head",
                AttentionSurface {
                    heads: 8,
                    gate: Some(Gate { act: GateAct::Softplus2, per_head: true, scale: 1.0f32.to_bits(), keeps_ungated: false, dtype: ReductionIoDType::Bf16 }),
                    query_prologue: Some(QueryPrologue {
                        norm_eps: None,
                        rope: Some(Rope { rotary_dim: hd, interleaved: true, trailing: false, rows: false }),
                        rope_first: true,
                        keeps: false,
                    }),
                    ..AttentionSurface::default()
                },
            ),
            (
                "carried",
                AttentionSurface {
                    heads: 8,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                    carried: Some(Carried { values: true }),
                    values_in_key: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "band_fill",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                    bias: Some(Bias::Band { width: 64, rows: true, heads: true, queries: true, origin_rows: true, bf16: false }),
                    fill: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "dropped",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    bias: Some(Bias::Separable),
                    dropout: Some(Dropout::of_rate(0.1, true, true)),
                    ..AttentionSurface::default()
                },
            ),
            (
                "quantized",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                    sinks: Some(Sinks::Head),
                    bias: Some(Bias::Key { rows: false, heads: true }),
                    query_scales: true,
                    key_scales: true,
                    rounds: Some(Rounds::of(127.5)),
                    ..AttentionSurface::default()
                },
            ),
        ] {
            let label = format!("{label}_{form}");
            let spec = AttentionCodegenSpec { symbol: format!("rime_{label}"), value_dim: hd / 2, stages: stages.max(2), surface, ..spec.clone() };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
        }
        // On a Blackwell tile of 128 keys, a row's every score in registers beside what each key adds: packed documents'
        // bits of its keys (Dew's packed bf16 heads of 64, row 20043), and a key's and a separable bias's terms.
        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) && !g2 {
            let base = AttentionSurface { layout: AttentionLayout::Bshd, heads: 2, ..AttentionSurface::default() };
            for (form, surface) in [
                ("documents", AttentionSurface { spans: Some(KeySpans { runs: 1, ids: true, bits: false }), ..base }),
                ("key_bias", AttentionSurface { bias: Some(Bias::Key { rows: false, heads: true }), ..base }),
                ("separable_bias", AttentionSurface { bias: Some(Bias::Separable), ..base }),
            ] {
                let label = format!("{label}_{form}_128x128");
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}"),
                    block_kv: 128,
                    head_dim: 64,
                    value_dim: 64,
                    mask: AttentionMask::Full,
                    softcap: false,
                    gqa_ratio: 1,
                    surface,
                    ..spec.clone()
                };
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            }
        }
        // Decoding on the forward over a cache, its tiles packing a key head's 8 query heads (`[B, T, H, D]`): rows that the
        // batch rows choose with spans, sinks of each query and a carried state, split; pages of 64 keys head-major that
        // boxes place, with sinks of each head; pages of one key that it gathers, values in the keys; each packed row's
        // own terms of a band with spans and sinks of each query, of a key's bias with dropout, and of a dense bias, split;
        // each its own scales of its query and keys, quantized.
        if g2 {
            return report;
        }
        let decoding = AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, ..AttentionSurface::default() };
        for (form, surface, splits) in [
            (
                "decode_sources_split",
                AttentionSurface {
                    cache: Some(KeyCache { pages: None, sources: true, partials: true, codes: None }),
                    spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                    ..decoding
                },
                4,
            ),
            (
                "decode_pages64",
                AttentionSurface { cache: Some(KeyCache { pages: Some(Pages { size: 64, head_major: true }), sources: false, partials: false, codes: None }), sinks: Some(Sinks::Head), ..decoding },
                1,
            ),
            (
                "decode_pages128",
                AttentionSurface { cache: Some(KeyCache { pages: Some(Pages { size: 128, head_major: true }), sources: false, partials: true, codes: None }), ..decoding },
                2,
            ),
            (
                "decode_pages1_in_key",
                AttentionSurface { cache: Some(KeyCache { pages: Some(Pages { size: 1, head_major: true }), sources: false, partials: true, codes: None }), values_in_key: true, ..decoding },
                2,
            ),
            (
                "decode_band_sinks",
                AttentionSurface {
                    cache: Some(KeyCache { pages: None, sources: true, partials: false, codes: None }),
                    spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                    sinks: Some(Sinks::Query),
                    bias: Some(Bias::Band { width: 64, rows: true, heads: true, queries: true, origin_rows: true, bf16: false }),
                    ..decoding
                },
                1,
            ),
            (
                "decode_key_bias_dropped",
                AttentionSurface {
                    cache: Some(KeyCache { pages: Some(Pages { size: 64, head_major: true }), sources: false, partials: false, codes: None }),
                    bias: Some(Bias::Key { rows: true, heads: true }),
                    dropout: Some(Dropout::of_rate(0.1, true, false)),
                    ..decoding
                },
                1,
            ),
            (
                "decode_quantized",
                AttentionSurface {
                    cache: Some(KeyCache { pages: None, sources: false, partials: false, codes: None }),
                    query_scales: true,
                    key_scales: true,
                    rounds: Some(Rounds::of(127.5)),
                    ..decoding
                },
                1,
            ),
            (
                "decode_dense_split",
                AttentionSurface {
                    cache: Some(KeyCache { pages: Some(Pages { size: 16, head_major: false }), sources: false, partials: true, codes: None }),
                    bias: Some(Bias::Dense { rows: true, heads: true }),
                    ..decoding
                },
                2,
            ),
            // A cache of codes: `int8` pages of 16 keys with each token's scales, whole; `e4m3` rows of the batch rows' own
            // with scales of each 32 columns, split; `int8` pages of one key holding the values, split.
            (
                "decode_s8_token",
                AttentionSurface {
                    cache: Some(KeyCache {
                        pages: Some(Pages { size: 16, head_major: true }),
                        sources: false,
                        partials: false,
                        codes: Some(Codes { kind: CodeKind::S8, scales: CodeScales::Token }),
                    }),
                    sinks: Some(Sinks::Head),
                    ..decoding
                },
                1,
            ),
            (
                "decode_e4m3_block32",
                AttentionSurface {
                    cache: Some(KeyCache {
                        pages: None,
                        sources: false,
                        partials: true,
                        codes: Some(Codes { kind: CodeKind::E4m3, scales: CodeScales::Block32 }),
                    }),
                    ..decoding
                },
                2,
            ),
            (
                "decode_e5m2_token",
                AttentionSurface {
                    cache: Some(KeyCache {
                        pages: None,
                        sources: false,
                        partials: true,
                        codes: Some(Codes { kind: CodeKind::E5m2, scales: CodeScales::Token }),
                    }),
                    ..decoding
                },
                2,
            ),
            (
                "decode_s8_pages1_in_key",
                AttentionSurface {
                    cache: Some(KeyCache {
                        pages: Some(Pages { size: 1, head_major: true }),
                        sources: false,
                        partials: true,
                        codes: Some(Codes { kind: CodeKind::S8, scales: CodeScales::Token }),
                    }),
                    values_in_key: true,
                    ..decoding
                },
                2,
            ),
        ] {
            let label = format!("{label}_{form}");
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}"),
                block_q: 64,
                value_dim: hd / 2,
                stages: stages.max(2),
                gqa_ratio: 8,
                surface,
                kv_splits: splits,
                packed_heads: 8,
                ..spec.clone()
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
        }
        // Absorbed MLA: queries and keys 576 wide whose leading 512 are the values, one key head for 16 query heads, as
        // the planner tiles it: a prefill, and a decode over head-major pages of 64 keys split, each CTA a part of 256 of
        // the values (`value_parts`) read from its keys' tile (`values_share_keys`).
        if cluster == 1 && stages >= 2 {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let prefill = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                dtype: MmaDType::Bf16,
                batch: 2,
                seq_q: 256,
                seq_kv: 256,
                num_q_heads: 16,
                num_kv_heads: 1,
                head_dim: 576,
                value_dim: 512,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 0,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: true,
                makes: GRADIENTS_MADE,
                split_grads: false,
            };
            let mla = AttentionSurface { layout: AttentionLayout::Bshd, heads: 16, values_in_key: true, ..AttentionSurface::default() };
            let plan = derive_attention_plan(prefill, facts).unwrap_or_else(|e| panic!("plan {label}_mla: {e:?}"));
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}_mla"),
                block_q: plan.block_q,
                block_kv: plan.block_kv,
                head_dim: 576,
                value_dim: 512,
                stages: plan.stages,
                softcap: false,
                gqa_ratio: 16,
                swizzle: plan.swizzle,
                surface: mla,
                ..spec.clone()
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}_mla: {e}"));
            check_clean_cubin(&format!("{label}_mla"), &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            // Values 400 wide: two parts of 208, the second from column 192.
            let uneven = AttentionPlanRequest { value_dim: 400, ..prefill };
            let plan = derive_attention_plan(uneven, facts).unwrap_or_else(|e| panic!("plan {label}_mla_400: {e:?}"));
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}_mla_400"),
                block_q: plan.block_q,
                block_kv: plan.block_kv,
                value_dim: 400,
                stages: plan.stages,
                swizzle: plan.swizzle,
                ..spec.clone()
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}_mla_400: {e}"));
            check_clean_cubin(&format!("{label}_mla_400"), &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            // Unswizzled, `mma.sync`'s tensor maps take boxes of up to 256 columns, whose atoms hold a part's first column
            // inside (keys 512 wide, values 384 in parts of 192): each load is placed by its own column.
            if sm == TargetSm::Sm120a {
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}_mla_unswizzled"),
                    block_q: 64,
                    block_kv: 16,
                    head_dim: 512,
                    value_dim: 384,
                    stages: 1,
                    swizzle: SwizzleMode::None,
                    ..spec.clone()
                };
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}_mla_unswizzled: {e}"));
                check_clean_cubin(&format!("{label}_mla_unswizzled"), &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            }
            let decode = AttentionPlanRequest { kind: AttentionScheduleKind::DecodeSplitKv, seq_q: 2, seq_kv: 4096, page_size: 64, ..prefill };
            let plan = derive_attention_plan(decode, facts).unwrap_or_else(|e| panic!("plan {label}_mla_decode: {e:?}"));
            assert!(plan.uses_tensor_core, "{label}: MLA decodes on the forward");
            let cache = KeyCache { pages: Some(Pages { size: 64, head_major: true }), sources: false, partials: true, codes: None };
            let spec = AttentionCodegenSpec::decoding(format!("rime_{label}_mla_decode"), sm, &decode, &plan, AttentionSurface { cache: Some(cache), ..mla });
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}_mla_decode: {e}"));
            check_clean_cubin(&format!("{label}_mla_decode"), &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
        }
        report
    });

    // Genuine single-stage sparse `spans+bits` (`L_MF_CHK` at `stages == 1`) where a second stage
    // (`225 KiB`) exceeds `sm_80`'s `163 KiB` SMEM budget.
    if ptxas_supports_target(version, TargetSm::Sm80) {
        let st1_label = "attn_fwd_sparse_st1_d256_sm80";
        let st1_spec = AttentionCodegenSpec {
            symbol: format!("rime_{st1_label}"), target_sm: TargetSm::Sm80, direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16, block_q: 64, block_kv: 128, head_dim: 256, value_dim: 128, stages: 1,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
            mask: AttentionMask::Causal, softcap: true, gqa_ratio: 4, swizzle: SwizzleMode::None,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd, heads: 8,
                spans: Some(KeySpans { runs: 2, ids: true, bits: true }), ..AttentionSurface::default()
            },
            kv_splits: 1, packed_heads: 1,
        };
        let generated = emit_attention_ptx(&st1_spec).unwrap_or_else(|e| panic!("emit {st1_label}: {e}"));
        check_clean_cubin(st1_label, &generated, TargetSm::Sm80, &st1_spec.symbol, ptxas, &scratch, &mut report);
    }

    if ptxas_supports_target(version, TargetSm::Sm100a) {
        let fp8_bkv16 = AttentionCodegenSpec {
            symbol: "rime_attn_fwd_fp8_bkv16_sm100a".into(),
            target_sm: TargetSm::Sm100a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::F8E4M3,
            block_q: 128,
            block_kv: 16,
            head_dim: 128,
            value_dim: 128,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: true,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&fp8_bkv16)
            .unwrap_or_else(|e| panic!("emit attn_fwd_fp8_bkv16_sm100a: {e}"));
        check_clean_cubin(
            "attn_fwd_fp8_bkv16_sm100a",
            &generated,
            TargetSm::Sm100a,
            &fp8_bkv16.symbol,
            ptxas,
            &scratch,
            &mut report,
        );
    }

    // Paged/sourced pre-wait prefetch and register-budget-partitioned multi-page (>8 pages, including 16-page
    // and 32-page tiles on 40-reg `setmaxnreg` producers) across Hopper and Blackwell.
    for (ptag, sm, dtype, swz, bkv, hd, dv, stages, pages, sources, persistent_ctas) in [
        ("attn_fwd_persistent_pg128_sm100a", TargetSm::Sm100a, MmaDType::Bf16, SwizzleMode::B128, 64u32, 128u32, 128u32, 3u32, Some(Pages { size: 128, head_major: true }), false, 2u32),
        ("attn_fwd_persistent_pg16_sm100a", TargetSm::Sm100a, MmaDType::Bf16, SwizzleMode::B128, 64, 128, 128, 3, Some(Pages { size: 16, head_major: true }), false, 2),
        ("attn_fwd_persistent_pg8_bkv128_sm100a", TargetSm::Sm100a, MmaDType::Bf16, SwizzleMode::B128, 128, 128, 128, 3, Some(Pages { size: 8, head_major: true }), false, 2),
        ("attn_fwd_persistent_pg8_bkv256_sm100a", TargetSm::Sm100a, MmaDType::Bf16, SwizzleMode::B128, 256, 64, 64, 3, Some(Pages { size: 8, head_major: true }), false, 2),
        ("attn_fwd_nonpersist_pg8_bkv128_sm100a", TargetSm::Sm100a, MmaDType::Bf16, SwizzleMode::B128, 128, 128, 128, 3, Some(Pages { size: 8, head_major: true }), false, 0),
        ("attn_fwd_persistent_sourced_sm100a", TargetSm::Sm100a, MmaDType::Bf16, SwizzleMode::B128, 64, 128, 128, 3, None, true, 2),
        ("attn_fwd_pg8_bkv128_sm90a", TargetSm::Sm90a, MmaDType::Bf16, SwizzleMode::B128, 128, 128, 128, 2, Some(Pages { size: 8, head_major: true }), false, 0),
        ("attn_fwd_pg8_bkv256_32pg_sm90a", TargetSm::Sm90a, MmaDType::Bf16, SwizzleMode::B128, 256, 64, 64, 2, Some(Pages { size: 8, head_major: true }), false, 0),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let pspec = AttentionCodegenSpec {
            symbol: format!("rime_{ptag}"), target_sm: sm, direction: AttentionDirection::Forward,
            dtype, block_q: 64, block_kv: bkv, head_dim: hd, value_dim: dv, stages,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
            mask: AttentionMask::Full, softcap: false, gqa_ratio: 4, swizzle: swz,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd, heads: 32,
                cache: Some(KeyCache { pages, sources, partials: false, codes: None }),
                persistent_batch_ctas: persistent_ctas, ..AttentionSurface::default()
            },
            kv_splits: 1, packed_heads: 4,
        };
        let pgen = emit_attention_ptx(&pspec).unwrap_or_else(|e| panic!("emit {ptag}: {e}"));
        check_clean_cubin(ptag, &pgen, sm, &pspec.symbol, ptxas, &scratch, &mut report);
    }

    let bwd_cases = [
        ("attn_bwd_sm80", TargetSm::Sm80, 64, 64, 64, SwizzleMode::None),
        ("attn_bwd_128x128_d64_sm80", TargetSm::Sm80, 128, 128, 64, SwizzleMode::None),
        ("attn_bwd_64x128_d128_sm80", TargetSm::Sm80, 64, 128, 128, SwizzleMode::None),
        ("attn_bwd_sm90a", TargetSm::Sm90a, 64, 64, 64, SwizzleMode::B128),
        ("attn_bwd_sm100a", TargetSm::Sm100a, 128, 64, 128, SwizzleMode::B128),
        ("attn_bwd_sm103a", TargetSm::Sm103a, 128, 64, 128, SwizzleMode::B128),
        ("attn_bwd_sm120a", TargetSm::Sm120a, 64, 64, 64, SwizzleMode::B128),
    ];
    report.each(&bwd_cases, |&(label, sm, bq, bkv, hd, swz)| {
        let mut report = Report::default();
        if !ptxas_supports_target(version, sm) {
            return report;
        }
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: bq,
            block_kv: bkv,
            head_dim: hd,
            value_dim: hd,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 4,
            swizzle: swz,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(
            label,
            &generated,
            sm,
            &spec.symbol,
            ptxas,
            &scratch,
            &mut report,
        );
        // Tokens' heads with spans of runs, ids and bits and IEEE division; the queries' gradient alone, of values in the
        // keys, narrower than they are.
        for (form, surface) in [
            (
                "surface",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    spans: Some(KeySpans { runs: 2, ids: true, bits: true }),
                    accurate: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "dq",
                AttentionSurface {
                    heads: 8,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                    values_in_key: true,
                    dq_only: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "separable",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    bias: Some(Bias::Separable),
                    bias_grads: true,
                    fill: true,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                    ..AttentionSurface::default()
                },
            ),
            (
                "alibi",
                AttentionSurface {
                    heads: 8,
                    bias: Some(Bias::Key { rows: false, heads: true }),
                    bias_grads: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "dense",
                AttentionSurface {
                    heads: 8,
                    bias: Some(Bias::Dense { rows: true, heads: false }),
                    bias_grads: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "dropped",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    bias: Some(Bias::Separable),
                    bias_grads: true,
                    dropout: Some(Dropout::of_rate(0.1, true, true)),
                    ..AttentionSurface::default()
                },
            ),
            // A delta call's `D` alone: from `O` by the backward's own `dP` product, and by its own walk, with a dropout and
            // without (a sink's rows, whose LSE holds the sink).
            (
                "delta",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                    fill: true,
                    dq_only: true,
                    delta: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "delta_dropped",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    bias: Some(Bias::Separable),
                    dropout: Some(Dropout::of_rate(0.1, true, true)),
                    dq_only: true,
                    delta: true,
                    delta_products: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "delta_products",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                    dq_only: true,
                    delta: true,
                    delta_products: true,
                    ..AttentionSurface::default()
                },
            ),
            // A gated delta call's output gradient through the gate and the gate's own, of each column and of each head.
            (
                "delta_gated",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    gate: Some(Gate { act: GateAct::Silu, per_head: false, scale: 0.75f32.to_bits(), keeps_ungated: false, dtype: ReductionIoDType::Bf16 }),
                    dq_only: true,
                    delta: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "delta_gated_head",
                AttentionSurface {
                    heads: 8,
                    gate: Some(Gate { act: GateAct::Softplus, per_head: true, scale: 1.0f32.to_bits(), keeps_ungated: false, dtype: ReductionIoDType::Bf16 }),
                    dq_only: true,
                    delta: true,
                    ..AttentionSurface::default()
                },
            ),
            // `dQ` and `dK` turned back by their rotations, the trailing half of each head; `dQ`'s partials in the order of
            // their key tiles.
            (
                "rotations",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    rope_pullback: Some(RopePullback {
                        rope: Rope { rotary_dim: hd / 2, interleaved: false, trailing: true, rows: true },
                        query: true,
                        key: true,
                    }),
                    ..AttentionSurface::default()
                },
            ),
            // Deterministic with a separable bias's gradients: its queries' terms in the turns, its keys' in the order of
            // the warps.
            (
                "deterministic_bias",
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    deterministic: true,
                    bias: Some(Bias::Separable),
                    bias_grads: true,
                    ..AttentionSurface::default()
                },
            ),
            (
                "deterministic",
                AttentionSurface {
                    heads: 8,
                    deterministic: true,
                    rope_pullback: Some(RopePullback {
                        rope: Rope { rotary_dim: hd, interleaved: true, trailing: false, rows: false },
                        query: true,
                        key: false,
                    }),
                    ..AttentionSurface::default()
                },
            ),
        ] {
            let label = format!("{label}_{form}");
            let spec = AttentionCodegenSpec { symbol: format!("rime_{label}"), value_dim: hd / 2, surface, ..spec.clone() };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            // A call of two passes' pass of the queries' gradient, which holds each tile of queries and walks the keys.
            if two_passes(&spec.surface) {
                let label = format!("{label}_queries");
                let queries = AttentionCodegenSpec { symbol: format!("rime_{label}"), direction: AttentionDirection::BackwardDq, ..spec.clone() };
                let generated = emit_attention_ptx(&queries).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                check_clean_cubin(&label, &generated, sm, &queries.symbol, ptxas, &scratch, &mut report);
                if sm == TargetSm::Sm80 && bq == 128 && bkv == 128 && spec.surface.bias_grads {
                    let f16_label = format!("{label}_f16");
                    let f16_queries = AttentionCodegenSpec {
                        symbol: format!("rime_{f16_label}"),
                        dtype: MmaDType::F16,
                        value_dim: hd,
                        ..queries
                    };
                    let generated = emit_attention_ptx(&f16_queries).unwrap_or_else(|e| panic!("emit {f16_label}: {e}"));
                    check_clean_cubin(&f16_label, &generated, sm, &f16_queries.symbol, ptxas, &scratch, &mut report);
                }
            }
        }
        report
    });
    // Hopper warp-specialized FA3 backward: 64x128 2-WG KV-split (3-stage overlapped, D=64/128)
    // and 64x64 2-WG col-split single-pass D=256 (0 B spills under setmaxnreg 40 / 232).
    if ptxas_supports_target(version, TargetSm::Sm90a) {
        for (label, bkv, hd, stages) in [
            ("attn_bwd_kvsplit_d64_sm90a", 128u32, 64u32, 3u32),
            ("attn_bwd_kvsplit_d128_sm90a", 128, 128, 3),
            ("attn_bwd_colsplit_d256_sm90a", 64, 256, 2),
        ] {
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}"),
                target_sm: TargetSm::Sm90a,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 64,
                block_kv: bkv,
                head_dim: hd,
                value_dim: hd,
                stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: true,
                mask: AttentionMask::Causal,
                softcap: false,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 8, ..AttentionSurface::default() },
                kv_splits: 1,
                packed_heads: 1,
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(label, &generated, TargetSm::Sm90a, &spec.symbol, ptxas, &scratch, &mut report);
        }
        // Gated packed wide-head (D=256) backward (both BF16 `dO` at 2 stages and FP32 `split_grads` `dO` at
        // 1 stage, with packed `spans`/`ids` + rotary pullback on both query and key): certifies single-pass
        // (P1-8) and deterministic two-pass fit SMEM on Hopper and Blackwell at 0 B spill under `(40, 232)`.
        for (sm_tag, sm) in [("sm90a", TargetSm::Sm90a), ("sm100a", TargetSm::Sm100a)] {
            if !ptxas_supports_target(version, sm) {
                continue;
            }
            for (grad_tag, split_grads, accurate, uses_pdl, stages) in [
                ("split_grads", true, false, false, 1u32),
                ("split_grads_acc", true, true, true, 1u32),
                ("bf16", false, false, false, 2u32),
            ] {
                for (mode_tag, direction, deterministic) in [
                    ("1pass", AttentionDirection::BackwardDkvDq, false),
                    ("dkv", AttentionDirection::BackwardDkvDq, true),
                    ("dq", AttentionDirection::BackwardDq, true),
                ] {
                    let label = format!("attn_bwd_d256_{grad_tag}_rope_{mode_tag}_{sm_tag}");
                    let spec = AttentionCodegenSpec {
                        symbol: format!("rime_{label}"),
                        target_sm: sm,
                        direction,
                        dtype: MmaDType::Bf16,
                        block_q: 64,
                        block_kv: 64,
                        head_dim: 256,
                        value_dim: 256,
                        stages,
                        cluster_ctas: 1,
                        allow_nonportable_cluster: false,
                        uses_cta_group_2: false,
                        uses_pdl,
                        mask: AttentionMask::Causal,
                        softcap: false,
                        gqa_ratio: 4,
                        swizzle: SwizzleMode::B128,
                        surface: AttentionSurface {
                            layout: AttentionLayout::Bshd,
                            heads: 16,
                            spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                            rope_pullback: Some(RopePullback {
                                rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true },
                                query: true,
                                key: true,
                            }),
                            deterministic,
                            split_grads,
                            accurate,
                            ..AttentionSurface::default()
                        },
                        kv_splits: 1,
                        packed_heads: 1,
                    };
                    let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                    check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
                }
            }
            // Default zero-SMEM coalesced subwarp-per-row gated `attention_delta` across `vec_w = 8` (`narrow_output=true`,
            // `row_lanes ∈ {4, 16, 32}` for `D=32`, `D=72` predicated per-head, `D=256`), `vec_w = 4` (mixed BF16/FP32 `O`
            // and FP32 `dO` at `D=256`), and `accurate=true` gated `narrow_output=true` at `D=64`.
            for (delta_tag, dv, split_grads, narrow_output, per_head, accurate) in [
                ("bf16_narrow_d32", 32u32, false, true, false, false),
                ("bf16_narrow_d64_acc", 64, false, true, false, true),
                ("bf16_narrow_d72_ph", 72, false, true, true, false),
                ("bf16_narrow_d256", 256, false, true, false, false),
                ("bf16_mixed_d256", 256, false, false, false, false),
                ("f32_d256", 256, true, false, false, false),
            ] {
                let label = format!("attn_delta_vec_gated_{delta_tag}_{sm_tag}");
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}"),
                    target_sm: sm,
                    direction: AttentionDirection::BackwardDkvDq,
                    dtype: MmaDType::Bf16,
                    block_q: 64,
                    block_kv: 64,
                    head_dim: dv,
                    value_dim: dv,
                    stages: 1,
                    cluster_ctas: 1,
                    allow_nonportable_cluster: false,
                    uses_cta_group_2: false,
                    uses_pdl: true,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    gqa_ratio: 4,
                    swizzle: SwizzleMode::B128,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 16,
                        gate: Some(Gate { act: GateAct::Sigmoid, per_head, scale: 1.0f32.to_bits(), keeps_ungated: false, dtype: ReductionIoDType::Bf16 }),
                        delta: true,
                        delta_products: false,
                        dq_only: true,
                        split_grads,
                        narrow_output,
                        accurate,
                        ..AttentionSurface::default()
                    },
                    kv_splits: 1,
                    packed_heads: 1,
                };
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                if !accurate {
                    assert_eq!(generated.smem_bytes, 0, "{label} must use zero SMEM");
                    assert_eq!(generated.tmem_columns, 0, "{label} must use zero TMEM");
                }
                check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            }
            if sm == TargetSm::Sm90a {
                // Certify Hopper `128x64 st=2` and `128x32 st=3` `D=256` ping-pong forward across surface variants (0 B spill).
                let base_128 = AttentionSurface { layout: AttentionLayout::Bshd, heads: 8, ..AttentionSurface::default() };
                let packed_128 = AttentionSurface {
                    spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                    gate: Some(Gate { act: GateAct::Sigmoid, per_head: false, scale: 1.0f32.to_bits(), keeps_ungated: true, dtype: ReductionIoDType::Bf16 }),
                    query_prologue: Some(QueryPrologue {
                        norm_eps: Some(1e-6f32.to_bits()),
                        rope: Some(Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: false }),
                        rope_first: false,
                        keeps: true,
                    }),
                    ..base_128
                };
                for (tag, bkv, st, softcap, surface) in [
                    ("128x64_st2_plain", 64u32, 2u32, false, base_128),
                    ("128x32_st3_plain", 32, 3, false, base_128),
                    ("128x64_st2_packed", 64, 2, false, packed_128),
                    ("128x32_st3_packed", 32, 3, false, packed_128),
                    ("128x64_st2_acc", 64, 2, false, AttentionSurface { accurate: true, ..base_128 }),
                    ("128x64_st2_cap", 64, 2, true, base_128),
                    ("128x64_st2_drop", 64, 2, false, AttentionSurface { dropout: Some(Dropout::of_rate(0.1, true, false)), ..base_128 }),
                ] {
                    let label = format!("attn_fwd_d256_{tag}_sm90a");
                    let spec = AttentionCodegenSpec {
                        symbol: format!("rime_{label}"),
                        target_sm: sm,
                        direction: AttentionDirection::Forward,
                        dtype: MmaDType::Bf16,
                        block_q: 128,
                        block_kv: bkv,
                        head_dim: 256,
                        value_dim: 256,
                        stages: st,
                        cluster_ctas: 1,
                        allow_nonportable_cluster: false,
                        uses_cta_group_2: false,
                        uses_pdl: true,
                        mask: AttentionMask::Causal,
                        softcap,
                        gqa_ratio: 4,
                        swizzle: SwizzleMode::B128,
                        surface,
                        kv_splits: 1,
                        packed_heads: 1,
                    };
                    let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                    check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
                }
                // Hopper `gqa_splits = 4` causal D=256 backward with partial RoPE + spans+ids.
                let label = "attn_bwd_d256_gqa_split4_rope_spans_sm90a";
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}"),
                    target_sm: sm,
                    direction: AttentionDirection::BackwardDkvDq,
                    dtype: MmaDType::Bf16,
                    block_q: 64,
                    block_kv: 64,
                    head_dim: 256,
                    value_dim: 256,
                    stages: 2,
                    cluster_ctas: 1,
                    allow_nonportable_cluster: false,
                    uses_cta_group_2: false,
                    uses_pdl: true,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    gqa_ratio: 4,
                    swizzle: SwizzleMode::B128,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 8,
                        spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                        rope_pullback: Some(RopePullback {
                            rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: false },
                            query: true,
                            key: true,
                        }),
                        gqa_splits: 4,
                        ..AttentionSurface::default()
                    },
                    kv_splits: 1,
                    packed_heads: 1,
                };
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                check_clean_cubin(label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
                // Hopper `128x128 st=3` `D=128` forward (issue-only ping-pong + causal remap) and
                // `64x128 st=3 D=128` dense backward (`use_rs_dq` + `(24, 240)` `setmaxnreg`).
                for (lbl, dir, bq, bkv) in [
                    ("attn_fwd_d128_128x128_st3_pp_sm90a", AttentionDirection::Forward, 128u32, 128u32),
                    ("attn_bwd_d128_64x128_st3_rsdq_sm90a", AttentionDirection::BackwardDkvDq, 64, 128),
                ] {
                    let sp_h = AttentionCodegenSpec {
                        symbol: format!("rime_{lbl}"),
                        direction: dir,
                        block_q: bq,
                        block_kv: bkv,
                        head_dim: 128,
                        value_dim: 128,
                        stages: 3,
                        surface: AttentionSurface {
                            layout: AttentionLayout::Bshd,
                            heads: 32,
                            narrow_output: dir == AttentionDirection::Forward,
                            output_only: dir != AttentionDirection::Forward,
                            ..AttentionSurface::default()
                        },
                        ..spec.clone()
                    };
                    let gen_h = emit_attention_ptx(&sp_h).unwrap_or_else(|e| panic!("emit {lbl}: {e}"));
                    check_clean_cubin(lbl, &gen_h, sm, &sp_h.symbol, ptxas, &scratch, &mut report);
                }
            }
            // Blackwell `128x64` `split_bf16_128` ping-pong (including `gqa_splits = 4`) + `dq_asym` at `D=256`,
            // plus `128x128` `D=64` 512-TMEM `disjoint_dq` & `D=128` 230 KiB `asym_q_ring` 1-CTA backward.
            if sm == TargetSm::Sm100a {
                let label = "attn_bwd_d256_split128_gqa_split4_sm100a";
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}"),
                    target_sm: sm,
                    direction: AttentionDirection::BackwardDkvDq,
                    dtype: MmaDType::Bf16,
                    block_q: 128,
                    block_kv: 64,
                    head_dim: 256,
                    value_dim: 256,
                    stages: 1,
                    cluster_ctas: 1,
                    allow_nonportable_cluster: false,
                    uses_cta_group_2: false,
                    uses_pdl: true,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    gqa_ratio: 4,
                    swizzle: SwizzleMode::B128,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 8,
                        separate_dq: true,
                        rope_pullback: Some(RopePullback {
                            rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: false },
                            query: false,
                            key: true,
                        }),
                        gqa_splits: 4,
                        ..AttentionSurface::default()
                    },
                    kv_splits: 1,
                    packed_heads: 1,
                };
                for (tag, hd, dv, st, want_smem, want_tmem) in [
                    ("d64_wide512", 64u32, 64u32, 2u32, 164_864u32, 512u32),
                    ("d128_asym230k", 128, 128, 1, 230_400, 512),
                    ("d192v32_asym230k", 192, 32, 1, 230_400, 512),
                ] {
                    let lbl = format!("attn_bwd_{tag}_sm100a");
                    let sp = AttentionCodegenSpec {
                        symbol: format!("rime_{lbl}"),
                        block_kv: 128,
                        head_dim: hd,
                        value_dim: dv,
                        stages: st,
                        surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 32, output_only: true, ..AttentionSurface::default() },
                        ..spec.clone()
                    };
                    let emitted = emit_attention_ptx(&sp).unwrap_or_else(|e| panic!("emit {lbl}: {e}"));
                    assert_eq!((emitted.smem_bytes, emitted.tmem_columns), (want_smem, want_tmem), "{lbl}");
                    check_clean_cubin(&lbl, &emitted, sm, &sp.symbol, ptxas, &scratch, &mut report);
                }
                // Blackwell forward of one softmax warpgroup (192t) and two (384t), alone and in pairs,
                // 4-WG `Tcgen05KeysFirst` backward (`64x128` 512t `D=64/128`, `softcap`, `gqa_splits=4`), and
                // 3-WG warp-specialized `pair_bwd` (`384t/CTA`, `D=256 st=1` & `D=128 st=2`).
                for (tag, dir, (bq, bkv, hd, st), pair, separate_dq, softcap, gqa_splits, want_t) in [
                    ("fwd_128x128_d128", AttentionDirection::Forward, (128, 128, 128, 3), false, false, false, 0u32, 192u32),
                    ("fwd_256x128_d128_3k2v", AttentionDirection::Forward, (256, 128, 128, 2), false, false, false, 0, 384),
                    ("fwd_256x128_d64", AttentionDirection::Forward, (256, 128, 64, 4), false, false, false, 0, 384),
                    ("fwd_pair_256x128_d256", AttentionDirection::Forward, (256, 128, 256, 2), true, false, false, 0, 192),
                    ("fwd_pair_512x128_d64", AttentionDirection::Forward, (512, 128, 64, 3), true, false, false, 0, 384),
                    ("fwd_pair_512x128_d128", AttentionDirection::Forward, (512, 128, 128, 3), true, false, false, 0, 384),
                    ("bwd_kf_64x128_d64", AttentionDirection::BackwardDkvDq, (64, 128, 64, 4), false, false, false, 0, 512),
                    ("bwd_kf_64x128_d128", AttentionDirection::BackwardDkvDq, (64, 128, 128, 3), false, false, false, 0, 512),
                    ("bwd_kf_64x128_d128_sc_gs4", AttentionDirection::BackwardDkvDq, (64, 128, 128, 3), false, false, true, 4, 512),
                    ("bwd_pair3wg_d256_st1", AttentionDirection::BackwardDkvDq, (128, 128, 256, 1), true, false, false, 0, 384),
                    ("bwd_pair3wg_d128_st2", AttentionDirection::BackwardDkvDq, (128, 128, 128, 2), true, false, false, 0, 384),
                    ("bwd_pk64_d256_st2", AttentionDirection::BackwardDkvDq, (64, 128, 256, 2), true, true, false, 0, 384),
                ] {
                    let lbl = format!("attn_{tag}_sm100a");
                    let sp = AttentionCodegenSpec {
                        symbol: format!("rime_{lbl}"),
                        direction: dir,
                        block_q: bq,
                        block_kv: bkv,
                        head_dim: hd,
                        value_dim: hd,
                        stages: st,
                        cluster_ctas: if pair { 2 } else { 1 },
                        uses_cta_group_2: pair,
                        softcap,
                        surface: AttentionSurface {
                            layout: AttentionLayout::Bshd,
                            heads: 32,
                            narrow_output: dir == AttentionDirection::Forward,
                            separate_dq,
                            output_only: dir != AttentionDirection::Forward,
                            gqa_splits,
                            ..AttentionSurface::default()
                        },
                        ..spec.clone()
                    };
                    let emitted = emit_attention_ptx(&sp).unwrap_or_else(|e| panic!("emit {lbl}: {e}"));
                    assert_eq!(emitted.threads_per_block, want_t, "{lbl}: threads mismatch");
                    check_clean_cubin(&lbl, &emitted, sm, &sp.symbol, ptxas, &scratch, &mut report);
                }
                // Blackwell D=256 QSA sparse-bits + packed-head + RoPE / prologue 0-spill certs (`Tcgen05PairedKeys64` + `3K+2V` fwd).
                let mk_pk64_sparse = |sym: &str, pk: u32, rope: Option<RopePullback>| AttentionCodegenSpec {
                    symbol: sym.into(),
                    direction: AttentionDirection::BackwardDkvDq,
                    block_q: 64,
                    block_kv: 128,
                    head_dim: 256,
                    value_dim: 256,
                    stages: 2,
                    cluster_ctas: 2,
                    uses_cta_group_2: true,
                    gqa_ratio: pk,
                    packed_heads: pk,
                    surface: AttentionSurface {
                        layout: AttentionLayout::Bshd,
                        heads: 16,
                        separate_dq: true,
                        spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                        rope_pullback: rope,
                        ..AttentionSurface::default()
                    },
                    ..spec.clone()
                };
                for (qsa_tag, qsa_spec, want_t) in [
                    (
                        "bwd_pk64_d256_sparse_pk8_rope",
                        mk_pk64_sparse(
                            "rime_attn_bwd_pk64_d256_sparse_pk8_rope_sm100a",
                            8,
                            Some(RopePullback {
                                rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true },
                                query: true,
                                key: true,
                            }),
                        ),
                        384u32,
                    ),
                    (
                        "bwd_pk64_d256_sparse_pk1",
                        mk_pk64_sparse("rime_attn_bwd_pk64_d256_sparse_pk1_sm100a", 1, None),
                        384,
                    ),
                    (
                        "fwd_d256_3k2v_prologue_sparse_pk8",
                        AttentionCodegenSpec {
                            symbol: "rime_attn_fwd_d256_3k2v_prologue_sparse_pk8_sm100a".into(),
                            direction: AttentionDirection::Forward,
                            block_q: 128,
                            block_kv: 64,
                            head_dim: 256,
                            value_dim: 256,
                            stages: 2,
                            cluster_ctas: 1,
                            uses_cta_group_2: false,
                            gqa_ratio: 8,
                            packed_heads: 8,
                            surface: AttentionSurface {
                                layout: AttentionLayout::Bshd,
                                heads: 16,
                                narrow_output: true,
                                spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                                gate: Some(rime_ptx::codegen::attention::Gate {
                                    act: rime_ptx::codegen::attention::GateAct::Sigmoid,
                                    per_head: false,
                                    scale: 1.0f32.to_bits(),
                                    keeps_ungated: false,
                                    dtype: rime_ptx::codegen::reduction::ReductionIoDType::Bf16,
                                }),
                                query_prologue: Some(rime_ptx::codegen::attention::QueryPrologue {
                                    norm_eps: Some(1e-6f32.to_bits()),
                                    rope: Some(Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true }),
                                    rope_first: false,
                                    keeps: false,
                                }),
                                ..AttentionSurface::default()
                            },
                            ..spec.clone()
                        },
                        192,
                    ),
                ] {
                    let lbl = format!("attn_{qsa_tag}_sm100a");
                    let emitted = emit_attention_ptx(&qsa_spec).unwrap_or_else(|e| panic!("emit {lbl}: {e}"));
                    assert_eq!(emitted.threads_per_block, want_t, "{lbl}: threads mismatch");
                    check_clean_cubin(&lbl, &emitted, sm, &qsa_spec.symbol, ptxas, &scratch, &mut report);
                }
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                check_clean_cubin(label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            }
            // Blackwell 128x64 `split_bf16_128` ping-pong + `dq_asym` (`2*K + 1*V` + TMEM `dS`) at `D=256`.
            if sm == TargetSm::Sm100a {
                for (mode_tag, direction) in [
                    ("split128_dkv", AttentionDirection::BackwardDkvDq),
                    ("dq_asym", AttentionDirection::BackwardDq),
                ] {
                    let label = format!("attn_bwd_d256_{mode_tag}_{sm_tag}");
                    let spec = AttentionCodegenSpec {
                        symbol: format!("rime_{label}"),
                        target_sm: sm,
                        direction,
                        dtype: MmaDType::Bf16,
                        block_q: 128,
                        block_kv: 64,
                        head_dim: 256,
                        value_dim: 256,
                        stages: 1,
                        cluster_ctas: 1,
                        allow_nonportable_cluster: false,
                        uses_cta_group_2: false,
                        uses_pdl: true,
                        mask: AttentionMask::Full,
                        softcap: false,
                        gqa_ratio: 4,
                        swizzle: SwizzleMode::B128,
                        surface: AttentionSurface {
                            layout: AttentionLayout::Bshd,
                            heads: 16,
                            spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
                            rope_pullback: Some(RopePullback {
                                rope: Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true },
                                query: true,
                                key: true,
                            }),
                            deterministic: true,
                            ..AttentionSurface::default()
                        },
                        kv_splits: 1,
                        packed_heads: 1,
                    };
                    let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                    check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
                }
            }
        }
        // P1-5 + P1-6: Partial head-pack decode (`Qwen 28/4`, GQA=7 packed into 64/128 rows -> 63/126 valid rows,
        // swapped grid with batch on grid.x) compiles at 0 B spill across Ampere, Hopper, Blackwell, and SM120.
        for (sm_tag, sm, block_q, swizzle) in [
            ("sm80", TargetSm::Sm80, 64, SwizzleMode::None),
            ("sm90a", TargetSm::Sm90a, 64, SwizzleMode::B128),
            ("sm100a", TargetSm::Sm100a, 128, SwizzleMode::B128),
            ("sm120a", TargetSm::Sm120a, 64, SwizzleMode::B128),
        ] {
            if !ptxas_supports_target(version, sm) {
                continue;
            }
            let label = format!("attn_decode_gqa7_packed_{sm_tag}");
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}"),
                target_sm: sm,
                direction: AttentionDirection::Forward,
                dtype: MmaDType::Bf16,
                block_q,
                block_kv: 64,
                head_dim: 128,
                value_dim: 128,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 7,
                swizzle,
                surface: AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 28,
                    cache: Some(KeyCache { pages: None, sources: false, partials: false, codes: None }),
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 7,
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
        }
        // P1-4: SM120a TMA forward with `spans.bits` continuous cross-chunk compaction compiles at 0 B spill.
        if ptxas_supports_target(version, TargetSm::Sm120a) {
            let label = "attn_fwd_sm120a_spans_bits";
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}"),
                target_sm: TargetSm::Sm120a,
                direction: AttentionDirection::Forward,
                dtype: MmaDType::Bf16,
                block_q: 64,
                block_kv: 64,
                head_dim: 128,
                value_dim: 128,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface {
                    layout: AttentionLayout::Bhsd,
                    heads: 4,
                    spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(label, &generated, TargetSm::Sm120a, &spec.symbol, ptxas, &scratch, &mut report);
        }
        // Ampere `sm_80` / `sm_86` 1-frag split-KV `D=256` forward & `output_only` `q_2frag` backward.
        type AmpereCert = (&'static str, TargetSm, &'static str, AttentionDirection, [u32; 4], u32);
        let ampere_cases: &[AmpereCert] = &[
            ("fwd_d256_128x96_st1", TargetSm::Sm80, "sm_80", AttentionDirection::Forward, [128, 96, 256, 1], 256),
            ("bwd_d128_64x128_st2_outonly", TargetSm::Sm80, "sm_80", AttentionDirection::BackwardDkvDq, [64, 128, 128, 2], 256),
            ("fwd_d256_64x64_st1", TargetSm::Sm86, "sm_86", AttentionDirection::Forward, [64, 64, 256, 1], 128),
            ("fwd_d128_64x64_st1", TargetSm::Sm86, "sm_86", AttentionDirection::Forward, [64, 64, 128, 1], 128),
            ("bwd_d128_64x64_st1_outonly", TargetSm::Sm86, "sm_86", AttentionDirection::BackwardDkvDq, [64, 64, 128, 1], 128),
            ("bwd_d64_64x64_st2_outonly", TargetSm::Sm86, "sm_86", AttentionDirection::BackwardDkvDq, [64, 64, 64, 2], 128),
            ("bwd_d64_64x128_st2_outonly", TargetSm::Sm86, "sm_86", AttentionDirection::BackwardDkvDq, [64, 128, 64, 2], 256),
        ];
        for &(tag, sm, sm_tag, dir, [bq, bkv, hd, st], want_t) in ampere_cases {
            if !ptxas_supports_target(version, sm) {
                continue;
            }
            let lbl = format!("attn_{tag}_{sm_tag}");
            let sp = AttentionCodegenSpec {
                symbol: format!("rime_{lbl}"), target_sm: sm, direction: dir, dtype: MmaDType::Bf16,
                block_q: bq, block_kv: bkv, head_dim: hd, value_dim: hd, stages: st,
                cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false,
                uses_pdl: false, mask: AttentionMask::Causal, softcap: false, gqa_ratio: 4,
                swizzle: SwizzleMode::None, kv_splits: 1, packed_heads: 1,
                surface: AttentionSurface {
                    layout: AttentionLayout::Bshd, heads: 32,
                    narrow_output: dir == AttentionDirection::Forward,
                    output_only: dir != AttentionDirection::Forward,
                    ..AttentionSurface::default()
                },
            };
            let emitted = emit_attention_ptx(&sp).unwrap_or_else(|e| panic!("emit {lbl}: {e}"));
            assert_eq!(emitted.threads_per_block, want_t, "{lbl}: threads mismatch");
            check_clean_cubin(&lbl, &emitted, sm, &sp.symbol, ptxas, &scratch, &mut report);
        }
    }
    // Tiles of 128 queries and 128 keys on Blackwell, whose maps of rows make no lane: the gradients of a key's own bias and
    // of a separable bias's columns, summed in the order of the warps.
    for (label, sm) in [("attn_bwd_square_sm100a", TargetSm::Sm100a), ("attn_bwd_square_sm103a", TargetSm::Sm103a)] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        for (form, bias) in [("key", Bias::Key { rows: true, heads: true }), ("separable", Bias::Separable)] {
            let label = format!("{label}_{form}");
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}"),
                target_sm: sm,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 128,
                block_kv: 128,
                head_dim: 64,
                value_dim: 64,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Causal,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: 8,
                    deterministic: true,
                    bias: Some(bias),
                    bias_grads: true,
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            // Its pass of the queries' gradient, of the same tiles.
            let label = format!("{label}_queries");
            let queries = AttentionCodegenSpec { symbol: format!("rime_{label}"), direction: AttentionDirection::BackwardDq, ..spec };
            let generated = emit_attention_ptx(&queries).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &queries.symbol, ptxas, &scratch, &mut report);
        }
    }
    // Heads 256 wide over packed documents, as Qwen-class models train (16 query heads to 2 of keys): each tile of keys
    // takes two CTAs, `dV` in one and `dK` with `dQ` in the other.
    for (label, sm) in [("attn_bwd_wide_sm100a", TargetSm::Sm100a), ("attn_bwd_wide_sm103a", TargetSm::Sm103a)] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 128,
            head_dim: 256,
            value_dim: 256,
            stages: 1,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: true,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 8,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 16,
                spans: Some(KeySpans { runs: 1, ids: true, bits: false }),
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
        // Capped, with a dropout and the gradient of a separable bias: the keys' CTA keeps the probabilities whole.
        let label = format!("{label}_dropped");
        let surface = AttentionSurface { bias: Some(Bias::Separable), bias_grads: true, dropout: Some(Dropout::of_rate(0.1, false, false)), ..spec.surface };
        let spec = AttentionCodegenSpec { symbol: format!("rime_{label}"), softcap: true, surface, ..spec };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
    }
    // Heads 72 wide (DiT-XL's 1152 over 16 heads) and 8 wide, forward and backward on every family as the planner tiles
    // them: tiles of whole steps of the products' 16 columns, those past the head zeros that the loads fill (a tensor
    // map's past its tensor, a copy's of no bytes) and no store writes back; and fp32 operands as `mma.sync`'s TF32
    // (`m16n8k8`) on every family, Hopper's and Blackwell's tiles loaded by TMA (`products_family`), at the highest
    // precision too.
    for (sm, width, dtype) in [
        (TargetSm::Sm80, 72, MmaDType::Bf16),
        (TargetSm::Sm86, 64, MmaDType::Bf16),
        (TargetSm::Sm86, 128, MmaDType::Bf16),
        (TargetSm::Sm90a, 72, MmaDType::Bf16),
        (TargetSm::Sm100a, 72, MmaDType::Bf16),
        (TargetSm::Sm120a, 72, MmaDType::Bf16),
        (TargetSm::Sm90a, 8, MmaDType::Bf16),
        (TargetSm::Sm100a, 8, MmaDType::Bf16),
        (TargetSm::Sm80, 128, MmaDType::Tf32),
        (TargetSm::Sm120a, 72, MmaDType::Tf32),
        (TargetSm::Sm90a, 128, MmaDType::Tf32),
        (TargetSm::Sm100a, 64, MmaDType::Tf32),
        (TargetSm::Sm103a, 72, MmaDType::Tf32),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        for (direction, kind) in [
            (AttentionDirection::Forward, AttentionScheduleKind::PrefillForward),
            (AttentionDirection::BackwardDkvDq, AttentionScheduleKind::PrefillBackward),
        ] {
            let label = format!(
                "attn_{}_{}_d{width}_{}",
                if kind == AttentionScheduleKind::PrefillForward { "fwd" } else { "bwd" },
                dtype.ptx_elem(),
                sm.ptx_arch_name().unwrap_or("sm")
            );
            let request = AttentionPlanRequest {
                kind,
                dtype,
                batch: 1,
                seq_q: 1024,
                seq_kv: 1024,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: width,
                value_dim: width,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 0,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            };
            let plan = derive_attention_plan(request, NvidiaTargetFacts::for_sm(sm).unwrap()).unwrap_or_else(|e| panic!("plan {label}: {e:?}"));
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_{label}"),
                target_sm: sm,
                direction,
                dtype,
                block_q: plan.block_q,
                block_kv: plan.block_kv,
                head_dim: width,
                value_dim: width,
                stages: plan.stages,
                cluster_ctas: plan.cluster_ctas,
                allow_nonportable_cluster: false,
                uses_cta_group_2: plan.uses_cta_group_2,
                uses_pdl: false,
                mask: AttentionMask::Causal,
                softcap: false,
                gqa_ratio: 4,
                swizzle: plan.swizzle,
                surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 16, ..AttentionSurface::default() },
                kv_splits: 1,
                packed_heads: 1,
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            // An output gradient in fp32 beside BF16 operands (`split_grads`): the backward's products and a delta call's
            // `D` take its two halves, on `mma.sync` with every family (`products_family`); and fp32 delta calls of either
            // form. Each as the planner tiles it.
            let deltas: &[(&str, bool, bool, bool)] = match (dtype, direction) {
                (MmaDType::Bf16, AttentionDirection::BackwardDkvDq) => &[("fp32_grad", true, false, false), ("fp32_grad_delta", true, true, false)],
                (MmaDType::Tf32, AttentionDirection::BackwardDkvDq) => &[("delta", false, true, false), ("delta_products", false, true, true)],
                _ => &[],
            };
            for &(suffix, split_grads, delta, delta_products) in deltas {
                let label = format!("{label}_{suffix}");
                let makes = if delta {
                    BackwardMakes { key_grads: false, query_grads: false, bias_grads: false, delta_of_output: !delta_products, adds_query_grads: false, ordered_band: false }
                } else {
                    GRADIENTS_MADE
                };
                let plan = derive_attention_plan(AttentionPlanRequest { split_grads, makes, ..request }, NvidiaTargetFacts::for_sm(sm).unwrap())
                    .unwrap_or_else(|e| panic!("plan {label}: {e:?}"));
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}"),
                    block_q: plan.block_q,
                    block_kv: plan.block_kv,
                    stages: plan.stages,
                    swizzle: plan.swizzle,
                    surface: AttentionSurface { split_grads, delta, delta_products, dq_only: delta, ..spec.surface },
                    ..spec.clone()
                };
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            }
            // At the highest precision, fp32 operands' products of three of their TF32 parts.
            if dtype == MmaDType::Tf32 {
                let label = format!("{label}_highest");
                let spec = AttentionCodegenSpec {
                    symbol: format!("rime_{label}"),
                    surface: AttentionSurface { highest: true, ..spec.surface },
                    ..spec
                };
                let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
                check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
            }
        }
    }
    // A pair of Blackwell CTAs over value heads whose halves no swizzle atom divides (72, 80 and 112 columns): each CTA's
    // half of the values whole 32-byte atoms (`plan::pair_value_cols`).
    for (sm, dv) in [(TargetSm::Sm100a, 72), (TargetSm::Sm100a, 80), (TargetSm::Sm103a, 112)] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let label = format!("attn_fwd_pair_dv{dv}_{}", sm.ptx_arch_name().unwrap_or("sm"));
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 256,
            block_kv: 128,
            head_dim: 64,
            value_dim: dv,
            stages: 2,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: true,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
    }
    // Blackwell `cta_group::2` single-pass 128x128 backward (`D=256 st=1`, `D=128 st=2`), Hopper
    // `64x128 st=2` `split_grads=true`, Hopper FA3 `128x128 D=64` `q_split` backward (plain & `split_grads`),
    // and Hopper FA3 `192x128 D=64` 3-consumer-WG forward compile spill-free under ptxas.
    for (sm, dir, bq, bkv, hd, st, cg2, split_grads) in [
        (TargetSm::Sm100a, AttentionDirection::BackwardDkvDq, 128u32, 128u32, 256u32, 1u32, true, false),
        (TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 128, 128, 256, 1, true, false),
        (TargetSm::Sm103a, AttentionDirection::BackwardDkvDq, 128, 128, 128, 2, true, false),
        (TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, 64, 128, 128, 2, false, true),
        (TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, 128, 128, 64, 3, false, false),
        (TargetSm::Sm90a, AttentionDirection::BackwardDkvDq, 128, 128, 64, 2, false, true),
        (TargetSm::Sm90a, AttentionDirection::Forward, 192, 128, 64, 4, false, false),
        (TargetSm::Sm90a, AttentionDirection::Forward, 192, 64, 80, 3, false, false),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let kind = if dir == AttentionDirection::Forward { "fwd" } else { "bwd" };
        let tag = if cg2 { "pair" } else if dir == AttentionDirection::Forward { "3wg" } else if bq == 128 { if split_grads { "qsplit_sg" } else { "qsplit" } } else { "split_grads" };
        let label = format!("attn_{kind}_{tag}_d{hd}_st{st}_{}", sm.ptx_arch_name().unwrap_or("sm"));
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: dir,
            dtype: MmaDType::Bf16,
            block_q: bq,
            block_kv: bkv,
            head_dim: hd,
            value_dim: hd,
            stages: st,
            cluster_ctas: if cg2 { 2 } else { 1 },
            allow_nonportable_cluster: false,
            uses_cta_group_2: cg2,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 4,
            swizzle: if hd == 80 { SwizzleMode::B32 } else { SwizzleMode::B128 },
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 8,
                split_grads,
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
    }
    // Heads wider than 128 with `mma.sync` and on Hopper: column groups of warps (warpgroups) take each gradient's columns
    // in parts, four on `mma.sync`'s 32 rows, two on Hopper's 64, which walk the queries twice, `dV` and then `dK` with
    // `dQ`; heads 256 wide, and 192 over values of 128 (on Hopper in parts of 128 and 64 columns, whole atoms). Each also
    // over packed documents with selected keys, a separable bias's gradient and a dropout.
    for (label, sm, rows, hd, dv, swz) in [
        ("attn_bwd_wide_sm80", TargetSm::Sm80, 32, 256, 256, SwizzleMode::None),
        ("attn_bwd_wide64_sm80", TargetSm::Sm80, 64, 256, 256, SwizzleMode::None),
        ("attn_bwd_latent_sm89", TargetSm::Sm89, 32, 192, 128, SwizzleMode::None),
        ("attn_bwd_wide_sm90a", TargetSm::Sm90a, 64, 256, 256, SwizzleMode::B128),
        ("attn_bwd_latent_sm90a", TargetSm::Sm90a, 64, 192, 128, SwizzleMode::B128),
        ("attn_bwd_wide_sm120a", TargetSm::Sm120a, 32, 256, 256, SwizzleMode::B128),
        ("attn_bwd_latent_sm120a", TargetSm::Sm120a, 32, 192, 128, SwizzleMode::B128),
        // Heads 144 wide take 32-byte atoms, which the column groups' parts of `P` and `dS` cross.
        ("attn_bwd_wide_sm120a_b32", TargetSm::Sm120a, 32, 144, 144, SwizzleMode::B32),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        // As many stages as the planner gives the tile: one where shared memory has room for a second is a defect.
        let request = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            dtype: MmaDType::Bf16,
            batch: 1,
            seq_q: 1024,
            seq_kv: 1024,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: hd,
            value_dim: dv,
            page_size: 0,
            mask: AttentionMask::Causal,
            softcap: true,
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: false,
            requested_block_q: rows,
            requested_block_kv: rows,
            requested_stages: 0,
            requested_splits: 0,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        };
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let stages = derive_attention_plan(request, facts).unwrap_or_else(|e| panic!("plan {label}: {e:?}")).stages;
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: rows,
            block_kv: rows,
            head_dim: hd,
            value_dim: dv,
            stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 4,
            swizzle: swz,
            surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 8, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
        let label = format!("{label}_dropped");
        let surface = AttentionSurface {
            spans: Some(KeySpans { runs: 2, ids: true, bits: true }),
            bias: Some(Bias::Separable),
            bias_grads: true,
            dropout: Some(Dropout::of_rate(0.1, false, false)),
            ..spec.surface
        };
        let spec = AttentionCodegenSpec { symbol: format!("rime_{label}"), surface, ..spec };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(&label, &generated, sm, &spec.symbol, ptxas, &scratch, &mut report);
    }
    report
}

fn certify_recurrence(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm86,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        // A Mamba-1 walk back through documents entering a given or held state.
        let forked = ChannelWalkSpec {
            target_sm: sm,
            kind: WalkKind::Selective {
                states: 16,
                biased: true,
                rows_dtype: ReductionIoDType::Bf16,
                slots: Some(WalkSlots { given: 2, held: 1 }),
            },
            io_dtype: ReductionIoDType::Bf16,
            gate_dtype: ReductionIoDType::Bf16,
            gate_group: 1,
            batch: 2,
            seq_len: 128,
            channels: 256,
            has_starts: false,
            uses_pdl: false,
            span_tokens: 0,
        };
        let walk_facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        for (tag, spec, bwd) in [
            ("selective_fork_bwd", forked, true),
            (
                "walk_diag_bf16_bwd",
                ChannelWalkSpec {
                    kind: WalkKind::Diagonal,
                    gate_dtype: ReductionIoDType::F32,
                    gate_group: 4,
                    has_starts: true,
                    ..forked
                },
                true,
            ),
            (
                "walk_wkv4_bf16_bwd",
                ChannelWalkSpec {
                    kind: WalkKind::Wkv4,
                    gate_dtype: ReductionIoDType::F32,
                    has_starts: true,
                    ..forked
                },
                true,
            ),
        ] {
            let walk = emit_channel_walk_with_facts(spec, walk_facts, bwd).unwrap();
            for launch in walk.launches {
                let kernel = launch.kernel;
                check_clean_cubin(tag, &kernel, sm, &kernel.symbol, ptxas, &scratch, &mut report);
            }
        }
    }
    report
}

fn certify_rows(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(version, sm) {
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
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }

        let gated_rms = RowNormSpec {
            gate_form: GateForm::GateAfterRounded,
            residual: ResidualMode::None,
            has_stream_cotangent: false,
            row_width_hint: 128,
            ..stream_rms
        };
        let wpr2_ungated_rms = RowNormSpec {
            gate_form: GateForm::None,
            residual: ResidualMode::None,
            has_stream_cotangent: false,
            weight_offset: true,
            threads_per_block: 64,
            row_width_hint: 128,
            ..stream_rms
        };
        let wpr2_gated_rms = RowNormSpec {
            gate_form: GateForm::GateAfter,
            weight_offset: false,
            threads_per_block: 64,
            ..gated_rms
        };
        let single_reg_rms = RowNormSpec {
            residual: ResidualMode::Injected,
            weight_period: 4,
            inject_group_size: 4,
            has_stream_cotangent: false,
            threads_per_block: 256,
            row_width_hint: 2048,
            ..stream_rms
        };
        let gated_bwd_128 = RowNormSpec {
            gate_form: GateForm::GateAfter,
            gate_activation: GateActivation::Sigmoid,
            weight_offset: false,
            ..gated_rms
        };
        for (tag, g) in [
            ("rows_gated_rmsnorm_fwd", emit_row_norm_fwd_ptx(gated_rms).unwrap()),
            ("rows_gated_rmsnorm_bwd", emit_row_norm_bwd_ptx(gated_rms).unwrap()),
            ("rows_gated_rmsnorm_bwd_d128", emit_row_norm_bwd_ptx(gated_bwd_128).unwrap()),
            ("rows_single_reg_rmsnorm_fwd_2048", emit_row_norm_fwd_ptx(single_reg_rms).unwrap()),
            ("rows_wpr2_ungated_rmsnorm_fwd_128", emit_row_norm_fwd_ptx(wpr2_ungated_rms).unwrap()),
            ("rows_wpr2_gated_rmsnorm_fwd_128", emit_row_norm_fwd_ptx(wpr2_gated_rms).unwrap()),
            (
                "rows_wpr16_ungated_rmsnorm_fwd_128",
                emit_row_norm_fwd_ptx(RowNormSpec { threads_per_block: 512, ..wpr2_ungated_rms }).unwrap(),
            ),
            (
                "rows_wpr16_gated_rmsnorm_fwd_128",
                emit_row_norm_fwd_ptx(RowNormSpec { threads_per_block: 512, ..wpr2_gated_rms }).unwrap(),
            ),
        ] {
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }
        let row_facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let (fwd_ep_prog, cot_1out_prog, cot_2out_prog) = {
            use rime_ptx::codegen::hooks::{Binary as HB, Builder as HBuild, Dtype as HDt, Index as HIdx};
            let mut fb = HBuild::new(1);
            let fy = fb.lane(0).unwrap();
            let fs = fb.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let fo = fb.binary(HB::Add, fy, fs).unwrap();
            fb.output(fo, HDt::F32).unwrap();
            let mut c1 = HBuild::new(1);
            let dx1 = c1.lane(0).unwrap();
            let s1 = c1.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let o1 = c1.binary(HB::Add, dx1, s1).unwrap();
            c1.output(o1, HDt::Bf16).unwrap();
            let mut c2 = HBuild::new(1);
            let dx2 = c2.lane(0).unwrap();
            let s2a = c2.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let s2b = c2.side(HDt::F32, HIdx::ROW).unwrap();
            let o2a = c2.binary(HB::Add, dx2, s2a).unwrap();
            let o2b = c2.binary(HB::Mul, dx2, s2b).unwrap();
            c2.output(o2a, HDt::Bf16).unwrap();
            c2.output(o2b, HDt::F32).unwrap();
            (fb.finish().unwrap(), c1.finish().unwrap(), c2.finish().unwrap())
        };
        let hooked_fwd_ops = RowNormOperands { epilogue_hook: Some(&fwd_ep_prog), ..Default::default() };
        let hooked_bwd_1out = RowNormOperands { cotangent_hook: Some(&cot_1out_prog), omit_dx: true, ..Default::default() };
        let hooked_bwd_2out = RowNormOperands { cotangent_hook: Some(&cot_2out_prog), omit_dx: false, ..Default::default() };
        let hooked_bwd_wpr128 = RowNormSpec {
            gate_form: GateForm::None,
            residual: ResidualMode::None,
            has_stream_cotangent: false,
            threads_per_block: 128,
            row_width_hint: 128,
            ..stream_rms
        };
        let hooked_bwd_sr2048 = RowNormSpec {
            threads_per_block: 256,
            row_width_hint: 2048,
            ..hooked_bwd_wpr128
        };
        let hooked_bwd_sr4096 = RowNormSpec {
            threads_per_block: 512,
            row_width_hint: 4096,
            ..hooked_bwd_wpr128
        };
        for (tag, g) in [
            ("rows_hooked_rmsnorm_fwd_wpr128", emit_row_norm_fwd_ptx_with_operands(wpr2_ungated_rms, hooked_fwd_ops, row_facts).unwrap()),
            (
                "rows_hooked_rmsnorm_fwd_wpr512",
                emit_row_norm_fwd_ptx_with_operands(
                    RowNormSpec { threads_per_block: 512, ..wpr2_ungated_rms },
                    hooked_fwd_ops,
                    row_facts,
                )
                .unwrap(),
            ),
            ("rows_hooked_rmsnorm_fwd_sr2048", emit_row_norm_fwd_ptx_with_operands(single_reg_rms, hooked_fwd_ops, row_facts).unwrap()),
            ("rows_hooked_rmsnorm_bwd_wpr128", emit_row_norm_bwd_ptx_with_operands(hooked_bwd_wpr128, hooked_bwd_1out, row_facts).unwrap()),
            ("rows_hooked_rmsnorm_bwd_sr2048", emit_row_norm_bwd_ptx_with_operands(hooked_bwd_sr2048, hooked_bwd_1out, row_facts).unwrap()),
            ("rows_hooked_rmsnorm_bwd_sr4096_2out", emit_row_norm_bwd_ptx_with_operands(hooked_bwd_sr4096, hooked_bwd_2out, row_facts).unwrap()),
            (
                "rows_hc_norm_seam_bwd_bf16_64t",
                emit_row_norm_bwd_ptx(RowNormSpec {
                    has_stream_cotangent: true,
                    threads_per_block: 64,
                    ..single_reg_rms
                })
                .unwrap(),
            ),
            (
                "rows_hc_norm_seam_bwd_bf16_256t",
                emit_row_norm_bwd_ptx(RowNormSpec {
                    has_stream_cotangent: true,
                    threads_per_block: 256,
                    ..single_reg_rms
                })
                .unwrap(),
            ),
        ] {
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }
        for (tag, backward, has_other, threads, io_dt, up_dt, out_dt) in [
            ("rows_gated_read_fwd_bf16", false, false, 0u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
            ("rows_gated_read_fwd_bf16_256t", false, false, 256u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
            ("rows_gated_read_bwd_bf16", true, false, 0u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
            ("rows_gated_read_bwd_bf16_256t", true, false, 256u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
            ("rows_gated_read_bwd_other_bf16", true, true, 0u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
            ("rows_gated_read_bwd_other_bf16_256t", true, true, 256u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
            ("rows_gated_read_bwd_f16", true, false, 0u32, ReductionIoDType::F16, ReductionIoDType::F16, ReductionIoDType::F16),
            ("rows_gated_read_bwd_f32", true, true, 0u32, ReductionIoDType::F32, ReductionIoDType::F32, ReductionIoDType::F32),
            ("rows_gated_read_mixed_f32_bf16_fwd", false, false, 0u32, ReductionIoDType::Bf16, ReductionIoDType::F32, ReductionIoDType::F32),
            ("rows_gated_read_mixed_f32_bf16_bwd", true, true, 0u32, ReductionIoDType::Bf16, ReductionIoDType::F32, ReductionIoDType::F32),
            ("rows_gated_read_mixed_bf16_f16_bwd", true, false, 0u32, ReductionIoDType::Bf16, ReductionIoDType::F16, ReductionIoDType::Bf16),
        ] {
            let g = emit_gated_read_ptx_with_facts(
                GatedReadSpec {
                    target_sm: sm,
                    io_dtype: io_dt,
                    up_dtype: up_dt,
                    out_dtype: out_dt,
                    ways: 4,
                    run_cols: 0,
                    backward,
                    has_other,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: threads,
                    row_width_hint: 2048,
                },
                GatedReadHooks::default(),
                row_facts,
            )
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }
        {
            use rime_ptx::codegen::hooks::{
                Axis as HookAxis, Binary as HookBinary, Builder as HookBuilder, Dtype as HookDtype,
                Index as HookIndex,
            };
            let gr_pro = {
                let mut b = HookBuilder::new(1);
                let l0 = b.lane(0).unwrap();
                let sc = b.side(HookDtype::F32, HookIndex::COL).unwrap();
                let y = b.binary(HookBinary::Mul, l0, sc).unwrap();
                b.output(y, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let gr_cot = {
                let mut b = HookBuilder::new(4);
                let side = b
                    .declare(
                        HookDtype::Bf16,
                        HookIndex { group: false, row: HookAxis::EACH, col: HookAxis::Parts(4) },
                    )
                    .unwrap();
                for s in 0..4u16 {
                    let ls = b.lane(s as u8).unwrap();
                    let rs = b.entry(side, s).unwrap();
                    let sum = b.binary(HookBinary::Add, ls, rs).unwrap();
                    b.output(sum, HookDtype::Bf16).unwrap();
                }
                b.finish().unwrap()
            };
            let gr_hook_base = GatedReadSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                up_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                ways: 4,
                run_cols: 0,
                backward: false,
                has_other: false,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 2048,
            };
            for (tag, spec, hooks) in [
                (
                    "rows_gated_read_fwd_pro_bf16",
                    gr_hook_base,
                    GatedReadHooks { streams_prologue: Some(&gr_pro), cotangent: None },
                ),
                (
                    "rows_gated_read_bwd_cot_parted_bf16",
                    GatedReadSpec { backward: true, has_other: true, ..gr_hook_base },
                    GatedReadHooks {
                        streams_prologue: Some(&gr_pro),
                        cotangent: Some((&gr_cot, &[CollapsedHookOut::Parted(HookDtype::Bf16)])),
                    },
                ),
            ] {
                let g = emit_gated_read_ptx_with_facts(spec, hooks, row_facts).unwrap();
                check_clean_cubin(tag, &g, sm, &g.module.kernels[0].name, ptxas, &scratch, &mut report);
            }
            // Vectorized `rime.row_map` (3 BF16 element sides + hoisted `U8` row mask -> 2 BF16
            // `Row` outputs, matching MoE SwiGLU backward).
            let rm_prog = {
                use rime_ptx::codegen::hooks::{Compare as HookCompare, Unary as HookUnary};
                let mut b = HookBuilder::new(0);
                let g = b.side(HookDtype::Bf16, HookIndex::ELEMENT).unwrap();
                let u = b.side(HookDtype::Bf16, HookIndex::ELEMENT).unwrap();
                let dy = b.side(HookDtype::Bf16, HookIndex::ELEMENT).unwrap();
                let act = b.side(HookDtype::U8, HookIndex::ROW).unwrap();
                let zero_u = b.integer(0).unwrap();
                let live = b.compare(HookCompare::Ne, act, zero_u).unwrap();
                let zero = b.constant(0.0).unwrap();
                let one = b.constant(1.0).unwrap();
                let sig = b.unary(HookUnary::Sigmoid, g).unwrap();
                let silu = b.binary(HookBinary::Mul, g, sig).unwrap();
                let one_m_sig = b.binary(HookBinary::Sub, one, sig).unwrap();
                let g_oms = b.binary(HookBinary::Mul, g, one_m_sig).unwrap();
                let one_p = b.binary(HookBinary::Add, one, g_oms).unwrap();
                let dsilu = b.binary(HookBinary::Mul, sig, one_p).unwrap();
                let dy_u = b.binary(HookBinary::Mul, dy, u).unwrap();
                let du = b.binary(HookBinary::Mul, dy, silu).unwrap();
                let dg = b.binary(HookBinary::Mul, dy_u, dsilu).unwrap();
                let du_m = b.select(live, du, zero).unwrap();
                let dg_m = b.select(live, dg, zero).unwrap();
                b.output(dg_m, HookDtype::Bf16).unwrap();
                b.output(du_m, HookDtype::Bf16).unwrap();
                b.finish().unwrap()
            };
            let rm_g = rime_ptx::codegen::rows::emit_row_map_ptx_with_facts(
                rime_ptx::codegen::rows::RowMapSpec {
                    target_sm: sm,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: 128,
                    row_width_hint: 2048,
                },
                &rm_prog,
                &[
                    rime_ptx::codegen::rows::RowMapOut::Row(HookDtype::Bf16),
                    rime_ptx::codegen::rows::RowMapOut::Row(HookDtype::Bf16),
                ],
                row_facts,
            )
            .unwrap();
            check_clean_cubin(
                "rows_row_map_swiglu_bwd_bf16",
                &rm_g,
                sm,
                &rm_g.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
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
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }

        // 2. SwiGLU packed Fwd + Bwd (fast & accurate) and mixed-dtype apart (f32 gate / bf16 up).
        for (tag, io_dtype, up_dtype, layout, backward, accurate) in [
            ("rows_swiglu_packed_fwd", ReductionIoDType::Bf16, ReductionIoDType::Bf16, SwigluLayout::Packed, false, false),
            ("rows_swiglu_packed_bwd_acc", ReductionIoDType::Bf16, ReductionIoDType::Bf16, SwigluLayout::Packed, true, true),
            ("rows_swiglu_mixed_f32_bf16_fwd", ReductionIoDType::F32, ReductionIoDType::Bf16, SwigluLayout::Apart, false, false),
            ("rows_swiglu_mixed_f32_bf16_bwd", ReductionIoDType::F32, ReductionIoDType::Bf16, SwigluLayout::Apart, true, false),
        ] {
            let g = emit_swiglu_ptx(SwigluSpec {
                target_sm: sm,
                io_dtype,
                up_dtype,
                layout,
                backward,
                accurate,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 5120,
            })
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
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
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }
        {
            use rime_ptx::codegen::hooks::{Axis as HAxis, Binary as HBin, Builder as HBuilder, Dtype as HDtype, Index as HIndex};
            let mut fb = HBuilder::new(0);
            for s in 0..4u16 {
                let a = fb.side(HDtype::Bf16, HIndex { group: false, row: HAxis::EACH, col: HAxis::Part { at: s, count: 4 } }).unwrap();
                let b = fb.side(HDtype::Bf16, HIndex { group: false, row: HAxis::EACH, col: HAxis::Part { at: s, count: 4 } }).unwrap();
                let sum = fb.binary(HBin::Add, a, b).unwrap();
                fb.output(sum, HDtype::Bf16).unwrap();
            }
            let formed_prog = fb.finish().unwrap();
            let mut cb = HBuilder::new(4);
            for s in 0..4u8 {
                let l = cb.lane(s).unwrap();
                let side = cb.side(HDtype::Bf16, HIndex { group: false, row: HAxis::EACH, col: HAxis::Part { at: u16::from(s), count: 4 } }).unwrap();
                let sum = cb.binary(HBin::Add, l, side).unwrap();
                cb.output(sum, HDtype::Bf16).unwrap();
            }
            let cot_prog = cb.finish().unwrap();
            let cot_outs = [CollapsedHookOut::Parted(HDtype::Bf16)];
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (tag, backward, width) in [
                ("rows_mhc_collapsed_fwd_formed", false, 2560u32),
                ("rows_mhc_collapsed_bwd_formed_cot_2560", true, 2560),
                ("rows_mhc_collapsed_bwd_formed_cot_4096", true, 4096),
            ] {
                let hooks = CollapsedHooks {
                    formed: Some(&formed_prog),
                    cotangent: backward.then_some((&cot_prog, &cot_outs[..])),
                    epilogue: None,
                };
                let g = emit_mhc_collapsed_norm_ptx_hooked(
                    MhcCollapsedNormSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::Bf16,
                        streams: 4,
                        has_weight: true,
                        weight_offset: false,
                        after_cast: false,
                        backward,
                        has_read_cotangent: false,
                        accurate: false,
                        uses_pdl: pdl,
                        threads_per_block: 0,
                        row_width_hint: width,
                    },
                    hooks,
                    facts,
                )
                .unwrap();
                let sym = &g.module.kernels[0].name;
                check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
            }
        }

        for (tag, kind, streams, branch_dtype, backward, opts, threads) in [
            ("rows_memblend_fwd", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::Bf16, false, MhcStreamMixOptions::default(), 0u32),
            ("rows_memblend_fwd_256t", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::Bf16, false, MhcStreamMixOptions::default(), 256u32),
            ("rows_memblend_bwd", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::Bf16, true, MhcStreamMixOptions::default(), 0u32),
            ("rows_memblend_bwd_256t", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::Bf16, true, MhcStreamMixOptions::default(), 256u32),
            ("rows_memblend_f32br_fwd", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::F32, false, MhcStreamMixOptions::default(), 0u32),
            ("rows_memblend_f32br_bwd", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::F32, true, MhcStreamMixOptions::default(), 0u32),
            ("rows_mhcmix_fwd_sq", StreamMixKind::MhcResidualMix, 4u32, ReductionIoDType::Bf16, false, MhcStreamMixOptions { emit_squares: true, transpose_mix: true, emit_param_grads: false }, 0u32),
            ("rows_mhcmix_bwd_pg_tm", StreamMixKind::MhcResidualMix, 4u32, ReductionIoDType::Bf16, true, MhcStreamMixOptions { emit_squares: false, transpose_mix: true, emit_param_grads: true }, 256u32),
            ("rows_memblend_bwd_pg_f32br", StreamMixKind::MemoryBlend, 4u32, ReductionIoDType::F32, true, MhcStreamMixOptions { emit_squares: false, transpose_mix: false, emit_param_grads: true }, 256u32),
            ("rows_mhcmix_bwd_pg_s6", StreamMixKind::MhcResidualMix, 6u32, ReductionIoDType::Bf16, true, MhcStreamMixOptions { emit_squares: false, transpose_mix: true, emit_param_grads: true }, 128u32),
            ("rows_memblend_bwd_pg_s6", StreamMixKind::MemoryBlend, 6u32, ReductionIoDType::Bf16, true, MhcStreamMixOptions { emit_squares: false, transpose_mix: true, emit_param_grads: true }, 128u32),
        ] {
            let g = emit_mhc_stream_mix_ptx_with_options(
                MhcStreamMixSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype,
                    kind,
                    streams,
                    backward,
                    uses_pdl: pdl,
                    threads_per_block: threads,
                    row_width_hint: 2560,
                },
                opts,
                row_facts,
            )
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
        }

        for (tag, dim, backward, transpose_output, threads) in [
            ("rows_sinkhorn_h4_i20_fwd", 4u32, false, false, 0u32),
            ("rows_sinkhorn_h4_i20_fwd_to", 4u32, false, true, 0u32),
            ("rows_sinkhorn_h4_i20_bwd", 4u32, true, false, 0u32),
            ("rows_sinkhorn_h4_i20_bwd_to", 4u32, true, true, 0u32),
            ("rows_sinkhorn_h12_i20_fwd_t256", 12u32, false, false, 256u32),
            ("rows_sinkhorn_h12_i20_fwd_to_t256", 12u32, false, true, 256u32),
            ("rows_sinkhorn_h12_i20_bwd", 12u32, true, false, 0u32),
            ("rows_sinkhorn_h12_i20_bwd_to", 12u32, true, true, 0u32),
        ] {
            let g = emit_sinkhorn_ptx_with_options(
                SinkhornSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    dim,
                    iters: 20,
                    backward,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: threads,
                },
                SinkhornOptions { transpose_output },
                row_facts,
            )
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g, sm, sym, ptxas, &scratch, &mut report);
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
        check_clean_cubin("rows_ln_1warp_acc", &ln_1w, sm, &ln_1w.module.kernels[0].name, ptxas, &scratch, &mut report);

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
        check_clean_cubin("rows_rms_gate_first_fp32_stage", &gf_rms, sm, &gf_rms.module.kernels[0].name, ptxas, &scratch, &mut report);

        let ms_base = MixedSourcesSpec {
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
        };
        for (tag, spec, opts) in [
            ("rows_mixed_sources_anchored", ms_base, MixedSourcesOptions::default()),
            (
                "rows_mixed_sources_anchored_512t",
                MixedSourcesSpec { threads_per_block: 512, row_width_hint: 4096, ..ms_base },
                MixedSourcesOptions::default(),
            ),
            (
                "rows_mixed_sources_fwd_1024t_part_str",
                MixedSourcesSpec { threads_per_block: 1024, row_width_hint: 4096, ..ms_base },
                MixedSourcesOptions {
                    backward: false,
                    last_partial: true,
                    emit_stream: true,
                    table_rows: 0,
                    want_dweights: false,
                },
            ),
            (
                "rows_mixed_sources_bwd_part_str",
                ms_base,
                MixedSourcesOptions {
                    backward: true,
                    last_partial: true,
                    emit_stream: true,
                    table_rows: 0,
                    want_dweights: false,
                },
            ),
            (
                "rows_mixed_sources_table_bwd_dw",
                ms_base,
                MixedSourcesOptions {
                    backward: true,
                    last_partial: true,
                    emit_stream: true,
                    table_rows: 6,
                    want_dweights: true,
                },
            ),
            (
                "rows_mixed_sources_table_bwd_512t",
                MixedSourcesSpec {
                    kind: MixedSourcesKind::Mixture,
                    sources: 2,
                    shifted: false,
                    has_known: false,
                    has_valid: false,
                    threads_per_block: 512,
                    row_width_hint: 2048,
                    ..ms_base
                },
                MixedSourcesOptions {
                    backward: true,
                    last_partial: false,
                    emit_stream: false,
                    table_rows: 4,
                    want_dweights: false,
                },
            ),
        ] {
            let ms = emit_mixed_sources_ptx_with_options(spec, opts, row_facts).unwrap();
            check_clean_cubin(
                tag,
                &ms,
                sm,
                &ms.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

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
            &rt,
            sm,
            &rt.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        let weights_only = emit_router_ptx(RouterSpec {
            target_sm: sm,
            top_k: 8,
            renormalize: true,
            emit_counts: false,
            accurate: false,
            uses_pdl: pdl,
            threads_per_block: 128,
        })
        .unwrap();
        check_clean_cubin(
            "rows_router_top8_no_counts",
            &weights_only,
            sm,
            &weights_only.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        let rt_packed = rime_ptx::codegen::rows::emit_router_ptx_with_options(
            RouterSpec {
                target_sm: sm,
                top_k: 8,
                renormalize: true,
                emit_counts: true,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 256,
            },
            rime_ptx::codegen::rows::RouterOptions {
                score_function: rime_ptx::codegen::rows::RouterScore::Sigmoid,
                has_bias: true,
                expert_groups: 8,
                groups_per_token: 4,
                group_score: rime_ptx::codegen::rows::RouterGroupScore::Top2,
                atomic_counts: true,
                ..Default::default()
            },
            NvidiaTargetFacts::for_sm(sm).unwrap(),
        )
        .unwrap();
        check_clean_cubin(
            "rows_router_grouped_256t_hist",
            &rt_packed,
            sm,
            &rt_packed.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        for (tag, kind, out_dt, routes, hw, hi, tpb, width) in [
            ("rows_gather_sum_k8", GatherRowKind::GatherSum, ReductionIoDType::Bf16, 8u32, true, true, 128u32, 2560u32),
            ("rows_gather_sum_k8_2048_256t", GatherRowKind::GatherSum, ReductionIoDType::Bf16, 8u32, true, false, 256u32, 2048u32),
            ("rows_gather_sum_k8_2048_128t_init", GatherRowKind::GatherSum, ReductionIoDType::Bf16, 8u32, true, true, 128u32, 2048u32),
            ("rows_gather_sum_k16_f32out_256t", GatherRowKind::GatherSum, ReductionIoDType::F32, 16u32, true, true, 256u32, 4096u32),
            ("rows_gather_sum_k8_f32out_512t", GatherRowKind::GatherSum, ReductionIoDType::F32, 8u32, true, true, 512u32, 4096u32),
            ("rows_gather_sum_k4_512t", GatherRowKind::GatherSum, ReductionIoDType::Bf16, 4u32, true, true, 512u32, 4096u32),
            ("rows_gather_dot_k12_64t", GatherRowKind::GatherDot, ReductionIoDType::F32, 12u32, false, false, 64u32, 2560u32),
            ("rows_gather_dot_k8", GatherRowKind::GatherDot, ReductionIoDType::F32, 8u32, false, false, 128u32, 2560u32),
            ("rows_gather_dot_k16", GatherRowKind::GatherDot, ReductionIoDType::F32, 16u32, false, false, 128u32, 2560u32),
            ("rows_gather_sum_k64_1w", GatherRowKind::GatherSum, ReductionIoDType::Bf16, 64u32, true, false, 32u32, 2560u32),
        ] {
            let g = emit_gather_row_ptx(GatherRowSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: out_dt,
                kind,
                routes,
                has_weights: hw,
                has_initial: hi,
                uses_pdl: pdl,
                threads_per_block: tpb,
                row_width_hint: width,
            })
            .unwrap();
            check_clean_cubin(
                tag,
                &g,
                sm,
                &g.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        // 5. Block-scaled quantization: MXFP8 on sm_89+, NVFP4 on sm_100a/sm_103a/sm_120a.
        let bq_base = BlockQuantizeSpec {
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
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: pdl,
            threads_per_block: 128,
        };
        if !matches!(sm, TargetSm::Sm80) {
            let mx = emit_block_quantize_ptx(BlockQuantizeSpec {
                fused_gated_swiglu: true,
                keep_activation: true,
                ..bq_base
            })
            .unwrap();
            check_clean_cubin(
                "rows_mxfp8_gated_tiled",
                &mx,
                sm,
                &mx.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
            for (tag, threads) in [
                ("rows_mxfp8_transposed_tiled_128t", 128u32),
                ("rows_mxfp8_transposed_tiled_256t", 256u32),
            ] {
                let mx_tr = emit_block_quantize_ptx(BlockQuantizeSpec {
                    transpose: true,
                    threads_per_block: threads,
                    ..bq_base
                })
                .unwrap();
                check_clean_cubin(
                    tag,
                    &mx_tr,
                    sm,
                    &mx_tr.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
            for (tag, io_dt, tiled_r, tiled_c, has_live) in [
                ("rows_mxfp8_dual_bf16_tiled", ReductionIoDType::Bf16, true, true, false),
                ("rows_mxfp8_dual_f32_linear", ReductionIoDType::F32, false, false, false),
                ("rows_mxfp8_dual_f16_live", ReductionIoDType::F16, true, false, true),
            ] {
                let dual = emit_block_quantize_ptx(BlockQuantizeSpec {
                    io_dtype: io_dt,
                    tiled_scales: tiled_r,
                    dual_orientation: true,
                    tiled_scales_col: tiled_c,
                    has_live,
                    ..bq_base
                })
                .unwrap();
                check_clean_cubin(
                    tag,
                    &dual,
                    sm,
                    &dual.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
        }
        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a) {
            let fp4 = emit_block_quantize_ptx(BlockQuantizeSpec {
                format: BlockQuantFormat::NvFp4,
                transpose: true,
                ..bq_base
            })
            .unwrap();
            check_clean_cubin(
                "rows_nvfp4_transposed_tiled",
                &fp4,
                sm,
                &fp4.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
            for (label, accurate, transpose, slice_planes, slices) in [
                ("rows_nvfp4_slices_tiled_fast", false, false, false, &[0u8, 1, 0][..]),
                ("rows_nvfp4_slices_tiled_acc", true, true, false, &[0u8, 1, 0][..]),
                ("rows_nvfp4_slices_planes_tiled", false, false, true, &[0u8, 1][..]),
            ] {
                let fp4_sl = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec {
                        io_dtype: ReductionIoDType::F32,
                        format: BlockQuantFormat::NvFp4,
                        transpose,
                        has_live: true,
                        dynamic_tensor_scale: true,
                        accurate,
                        ..bq_base
                    },
                    BlockQuantizeOptions { slices, slice_planes, ..Default::default() },
                    NvidiaTargetFacts::for_sm(sm).unwrap(),
                )
                .unwrap();
                check_clean_cubin(
                    label,
                    &fp4_sl,
                    sm,
                    &fp4_sl.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
            // Per-row 4/6 MAE NVFP4 quantizer (cached plain + 2-part gated prologue with row side).
            let pr46_pro = {
                use rime_ptx::codegen::hooks::{
                    Binary as HookBinary, Builder as HookBuilder, Dtype as HookDtype,
                    Index as HookIndex, Unary as HU,
                };
                let mut b = HookBuilder::new(2);
                let g = b.lane(0).unwrap();
                let u = b.lane(1).unwrap();
                let gs = b.declare(HookDtype::F32, HookIndex::ROW).unwrap();
                let gv = b.read(gs).unwrap();
                let act = b.unary(HU::Silu, g).unwrap();
                let gu = b.binary(HookBinary::Mul, act, u).unwrap();
                let out = b.binary(HookBinary::Mul, gu, gv).unwrap();
                b.output(out, HookDtype::Bf16).unwrap();
                b.finish().unwrap()
            };
            let pr46_spec = BlockQuantizeSpec {
                io_dtype: ReductionIoDType::Bf16,
                format: BlockQuantFormat::NvFp4,
                transpose: false,
                tiled_scales: true,
                ..bq_base
            };
            let pr46_facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (label, pro, parts, hint, tpb, keep) in [
                ("rows_nvfp4_pr46_cached", None, 1u32, 2304u32, 128u32, false),
                ("rows_nvfp4_pr46_pro2_cached", Some(&pr46_pro), 2u32, 2304u32, 128u32, false),
                ("rows_nvfp4_pr46_reg_fast", None, 1u32, 1152u32, 128u32, false),
                ("rows_nvfp4_pr46_pro2_reg_fast", Some(&pr46_pro), 2u32, 1152u32, 128u32, true),
                ("rows_nvfp4_pr46_pro2_256t_reg", Some(&pr46_pro), 2u32, 2304u32, 256u32, false),
            ] {
                let k = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec {
                        threads_per_block: tpb,
                        keep_activation: keep,
                        ..pr46_spec
                    },
                    BlockQuantizeOptions {
                        prologue: pro,
                        input_parts: parts,
                        per_row_46_mae: true,
                        row_width_hint: hint,
                        ..Default::default()
                    },
                    pr46_facts,
                )
                .unwrap();
                check_clean_cubin(label, &k, sm, &k.module.kernels[0].name, ptxas, &scratch, &mut report);
            }
            let k_cp2 = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec {
                    format: BlockQuantFormat::MxFp8,
                    io_dtype: ReductionIoDType::Bf16,
                    transpose: false,
                    tiled_scales: true,
                    ..bq_base
                },
                BlockQuantizeOptions {
                    prologue: Some(&pr46_pro),
                    input_parts: 2,
                    ceil_pow2_scale: true,
                    ..Default::default()
                },
                pr46_facts,
            )
            .unwrap();
            check_clean_cubin("rows_mxfp8_ceil_pow2_pro2", &k_cp2, sm, &k_cp2.module.kernels[0].name, ptxas, &scratch, &mut report);
            let k_cp2_dual = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec {
                    format: BlockQuantFormat::MxFp8,
                    io_dtype: ReductionIoDType::Bf16,
                    transpose: false,
                    dual_orientation: true,
                    tiled_scales: true,
                    tiled_scales_col: true,
                    ..bq_base
                },
                BlockQuantizeOptions { ceil_pow2_scale: true, ..Default::default() },
                pr46_facts,
            )
            .unwrap();
            check_clean_cubin("rows_mxfp8_dual_ceil_pow2", &k_cp2_dual, sm, &k_cp2_dual.module.kernels[0].name, ptxas, &scratch, &mut report);
            for (tag, acc, pro) in [
                ("rows_nvfp4_untransposed_vec_fast", false, None),
                ("rows_nvfp4_untransposed_vec_acc", true, None),
                ("rows_nvfp4_untransposed_vec_pro2", false, Some(&pr46_pro)),
            ] {
                let k_nv = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec {
                        format: BlockQuantFormat::NvFp4,
                        io_dtype: ReductionIoDType::Bf16,
                        transpose: false,
                        tiled_scales: true,
                        accurate: acc,
                        keep_activation: pro.is_some(),
                        ..bq_base
                    },
                    BlockQuantizeOptions {
                        prologue: pro,
                        input_parts: if pro.is_some() { 2 } else { 1 },
                        ..Default::default()
                    },
                    pr46_facts,
                )
                .unwrap();
                check_clean_cubin(tag, &k_nv, sm, &k_nv.module.kernels[0].name, ptxas, &scratch, &mut report);
            }
        }
    }
    report
}

fn certify_stage4_gemm(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    let default_req = |uses_pdl| GemmPlanRequest {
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
        uses_pdl,
        uses_clc: false,
        accurate: false,
        requested_tile_m: 0,
        requested_tile_n: 0,
        requested_tile_k: 0,
        requested_stages: 0,
        requested_splits: 0,
    };
    report.each(&TARGETS, |&sm| {
        let mut report = Report::default();
        if !ptxas_supports_target(version, sm) {
            return report;
        }
        let pdl = matches!(
            sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        );
        let base_req = default_req(pdl);
        let dense = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
        req: base_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_dense_persist_bias_res",
            &dense,
            sm,
            &dense.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        let swiglu = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            ..base_req
        },
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_swiglu_packed",
            &swiglu,
            sm,
            &swiglu.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        if matches!(sm, TargetSm::Sm90a) {
            for (label, b_kn) in [
                ("gemm_s4_hopper_mcast_2x1_nk", false),
                ("gemm_s4_hopper_mcast_2x1_kn", true),
            ] {
                let mcast = emit_stage4_gemm_ptx(Stage4GemmSpec {
                    target_sm: sm,
                    req: GemmPlanRequest {
                        m: 2048,
                        n: 4096,
                        k: 4096,
                        epilogue: GemmEpilogue::Plain,
                        requested_tile_m: 256,
                        requested_tile_n: 256,
                        ..base_req
                    },
                    b_kn,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                })
                .unwrap();
                check_clean_cubin(
                    label,
                    &mcast,
                    sm,
                    &mcast.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
        }

        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            let clc = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                uses_clc: true,
                epilogue: GemmEpilogue::Gelu,
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_clc_gelu",
                &clc,
                sm,
                &clc.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_nvfp4_tiled",
                &nvfp4,
                sm,
                &nvfp4.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            for (label, m_dim, tm, tn, b_kn, out_dt, splits) in [
                ("gemm_s4_blackwell_swab_1cta_bf16_kn", 16u32, 16u32, 128u32, true, GemmOutputDType::Bf16, 1u32),
                ("gemm_s4_blackwell_swab_1cta_f32_splitk", 8, 8, 128, false, GemmOutputDType::F32, 2),
            ] {
                let swab = emit_stage4_gemm_ptx(Stage4GemmSpec {
                    target_sm: sm,
                    req: GemmPlanRequest {
                        m: m_dim,
                        output_dtype: out_dt,
                        epilogue: GemmEpilogue::Plain,
                        persistent: splits == 1,
                        requested_tile_m: tm,
                        requested_tile_n: tn,
                        requested_splits: splits,
                        ..base_req
                    },
                    b_kn,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                })
                .unwrap();
                check_clean_cubin(label, &swab, sm, &swab.module.kernels[0].name, ptxas, &scratch, &mut report);
            }

            for (label, tm, tn, k_dim) in [
                ("gemm_s4_blackwell_nvfp4_res2_1cta", 128u32, 128u32, 1024u32),
                ("gemm_s4_blackwell_nvfp4_res2_2cta", 256u32, 256u32, 768u32),
            ] {
                let res2 = emit_stage4_gemm_residual2_with_facts(
                    Stage4GemmSpec {
                        target_sm: sm,
                        req: GemmPlanRequest {
                            dtype: MmaDType::NvFp4,
                            scale_mode: GemmScaleMode::BlockScaledNvFp4,
                            output_dtype: GemmOutputDType::Bf16,
                            epilogue: GemmEpilogue::Plain,
                            m: 1024,
                            n: 1024,
                            k: k_dim,
                            requested_tile_m: tm,
                            requested_tile_n: tn,
                            requested_tile_k: 256,
                            ..base_req
                        },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: true,
                        round_pre_act: false,
                    },
                    NvidiaTargetFacts::for_sm(sm).unwrap(),
                    Hooks::default(),
                )
                .unwrap();
                check_clean_cubin(label, &res2, sm, &res2.module.kernels[0].name, ptxas, &scratch, &mut report);
            }
            if sm == TargetSm::Sm103a {
                let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
                for (blabel, basis) in [
                    ("gemm_s4_bilinear_ks", BilinearBasisMode::KarstadtSchwartz),
                    ("gemm_s4_bilinear_ks_h2", BilinearBasisMode::KarstadtSchwartzH2),
                ] {
                    let bplan = plan_bilinear_gemm(
                        BilinearGemmSpec {
                            target_sm: sm,
                            dtype: MmaDType::Bf16,
                            output_dtype: GemmOutputDType::Bf16,
                            m: 1024,
                            n: 1024,
                            k: 1024,
                            basis,
                            accurate: false,
                            uses_pdl: pdl,
                        },
                        facts,
                    )
                    .unwrap();
                    let bemit = emit_bilinear_gemm_kernels(&bplan, facts).unwrap();
                    for (tag, kern) in [
                        (format!("{blabel}_basis_a"), &bemit.basis_a),
                        (format!("{blabel}_basis_b"), &bemit.basis_b),
                    ] {
                        check_clean_cubin(&tag, kern, sm, &kern.module.kernels[0].name, ptxas, &scratch, &mut report);
                    }
                    for (step, kern) in bplan.steps.iter().zip(&bemit.steps) {
                        check_clean_cubin(
                            &format!("{blabel}_m{}", step.index),
                            kern,
                            sm,
                            &kern.module.kernels[0].name,
                            ptxas,
                            &scratch,
                            &mut report,
                        );
                    }
                }
            }

            let nvfp4_acc = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::Bf16,
                scale_mode: GemmScaleMode::None,
                output_dtype: GemmOutputDType::NvFp4,
                epilogue: GemmEpilogue::Plain,
                tiled_scales: true,
                accurate: true,
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_nvfp4_tiled_acc",
                &nvfp4_acc,
                sm,
                &nvfp4_acc.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            let step128 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::StepScales1x128,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_step128",
                &step128,
                sm,
                &step128.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            let mxfp8_in = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_mxfp8_in",
                &mxfp8_in,
                sm,
                &mxfp8_in.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_mxfp8_m64",
                &mxfp8_m64,
                sm,
                &mxfp8_m64.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
                .unwrap();
                check_clean_cubin(
                    label,
                    &fp4_nt,
                    sm,
                    &fp4_nt.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_nvfp4_block_scaled_n192",
                &bs_nv_192,
                sm,
                &bs_nv_192.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_mxfp8_block_scaled_n192",
                &bs_mx_192,
                sm,
                &bs_mx_192.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
                    &sib,
                    sm,
                    &sib.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_swiglu_mxfp8_n192",
                &lone_n192,
                sm,
                &lone_n192.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_swiglu_tail24",
                &sw_tail24,
                sm,
                &sw_tail24.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            let sw_fp4 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::NvFp4,
                epilogue: GemmEpilogue::SwigluPacked,
                tiled_scales: true,
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_swiglu_nvfp4",
                &sw_fp4,
                sm,
                &sw_fp4.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_nvfp4_block_scaled",
                &sm120_nvfp4,
                sm,
                &sm120_nvfp4.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            let sm120_mxfp8 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_mxfp8_block_scaled",
                &sm120_mxfp8,
                sm,
                &sm120_mxfp8.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_nvfp4_k80_nontma",
                &sm120_fp4_k80,
                sm,
                &sm120_fp4_k80.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_step128_lone_m128",
                &sm120_step128_m128,
                sm,
                &sm120_step128_m128.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_step128_fp8",
                &step128_other,
                sm,
                &step128_other.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            assert!(!unaligned_k65.uses_tma);
            check_clean_cubin(
                "gemm_s4_unaligned_k65_non_tma",
                &unaligned_k65,
                sm,
                &unaligned_k65.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_hopper_nonpersist_odd_n",
                &h_nonpersist,
                sm,
                &h_nonpersist.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_f8e4m3_residual_accumulate",
                &f8_res_acc,
                sm,
                &f8_res_acc.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            let mx = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::MxFp8,
                epilogue: GemmEpilogue::Plain,
                tiled_scales: matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a),
                ..base_req
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_mxfp8_epilogue",
                &mx,
                sm,
                &mx.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_gmm_gathered_swiglu",
            &gmm,
            sm,
            &gmm.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        let gmm_acc = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            epilogue: GemmEpilogue::Plain,
            accumulate: true,
            groups: 8,
            ..base_req
        },
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_gmm_accumulate",
            &gmm_acc,
            sm,
            &gmm_acc.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        for (label, scale_mode, epilogue, out_dt, gather_mode) in [
            (
                "gemm_s4_weight_only_nvfp4_plain",
                GemmScaleMode::WeightOnlyNvFp4,
                GemmEpilogue::Plain,
                GemmOutputDType::F32,
                GemmGatherMode::GatheredRows,
            ),
            (
                "gemm_s4_weight_only_nvfp4_swiglu",
                GemmScaleMode::WeightOnlyNvFp4,
                GemmEpilogue::SwigluPacked,
                GemmOutputDType::Bf16,
                GemmGatherMode::None,
            ),
            (
                "gemm_s4_weight_only_mxfp8_bias",
                GemmScaleMode::WeightOnlyMxFp8,
                GemmEpilogue::Bias,
                GemmOutputDType::Bf16,
                GemmGatherMode::GatheredRows,
            ),
            (
                "gemm_s4_weight_only_mxfp8_swiglu_rpa",
                GemmScaleMode::WeightOnlyMxFp8,
                GemmEpilogue::SwigluPacked,
                GemmOutputDType::Bf16,
                GemmGatherMode::GatheredRows,
            ),
        ] {
            let wo = emit_grouped_gmm_ptx(GroupedGemmSpec {
                target_sm: sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    scale_mode,
                    epilogue,
                    output_dtype: out_dt,
                    gather_mode,
                    m: 16,
                    n: 128,
                    k: 128,
                    groups: 8,
                    ..base_req
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: matches!(epilogue, GemmEpilogue::SwigluPacked),
            })
            .unwrap();
            check_clean_cubin(
                label,
                &wo,
                sm,
                &wo.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        // Wide-prefill 320-thread 4-row NVFP4 batch (`64x128x64`, 3 stages, 2 CTAs/SM -> 96-reg budget).
        let wo_prefill = emit_grouped_gmm_ptx(GroupedGemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                epilogue: GemmEpilogue::Plain,
                output_dtype: GemmOutputDType::Bf16,
                gather_mode: GemmGatherMode::GatheredRows,
                m: 32_768,
                n: 3_072,
                k: 4_096,
                groups: 256,
                ..base_req
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_weight_only_nvfp4_prefill_4row_2cta",
            &wo_prefill,
            sm,
            &wo_prefill.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (label, dt, sc, gm, m_val, k_val, tm, tk, its) in [
                ("gmm_wasa_nvfp4_32x128x256_gath", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::GatheredRows, 4096u32, 2304u32, 32u32, 256u32, false),
                ("gmm_wasa_nvfp4_16x128x256_c1_tiled", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::GatheredRows, 8u32, 1152u32, 16u32, 256u32, true),
                ("gmm_wasa_nvfp4_16x128x128_seq", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::None, 4096u32, 2304u32, 16u32, 128u32, false),
                ("gmm_wasa_mxfp8_32x128x128_gath", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, GemmGatherMode::GatheredRows, 4096u32, 2304u32, 32u32, 128u32, false),
            ] {
                let k = emit_grouped_gmm_ptx_with_facts(
                    GroupedGemmSpec {
                        target_sm: sm,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::GroupedGmm,
                            dtype: dt,
                            output_dtype: GemmOutputDType::Bf16,
                            epilogue: GemmEpilogue::Plain,
                            scale_mode: sc,
                            gather_mode: gm,
                            m: m_val,
                            n: 2304,
                            k: k_val,
                            groups: 128,
                            persistent: true,
                            uses_pdl: pdl,
                            uses_clc: false,
                            accumulate: false,
                            accurate: false,
                            tiled_scales: false,
                            requested_tile_m: tm,
                            requested_tile_n: 128,
                            requested_tile_k: tk,
                            requested_stages: 0,
                            requested_splits: 1,
                        },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: its,
                        round_pre_act: false,
                    },
                    facts,
                )
                .unwrap();
                check_clean_cubin(
                    label,
                    &k,
                    sm,
                    &k.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
        }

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
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_tgmm_splitk_gathered_acc",
            &tgmm,
            sm,
            &tgmm.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        // Hooked MN-major TGMM (`emit_tgmm_mn_rows_copy` vectorized 16B `cvt.rn.{bf16,f16}x2.f32`
        // + hoisted row-side prologue) certified with real `ptxas` on Hopper and Blackwell.
        if matches!(sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a) {
            use rime_ptx::codegen::gemm::hooked::{Read, Stored};
            use rime_ptx::codegen::hooks::{Axis as HAxis, Binary as HBinary, Builder as HBuilder, Dtype as HDtype, Index as HIndex};
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (tag, dt, hdt) in [
                ("bf16", MmaDType::Bf16, HDtype::Bf16),
                ("f16", MmaDType::F16, HDtype::F16),
            ] {
                let mut pb = HBuilder::new(1);
                let l0 = pb.lane(0).unwrap();
                let msq = pb.side(HDtype::F32, HIndex { group: false, row: HAxis::EACH, col: HAxis::Broadcast }).unwrap();
                let sc = pb.side(HDtype::F32, HIndex { group: false, row: HAxis::Broadcast, col: HAxis::EACH }).unwrap();
                let t = pb.binary(HBinary::Mul, l0, msq).unwrap();
                let y = pb.binary(HBinary::Mul, t, sc).unwrap();
                pb.output(y, hdt).unwrap();
                let prog = pb.finish().unwrap();
                let hooks = Hooks {
                    epilogue: None,
                    a: Some(Read { stored: Stored::Elements(dt), program: &prog }),
                    b: None,
                };
                let hooked_tgmm = emit_grouped_tgmm_ptx_called(
                    GroupedGemmSpec {
                        target_sm: sm,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::GroupedTgmm,
                            dtype: dt,
                            output_dtype: GemmOutputDType::F32,
                            epilogue: GemmEpilogue::Plain,
                            gather_mode: GemmGatherMode::None,
                            m: 512,
                            n: 256,
                            k: 256,
                            groups: 2,
                            ..base_req
                        },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    facts,
                    hooks,
                )
                .unwrap();
                check_clean_cubin(
                    &format!("gemm_s4_tgmm_mn_hooked_{tag}"),
                    &hooked_tgmm,
                    sm,
                    &hooked_tgmm.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
            if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                for (label, m, n, k, groups, check_paired_tma) in [
                    ("gemm_s4_tgmm_2cta_paired_interior_bf16", 1024u32, 256u32, 256u32, 4u32, true),
                    ("gemm_s4_tgmm_2cta_unaligned_k260_bf16", 65536u32, 8192u32, 260u32, 1u32, false),
                ] {
                    let tgmm = emit_grouped_tgmm_ptx_called(
                        GroupedGemmSpec {
                            target_sm: sm,
                            req: GemmPlanRequest {
                                kind: GemmKernelKind::GroupedTgmm,
                                dtype: MmaDType::Bf16,
                                output_dtype: GemmOutputDType::F32,
                                epilogue: GemmEpilogue::Plain,
                                gather_mode: GemmGatherMode::None,
                                m,
                                n,
                                k,
                                groups,
                                persistent: true,
                                requested_tile_m: 256,
                                requested_tile_n: 128,
                                requested_tile_k: 64,
                                ..base_req
                            },
                            b_kn: false,
                            b_parts: 1,
                            epilogue_scales: GemmEpilogueScales::default(),
                            input_tiled_scales: false,
                            round_pre_act: false,
                        },
                        facts,
                        Hooks::default(),
                    )
                    .unwrap();
                    if check_paired_tma {
                        assert_eq!(tgmm.formal_abi.required_cluster, [2, 1, 1]);
                        use rime_ptx::codegen::inst::{PtxInst, PtxStmt};
                        let stmts = tgmm.module.kernels[0].body.stmts().unwrap();
                        assert!(
                            stmts.iter().any(|s| matches!(
                                s,
                                PtxStmt::Op { inst: PtxInst::TmaLoad { cta_group_2: true, .. }, .. }
                            )) && stmts.iter().any(|s| matches!(
                                s,
                                PtxStmt::Op { inst: PtxInst::TmaLoad { cta_group_2: false, .. }, .. }
                            )),
                            "2-CTA paired-interior TGMM cert must exercise both paired interior and local tail TMA loads",
                        );
                    }
                    check_clean_cubin(
                        label,
                        &tgmm,
                        sm,
                        &tgmm.module.kernels[0].name,
                        ptxas,
                        &scratch,
                        &mut report,
                    );
                }
            }
        }

        let gmm_geglu = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            epilogue: GemmEpilogue::GegluPacked,
            groups: 8,
            ..base_req
        },
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_gmm_seq_geglu",
            &gmm_geglu,
            sm,
            &gmm_geglu.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_unpaired",
            &gemv_unp,
            sm,
            &gemv_unp.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        let gemv_f32 = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                epilogue: GemmEpilogue::Plain,
                output_dtype: GemmOutputDType::F32,
                m: 4,
                n: 2560,
                k: 512,
                persistent: false,
                requested_splits: 1,
                ..base_req
            },
            round_pre_act: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_gemv_f32",
            &gemv_f32,
            sm,
            &gemv_f32.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
                requested_splits: 1,
                ..base_req
            },
            round_pre_act: true,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_routed_geglu",
            &gemv_routed,
            sm,
            &gemv_routed.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
                requested_splits: 4,
                ..base_req
            },
            round_pre_act: true,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_merge_swiglu",
            &gemv_merge,
            sm,
            &gemv_merge.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
                requested_splits: 4,
                ..base_req
            },
            round_pre_act: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_merge_routed_bias",
            &gemv_merge_rbias,
            sm,
            &gemv_merge_rbias.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
            store_logits: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_linear_ce_fwd_bias_best",
            &lce_fwd,
            sm,
            &lce_fwd.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            let lce_z = emit_linear_ce_fwd_ptx(LinearCeSpec {
                target_sm: sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::LinearCe,
                    epilogue: GemmEpilogue::Plain,
                    output_dtype: GemmOutputDType::F32,
                    m: 2048,
                    n: 248_320,
                    k: 2048,
                    persistent: false,
                    requested_tile_n: 128,
                    ..base_req
                },
                round_logits: false,
                emit_best: true,
                keep_oob_logsumexp: false,
                store_logits: true,
            })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_linear_ce_fwd_2cta_store_logits",
                &lce_z,
                sm,
                &lce_z.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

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
            store_logits: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_linear_ce_merge_best",
            &lce_merge,
            sm,
            &lce_merge.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        // An element program (`codegen::hooks`) in a dense and a grouped GEMM: a gated pair's GELU on its
        // lanes rounded to bf16, a column bias, a halving, the biased sum a further FP32 output.
        let program = {
            use rime_ptx::codegen::hooks as hk;
            let mut b = hk::Builder::new(2);
            let (gate, up) = (b.lane(0).unwrap(), b.lane(1).unwrap());
            let gate = b.round(hk::Dtype::Bf16, gate).unwrap();
            let up = b.round(hk::Dtype::Bf16, up).unwrap();
            let act = b.unary(hk::Unary::GeluTanh, gate).unwrap();
            let product = b.binary(hk::Binary::Mul, act, up).unwrap();
            let bias = b.side(hk::Dtype::F32, hk::Index::COL).unwrap();
            let sum = b.binary(hk::Binary::Add, product, bias).unwrap();
            let half = b.constant(0.5).unwrap();
            let out = b.binary(hk::Binary::Mul, sum, half).unwrap();
            b.output(out, hk::Dtype::Bf16).unwrap();
            b.output(sum, hk::Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let hooked_req = GemmPlanRequest {
                epilogue: GemmEpilogue::GegluPacked,
                output_dtype: GemmOutputDType::Bf16,
                m: 128,
                n: 256,
                k: 128,
                ..base_req
            };
            let dense = emit_stage4_gemm_ptx_hooked(
                Stage4GemmSpec {
                    target_sm: sm,
                    req: GemmPlanRequest { kind: GemmKernelKind::Dense, ..hooked_req },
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
            check_clean_cubin("gemm_s4_hooked_dense", &dense, sm, &dense.module.kernels[0].name, ptxas, &scratch, &mut report);
            // Its rows where they lie and scattered (`GroupedCall::scatter`), the further output alike.
            for (scatter, label) in [(false, "gemm_s4_hooked_grouped"), (true, "gemm_s4_hooked_grouped_scattered")] {
                let grouped = emit_grouped_gmm_ptx_called(
                    GroupedGemmSpec {
                        target_sm: sm,
                        req: GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 4, ..hooked_req },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    facts,
                    GroupedCall { hooks: Hooks { epilogue: Some(&program), ..Hooks::default() }, scatter, ..GroupedCall::default() },
                )
                .unwrap();
                check_clean_cubin_with_mma_tput(label, grouped, sm, version, ptxas, &scratch, &mut report);
            }
        }

        // A 256-expert MoE's grouped products at 35B-class widths (hidden 2048, expert width 512): the
        // gate and up halves under SwiGLU with rows gathered by their routes, the down projection, and each
        // matrix's gradient, in BF16 and in MXFP8, each planned once as Rime plans it and spilling nothing.
        let moe = GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 256, m: 65_536, ..base_req };
        // Block-scaled MXFP8 multiplies on Blackwell's datacenter tensor cores alone.
        let blackwell = matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a);
        let moe_inputs = [
            ("bf16", MmaDType::Bf16, GemmScaleMode::None),
            ("mxfp8", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8),
        ];
        for (format, dtype, scale_mode) in moe_inputs {
            for (label, gather_mode, epilogue, n, k) in [
                ("gate_up", GemmGatherMode::GatheredRows, GemmEpilogue::SwigluPacked, 1024, 2048),
                ("down", GemmGatherMode::None, GemmEpilogue::Plain, 2048, 512),
            ] {
                let req = GemmPlanRequest { dtype, scale_mode, gather_mode, epilogue, n, k, ..moe };
                let spec = GroupedGemmSpec {
                    target_sm: sm,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                match emit_grouped_gmm_ptx(spec) {
                    Ok(kernel) => {
                        let name = kernel.module.kernels[0].name.clone();
                        let label = format!("lab_moe_{format}_{label}");
                        check_clean_cubin(&label, &kernel, sm, &name, ptxas, &scratch, &mut report);
                    }
                    Err(error) if scale_mode != GemmScaleMode::None && !blackwell => {
                        eprintln!("[LAB MOE] {format} {label} on {sm}: {error:?}");
                    }
                    Err(error) => report.failures.push(format!("lab_moe_{format}_{label} ({sm}): {error:?}")),
                }
                let gradient = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedTgmm,
                    gather_mode: GemmGatherMode::None,
                    epilogue: GemmEpilogue::Plain,
                    output_dtype: GemmOutputDType::F32,
                    ..req
                };
                let spec = GroupedGemmSpec { req: gradient, ..spec };
                match emit_grouped_tgmm_ptx(spec) {
                    Ok(kernel) => {
                        let name = kernel.module.kernels[0].name.clone();
                        let label = format!("lab_moe_{format}_{label}_gradient");
                        check_clean_cubin(&label, &kernel, sm, &name, ptxas, &scratch, &mut report);
                    }
                    Err(error) if scale_mode != GemmScaleMode::None && !blackwell => {
                        eprintln!("[LAB MOE] {format} {label} gradient on {sm}: {error:?}");
                    }
                    Err(error) => report.failures.push(format!("lab_moe_{format}_{label}_gradient ({sm}): {error:?}")),
                }
            }
        }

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
                    b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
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
                    b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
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
                        store_logits: false,
                    })
                    .unwrap(),
                ),
            ] {
                check_clean_cubin(
                    label,
                    &k_gen,
                    sm,
                    &k_gen.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
        }

        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_tcgen05_rings64_halves_swizzle_192",
                &halves,
                sm,
                &halves.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_odd_k65_gmm",
                &odd_gmm,
                sm,
                &odd_gmm.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
                store_logits: false,
            })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_odd_k65_linear_ce",
                &odd_lce,
                sm,
                &odd_lce.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            assert!(!m64_n48.uses_tma && m64_n48.tmem_columns > 0);
            check_clean_cubin(
                "gemm_s4_dc_m64_n48_k64_non_tma",
                &m64_n48,
                sm,
                &m64_n48.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
                b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
                .unwrap();
                check_clean_cubin(
                    tag,
                    &kn_k,
                    sm,
                    &kn_k.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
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
            b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gmm_kn_swiglu_gath",
                &gmm_kn,
                sm,
                &gmm_kn.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
            let swiglu_keep = {
                use rime_ptx::codegen::hooks::{Binary, Builder, Dtype as HD, Unary};
                let mut b = Builder::new(2);
                let g = b.lane(0).unwrap();
                let u = b.lane(1).unwrap();
                let act = b.unary(Unary::Silu, g).unwrap();
                let y = b.binary(Binary::Mul, act, u).unwrap();
                b.output(y, HD::Bf16).unwrap();
                b.output(g, HD::Bf16).unwrap();
                b.output(u, HD::Bf16).unwrap();
                b.finish().unwrap()
            };
            let gmm_256_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                output_dtype: GemmOutputDType::Bf16,
                m: 8192,
                k: 512,
                groups: 8,
                persistent: true,
                requested_tile_m: 256,
                requested_tile_n: 256,
                requested_tile_k: 64,
                ..base_req
            };
            for (tag, epilogue, n, b_kn, b_parts, hook, k_parted, gather, req_tk) in [
                ("gmm_kn_plain_bf16_ep128", GemmEpilogue::Plain, 2048u32, true, 1u8, None, false, GemmGatherMode::None, 64u32),
                ("gmm_swiglu_3out_kept_smem", GemmEpilogue::SwigluPacked, 1024u32, false, 2u8, Some(&swiglu_keep), false, GemmGatherMode::None, 64),
                ("gmm_k_parted_bf16", GemmEpilogue::Plain, 2048u32, false, 1u8, None, true, GemmGatherMode::None, 64),
                ("gmm_gath_gather4_tk64", GemmEpilogue::Plain, 2048u32, true, 1u8, None, false, GemmGatherMode::GatheredRows, 64),
                ("gmm_gath_b128_tk256", GemmEpilogue::Plain, 128u32, true, 1u8, None, false, GemmGatherMode::GatheredRows, 256),
            ] {
                let gmm_k = emit_grouped_gmm_ptx_called(
                    GroupedGemmSpec {
                        target_sm: sm,
                        req: GemmPlanRequest {
                            epilogue,
                            n,
                            gather_mode: gather,
                            requested_tile_m: if req_tk == 256 { 128 } else { 256 },
                            requested_tile_n: if req_tk == 256 { 128 } else { 256 },
                            requested_tile_k: req_tk,
                            ..gmm_256_req
                        },
                        b_kn,
                        b_parts,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    facts,
                    GroupedCall {
                        hooks: Hooks { epilogue: hook, ..Hooks::default() },
                        k_parted,
                        ..GroupedCall::default()
                    },
                )
                .unwrap();
                check_clean_cubin(
                    tag,
                    &gmm_k,
                    sm,
                    &gmm_k.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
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
            b_kn: false, b_parts: 1, epilogue_scales: dev_scales, input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_traced_dev_scales_swiglu",
                &sc_dense,
                sm,
                &sc_dense.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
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
            b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales {
                has_a_tensor_scale: true,
                has_b_tensor_scale: true,
                has_b_column_scales: true,
                has_out_tensor_scale_buf: false,
            }, input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gmm_kn_traced_dev_scales_swiglu",
                &sc_gmm,
                sm,
                &sc_gmm.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
            // v0.1.6: rank-4/5 tiled input scales + block-scaled MXFP8/NVFP4 GroupedGmm & GroupedTgmm.
            if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a) {
                for (tag, dt, scale_mode, tiled_in, req_tm, req_tn, req_tk) in [
                    ("dense_mxfp8_tiled_in", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, true, 0u32, 0u32, 0u32),
                    ("dense_mxfp8_256x256x128_direct_tma", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, true, 256, 256, 128),
                    ("dense_nvfp4_tiled_in", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, true, 0, 0, 0),
                ] {
                    if req_tm == 256 && !matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                        continue;
                    }
                    let k_dt = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
                    req: GemmPlanRequest {
                        dtype: dt,
                        output_dtype: GemmOutputDType::Bf16,
                        scale_mode,
                        m: 256,
                        n: 256,
                        k: 256,
                        requested_tile_m: req_tm,
                        requested_tile_n: req_tn,
                        requested_tile_k: req_tk,
                        ..base_req
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales {
                        has_a_tensor_scale: true,
                        has_b_tensor_scale: true,
                        has_b_column_scales: false,
                        has_out_tensor_scale_buf: false,
                    }, input_tiled_scales: tiled_in, round_pre_act: false })
                    .unwrap();
                    check_clean_cubin(
                        tag,
                        &k_dt,
                        sm,
                        &k_dt.module.kernels[0].name,
                        ptxas,
                        &scratch,
                        &mut report,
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
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales {
                        has_a_tensor_scale: true,
                        has_b_tensor_scale: true,
                        has_b_column_scales: true,
                        has_out_tensor_scale_buf: false,
                    }, input_tiled_scales: tiled_in, round_pre_act: false })
                    .unwrap();
                    check_clean_cubin(
                        tag,
                        &k_gmm,
                        sm,
                        &k_gmm.module.kernels[0].name,
                        ptxas,
                        &scratch,
                        &mut report,
                    );
                }
                if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                    use rime_ptx::codegen::hooks::{Axis as HAxis, Binary as HBinary, Builder as HBuilder, Dtype as HDtype, Index as HIndex};
                    let bparts_hook = {
                        let gidx = HIndex { group: true, row: HAxis::Broadcast, col: HAxis::Broadcast };
                        let mut hb = HBuilder::new(1);
                        let (acc, rs, t0, t1, sel) = (
                            hb.lane(0).unwrap(),
                            hb.side(HDtype::F32, HIndex::ROW).unwrap(),
                            hb.side(HDtype::F32, gidx).unwrap(),
                            hb.side(HDtype::F32, gidx).unwrap(),
                            hb.side(HDtype::F32, HIndex::COL).unwrap(),
                        );
                        let rt0 = hb.binary(HBinary::Mul, rs, t0).unwrap();
                        let st1 = hb.binary(HBinary::Mul, sel, t1).unwrap();
                        let sc = hb.binary(HBinary::Add, rt0, st1).unwrap();
                        let y = hb.binary(HBinary::Mul, acc, sc).unwrap();
                        hb.output(y, HDtype::Bf16).unwrap();
                        hb.finish().unwrap()
                    };
                    let facts_bs = NvidiaTargetFacts::for_sm(sm).unwrap();
                    for (tag, dt, scale_mode, m_rows, req_tm, req_tn, tiled_in) in [
                        ("gmm_nvfp4_bparts2_wasa", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, 64u32, 16u32, 128u32, true),
                        ("gmm_nvfp4_bparts2_std", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, 4096u32, 128u32, 128u32, true),
                        ("gmm_nvfp4_bparts2_2cta", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, 4096u32, 256u32, 256u32, true),
                        ("gmm_mxfp8_bparts2_std", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, 4096u32, 128u32, 128u32, false),
                    ] {
                        let k_bp = emit_grouped_gmm_ptx_called(
                            GroupedGemmSpec {
                                target_sm: sm,
                                req: GemmPlanRequest {
                                    kind: GemmKernelKind::GroupedGmm, dtype: dt,
                                    output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::Plain,
                                    scale_mode, gather_mode: GemmGatherMode::GatheredRows,
                                    m: m_rows, n: 1024, k: 2048, groups: 128, persistent: true,
                                    requested_tile_m: req_tm, requested_tile_n: req_tn,
                                    requested_tile_k: 128, ..base_req
                                },
                                b_kn: false, b_parts: 2, epilogue_scales: GemmEpilogueScales::default(),
                                input_tiled_scales: tiled_in, round_pre_act: false,
                            },
                            facts_bs,
                            GroupedCall {
                                hooks: Hooks { epilogue: Some(&bparts_hook), ..Hooks::default() },
                                first: true,
                                ..GroupedCall::default()
                            },
                        )
                        .unwrap();
                        check_clean_cubin(
                            tag,
                            &k_bp,
                            sm,
                            &k_bp.module.kernels[0].name,
                            ptxas,
                            &scratch,
                            &mut report,
                        );
                    }
                    for (label, dtype, scale_mode, gather_mode, m, n, k, tile_m, tile_n, tile_k, b_parts, b_tiled) in [
                        ("wasa_nvfp4_cg2_k512_bts", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::None, 512u32, 2304u32, 2304u32, 32u32, 256u32, 512u32, 1u8, true),
                        ("wasa_nvfp4_cg2_k512_gath", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::GatheredRows, 4096u32, 2304u32, 2304u32, 64u32, 256u32, 512u32, 1u8, false),
                        ("wasa_nvfp4_c1_m8_k512_bts", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::None, 8u32, 2304u32, 1152u32, 8u32, 128u32, 512u32, 1u8, true),
                        ("wasa_mxfp8_cg2_k256_bts", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, GemmGatherMode::None, 4096u32, 2304u32, 2304u32, 64u32, 256u32, 256u32, 1u8, true),
                        ("wasa_nvfp4_cg2_k512_p2_bts", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, GemmGatherMode::None, 512u32, 2048u32, 2048u32, 32u32, 256u32, 512u32, 2u8, true),
                    ] {
                        let k_wasa = emit_grouped_gmm_ptx_called(
                            GroupedGemmSpec {
                                target_sm: sm,
                                req: GemmPlanRequest {
                                    kind: GemmKernelKind::GroupedGmm, dtype,
                                    output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::Plain,
                                    scale_mode, gather_mode, m, n, k, groups: 128, persistent: true,
                                    uses_pdl: true, requested_tile_m: tile_m,
                                    requested_tile_n: tile_n, requested_tile_k: tile_k, ..base_req
                                },
                                b_kn: false, b_parts, epilogue_scales: GemmEpilogueScales::default(),
                                input_tiled_scales: false, round_pre_act: false,
                            },
                            facts_bs,
                            GroupedCall { b_tiled_scales: b_tiled, ..GroupedCall::default() },
                        )
                        .unwrap();
                        check_clean_cubin(
                            label,
                            &k_wasa,
                            sm,
                            &k_wasa.module.kernels[0].name,
                            ptxas,
                            &scratch,
                            &mut report,
                        );
                    }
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
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales {
                        has_a_tensor_scale: true,
                        has_b_tensor_scale: true,
                        has_b_column_scales: true,
                        has_out_tensor_scale_buf: false,
                    }, input_tiled_scales: tiled_in, round_pre_act: false })
                    .unwrap();
                    check_clean_cubin(
                        tag,
                        &k_tgmm,
                        sm,
                        &k_tgmm.module.kernels[0].name,
                        ptxas,
                        &scratch,
                        &mut report,
                    );
                }
            }
        }

        // Hopper `2×1` B-multicast & Blackwell `tcgen05` cluster A-multicast: certify 0 B spills.
        let cert_mcast = |tag: &str, m: u32, tm: u32, tn: u32, ep: GemmEpilogue, b_kn: bool, want_cl: u32, rep: &mut Report| {
            let k = emit_stage4_gemm_ptx(Stage4GemmSpec {
                target_sm: sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::Dense,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: ep,
                    m,
                    n: 4096,
                    k: 4096,
                    requested_tile_m: tm,
                    requested_tile_n: tn,
                    requested_tile_k: 64,
                    ..base_req
                },
                b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            })
            .unwrap();
            assert_eq!(k.formal_abi.required_cluster, [want_cl, 1, 1], "{tag}");
            check_clean_cubin(tag, &k, sm, &k.module.kernels[0].name, ptxas, &scratch, rep);
        };
        if matches!(sm, TargetSm::Sm90a) {
            use rime_ptx::codegen::hooks as hk;
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (tag, tn, ep, b_kn) in [
                ("hopper_mcast_256x128_kminor", 128u32, GemmEpilogue::Plain, false),
                ("hopper_mcast_256x128_bkn", 128, GemmEpilogue::Plain, true),
                ("hopper_mcast_256x256_bkn", 256, GemmEpilogue::Plain, true),
                ("hopper_mcast_256x128_swiglu", 128, GemmEpilogue::SwigluPacked, false),
            ] {
                cert_mcast(tag, 512, 256, tn, ep, b_kn, 2, &mut report);
            }
            let mut rms_b = hk::Builder::new(1);
            let (lx, s_inv, s_w, c1) = (
                rms_b.lane(0).unwrap(), rms_b.side(hk::Dtype::F32, hk::Index::ROW).unwrap(),
                rms_b.side(hk::Dtype::F32, hk::Index::COL).unwrap(), rms_b.constant(1.0).unwrap(),
            );
            let (xn, wp1) = (rms_b.binary(hk::Binary::Mul, lx, s_inv).unwrap(), rms_b.binary(hk::Binary::Add, s_w, c1).unwrap());
            let rms_y = rms_b.binary(hk::Binary::Mul, xn, wp1).unwrap();
            rms_b.output(rms_y, hk::Dtype::Bf16).unwrap();
            let rms_a = rms_b.finish().unwrap();
            let k_hk = emit_stage4_gemm_ptx_hooked(
                Stage4GemmSpec {
                    target_sm: sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::Dense,
                        dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::Bf16,
                        epilogue: GemmEpilogue::Plain,
                        m: 512,
                        n: 4096,
                        k: 4096,
                        requested_tile_m: 256,
                        requested_tile_n: 128,
                        requested_tile_k: 64,
                        ..base_req
                    },
                    b_kn: true,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                Hooks {
                    a: Some(rime_ptx::codegen::gemm::hooked::Read {
                        stored: rime_ptx::codegen::gemm::hooked::Stored::Elements(MmaDType::Bf16),
                        program: &rms_a,
                    }),
                    ..Hooks::default()
                },
            )
            .unwrap();
            assert_eq!(k_hk.formal_abi.required_cluster, [2, 1, 1]);
            check_clean_cubin(
                "hopper_mcast_256x128_hooked_rms_bkn",
                &k_hk,
                sm,
                &k_hk.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }
        report
    });
    if ptxas_supports_target(version, TargetSm::Sm86) {
        // A10 (sm_86) wide vocabulary head planned through the cost search must emit a 0 B spill cubin.
        let vocab_head_sm86 = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm86,
            req: GemmPlanRequest {
                epilogue: GemmEpilogue::Plain,
                m: 256,
                n: 151_936,
                k: 4096,
                ..default_req(false)
            },
            b_kn: true,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_sm86_vocab_head_bf16",
            &vocab_head_sm86,
            TargetSm::Sm86,
            &vocab_head_sm86.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
    }
    for (sm, label, m, n, k, tm, tn, tk, max_regs) in [
        (TargetSm::Sm80, "gemm_s4_sm80_128x128x32_bf16", 1024, 4096, 4096, 128, 128, 32, 128u32),
        (TargetSm::Sm80, "gemm_s4_sm80_128x256x64_bf16", 4096, 4096, 4096, 128, 256, 64, 255u32),
        (TargetSm::Sm86, "gemm_s4_sm86_128x128x32_bf16", 1024, 4096, 4096, 128, 128, 32, 128u32),
        (TargetSm::Sm86, "gemm_s4_sm86_128x256x32_bf16", 4096, 4096, 4096, 128, 256, 32, 255u32),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let k_amp = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                epilogue: GemmEpilogue::Plain,
                m,
                n,
                k,
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: tk,
                ..default_req(false)
            },
            b_kn: true,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        if let Some(regs) = check_clean_cubin(
            label,
            &k_amp,
            sm,
            &k_amp.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        ) && regs > max_regs
        {
            report.failures.push(format!(
                "{label} ({sm}): expected <= {max_regs} regs for target occupancy, got {regs}"
            ));
        }
    }
    for (sm, label_prefix, epilogue, tm, tn, tk, atomic_only) in [
        (TargetSm::Sm80, "gemm_s4_sm80_splitk_f32", GemmEpilogue::Plain, 64u32, 64u32, 32u32, true),
        (TargetSm::Sm86, "gemm_s4_sm86_splitk_ord_res_bf16", GemmEpilogue::ResidualAdd, 64, 64, 32, false),
        (TargetSm::Sm120a, "gemm_s4_sm120a_splitk_ord_bf16", GemmEpilogue::Plain, 64, 64, 64, false),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let facts = NvidiaTargetFacts::for_sm(sm).expect("facts");
        let spec = Stage4GemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: if atomic_only { GemmOutputDType::F32 } else { GemmOutputDType::Bf16 },
                epilogue,
                m: 64,
                n: 64,
                k: 2048,
                persistent: true,
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: tk,
                requested_splits: 4,
                ..default_req(false)
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        if atomic_only {
            let k_sp = emit_stage4_gemm_ptx(spec).expect("sm80 atomic split-k");
            check_clean_cubin(
                label_prefix,
                &k_sp,
                sm,
                &k_sp.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        } else {
            let pair = emit_stage4_gemm_pair_for(spec, facts, Hooks::default(), true)
                .expect("ordered split-k pair")
                .expect("ordered split-k pair active");
            check_clean_cubin(
                &format!("{label_prefix}_sums"),
                &pair.sums,
                sm,
                &pair.sums.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
            check_clean_cubin(
                &format!("{label_prefix}_finish"),
                &pair.finish,
                sm,
                &pair.finish.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }
    }
    report
}

fn certify_decode(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(version, sm) {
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
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: pdl,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        };
        let sp = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: base_req,
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_decode_split_paged_cap",
            &sp,
            sm,
            &sp.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        // The merge of those partials, with the rows' sinks of each query and carried values.
        let mg = emit_decode_merge_ptx(DecodeMergeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            splits: match sp.formal_abi.ret_specs[0].dims[2] {
                rime_ptx::codegen::abi::DimConstraint::Fixed(splits) => u32::try_from(splits).expect("a few splits"),
                other => panic!("the split's partials have their splits fixed, not {other:?}"),
            },
            value_dim: 128,
            heads: 32,
            sinks: Some(Sinks::Query),
            carried: Some(Carried { values: true }),
            gate: None,
            accurate: false,
            uses_pdl: pdl,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_decode_merge",
            &mg,
            sm,
            &mg.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        if matches!(sm, TargetSm::Sm80 | TargetSm::Sm100a) {
            let mg40 = emit_decode_merge_ptx(DecodeMergeSpec {
                target_sm: sm, io_dtype: ReductionIoDType::Bf16, splits: 40, value_dim: 128, heads: 32,
                sinks: Some(Sinks::Query), carried: Some(Carried { values: true }), gate: None, accurate: false, uses_pdl: pdl,
            })
            .unwrap();
            check_clean_cubin("attn_s4_decode_merge_sp40", &mg40, sm, &mg40.module.kernels[0].name, ptxas, &scratch, &mut report);
        }
    }

    // Absorbed MLA `Dqk=576 (512+64), Dv=512` on Blackwell B300 + tight-SMEM auto prefill on L4 (`sm_89`).
    if ptxas_supports_target(version, TargetSm::Sm103a) {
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
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: true,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        };
        let sp576 = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: mla576_req,
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_decode_split_mla576",
            &sp576,
            TargetSm::Sm103a,
            &sp576.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
    }
    if ptxas_supports_target(version, TargetSm::Sm89) {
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
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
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
            value_dim: l4_plan.head_dim,
            stages: l4_plan.stages,
            cluster_ctas: l4_plan.cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: l4_plan.uses_cta_group_2,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: l4_plan.gqa_ratio,
            swizzle: l4_plan.swizzle,
            surface: Default::default(),
            kv_splits: 1,
            packed_heads: 1,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_l4_d192_auto_prefill",
            &l4_gen,
            TargetSm::Sm89,
            &l4_gen.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
    }

    // LDG.E.128 MLA 576/512 DecodeDirect on Blackwell B300.
    if ptxas_supports_target(version, TargetSm::Sm103a) {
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
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            },
            kv_head_major_pages: false,
            has_spans: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_t7_mla576_decode_direct",
            &mla_dir,
            TargetSm::Sm103a,
            &mla_dir.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
    }
    if ptxas_supports_target(version, TargetSm::Sm86) {
        // A10 (sm_86) BF16 head-major paged direct decode with 1-run spans, softcap, and sinks (D=256).
        let paged_spans_dir = rime_ptx::codegen::attention::emit_flash_decode_direct_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm86,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                dtype: MmaDType::Bf16,
                batch: 2,
                seq_q: 1,
                seq_kv: 32,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 256,
                value_dim: 256,
                page_size: 16,
                mask: AttentionMask::Full,
                softcap: true,
                has_sinks: true,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 1,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            },
            kv_head_major_pages: true,
            has_spans: true,
        })
        .unwrap();
        check_clean_cubin(
            "attn_decode_direct_paged_spans_softcap_sinks_d256_sm86",
            &paged_spans_dir,
            TargetSm::Sm86,
            &paged_spans_dir.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
    }
    // Striped decode O/Q register-budget boundaries (BF16 GQA4 & F32 GQA8 Q-in-regs, F32 GQA16 striped O).
    for (tag, sm, io_dtype, mma_dtype, hq, hkv, d) in [
        ("attn_decode_direct_bf16_gqa4_qreg_sm80", TargetSm::Sm80, ReductionIoDType::Bf16, MmaDType::Bf16, 8u32, 2u32, 128u32),
        ("attn_decode_direct_f32_gqa8_qreg_sm80", TargetSm::Sm80, ReductionIoDType::F32, MmaDType::Tf32, 16, 2, 128),
        ("attn_decode_direct_f32_gqa16_striped_sm80", TargetSm::Sm80, ReductionIoDType::F32, MmaDType::Tf32, 32, 2, 128),
        ("attn_decode_direct_bf16_gqa14_striped_sm80", TargetSm::Sm80, ReductionIoDType::Bf16, MmaDType::Bf16, 28, 2, 128),
        ("attn_decode_direct_bf16_gqa4_qreg_sm100a", TargetSm::Sm100a, ReductionIoDType::Bf16, MmaDType::Bf16, 8, 2, 128),
        ("attn_decode_direct_f32_gqa8_qreg_sm100a", TargetSm::Sm100a, ReductionIoDType::F32, MmaDType::Tf32, 16, 2, 128),
        ("attn_decode_direct_f32_gqa16_striped_sm100a", TargetSm::Sm100a, ReductionIoDType::F32, MmaDType::Tf32, 32, 2, 128),
    ] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let bdir = rime_ptx::codegen::attention::emit_flash_decode_direct_ptx(FlashDecodeSpec {
            target_sm: sm,
            io_dtype,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect, dtype: mma_dtype, batch: 2, seq_q: 1, seq_kv: 64,
                num_q_heads: hq, num_kv_heads: hkv, head_dim: d, value_dim: d, page_size: 16,
                mask: AttentionMask::Full, softcap: true, has_sinks: true, has_doc_ids: false, accurate: false,
                uses_pdl: false, requested_block_q: 0, requested_block_kv: 0, requested_stages: 0,
                requested_splits: 1, keeps_probabilities: false, staged_key_bytes: 0, values_in_key: false,
                makes: GRADIENTS_MADE, split_grads: false,
            },
            kv_head_major_pages: true,
            has_spans: true,
        })
        .unwrap();
        check_clean_cubin(tag, &bdir, sm, &bdir.module.kernels[0].name, ptxas, &scratch, &mut report);
    }
    // Vectorized BF16 `Bias::Band` forward + striped vector FlashDecoding with BF16 `BandBias` & `QuerySinks`
    // (`0 B` spill on Blackwell `sm_100a`/`sm_103a`).
    for sm in [TargetSm::Sm100a, TargetSm::Sm103a] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let bf16_band = rime_ptx::codegen::attention::BandBias {
            width: 1024, rows: true, heads: true, queries: true, origin_rows: true, bf16: true,
        };
        let dec_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeDirect, dtype: MmaDType::Bf16, batch: 64, seq_q: 1, seq_kv: 32_768,
            num_q_heads: 24, num_kv_heads: 8, head_dim: 128, value_dim: 128, page_size: 64,
            mask: AttentionMask::Full, softcap: false, has_sinks: true, has_doc_ids: false, accurate: false,
            uses_pdl: true, requested_block_q: 0, requested_block_kv: 0, requested_stages: 0, requested_splits: 1,
            keeps_probabilities: false, staged_key_bytes: 0, values_in_key: false, makes: GRADIENTS_MADE,
            split_grads: false,
        };
        let f32_gate = Gate {
            act: GateAct::Sigmoid,
            per_head: false,
            scale: 1.0f32.to_bits(),
            keeps_ungated: false,
            dtype: ReductionIoDType::F32,
        };
        let d_direct = rime_ptx::codegen::attention::decode::emit_flash_decode_direct_ptx_with_options(
            FlashDecodeSpec { target_sm: sm, io_dtype: ReductionIoDType::Bf16, req: dec_req, kv_head_major_pages: true, has_spans: true },
            rime_ptx::codegen::attention::decode::FlashDecodeOptions { query_sinks: true, band_bias: Some(bf16_band), gate: Some(f32_gate) },
            facts,
        )
        .unwrap();
        check_clean_cubin(&format!("decode_direct_bf16_band_qsnk_f32gate_{sm:?}"), &d_direct, sm, &d_direct.module.kernels[0].name, ptxas, &scratch, &mut report);
        let d_merge = emit_decode_merge_ptx(DecodeMergeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            splits: 8,
            value_dim: 128,
            heads: 24,
            sinks: Some(Sinks::Query),
            carried: None,
            gate: Some(f32_gate),
            accurate: false,
            uses_pdl: true,
        })
        .unwrap();
        check_clean_cubin(&format!("decode_merge_bf16_f32gate_{sm:?}"), &d_merge, sm, &d_merge.module.kernels[0].name, ptxas, &scratch, &mut report);
        let d_split = rime_ptx::codegen::attention::decode::emit_flash_decode_split_kv_ptx_with_options(
            FlashDecodeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: AttentionPlanRequest { kind: AttentionScheduleKind::DecodeSplitKv, batch: 1, has_sinks: false, requested_splits: 8, ..dec_req },
                kv_head_major_pages: true,
                has_spans: true,
            },
            rime_ptx::codegen::attention::decode::FlashDecodeOptions { query_sinks: false, band_bias: Some(bf16_band), gate: None },
            facts,
        )
        .unwrap();
        check_clean_cubin(&format!("decode_split_bf16_band_{sm:?}"), &d_split, sm, &d_split.module.kernels[0].name, ptxas, &scratch, &mut report);
        let bf16_band_fwd = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: format!("rime_attn_fwd_bf16_band_{sm:?}"), target_sm: sm, direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16, block_q: 64, block_kv: 64, head_dim: 128, value_dim: 128, stages: 2,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: true,
            mask: AttentionMask::Full, softcap: false, gqa_ratio: 3, swizzle: SwizzleMode::B128,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd, heads: 24, spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                sinks: Some(Sinks::Query), bias: Some(bf16_band.into_bias()), gate: Some(f32_gate),
                cache: Some(KeyCache { pages: Some(Pages { size: 64, head_major: true }), sources: false, partials: false, codes: None }),
                ..AttentionSurface::default()
            },
            kv_splits: 1, packed_heads: 3,
        })
        .unwrap();
        check_clean_cubin(&format!("attn_fwd_bf16_band_f32gate_{sm:?}"), &bf16_band_fwd, sm, &bf16_band_fwd.module.kernels[0].name, ptxas, &scratch, &mut report);
    }
    // QSA's selection packed as bits (row 20095), bare and with each query's own run and the documents' ids.
    for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm120a] {
        if !ptxas_supports_target(version, sm) {
            continue;
        }
        for (own, documents) in [(false, false), (true, true)] {
            let spec = rime_ptx::codegen::attention::bits::PackedBitsSpec {
                target_sm: sm,
                rows: 2,
                queries: 4096,
                entries: 256,
                words: 128,
                own,
                documents,
                uses_pdl: false,
            };
            let bits = rime_ptx::codegen::attention::bits::emit_packed_bits_ptx(spec).unwrap();
            let label = format!("packed_bits_{sm:?}{}", if documents { "_own_docs" } else { "" });
            check_clean_cubin(&label, &bits, sm, &bits.module.kernels[0].name, ptxas, &scratch, &mut report);
        }
        let slots = rime_ptx::codegen::attention::bits::PackedSlotBitsSpec {
            target_sm: sm,
            rows: 2,
            queries: 4096,
            kept: 64,
            keys: 4000,
            uses_pdl: false,
        };
        let bits = rime_ptx::codegen::attention::bits::emit_packed_slot_bits_ptx(slots).unwrap();
        let label = format!("packed_slot_bits_{sm:?}");
        check_clean_cubin(&label, &bits, sm, &bits.module.kernels[0].name, ptxas, &scratch, &mut report);
    }
    report
}

fn certify_recurrence_steps(ptxas: &Path, version: Version) -> Report {
    let scratch = scratch_root();
    let mut report = Report::default();

    report.each(&TARGETS, |&sm| {
        let mut report = Report::default();
        if !ptxas_supports_target(version, sm) {
            return report;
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
            has_active: false,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pkd_delta_skip",
            &step_k,
            sm,
            &step_k.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        let step_act_k = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: base_req,
            has_active: true,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pkd_delta_skip_act",
            &step_act_k,
            sm,
            &step_act_k.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );
        let step_f32 = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::F32,
            req: RecurrencePlanRequest { dtype: MmaDType::Tf32, ..base_req },
            has_active: false,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_f32",
            &step_f32,
            sm,
            &step_f32.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        let step_stateless = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                has_state_in: false,
                has_state_out: false,
                ..base_req
            },
            has_active: false,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pkd_delta_stateless",
            &step_stateless,
            sm,
            &step_stateless.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
            has_active: false,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_bwd_pkd_delta_skip_dhf",
            &bwd_k,
            sm,
            &bwd_k.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
            has_active: false,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_bwd_phd_linear_skip",
            &bwd_lin,
            sm,
            &bwd_lin.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
            let cf = emit_depthwise_conv1d_fwd_ptx(DepthwiseConv1dSpec::whole(sm, ReductionIoDType::Bf16, conv_base))
            .unwrap();
            check_clean_cubin(
                &format!("rec_s4_conv1d_fwd_w{w}_silu_state_2560"),
                &cf,
                sm,
                &cf.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );

            let cb_spec = DepthwiseConv1dSpec::whole(sm, ReductionIoDType::Bf16, RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
                has_state_out: true,
                ..conv_base
            });
            let cb = emit_depthwise_conv1d_bwd_ptx(cb_spec.clone()).unwrap();
            let cb_sums = rime_ptx::codegen::recurrence::conv1d::emit_depthwise_conv1d_bwd_sums_ptx_with_facts(
                cb_spec,
                rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(sm).unwrap(),
            )
                .unwrap();
            for (label, kernel) in [("walk", &cb), ("sums", &cb_sums)] {
                check_clean_cubin(
                    &format!("rec_s4_conv1d_bwd_{label}_w{w}_silu_dsin_dsout_2560"),
                    kernel,
                    sm,
                    &kernel.module.kernels[0].name,
                    ptxas,
                    &scratch,
                    &mut report,
                );
            }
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
            has_active: false,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pool_pkd_delta_ldg128",
            &pool_k,
            sm,
            &pool_k.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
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
        // Eight value heads reading two key heads' queries and keys (grouped, in place). Per-key exponents take so
        // much shared memory that some of these hold one chunk.
        for decay in [DecayKind::PerHead, DecayKind::PerKeyDim] {
            let dqdh_k = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                requested_key_heads: 2,
                ..ChunkRecurrenceBwdSpec::plain(
                    sm,
                    ReductionIoDType::Bf16,
                    RecurrencePlanRequest { decay, ..cbwd_base },
                )
            })
            .unwrap();
            check_clean_cubin(
                "rec_s4_chunk_bwd_dq_dh",
                &dqdh_k,
                sm,
                &dqdh_k.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        let wykey_k = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
            requested_key_heads: 2,
            ..ChunkRecurrenceBwdSpec::plain(
                sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkBwdWyKey,
                    has_state_out: false,
                    ..cbwd_base
                },
            )
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_chunk_bwd_wy_key_vq_held",
            &wykey_k,
            sm,
            &wykey_k.module.kernels[0].name,
            ptxas,
            &scratch,
            &mut report,
        );

        // Every chunked launch of a packed row's chunk table: nine chunks for a row of 256 tokens, its documents
        // each starting a chunk of its own.
        let tabled = |kind, states: bool| ChunkRecurrenceBwdSpec {
            requested_key_heads: 2,
            requested_chunks: 9,
            ..ChunkRecurrenceBwdSpec::plain(
                sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest { kind, has_state_in: states, has_state_out: states, ..cbwd_base },
            )
        };
        use RecurrenceKernelKind::{ChunkBwdDqDh, ChunkBwdWyKey, ChunkIntra, ChunkOutput, ChunkState};
        // A forked call's walks over a table of two given memories and three held (`ChunkSlots`).
        let forked = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.slots = ChunkSlots::of(2, 3);
            spec
        };
        // A forked call's documents each adding an entry write to the memory it enters (`ChunkSlots::entries`).
        let entered = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.slots = ChunkSlots { entries: 4, turns: spec.req.key_dim / 2, ..ChunkSlots::of(2, 3) };
            spec
        };
        // The linear rule's states, its values as they come.
        let linear = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.req.delta_rule = false;
            spec
        };
        // The state the queries read (`ChunkReadout`): before each token's update, or apart from each group of two
        // tokens' writes.
        let reading_out = |readout: ChunkReadout, kind| ChunkRecurrenceBwdSpec { readout, ..tabled(kind, false) };
        // The states' and adjoints' tape in the tokens' dtype: the reverse walk's stores and the WY-key backward's
        // reads, a head's decay and a key dimension's (its stripes of keys).
        let taped = |kind, decay| {
            let mut spec = ChunkRecurrenceBwdSpec { token_tape: true, ..tabled(kind, false) };
            spec.req.decay = decay;
            spec
        };
        let (before, apart) = (ChunkReadout::Before, ChunkReadout::Apart { ranks: 2 });
        // Before the update, each token's own write weighed in the scores' diagonal (RWKV6's bonus).
        let owned = ChunkRecurrenceBwdSpec { own: true, ..reading_out(before, ChunkOutput) };
        let f32_linear = |kind, gated, dk, dv, accurate: bool| {
            let mut s = linear(tabled(kind, gated));
            s.io_dtype = ReductionIoDType::F32;
            s.gated = gated && matches!(kind, ChunkState);
            s.req.dtype = MmaDType::Tf32;
            s.req.key_dim = dk;
            s.req.value_dim = dv;
            s.req.accurate = accurate;
            s.requested_chunks = 0;
            s
        };
        let whole_linear = |kind, io: ReductionIoDType, gated, dk, dv, accurate: bool| {
            let mut s = f32_linear(kind, gated, dk, dv, accurate);
            s.io_dtype = io;
            s
        };
        let table_kernels = [
            ("rec_s4_chunk_bwd_dq_dh_table", emit_recurrence_chunk_bwd_dq_dh_ptx(tabled(ChunkBwdDqDh, false))),
            ("rec_s4_chunk_bwd_dq_dh_wide_lin", emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                wide: true,
                ..linear(tabled(ChunkBwdDqDh, false))
            })),
            ("rec_s4_chunk_bwd_dq_dh_wide_delta", emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                wide: true,
                ..tabled(ChunkBwdDqDh, false)
            })),
            ("rec_s4_chunk_bwd_wy_key_table", emit_recurrence_chunk_bwd_wy_key_ptx(tabled(ChunkBwdWyKey, false))),
            ("rec_s4_chunk_fwd_wu_table", emit_recurrence_chunk_fwd_wu_ptx(tabled(ChunkIntra, false))),
            ("rec_s4_chunk_fwd_h_table", emit_recurrence_chunk_fwd_h_ptx(tabled(ChunkState, true))),
            ("rec_s4_chunk_fwd_o_table", emit_recurrence_chunk_fwd_o_ptx(tabled(ChunkOutput, false))),
            ("rec_s4_chunk_fwd_h_forked", emit_recurrence_chunk_fwd_h_ptx(forked(tabled(ChunkState, true)))),
            ("rec_s4_chunk_fwd_h_linear", emit_recurrence_chunk_fwd_h_ptx(linear(tabled(ChunkState, true)))),
            // Pre-scaled KDA (`PerKeyDim` with `key_tape` + `query_tape` + `score_tape`) dense.
            ("rec_s4_chunk_fwd_wu_kda_kg", emit_recurrence_chunk_fwd_wu_ptx(ChunkRecurrenceBwdSpec {
                token_tape: false, key_tape: true, requested_chunks: 0,
                ..taped(ChunkIntra, DecayKind::PerKeyDim)
            })),
            ("rec_s4_chunk_fwd_h_kda_kg", emit_recurrence_chunk_fwd_h_ptx(ChunkRecurrenceBwdSpec {
                key_tape: true, requested_chunks: 0,
                req: RecurrencePlanRequest {
                    decay: DecayKind::PerKeyDim, has_state_in: true, has_state_out: true, ..tabled(ChunkState, true).req
                },
                ..taped(ChunkState, DecayKind::PerKeyDim)
            })),
            ("rec_s4_chunk_fwd_o_kda_qg", emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec {
                score_tape: true, query_tape: true, requested_chunks: 0,
                ..taped(ChunkOutput, DecayKind::PerKeyDim)
            })),
            ("rec_s4_chunk_bwd_dqdh_kda_taped", emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                score_tape: true, key_tape: true, query_tape: true, requested_chunks: 0,
                ..taped(ChunkBwdDqDh, DecayKind::PerKeyDim)
            })),
            ("rec_s4_chunk_bwd_dq_dh_forked", emit_recurrence_chunk_bwd_dq_dh_ptx(forked(tabled(ChunkBwdDqDh, false)))),
            ("rec_s4_chunk_fwd_h_entries", emit_recurrence_chunk_fwd_h_ptx(entered(tabled(ChunkState, true)))),
            ("rec_s4_chunk_bwd_dq_dh_entries",
             emit_recurrence_chunk_bwd_dq_dh_ptx(entered(tabled(ChunkBwdDqDh, false)))),
            ("rec_s4_chunk_fwd_o_before", emit_recurrence_chunk_fwd_o_ptx(reading_out(before, ChunkOutput))),
            ("rec_s4_chunk_fwd_o_own", emit_recurrence_chunk_fwd_o_ptx(owned)),
            ("rec_s4_chunk_bwd_dq_dh_apart", emit_recurrence_chunk_bwd_dq_dh_ptx(reading_out(apart, ChunkBwdDqDh))),
            ("rec_s4_chunk_bwd_wy_key_before",
             emit_recurrence_chunk_bwd_wy_key_ptx(reading_out(before, ChunkBwdWyKey))),
            ("rec_s4_chunk_bwd_dq_dh_taped",
             emit_recurrence_chunk_bwd_dq_dh_ptx(taped(ChunkBwdDqDh, DecayKind::PerHead))),
            ("rec_s4_chunk_bwd_wy_key_taped",
             emit_recurrence_chunk_bwd_wy_key_ptx(taped(ChunkBwdWyKey, DecayKind::PerHead))),
            ("rec_s4_chunk_bwd_wy_key_taped_pkd",
             emit_recurrence_chunk_bwd_wy_key_ptx(taped(ChunkBwdWyKey, DecayKind::PerKeyDim))),
            ("rec_s4_chunk_bwd_wy_key_dense_pkd",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
                 token_tape: false, requested_chunks: 0,
                 ..taped(ChunkBwdWyKey, DecayKind::PerKeyDim)
             })),
            ("rec_s4_chunk_fwd_h_f32_linear",
             emit_recurrence_chunk_fwd_h_ptx(f32_linear(ChunkState, true, 64, 64, false))),
            ("rec_s4_chunk_fwd_o_f32_dk256",
             emit_recurrence_chunk_fwd_o_ptx(f32_linear(ChunkOutput, false, 256, 64, false))),
            ("rec_s4_chunk_bwd_dq_dh_f32_dk256",
             emit_recurrence_chunk_bwd_dq_dh_ptx(f32_linear(ChunkBwdDqDh, false, 256, 64, false))),
            ("rec_s4_chunk_bwd_dq_dh_f32_dk64_dv128",
             emit_recurrence_chunk_bwd_dq_dh_ptx(f32_linear(ChunkBwdDqDh, false, 64, 128, false))),
            ("rec_s4_chunk_bwd_wy_key_f32_dk256",
             emit_recurrence_chunk_bwd_wy_key_ptx(f32_linear(ChunkBwdWyKey, false, 256, 64, false))),
            ("rec_s4_chunk_bwd_wy_key_f32_dk128_dv32",
             emit_recurrence_chunk_bwd_wy_key_ptx(f32_linear(ChunkBwdWyKey, false, 128, 32, false))),
            ("rec_s4_chunk_fwd_h_f32_acc",
             emit_recurrence_chunk_fwd_h_ptx(f32_linear(ChunkState, true, 64, 64, true))),
            ("rec_s4_chunk_fwd_o_f32_acc_dk256",
             emit_recurrence_chunk_fwd_o_ptx(f32_linear(ChunkOutput, false, 256, 64, true))),
            ("rec_s4_chunk_bwd_dq_dh_f32_acc_dk256",
             emit_recurrence_chunk_bwd_dq_dh_ptx(f32_linear(ChunkBwdDqDh, false, 256, 64, true))),
            ("rec_s4_chunk_bwd_dq_dh_f32_acc_dk64_dv128",
             emit_recurrence_chunk_bwd_dq_dh_ptx(f32_linear(ChunkBwdDqDh, false, 64, 128, true))),
            ("rec_s4_chunk_bwd_wy_key_f32_acc_dk256",
             emit_recurrence_chunk_bwd_wy_key_ptx(f32_linear(ChunkBwdWyKey, false, 256, 64, true))),
            ("rec_s4_chunk_bwd_wy_key_f32_acc_dk128_dv32",
             emit_recurrence_chunk_bwd_wy_key_ptx(f32_linear(ChunkBwdWyKey, false, 128, 32, true))),
            ("rec_s4_chunk_bwd_wy_key_f32_dk128_dv128",
             emit_recurrence_chunk_bwd_wy_key_ptx(f32_linear(ChunkBwdWyKey, false, 128, 128, false))),
            ("rec_s4_chunk_bwd_wy_key_step_decay_bf16",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..tabled(ChunkBwdWyKey, false) })),
            ("rec_s4_chunk_bwd_wy_key_step_decay_before",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..reading_out(before, ChunkBwdWyKey) })),
            ("rec_s4_chunk_bwd_wy_key_step_decay_f32_dk256",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..f32_linear(ChunkBwdWyKey, false, 256, 64, false) })),
            ("rec_s4_chunk_bwd_wy_key_step_decay_f32_dk128_dv32",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..f32_linear(ChunkBwdWyKey, false, 128, 32, false) })),
            ("rec_s4_chunk_bwd_wy_key_step_decay_f32_acc_dk256",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..f32_linear(ChunkBwdWyKey, false, 256, 64, true) })),
            ("rec_s4_chunk_fwd_h_whole_bf16",
             emit_recurrence_chunk_fwd_h_ptx(whole_linear(ChunkState, ReductionIoDType::Bf16, true, 64, 64, false))),
            ("rec_s4_chunk_fwd_o_whole_bf16_scores",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec { score_tape: true, ..whole_linear(ChunkOutput, ReductionIoDType::Bf16, false, 256, 64, false) })),
            ("rec_s4_chunk_bwd_dq_dh_whole_bf16_scores",
             emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec { score_tape: true, ..whole_linear(ChunkBwdDqDh, ReductionIoDType::Bf16, false, 256, 64, false) })),
            ("rec_s4_chunk_bwd_wy_key_whole_bf16_sd",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..whole_linear(ChunkBwdWyKey, ReductionIoDType::Bf16, false, 256, 64, false) })),
            ("rec_s4_chunk_fwd_h_whole_f16_acc",
             emit_recurrence_chunk_fwd_h_ptx(whole_linear(ChunkState, ReductionIoDType::F16, true, 64, 64, true))),
            ("rec_s4_chunk_fwd_o_whole_f16_acc",
             emit_recurrence_chunk_fwd_o_ptx(whole_linear(ChunkOutput, ReductionIoDType::F16, false, 64, 64, true))),
            ("rec_s4_chunk_bwd_dq_dh_whole_f16_acc",
             emit_recurrence_chunk_bwd_dq_dh_ptx(whole_linear(ChunkBwdDqDh, ReductionIoDType::F16, false, 64, 64, true))),
            ("rec_s4_chunk_bwd_wy_key_whole_f16_acc_sd",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, ..whole_linear(ChunkBwdWyKey, ReductionIoDType::F16, false, 64, 64, true) })),
            ("rec_s4_chunk_fwd_wu_step_exps",
             emit_recurrence_chunk_fwd_wu_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, ..tabled(ChunkIntra, false) })),
            ("rec_s4_chunk_fwd_h_step_exps",
             emit_recurrence_chunk_fwd_h_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, ..tabled(ChunkState, true) })),
            ("rec_s4_chunk_fwd_o_step_exps",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, ..reading_out(before, ChunkOutput) })),
            ("rec_s4_chunk_bwd_dq_dh_step_exps",
             emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, ..tabled(ChunkBwdDqDh, false) })),
            ("rec_s4_chunk_bwd_wy_key_step_exps",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, step_exponents: true, ..tabled(ChunkBwdWyKey, false) })),
            ("rec_s4_chunk_fwd_h_whole_se_acc",
             emit_recurrence_chunk_fwd_h_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, ..whole_linear(ChunkState, ReductionIoDType::Bf16, true, 64, 64, true) })),
            ("rec_s4_chunk_fwd_o_whole_se_acc",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, score_tape: true, ..whole_linear(ChunkOutput, ReductionIoDType::Bf16, false, 64, 64, true) })),
            ("rec_s4_chunk_bwd_dq_dh_whole_se_acc",
             emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec { step_exponents: true, score_tape: true, ..whole_linear(ChunkBwdDqDh, ReductionIoDType::Bf16, false, 64, 64, true) })),
            ("rec_s4_chunk_bwd_wy_key_whole_se_acc",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { step_decay: true, step_exponents: true, ..whole_linear(ChunkBwdWyKey, ReductionIoDType::Bf16, false, 64, 64, true) })),
            ("rec_s4_chunk_fwd_o_gated_se",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec {
                 gated: true,
                 step_exponents: true,
                 req: RecurrencePlanRequest { delta_rule: false, ..tabled(ChunkOutput, false).req },
                 ..tabled(ChunkOutput, false)
             })),
            ("rec_s4_chunk_bwd_wy_key_gated_se",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
                 gated: true,
                 step_decay: true,
                 step_exponents: true,
                 req: RecurrencePlanRequest { delta_rule: false, ..tabled(ChunkBwdWyKey, false).req },
                 ..tabled(ChunkBwdWyKey, false)
             })),
            ("rec_s4_chunk_fwd_o_whole_gated_se",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec {
                 gated: true,
                 step_exponents: true,
                 ..whole_linear(ChunkOutput, ReductionIoDType::Bf16, false, 256, 64, false)
             })),
            ("rec_s4_chunk_fwd_o_tapes_only_kda",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec {
                 score_tape: true,
                 query_tape: true,
                 tapes_only: true,
                 req: RecurrencePlanRequest { decay: DecayKind::PerKeyDim, key_dim: 128, value_dim: 128, ..tabled(ChunkOutput, false).req },
                 ..tabled(ChunkOutput, false)
             })),
            ("rec_s4_chunk_fwd_o_tapes_only_per_head",
             emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec {
                 score_tape: true,
                 tapes_only: true,
                 ..tabled(ChunkOutput, false)
             })),
            ("rec_s4_chunk_bwd_wy_key_whole_gated_se",
             emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
                 gated: true,
                 step_decay: true,
                 step_exponents: true,
                 ..whole_linear(ChunkBwdWyKey, ReductionIoDType::Bf16, false, 256, 64, false)
             })),
        ];
        // The WY backward holds a chunk's six `[C, C]` products beside its `[C, D]` tiles in shared memory (a key
        // dimension's decay its exponents too): a target whose CTA holds fewer bytes (sm89's, sm120's) is one
        // its planner refuses, which Dew's selector reads; every target that holds its layout emits it, a head's
        // decay and a key dimension's.
        let wy_facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let by_key = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.req.decay = DecayKind::PerKeyDim;
            spec
        };
        // A correction's reads of its own: the WY launch's and its backward's reads tile beside.
        let reading = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.reads = true;
            spec
        };
        // Narrow value width (`dv = 32`) exercises mixed `n = 32/64/128` Hopper accumulator banks.
        let narrow_v = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.req.value_dim = 32;
            spec
        };
        let wy_kernels = [
            ("rec_s4_chunk_wu_bwd_table", tabled(ChunkIntra, false)),
            ("rec_s4_chunk_wu_bwd_table_pkd", by_key(tabled(ChunkIntra, false))),
            ("rec_s4_chunk_wu_bwd_dense_pkd", ChunkRecurrenceBwdSpec { requested_chunks: 0, ..by_key(tabled(ChunkIntra, false)) }),
            ("rec_s4_chunk_wu_bwd_reads_pkd", reading(by_key(tabled(ChunkIntra, false)))),
            ("rec_s4_chunk_wu_bwd_table_reads", reading(tabled(ChunkIntra, false))),
            ("rec_s4_chunk_wu_bwd_step_decay", ChunkRecurrenceBwdSpec { step_decay: true, ..tabled(ChunkIntra, false) }),
            ("rec_s4_chunk_wu_bwd_step_exps", ChunkRecurrenceBwdSpec { step_decay: true, step_exponents: true, ..tabled(ChunkIntra, false) }),
            ("rec_s4_chunk_wu_bwd_dv32", narrow_v(tabled(ChunkIntra, false))),
        ]
        .into_iter()
        .filter(|(_, spec)| {
            derive_chunk_wu_bwd_layout(spec.req.decay, spec.req.key_dim, spec.req.value_dim, spec.reads)
                .is_ok_and(|layout| layout.total_bytes <= wy_facts.max_smem_bytes)
        })
        .map(|(label, spec)| (label, emit_recurrence_chunk_wu_bwd_ptx(spec)))
        .chain([
            ("rec_s4_chunk_fwd_wu_table_reads", emit_recurrence_chunk_fwd_wu_ptx(reading(tabled(ChunkIntra, false)))),
            ("rec_s4_chunk_fwd_h_dv32", emit_recurrence_chunk_fwd_h_ptx(narrow_v(tabled(ChunkState, true)))),
            ("rec_s4_chunk_bwd_dq_dh_dv32", emit_recurrence_chunk_bwd_dq_dh_ptx(narrow_v(tabled(ChunkBwdDqDh, false)))),
        ]);
        for (label, kernel) in table_kernels.into_iter().chain(wy_kernels) {
            let kernel = kernel.unwrap_or_else(|e| panic!("emit {label}: {e:?}"));
            check_clean_cubin(label, &kernel, sm, &kernel.module.kernels[0].name, ptxas, &scratch, &mut report);
        }

        let rch_base = RowChainSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            out_dtype: ReductionIoDType::Bf16,
            reduce: RowChainReduce::RmsNorm { has_weight: true, weight_offset: true },
            num_sides: 0,
            num_aux_outs: 0,
            eps_bits: 1e-6f32.to_bits(),
            accurate: false,
            uses_pdl: pdl,
            threads_per_block: 0,
            row_width_hint: 2560,
        };
        for (tag, spec, pre, post) in [
            (
                "rows_s4_chain_rmsnorm_silu_mul",
                RowChainSpec { num_sides: 2, num_aux_outs: 1, ..rch_base },
                &[RowChainOp::AddSide(0), RowChainOp::TeeAuxOut(0)][..],
                &[RowChainOp::Silu, RowChainOp::MulSide(1)][..],
            ),
            (
                "rows_s4_chain_ln_f32_bf16_stream",
                RowChainSpec {
                    io_dtype: ReductionIoDType::F32,
                    reduce: RowChainReduce::LayerNorm { has_weight: true, has_bias: true },
                    num_sides: 1,
                    eps_bits: 1e-5f32.to_bits(),
                    accurate: true,
                    threads_per_block: 256,
                    row_width_hint: 0,
                    ..rch_base
                },
                &[RowChainOp::SubSide(0)][..],
                &[RowChainOp::PreSubRed, RowChainOp::Gelu][..],
            ),
            (
                "rows_s4_chain_softmax_bf16_f32_512t",
                RowChainSpec {
                    out_dtype: ReductionIoDType::F32,
                    reduce: RowChainReduce::Softmax,
                    threads_per_block: 512,
                    row_width_hint: 4096,
                    ..rch_base
                },
                &[][..],
                &[][..],
            ),
        ] {
            let rch_k = emit_row_chain_ptx(spec, pre, post).unwrap();
            check_clean_cubin(
                tag,
                &rch_k,
                sm,
                &rch_k.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        for (tag, io_dt, top_k, emit_iv, has_keep, mask_output, tpb) in [
            ("rows_s4_top_k_mask_k100", ReductionIoDType::Bf16, 100u32, true, false, false, 0u32),
            ("rows_s4_topk_radix_masked_bf16", ReductionIoDType::Bf16, 128u32, false, true, false, 0u32),
            ("rows_s4_topk_radix_mask_u8", ReductionIoDType::Bf16, 128u32, false, true, true, 0u32),
            ("rows_s4_topk_radix_f32_512t", ReductionIoDType::F32, 2048u32, false, false, true, 512u32),
            ("rows_s4_topk_radix_f32_1024t", ReductionIoDType::F32, 2048u32, false, false, true, 1024u32),
        ] {
            let tkm_k = emit_top_k_mask_ptx(TopKMaskSpec {
                target_sm: sm,
                io_dtype: io_dt,
                top_k,
                emit_indices: emit_iv,
                emit_values: emit_iv,
                has_keep,
                mask_output,
                uses_pdl: pdl,
                threads_per_block: tpb,
            })
            .unwrap();
            check_clean_cubin(
                tag,
                &tkm_k,
                sm,
                &tkm_k.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        for (tag, op, excl, rev, chunked) in [
            ("rows_s4_prefix_scan_add_rev", PrefixScanOp::Add, true, true, true),
            ("rows_s4_prefix_scan_affine_fwd", PrefixScanOp::Affine, false, false, true),
            ("rows_s4_prefix_scan_add_fwd", PrefixScanOp::Add, false, false, false),
        ] {
            let sc_k = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
                target_sm: sm,
                op,
                exclusive: excl,
                reverse: rev,
                emit_chunk_totals: chunked,
                has_carry_in: chunked,
                uses_pdl: pdl,
                threads_per_block: 0,
            })
            .unwrap();
            check_clean_cubin(
                tag,
                &sc_k,
                sm,
                &sc_k.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let paired_terms = ScanTerms::new(std::f32::consts::LOG2_E, true, true).unwrap();
        for (tag, op, rev, chunked, terms) in [
            ("rows_s4_channel_scan_add_fwd", PrefixScanOp::Add, false, false, ScanTerms::default().for_channels(512)),
            ("rows_s4_channel_scan_add_fwd_v2", PrefixScanOp::Add, false, false, ScanTerms::default().for_channels(510)),
            ("rows_s4_channel_scan_add_fwd_v1", PrefixScanOp::Add, false, false, ScanTerms::default().for_channels(511)),
            ("rows_s4_channel_scan_add_rev_terms", PrefixScanOp::Add, true, false, paired_terms.for_channels(512)),
            ("rows_s4_channel_scan_affine_rev_terms", PrefixScanOp::Affine, true, true, paired_terms.for_channels(512)),
            ("rows_s4_channel_scan_affine_rev_terms_v1", PrefixScanOp::Affine, true, true, paired_terms.for_channels(511)),
        ] {
            let cs_k = emit_channel_scan_with_terms(
                ChunkedPrefixScanSpec {
                    target_sm: sm,
                    op,
                    exclusive: false,
                    reverse: rev,
                    emit_chunk_totals: chunked,
                    has_carry_in: chunked,
                    uses_pdl: pdl,
                    threads_per_block: 32,
                },
                facts,
                terms,
            )
            .unwrap();
            check_clean_cubin(
                tag,
                &cs_k,
                sm,
                &cs_k.module.kernels[0].name,
                ptxas,
                &scratch,
                &mut report,
            );
        }

        report
    });
    report
}

/// Every operation on elements of every type that has it, on vectors and what is left over of them, and a fold.
fn certify_loops(ptxas: &Path, version: Version) -> Report {
    const TYPES: [Ty; 14] = [
        Ty::Pred, Ty::S8, Ty::S16, Ty::S32, Ty::S64, Ty::U8, Ty::U16, Ty::U32, Ty::U64, Ty::E2m1, Ty::F16, Ty::Bf16, Ty::F32,
        Ty::F64,
    ];
    const UNARY: [Unary; 25] = [
        Unary::Abs, Unary::Cbrt, Unary::Ceil, Unary::Cosine, Unary::Exp, Unary::Exp2, Unary::ExpMinusOne, Unary::Floor,
        Unary::IsFinite, Unary::LeadingZeros, Unary::Log, Unary::Log2, Unary::LogPlusOne, Unary::Logistic, Unary::Negate,
        Unary::Not, Unary::Popcnt, Unary::RoundAwayFromZero, Unary::RoundEven, Unary::Rsqrt, Unary::Sign,
        Unary::Sine, Unary::Sqrt, Unary::Tan, Unary::Tanh,
    ];
    const BINARY: [Binary; 15] = [
        Binary::Add, Binary::And, Binary::Atan2, Binary::Divide, Binary::Maximum, Binary::Minimum, Binary::Multiply,
        Binary::Or, Binary::Power, Binary::Remainder, Binary::ShiftLeft, Binary::ShiftRightArithmetic,
        Binary::ShiftRightLogical, Binary::Subtract, Binary::Xor,
    ];
    const COMPARE: [Compare; 6] =
        [Compare::Eq, Compare::Ne, Compare::Ge, Compare::Gt, Compare::Le, Compare::Lt];
    let scratch = scratch_root();
    let mut report = Report::default();
    let load = |input| Node::Load { input, at: Index::dim(0) };
    let mut kernels = Vec::new();
    for ty in TYPES {
        // Two operands, then an operation on them for each output, with the type that it gives.
        let mut nodes = vec![load(0), load(1)];
        let mut outputs = Vec::new();
        for op in UNARY.into_iter().filter(|op| has_unary(*op, ty)) {
            nodes.push(Node::Unary(op, 0));
            outputs.push(if op == Unary::IsFinite { Ty::Pred } else { ty });
        }
        for op in BINARY.into_iter().filter(|op| has_binary(*op, ty)) {
            nodes.push(Node::Binary(op, 0, 1));
            outputs.push(ty);
        }
        for op in COMPARE {
            nodes.push(Node::Compare(op, 0, 1));
            outputs.push(Ty::Pred);
        }
        for to in TYPES {
            nodes.push(Node::Convert(to, 0));
            outputs.push(to);
        }
        let stores = (0..outputs.len()).map(|nth| Store::new(nth, Index::dim(0), nth + 2));
        let count = 70;
        kernels.push((
            format!("loops_{ty:?}"),
            Loops {
                parts: vec![Part { dims: vec![count], nodes, fold: None, stores: stores.collect() }],
                inputs: vec![Buffer { ty, count }; 2],
                outputs: outputs.into_iter().map(|ty| Buffer { ty, count }).collect(),
                in_place: Vec::new(),
                scalars: Vec::new(),
            },
        ));
        // The least of each of 5 rows.
        let (rows, columns) = (5, 1000);
        let nodes = vec![
            Node::Const(ty, 0),
            Node::Held(0),
            Node::Load { input: 0, at: Index::dim(0).times(columns).plus(&Index::dim(1)) },
            Node::Binary(Binary::Minimum, 1, 2),
        ];
        let fold = Fold::alone(vec![columns as u64], vec![0], vec![3]);
        kernels.push((
            format!("loops_fold_{ty:?}"),
            Loops {
                parts: vec![Part {
                    dims: vec![rows],
                    nodes,
                    fold: Some(fold),
                    stores: vec![Store::new(0, Index::dim(0), 1)],
                }],
                inputs: vec![Buffer { ty, count: rows * columns as u64 }],
                outputs: vec![Buffer { ty, count: rows }],
                in_place: Vec::new(),
                scalars: Vec::new(),
            },
        ));
    }
    // Rows that go where integers say, if there is such a place, and are combined there in every way there is.
    let ways = [Binary::Add, Binary::And, Binary::Maximum, Binary::Minimum, Binary::Multiply, Binary::Or, Binary::Xor];
    for (ty, by) in TYPES.into_iter().flat_map(|ty| ways.map(Some).into_iter().chain([None]).map(move |by| (ty, by))) {
        if by.is_some_and(|by| !has_reduction(by, ty)) {
            continue;
        }
        let (rows, width, count) = (100, 64, 37);
        let nodes = vec![
            Node::Load { input: 1, at: Index::dim(0) },
            Node::Start { of: 0, most: rows - 1 },
            Node::Convert(Ty::S64, 0),
            Node::Bitcast(Ty::U64, 2),
            Node::Const(Ty::U64, rows - 1),
            Node::Compare(Compare::Le, 3, 4),
            Node::Load { input: 2, at: Index::dim(0).times(width as i64).plus(&Index::dim(1)) },
        ];
        let at = Index::start(1, rows - 1).times(width as i64).plus(&Index::dim(1));
        let store = Store { when: Some(5), by, ..Store::new(0, at, 6) };
        let whole = Buffer { ty, count: rows * width };
        kernels.push((
            format!("loops_scatter_{ty:?}_{by:?}"),
            Loops {
                parts: vec![Part { dims: vec![count, width], nodes, fold: None, stores: vec![store] }],
                inputs: vec![whole, Buffer { ty: Ty::S32, count }, Buffer { ty, count: count * width }],
                outputs: vec![whole],
                in_place: vec![(0, 0)],
                scalars: Vec::new(),
            },
        ));
    }
    // More elements than a signed index of 32 bits counts, by a start that is only known when it runs.
    let (many, some) = (3 << 30, 1 << 10);
    let nodes = vec![
        Node::Load { input: 1, at: Index::default() },
        Node::Start { of: 0, most: many - some },
        Node::Load { input: 0, at: Index::start(1, many - some).plus(&Index::dim(0)) },
    ];
    kernels.push((
        "loops_large".into(),
        Loops {
            parts: vec![Part {
                dims: vec![some],
                nodes,
                fold: None,
                stores: vec![Store::new(0, Index::dim(0), 2)],
            }],
            inputs: vec![Buffer { ty: Ty::F32, count: many }, Buffer { ty: Ty::S64, count: 1 }],
            outputs: vec![Buffer { ty: Ty::F32, count: some }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        },
    ));
    // Parameterized loop with runtime scalar U32/U64 layer index + bounded affine offset.
    kernels.push((
        "loops_scalar_params".into(),
        Loops {
            parts: vec![Part {
                dims: vec![128],
                nodes: vec![
                    Node::Param(0),
                    Node::Start { of: 0, most: 35 },
                    Node::Load { input: 0, at: Index::start(1, 35).times(128).plus(&Index::dim(0)) },
                    Node::Param(1),
                    Node::Convert(Ty::Bf16, 3),
                    Node::Binary(Binary::Add, 2, 4),
                ],
                fold: None,
                stores: vec![
                    Store::new(0, Index::dim(0), 5),
                    Store::new(1, Index::dim(0), 0),
                ],
            }],
            inputs: vec![Buffer { ty: Ty::Bf16, count: 36 * 128 }],
            outputs: vec![Buffer { ty: Ty::Bf16, count: 128 }, Buffer { ty: Ty::S32, count: 128 }],
            in_place: Vec::new(),
            scalars: vec![Ty::S32, Ty::F64],
        },
    ));
    // A transpose of [4, 2^30] words, whose stores go four words at once, each read a stride of gigabytes past the last.
    let (rows, columns) = (1 << 30, 4);
    kernels.push((
        "loops_wide_stride".into(),
        Loops {
            parts: vec![Part {
                dims: vec![rows, columns],
                nodes: vec![Node::Load { input: 0, at: Index::dim(1).times(rows as i64).plus(&Index::dim(0)) }],
                fold: None,
                stores: vec![Store::new(0, Index::dim(0).times(columns as i64).plus(&Index::dim(1)), 0)],
            }],
            inputs: vec![Buffer { ty: Ty::F32, count: rows * columns }],
            outputs: vec![Buffer { ty: Ty::F32, count: rows * columns }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        },
    ));
    report.each(&TARGETS, |&sm| {
        let mut report = Report::default();
        if !ptxas_supports_target(version, sm) {
            return report;
        }
        for (label, kernel) in &kernels {
            let kernel = loops::emit(kernel, sm).unwrap_or_else(|why| panic!("{label} ({sm}): {why}"));
            check_clean_cubin(label, &kernel, sm, &kernel.symbol, ptxas, &scratch, &mut report);
        }
        let facts = NvidiaTargetFacts::for_sm(sm).expect("facts");
        // Whole and by their first few, by one of many, and of more elements than a signed index of 32 bits counts.
        for (label, of, (lines, length, wanted), most) in [
            ("sort_pairs", vec![Ty::F32, Ty::S32], (3, 20_000, 20_000), 9),
            ("sort_first", vec![Ty::Bf16, Ty::S32], (70, 32_000, 50), 9),
            ("sort_short", vec![Ty::F64], (1000, 48, 48), 9),
            ("sort_types", TYPES.to_vec(), (1, 3000, 3000), 9),
            ("sort_large", vec![Ty::U8], (1, many, many), 2),
        ] {
            let mut left = length;
            let bytes = of.iter().map(|ty| ty.bytes()).sum();
            for pass in loops::passes(length, wanted, bytes, &facts).expect("passes").into_iter().take(most) {
                let nodes = [0, 1].map(|input| Node::Load { input, at: Index::default() }).into_iter();
                let nodes = nodes.chain([Node::Compare(Compare::Lt, 0, 1)]).collect();
                let part = Part { nodes, stores: vec![Store::new(0, Index::default(), 2)], ..Part::default() };
                let one = |ty: Ty| Buffer { ty, count: 1 };
                let before = Loops {
                    inputs: of.iter().flat_map(|ty| [one(*ty); 2]).collect(),
                    outputs: vec![one(Ty::Pred)],
                    parts: vec![part],
                    in_place: Vec::new(),
                    scalars: Vec::new(),
                };
                let sort = Sort { of: of.clone(), lines, length: left, pass, before };
                let kernel = loops::emit_sort(&sort, &facts).unwrap_or_else(|why| panic!("{label} ({sm}), {pass:?}: {why}"));
                check_clean_cubin(label, &kernel, sm, &kernel.symbol, ptxas, &scratch, &mut report);
                left = pass.left(left);
            }
        }
        // Lightning indexer scores (`rime.indexer_scores`): dense/paged prefill & decode, head-count invariance
        // (`H ∈ {8, 16, 64}` at `32768×8192`: flat shared bytes, registers `<= H=8`, 0 spills, 0 frame),
        // decode tile sizing (`S=1 <= S=16 < S=64`), and wide `D=320` K-resident QSA on `Sm103a`.
        use rime_ptx::codegen::attention::indexer::{
            IndexerIntKind, IndexerOffset, IndexerPages, IndexerScoresSpec, emit_indexer_scores_ptx_with_facts,
            plan_indexer_scores_with_facts,
        };
        let cert_indexer = |report: &mut Report,
                            label: &str,
                            dtype: MmaDType,
                            shape: (u32, u32, u32, u32),
                            keys_chunk: (u32, u32),
                            paged: Option<IndexerPages>,
                            flags: (Option<IndexerIntKind>, Option<IndexerOffset>, bool)|
         -> (u32, u32, u32, bool, Option<u32>) {
            let spec = IndexerScoresSpec::new(sm, dtype, shape, keys_chunk, paged, flags);
            let plan = plan_indexer_scores_with_facts(spec, facts)
                .unwrap_or_else(|why| panic!("{label} ({sm}): {why:?}"));
            let lp = plan.launch_plan;
            let tag = format!("{label}_q{}k{}{}", lp.block_q, lp.block_kv, if lp.gqa_packed_q { "p" } else { "" });
            let k = emit_indexer_scores_ptx_with_facts(spec, facts)
                .unwrap_or_else(|why| panic!("{tag} ({sm}): {why:?}"));
            let regs = check_clean_cubin(&tag, &k, sm, &k.symbol, ptxas, &scratch, report);
            (k.formal_abi.smem_bytes, lp.block_q, lp.block_kv, lp.gqa_packed_q, regs)
        };
        let s32 = Some(IndexerIntKind::S32);
        let off_bcast = Some(IndexerOffset::broadcast(IndexerIntKind::S32));
        let off_row = Some(IndexerOffset::per_row(IndexerIntKind::S32));
        let pg_split = IndexerPages { num_pages: 32, page_size: 6, max_pages: 24, per: 6, size: 32, table_kind: IndexerIntKind::S32 };
        let pg_16 = IndexerPages { num_pages: 160, page_size: 16, max_pages: 64, per: 4, size: 64, table_kind: IndexerIntKind::S32 };
        let pg_small = IndexerPages { num_pages: 32, page_size: 16, max_pages: 2, per: 4, size: 64, table_kind: IndexerIntKind::S32 };
        cert_indexer(&mut report, "indexer_prefill_bf16", MmaDType::Bf16, (2, 64, 8, 64), (256, 192), None, (s32, off_bcast, false));
        cert_indexer(&mut report, "indexer_prefill_bf16_rowoff", MmaDType::Bf16, (2, 64, 8, 64), (256, 192), None, (s32, off_row, false));
        cert_indexer(&mut report, "indexer_decode_f16_pg", MmaDType::F16, (4, 1, 8, 128), (128, 128), Some(pg_split), (s32, off_bcast, false));
        cert_indexer(&mut report, "indexer_decode_f16_pg_rowoff", MmaDType::F16, (4, 1, 8, 128), (128, 128), Some(pg_split), (s32, off_row, false));
        cert_indexer(&mut report, "indexer_h16_d16", MmaDType::Bf16, (2, 64, 16, 16), (32, 32), None, (None, None, false));
        cert_indexer(&mut report, "indexer_h16_d16_pg", MmaDType::Bf16, (2, 64, 16, 16), (32, 32), Some(pg_small), (s32, None, false));
        cert_indexer(&mut report, "indexer_long_h4_d64", MmaDType::Bf16, (2, 32_768, 4, 64), (8_192, 8_192), None, (None, None, false));

        // Across 8, 16, and 64 heads at 32768 queries over 8192 keys (`D=128`): 0 spills, 0 frame,
        // native tensor-core tile (128 rows on Hopper/Blackwell, 64 on `mma.sync`), shared bytes flat in
        // heads, and registers no higher than at 8 heads.
        let want_long_bq = if matches!(sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a) { 128 } else { 64 };
        let mut h8_state: Option<(u32, u32)> = None;
        for heads in [8u32, 16, 64] {
            let lbl = format!("indexer_long_h{heads}_d128");
            let (smem, bq, _, _, regs) = cert_indexer(&mut report, &lbl, MmaDType::Bf16, (2, 32_768, heads, 128), (8_192, 8_192), None, (None, None, false));
            if bq != want_long_bq {
                report.failures.push(format!("{lbl} ({sm}): expected block_q={want_long_bq}, got {bq}"));
            }
            if let Some(r) = regs {
                if let Some((base_smem, base_regs)) = h8_state {
                    if smem != base_smem {
                        report.failures.push(format!("{lbl} ({sm}): smem {smem}B != H=8 {base_smem}B"));
                    }
                    if r > base_regs {
                        report.failures.push(format!("{lbl} ({sm}): regs {r} > H=8 {base_regs}"));
                    }
                } else {
                    h8_state = Some((smem, r));
                }
            }
        }
        // Single-query decode (`S=1`, head-packed `block_q=16`) stages no more shared bytes than a 16-query tile
        // (`S=16`: native `block_q=64` on Hopper/Blackwell DC, `block_q=16` on `mma.sync`), dense and paged, and
        // strictly less than a saturated long-context tile (`H=8` long context).
        let (s1_smem, s1_bq, _, s1_pack, _) = cert_indexer(&mut report, "indexer_s1_h8_d128", MmaDType::Bf16, (2, 1, 8, 128), (1_024, 1_024), None, (None, None, false));
        let (s1_pg_smem, _, _, s1_pg_pack, _) = cert_indexer(&mut report, "indexer_s1_h8_d128_pg", MmaDType::Bf16, (2, 1, 8, 128), (1_024, 1_024), Some(pg_16), (s32, None, false));
        let (s16_smem, s16_bq, _, _, _) = cert_indexer(&mut report, "indexer_s16_h8_d128", MmaDType::Bf16, (2, 16, 8, 128), (1_024, 1_024), None, (None, None, false));
        let (s64_smem, _, _, _, _) = cert_indexer(&mut report, "indexer_s64_h8_d128", MmaDType::Bf16, (2, 64, 8, 128), (1_024, 1_024), None, (None, None, false));
        let long_h8_smem = h8_state.map_or(u32::MAX, |(s, _)| s);
        let want_s16_bq = if matches!(sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a) { 64 } else { 16 };
        if !(s1_bq == 16 && s1_pack && s1_pg_pack && s16_bq == want_s16_bq && s1_smem <= s16_smem && s1_pg_smem <= s16_smem && s16_smem <= s64_smem && s16_smem < long_h8_smem) {
            report.failures.push(format!(
                "indexer tile sizing ({sm}): expected pack s1({s1_smem}) & s1_pg({s1_pg_smem}) <= s16({s16_smem}, bq={s16_bq} want {want_s16_bq}) <= s64({s64_smem}) and < long_h8({long_h8_smem})"
            ));
        }
        if sm == TargetSm::Sm103a {
            cert_indexer(&mut report, "indexer_qsa_s1_h16_d320", MmaDType::Bf16, (2, 1, 16, 320), (1_024, 1_024), None, (None, None, false));
            cert_indexer(&mut report, "indexer_qsa_s64_h16_d320", MmaDType::Bf16, (2, 64, 16, 320), (1_024, 1_024), None, (None, None, false));
        }
        report
    });
    report
}

fn certify_cute(ptxas: &Path, version: Version) -> Report {
    use rime_ptx::codegen::cute::{
        CopyAtom, MmaAtom, MmaOperandType, MmaSyncCoordRegs, MmaSyncScale, Tcgen05A,
        Tcgen05Collector, Tcgen05Kind, Tcgen05LdShape, Tcgen05Operands, TiledMma, TmaClusterMode,
        TmaCopyMode, WgmmaA, emit_composed_addr, emit_cp_async, emit_cp_async_commit,
        emit_cp_async_wait, emit_ldmatrix, emit_mma_sync_atom, emit_mma_sync_coords,
        emit_mma_sync_warp_tile, emit_stmatrix, emit_tcgen05_commit, emit_tcgen05_cp_32x128b,
        emit_tcgen05_ld, emit_tcgen05_mma, emit_tcgen05_st, emit_tcgen05_wait_ld,
        emit_tcgen05_wait_st, emit_tma_copy, emit_vec_global_load, emit_vec_global_store,
        emit_wgmma_atom, emit_wgmma_commit, emit_wgmma_fence, emit_wgmma_wait, tile_layout,
    };
    use rime_ptx::codegen::ir::{KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
    use rime_ptx::codegen::legalize::{IsaRequest, legalize_nvidia_request};

    let scratch = scratch_root();
    let mut report = Report::default();

    let mut check = |label: &str, sm: TargetSm, threads: u32, cluster: Option<[u32; 3]>, uses_tma: bool, params: Vec<PtxParam>, reg_decls: Vec<PtxRegDecl>, body: Vec<String>| {
        if !ptxas_supports_target(version, sm) {
            return;
        }
        let ptx_version = legalize_nvidia_request(IsaRequest {
            target_sm: sm, mma_dtype: MmaDType::Bf16, tile_m: 128, tile_n: 128, tile_k: 16,
            stages: 1, smem_bytes: 0, tmem_columns: 0, threads_per_block: threads,
            cluster_ctas: cluster.map_or(1, |[x, y, z]| x * y * z), allow_nonportable_cluster: false,
            uses_tma, uses_mma: false, uses_cta_group_2: cluster.is_some(), uses_clc: false, uses_pdl: false,
        })
        .expect("legalize cute cert target")
        .ptx_version;
        let name = format!("cert_cute_{label}");
        let kernel = PtxKernel {
            name: name.clone(),
            params,
            directives: KernelDirectives {
                reqntid: Some([threads, 1, 1]),
                maxntid: None,
                minnctapersm: None,
                reqnctapercluster: cluster,
            },
            extern_shared_sym: Some("smem_cute".into()),
            reg_decls,
            body: body.into(),
        };
        let ptx = PtxModule { ptx_version, target_sm: sm, kernels: vec![kernel], mma_throughput: false }
            .emit_text()
            .expect("emit cute cert PTX");
        check_clean_cubin_ptx(label, &ptx, sm, &name, ptxas, &scratch, &mut report);
    };

    // 1. Ampere (sm_80): mma.sync (BF16/TF32), coords, composed_addr (nonzero offset), ldmatrix, cp.async, vec global.
    {
        let mut body = vec![
            "ld.param.u64 %rd_g, [p_g]; cvta.to.global.u64 %rd_g, %rd_g;".into(),
            "mov.u64 %rd_s, smem_cute; cvt.u32.u64 %r_sm, %rd_s;".into(),
            "mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into(),
            "mov.u32 %r_sz, 16; setp.lt.u32 %p_in, %r_tid, 16;".into(),
            "mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;".into(),
        ];
        emit_mma_sync_coords(&mut body, "%r_lane", "%r_warp", 1, MmaSyncCoordRegs {
            warp_mn: None, grp: "%r_grp", clane: "%r_cl", c2: "%r_c2", row0: "%r_r0", row1: "%r_r1",
            ldmatrix: Some(["%r_ar", "%r_ac", "%r_br", "%r_bc", "%r_tr", "%r_tc"]),
        });
        let mut lay = tile_layout(128, SwizzleMode::B128, 128, 32, true);
        lay.offset = 128;
        emit_composed_addr(&mut body, &lay, ("%r_dst", "%r_sm"), ("%r_r0", "%r_c2", "%r_ta", "%r_tb"));
        emit_cp_async(&mut body, CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_dst", "%rd_g", Some("%r_sz"));
        emit_cp_async(&mut body, CopyAtom::CpAsync { bytes: 16, cache_global: false }, "%r_dst", "%rd_g", Some("%r_sz"));
        emit_cp_async(&mut body, CopyAtom::CpAsync { bytes: 4, cache_global: false }, "%r_dst", "%rd_g", None);
        emit_cp_async_commit(&mut body);
        emit_cp_async_wait(&mut body, 0);
        emit_ldmatrix(&mut body, CopyAtom::LdMatrix { matrices: 4, transpose: true }, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_dst");
        emit_ldmatrix(&mut body, CopyAtom::LdMatrix { matrices: 2, transpose: false }, &["%r_b0", "%r_b1"], "%r_dst");
        let ms = TiledMma::new(MmaAtom::mma_sync(MmaOperandType::Bf16), [1, 1, 1], [1, 1, 1]).unwrap();
        emit_mma_sync_warp_tile(&mut body, ms, MmaDType::Bf16, "%f_c", 0, |_| ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], |_| ["%r_b0", "%r_b1"], |_, _| MmaSyncScale::None);
        emit_mma_sync_atom(&mut body, MmaDType::Tf32, &["%f_c0", "%f_c1", "%f_c2", "%f_c3"], &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], &["%r_b0", "%r_b1"], &["%f_c0", "%f_c1", "%f_c2", "%f_c3"], MmaSyncScale::None);
        emit_vec_global_load(&mut body, CopyAtom::LdgVec { bytes: 16 }, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%rd_g", Some("%p_in"));
        emit_vec_global_store(&mut body, CopyAtom::StgVec { bytes: 8 }, "%rd_g", &["%r_b0", "%r_b1"], Some("%p_in"));
        body.push("st.global.f32 [%rd_g], %f_c0; ret;".into());
        check(
            "sm80", TargetSm::Sm80, 32, None, false,
            vec![PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) }],
            vec![
                PtxRegDecl::named(PtxType::U64, &["%rd_g", "%rd_s"]),
                PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_sm", "%r_lane", "%r_warp", "%r_sz", "%r_grp", "%r_cl", "%r_c2", "%r_r0", "%r_r1", "%r_ar", "%r_ac", "%r_br", "%r_bc", "%r_tr", "%r_tc", "%r_dst", "%r_ta", "%r_tb"]),
                PtxRegDecl::named(PtxType::B32, &["%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1"]),
                PtxRegDecl::named(PtxType::F32, &["%f_c0", "%f_c1", "%f_c2", "%f_c3"]),
                PtxRegDecl::named(PtxType::Pred, &["%p_in"]),
            ],
            body,
        );
    }

    // 2. Hopper (sm_90a): wgmma SS/RS (BF16/FP8), stmatrix, TMA 2D/4D Load/Store/ReduceAdd.
    {
        let mut body = vec![
            "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
            "mov.u64 %rd_tm, p_tm; cvta.param.u64 %rd_tm, %rd_tm;".into(),
            "mov.u64 %rd_s, smem_cute; cvt.u32.u64 %r_sm, %rd_s; mov.u32 %r_bar, %r_sm;".into(),
            "mov.u32 %r_c0, 0; mov.u32 %r_c1, 0; mov.u32 %r_c2, 0; mov.u32 %r_c3, 0;".into(),
            "mov.b64 %rd_da, 0; mov.b64 %rd_db, 0; mov.b32 %r_p0, 0; mov.b32 %r_p1, 0; mov.b32 %r_p2, 0; mov.b32 %r_p3, 0;".into(),
        ];
        emit_tma_copy(&mut body, 2, TmaCopyMode::Load { bar: "%r_bar", cluster: TmaClusterMode::Local }, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1"]);
        emit_tma_copy(&mut body, 2, TmaCopyMode::Store, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1"]);
        emit_tma_copy(&mut body, 4, TmaCopyMode::ReduceAdd, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1", "%r_c2", "%r_c3"]);
        emit_stmatrix(&mut body, CopyAtom::StMatrix { matrices: 2, transpose: false }, "%r_sm", &["%r_p0", "%r_p1"]);
        let wg16 = MmaAtom::wgmma(MmaOperandType::Bf16, 16, 16);
        let wg_fp8 = MmaAtom::wgmma(MmaOperandType::Fp8, 16, 32);
        emit_wgmma_fence(&mut body);
        emit_wgmma_atom(&mut body, wg16, MmaDType::Bf16, WgmmaA::SmemDesc("%rd_da"), "%rd_db", "%f_c", 0, false, false, false);
        emit_wgmma_atom(&mut body, wg16, MmaDType::Bf16, WgmmaA::Regs(["%r_p0", "%r_p1", "%r_p2", "%r_p3"]), "%rd_db", "%f_c", 0, true, false, true);
        emit_wgmma_atom(&mut body, wg_fp8, MmaDType::F8E4M3, WgmmaA::SmemDesc("%rd_da"), "%rd_db", "%f_c", 0, true, false, false);
        emit_wgmma_commit(&mut body);
        emit_wgmma_wait(&mut body, 0);
        body.push("st.global.f32 [%rd_out], %f_c0; ret;".into());
        check(
            "sm90a", TargetSm::Sm90a, 128, None, true,
            vec![
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_tm".into(), kind: PtxParamKind::TensorMap },
            ],
            vec![
                PtxRegDecl::named(PtxType::U64, &["%rd_out", "%rd_tm", "%rd_s"]),
                PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
                PtxRegDecl::named(PtxType::U32, &["%r_sm", "%r_bar", "%r_c0", "%r_c1", "%r_c2", "%r_c3"]),
                PtxRegDecl::named(PtxType::B32, &["%r_p0", "%r_p1", "%r_p2", "%r_p3"]),
                PtxRegDecl::bank(PtxType::F32, "%f_c", 8),
            ],
            body,
        );
    }

    // 3. Blackwell (sm_100a & sm_103a): separate 1-CTA and 2-CTA kernels with paired `.collector::a::*`
    //    lifecycles, SS/TS/block-scaled `tcgen05.mma`, `tcgen05.{commit,cp,ld,st,wait}`, and 1/2-CTA TMA.
    for (label, sm, bs_kind) in [
        ("sm100a", TargetSm::Sm100a, Tcgen05Kind::Mxf4Nvf4),
        ("sm103a", TargetSm::Sm103a, Tcgen05Kind::Mxf4Nvf4Block16),
    ] {
        let tc1 = TiledMma::new(MmaAtom::tcgen05(MmaOperandType::Bf16, 1, 128, 128, 16, false), [1, 1, 1], [1, 1, 1]).unwrap();
        let tc2 = TiledMma::new(MmaAtom::tcgen05(MmaOperandType::Bf16, 2, 256, 128, 16, false), [1, 1, 1], [1, 1, 1]).unwrap();
        let tc_bs = TiledMma::new(MmaAtom::tcgen05(MmaOperandType::NvFp4, 2, 256, 128, 64, true), [1, 1, 1], [1, 1, 1]).unwrap();
        let bw_params = || vec![
            PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_tm".into(), kind: PtxParamKind::TensorMap },
        ];
        let bw_init = |tmem_init: &str, extra: &str| vec![
            "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
            "mov.u64 %rd_tm, p_tm; cvta.param.u64 %rd_tm, %rd_tm;".into(),
            "mov.u64 %rd_s, smem_cute; cvt.u32.u64 %r_sm, %rd_s; mov.u32 %r_bar, %r_sm;".into(),
            tmem_init.into(),
            extra.into(),
            "mov.u32 %r_c0, 0; mov.u32 %r_c1, 0; mov.u32 %r_y1, 1; mov.u32 %r_y2, 2; mov.u32 %r_y3, 3;".into(),
            "mov.u32 %r_tid, %tid.x; setp.eq.u32 %p_mma, %r_tid, 0; setp.ne.u32 %p_acc, %r_tid, 0;".into(),
        ];
        let emit_tc = |body: &mut Vec<String>, tiled, a, scale_tmem, kind, collector| {
            emit_tcgen05_mma(body, tiled, Tcgen05Operands {
                pred: Some("%p_mma"), d_tmem: "%r_td", a,
                b_desc: "%rd_db", idesc_reg: "%r_id", acc_pred: "%p_acc",
                scale_tmem, kind, collector,
            });
        };

        // 3a. 1-CTA Blackwell: paired AFill -> AUse -> ALastUse -> ADiscard on cta_group::1 before TS,
        //     plus commit, cp, 32x32b & 16x256b ld/st/wait, and 1-CTA Gather4.
        {
            let mut body = bw_init(
                "mov.b32 %r_td, 0; mov.b32 %r_ta, 0; mov.b32 %r_id, 0;",
                "mov.b64 %rd_da, 0; mov.b64 %rd_db, 0;",
            );
            for col in [Tcgen05Collector::AFill, Tcgen05Collector::AUse, Tcgen05Collector::ALastUse, Tcgen05Collector::ADiscard] {
                emit_tc(&mut body, tc1, Tcgen05A::SmemDesc("%rd_da"), None, Tcgen05Kind::F16, Some(col));
            }
            emit_tc(&mut body, tc1, Tcgen05A::TmemAddr("%r_ta"), None, Tcgen05Kind::F16, None);
            emit_tcgen05_commit(&mut body, 1, Some("%p_mma"), "%r_bar", None);
            emit_tcgen05_cp_32x128b(&mut body, 1, "%r_td", "%rd_da");
            emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &["%r0", "%r1", "%r2", "%r3"], "%r_td");
            emit_tcgen05_ld(&mut body, Tcgen05LdShape::S16x256b, &["%r0", "%r1", "%r2", "%r3", "%r4", "%r5", "%r6", "%r7"], "%r_td");
            emit_tcgen05_wait_ld(&mut body);
            emit_tcgen05_st(&mut body, Tcgen05LdShape::S16x256b, "%r_td", &["%r0", "%r1", "%r2", "%r3"]);
            emit_tcgen05_wait_st(&mut body);
            emit_tma_copy(&mut body, 2, TmaCopyMode::Gather4 { bar: "%r_bar", cta_group: 1 }, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1", "%r_y1", "%r_y2", "%r_y3"]);
            body.push("st.global.b32 [%rd_out], %r0; ret;".into());
            check(
                &format!("{label}_g1"), sm, 128, None, true, bw_params(),
                vec![
                    PtxRegDecl::named(PtxType::U64, &["%rd_out", "%rd_tm", "%rd_s"]),
                    PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
                    PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_sm", "%r_bar", "%r_c0", "%r_c1", "%r_y1", "%r_y2", "%r_y3"]),
                    PtxRegDecl::named(PtxType::B32, &["%r_td", "%r_ta", "%r_id", "%r0", "%r1", "%r2", "%r3", "%r4", "%r5", "%r6", "%r7"]),
                    PtxRegDecl::named(PtxType::Pred, &["%p_mma", "%p_acc"]),
                ],
                body,
            );
        }

        // 3b. 2-CTA Blackwell cluster: paired AFill -> ALastUse on cta_group::2, block-scaled ADiscard,
        //     multicast commit, 2-CTA cp, and Paired2Cta / Paired2CtaMulticast / Gather4 TMA.
        {
            let mut body = bw_init(
                "mov.b32 %r_td, 0; mov.b32 %r_sfa, 0; mov.b32 %r_sfb, 0; mov.b32 %r_id, 0;",
                "mov.b64 %rd_da, 0; mov.b64 %rd_db, 0; mov.u16 %rh_mc, 3;",
            );
            emit_tc(&mut body, tc2, Tcgen05A::SmemDesc("%rd_da"), None, Tcgen05Kind::F16, Some(Tcgen05Collector::AFill));
            emit_tc(&mut body, tc2, Tcgen05A::SmemDesc("%rd_da"), None, Tcgen05Kind::F16, Some(Tcgen05Collector::ALastUse));
            emit_tc(&mut body, tc_bs, Tcgen05A::SmemDesc("%rd_da"), Some(("%r_sfa", "%r_sfb")), bs_kind, Some(Tcgen05Collector::ADiscard));
            emit_tcgen05_commit(&mut body, 2, Some("%p_mma"), "%r_bar", Some("%rh_mc"));
            emit_tcgen05_cp_32x128b(&mut body, 2, "%r_td", "%rd_da");
            emit_tma_copy(&mut body, 2, TmaCopyMode::Load { bar: "%r_bar", cluster: TmaClusterMode::Paired2Cta }, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1"]);
            emit_tma_copy(&mut body, 2, TmaCopyMode::Load { bar: "%r_bar", cluster: TmaClusterMode::Paired2CtaMulticast("%rh_mc") }, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1"]);
            emit_tma_copy(&mut body, 2, TmaCopyMode::Gather4 { bar: "%r_bar", cta_group: 2 }, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1", "%r_y1", "%r_y2", "%r_y3"]);
            body.push("st.global.u32 [%rd_out], %r_sm; ret;".into());
            check(
                &format!("{label}_g2"), sm, 128, Some([2, 1, 1]), true, bw_params(),
                vec![
                    PtxRegDecl::named(PtxType::U64, &["%rd_out", "%rd_tm", "%rd_s"]),
                    PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
                    PtxRegDecl::named(PtxType::U16, &["%rh_mc"]),
                    PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_sm", "%r_bar", "%r_c0", "%r_c1", "%r_y1", "%r_y2", "%r_y3"]),
                    PtxRegDecl::named(PtxType::B32, &["%r_td", "%r_sfa", "%r_sfb", "%r_id"]),
                    PtxRegDecl::named(PtxType::Pred, &["%p_mma", "%p_acc"]),
                ],
                body,
            );
        }
    }

    // 4. SM120 (sm_120a): block-scaled `mma.sync.aligned.m16n8k{32,64}` MXFP8 & NVFP4.
    {
        let mut body = vec![
            "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
            "mov.b32 %r_a0, 0; mov.b32 %r_a1, 0; mov.b32 %r_a2, 0; mov.b32 %r_a3, 0;".into(),
            "mov.b32 %r_b0, 0; mov.b32 %r_b1, 0; mov.b32 %r_sfa, 0; mov.b32 %r_sfb, 0;".into(),
            "mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;".into(),
        ];
        emit_mma_sync_atom(&mut body, MmaDType::F8E4M3, &["%f0", "%f1", "%f2", "%f3"], &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], &["%r_b0", "%r_b1"], &["%f0", "%f1", "%f2", "%f3"], MmaSyncScale::BlockScaled { sfa: "%r_sfa", sfb: "%r_sfb" });
        emit_mma_sync_atom(&mut body, MmaDType::NvFp4, &["%f0", "%f1", "%f2", "%f3"], &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], &["%r_b0", "%r_b1"], &["%f0", "%f1", "%f2", "%f3"], MmaSyncScale::BlockScaled { sfa: "%r_sfa", sfb: "%r_sfb" });
        body.push("st.global.f32 [%rd_out], %f0; ret;".into());
        check(
            "sm120a", TargetSm::Sm120a, 32, None, false,
            vec![PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) }],
            vec![
                PtxRegDecl::named(PtxType::U64, &["%rd_out"]),
                PtxRegDecl::named(PtxType::B32, &["%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_sfa", "%r_sfb"]),
                PtxRegDecl::named(PtxType::F32, &["%f0", "%f1", "%f2", "%f3"]),
            ],
            body,
        );
    }

    // 5. Verified `rime-schedule` -> `NvidiaPtxLowerer` PTX certification across Sm80..Sm120a.
    {
        use rime_ptx::codegen::cute::NvidiaPtxLowerer;
        use rime_schedule::ir::{
            BarrierSpec, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, PrecisionMode,
            RoleKind, RoleSpec, ScalarDType, ScheduleLowerer, ScheduleOp, Scope, TensorView,
        };
        let sched = KernelSchedule {
            name: "cert_sched_bf16_gemm".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1], block: [32, 1, 1], cluster: [1, 1, 1], cta_group: 1,
            roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: 32, reg_target: None }],
            views: vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, ScalarDType::Bf16, vec![4, 8], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, vec![8, 4], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Smem, false),
            ],
            barriers: vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }],
            rings: vec![],
            ops: vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 4, n: 4, k: 8, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 64, role: 0, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        };
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            if !ptxas_supports_target(version, sm) {
                continue;
            }
            let lowered = NvidiaPtxLowerer
                .lower(&sched, &sm)
                .unwrap_or_else(|e| panic!("lower schedule on {sm}: {e}"));
            check_clean_cubin_ptx(&sched.name, &lowered.ptx_text, sm, &sched.name, ptxas, &scratch, &mut report);
        }

        // 6. Real `ptxas` CUBIN + 0-spill certification for unified `TiledProgram` tensor-core
        //    (`mma.sync.aligned.m16n8k16`) BF16 GEMM, MoE Grouped GEMM, FlashAttention fwd/bwd,
        //    and ChunkRecurrence fwd/bwd across Sm80..Sm120a.
        use rime_schedule::tile_graph::{
            GridRemap, TiledScheduleLowerer, build_tiled_chunk_recurrence_bwd_program,
            build_tiled_chunk_recurrence_fwd_program, build_tiled_flash_attention_bwd_program,
            build_tiled_flash_attention_masked_program, build_tiled_gemm_program,
            build_tiled_grouped_gemm_program,
        };
        let tiled_progs = vec![
            build_tiled_gemm_program(
                "cert_tiled_async_gemm", (256, 32, 64), (128, 32, 32), ScalarDType::Bf16,
                MemorySpace::Smem, 128, GridRemap::Identity, 1,
            ).expect("staged warpgroup and tensor memory GEMM"),
            build_tiled_gemm_program(
                "cert_tiled_tc_gemm_bf16", (64, 64, 64), (32, 32, 16), ScalarDType::Bf16,
                MemorySpace::Smem, 128, GridRemap::SwizzleGroup { group_x: 2 }, 1,
            ).expect("cert tiled gemm"),
            build_tiled_grouped_gemm_program(
                "cert_tiled_tc_moe_bf16", (4, 64, 64, 32), (32, 32, 16), ScalarDType::Bf16,
                MemorySpace::Smem, 128, GridRemap::SwizzleGroup { group_x: 2 }, true,
            ).expect("cert tiled moe"),
            build_tiled_flash_attention_masked_program(
                "cert_tiled_tc_fa_fwd_bf16", (64, 64, 32), (32, 32), ScalarDType::Bf16,
                MemorySpace::Smem, 128, GridRemap::CausalBandPartition { group_x: 2, longest_first: true },
                0.25, true, true,
            ).expect("cert tiled fa fwd"),
            build_tiled_flash_attention_bwd_program(
                "cert_tiled_tc_fa_bwd_bf16", (64, 64, 32), (32, 32), ScalarDType::Bf16,
                MemorySpace::Smem, 128, GridRemap::CausalBandPartition { group_x: 2, longest_first: true },
                0.25, true, true,
            ).expect("cert tiled fa bwd"),
            build_tiled_chunk_recurrence_fwd_program(
                "cert_tiled_tc_rec_fwd_bf16", (64, 32, 32), 32, ScalarDType::Bf16,
                MemorySpace::Smem, 128, 0.25, true,
            ).expect("cert tiled rec fwd"),
            build_tiled_chunk_recurrence_bwd_program(
                "cert_tiled_tc_rec_bwd_bf16", (64, 32, 32), 32, ScalarDType::Bf16,
                MemorySpace::Smem, 128, 0.25, true,
            ).expect("cert tiled rec bwd"),
        ];
        let mut cert_tiled_on = |prog: &rime_schedule::tile_graph::TiledProgram, sm: TargetSm| {
            let lowered = NvidiaPtxLowerer
                .lower_tiled(prog, &sm)
                .unwrap_or_else(|e| panic!("lower_tiled {} on {sm}: {e}", prog.schedule.name));
            check_clean_cubin_ptx(
                &prog.schedule.name, &lowered.ptx_text, sm, &prog.schedule.name, ptxas, &scratch, &mut report,
            );
        };
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            if !ptxas_supports_target(version, sm) {
                continue;
            }
            for prog in &tiled_progs {
                cert_tiled_on(prog, sm);
            }
        }

        // 7. Real `ptxas` CUBIN + 0-spill certification for warp-specialized TMA + RingCycle
        //    GEMMs and `TiledFusedDag` cross-template schedules across Sm90a/Sm100a/Sm103a.
        use rime_schedule::fused_dag::{
            BridgePlacement, BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot,
            FusedReadout, FusedRecurrenceKind, FusedStage, FusedStageKind, FusedTensorSlot,
            FusedValueRef, TILED_FUSED_DAG_VERSION, TiledFusedDag, build_tiled_fused_program,
        };
        use rime_schedule::tile_graph::{RowReduceMode, build_tiled_pipelined_gemm_program};
        let ws_hopper = build_tiled_pipelined_gemm_program(
            "cert_ws_tma_wgmma_gemm", (64, 64, 256), (64, 64, 64), ScalarDType::Bf16,
            3, false, true, GridRemap::Identity,
        ).expect("cert ws hopper gemm");
        let ws_blackwell = build_tiled_pipelined_gemm_program(
            "cert_ws_tma_tcgen_gemm", (128, 64, 256), (128, 64, 64), ScalarDType::Bf16,
            3, true, false, GridRemap::Identity,
        ).expect("cert ws blackwell gemm");
        let mk_g = |m, n, k, operands, out_dt| FusedStage {
            kind: FusedStageKind::Gemm {
                m, n, k, batch: 1, transpose_a: false, transpose_b: false,
                accum_dtype: ScalarDType::F32, cta_group: 1,
            },
            operands,
            result_dtypes: vec![out_dt],
            result_shapes: vec![vec![m, n]],
        };
        let mk_br = |placement, space| vec![FusedBridge {
            producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16, placement, space,
        }];
        let fused_chain_dag = TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 32] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
            ],
            outputs: vec![FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::F32, shape: vec![128, 32], escapes: true }],
            stages: vec![
                mk_g(128, 32, 32, vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)], ScalarDType::Bf16),
                mk_g(128, 32, 32, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2)], ScalarDType::F32),
            ],
            bridges: mk_br(BridgePlacement::OnChipOnly, BridgeSpace::Auto),
            accurate: false,
        };
        let fused_rms_dag = TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 32] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
            ],
            outputs: vec![FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::F32, shape: vec![64, 32], escapes: true }],
            stages: vec![
                FusedStage { kind: FusedStageKind::RowReduce { mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() }, has_weight: false }, operands: vec![FusedValueRef::ExternalInput(0)], result_dtypes: vec![ScalarDType::Bf16], result_shapes: vec![vec![64, 32]] },
                mk_g(64, 32, 32, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(1)], ScalarDType::F32),
            ],
            bridges: mk_br(BridgePlacement::OnChipOnly, BridgeSpace::Smem),
            accurate: false,
        };
        let fused_chunk_dag = TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 16, 2, 16] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 16, 2, 16] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 16, 4, 16] },
                FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![1, 4, 1, 16, 16] },
                FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![1, 16, 4] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 16] },
            ],
            outputs: vec![FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::F32, shape: vec![16, 16], escapes: true }],
            stages: vec![
                FusedStage {
                    kind: FusedStageKind::Recurrence {
                        kind: FusedRecurrenceKind::ChunkO, chunk_size: 16, heads_k: 2, heads_v: 4,
                        head_dim: 16, value_dim: 16, decay: FusedDecayKind::PerHead, delta_rule: true,
                        has_write_gate: false, has_chunks: false, has_own: false,
                        score_tape: false, query_tape: false, readout: FusedReadout::After,
                        ranks: 1, wide: false, whole: false, step_exponents: false,
                    },
                    operands: (0..5u32).map(FusedValueRef::ExternalInput).collect(),
                    result_dtypes: vec![ScalarDType::Bf16],
                    result_shapes: vec![vec![1, 16, 4, 16]],
                },
                mk_g(16, 16, 64, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(5)], ScalarDType::F32),
            ],
            bridges: mk_br(BridgePlacement::ReduceAcrossGrid, BridgeSpace::Smem),
            accurate: false,
        };
        for sm in [TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a] {
            if !ptxas_supports_target(version, sm) {
                continue;
            }
            let spec = rime_facts::catalog::target_for_sm(sm).expect("target spec");
            let caps = rime_schedule::ir::TargetCapabilities::from_target_spec(&spec);
            let mut sm_progs = vec![
                build_tiled_fused_program("cert_fused_gemm_chain", &fused_chain_dag, &caps).expect("fused chain"),
                build_tiled_fused_program("cert_fused_rms_gemm", &fused_rms_dag, &caps).expect("fused rms"),
                build_tiled_fused_program("cert_fused_chunk_o_gemm", &fused_chunk_dag, &caps).expect("fused chunk_o"),
            ];
            sm_progs.push(if sm == TargetSm::Sm90a { ws_hopper.clone() } else { ws_blackwell.clone() });
            if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                use rime_schedule::ir::{BarrierSpec, PrecisionMode, RingSpec, RoleKind, RoleSpec};
                use rime_schedule::physical_layout::{
                    PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember,
                    TmemColumnLayout, TmemSlicePlacement,
                };
                // Certify Blackwell TMEM `RowReduce(RmsNorm) -> Gemm` (BF16 packed `v2.b32` drain)
                // and TS `tcgen05` `Gemm -> SiLU -> Gemm` + `DynamicWorkBound` under real `ptxas`.
                let silu_hook = {
                    use rime_ptx::codegen::hooks::{Builder, Dtype, Unary};
                    let mut b = Builder::new(1);
                    let x = b.lane(0).unwrap();
                    let y = b.unary(Unary::Silu, x).unwrap();
                    b.output(y, Dtype::Bf16).unwrap();
                    b.finish().unwrap().canonical()
                };
                let tmem_rms_dag = TiledFusedDag {
                    version: TILED_FUSED_DAG_VERSION,
                    inputs: vec![
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
                    ],
                    outputs: vec![FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::Bf16, shape: vec![128, 64], escapes: true }],
                    stages: vec![
                        FusedStage { kind: FusedStageKind::RowReduce { mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() }, has_weight: false }, operands: vec![FusedValueRef::ExternalInput(0)], result_dtypes: vec![ScalarDType::Bf16], result_shapes: vec![vec![128, 64]] },
                        mk_g(128, 64, 64, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(1)], ScalarDType::Bf16),
                    ],
                    bridges: mk_br(BridgePlacement::OnChipOnly, BridgeSpace::Smem),
                    accurate: false,
                };
                let tmem_silu_dag = TiledFusedDag {
                    version: TILED_FUSED_DAG_VERSION,
                    inputs: vec![
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
                        FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
                    ],
                    outputs: vec![FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 2, output: 0 }, dtype: ScalarDType::Bf16, shape: vec![128, 64], escapes: true }],
                    stages: vec![
                        mk_g(128, 64, 64, vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)], ScalarDType::Bf16),
                        FusedStage { kind: FusedStageKind::Elementwise { hook_program: silu_hook }, operands: vec![FusedValueRef::StageOutput { stage: 0, output: 0 }], result_dtypes: vec![ScalarDType::Bf16], result_shapes: vec![vec![128, 64]] },
                        mk_g(128, 64, 64, vec![FusedValueRef::StageOutput { stage: 1, output: 0 }, FusedValueRef::ExternalInput(2)], ScalarDType::Bf16),
                    ],
                    bridges: vec![
                        FusedBridge { producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0, handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Auto },
                        FusedBridge { producer_stage: 1, producer_output: 0, consumer_stage: 2, consumer_operand: 0, handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Tmem },
                    ],
                    accurate: false,
                };
                sm_progs.push(
                    build_tiled_fused_program("cert_fused_rms_gemm_tmem", &tmem_rms_dag, &caps)
                        .expect("fused rms tmem")
                        .with_dynamic_work(rime_schedule::tile_graph::DynamicWorkBound {
                            count_offset: 20,
                            axis: rime_schedule::tile_graph::DynamicWorkAxis::X,
                            early_exit_bit: Some(0),
                        }),
                );
                sm_progs.push(
                    build_tiled_fused_program("cert_fused_silu_chain_tmem", &tmem_silu_dag, &caps)
                        .expect("fused silu chain tmem"),
                );
                use rime_schedule::tile_graph::{
                    DrainMode, GridAxis, TileDimMap, TileIndexSource, TileOpAttachment,
                    TiledProgram, ViewTileMap,
                };
                let rm = |id, dt, r: u64, c: u64, sp, out| TensorView::row_major(id, dt, vec![r, c], &["r", "c"], sp, out);
                let cp = |s, d, ring, b, role| ScheduleOp::AsyncCopy { src: s, dst: d, ring, slot: 0, bytes: b, role, multicast_mask: 0 };
                let bar = |id, tx| BarrierSpec { id, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: tx };
                let arr = |b, role, tx| ScheduleOp::BarrierArrive { barrier: b, role, scope: Scope::Cta, slot: 0, tx_bytes: tx, masked_drain: false };
                let wait = |b, role| ScheduleOp::BarrierWait { barrier: b, role, scope: Scope::Cta, slot: 0, phase: 0 };

                // (a) 512t (144/144/144/80) per-warp sub-role control WG + detached 32t MMA + TcgenCommit + SMEM overlay
                let (ab, bb, cb) = (128u64 * 64 * 2, 64u64 * 64 * 2, 128u64 * 64 * 4);
                let mut roles_512: Vec<RoleSpec> = (0..3u32)
                    .map(|id| RoleSpec { id, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) })
                    .collect();
                roles_512.extend((3..7u32).map(|id| RoleSpec {
                    id, kind: if id == 4 { RoleKind::Consumer } else { RoleKind::Producer }, threads: 32, reg_target: Some(80),
                }));
                let tma_st = TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false };
                sm_progs.push(TiledProgram {
                    schedule: KernelSchedule {
                        name: "cert_w2_512t_subrole_detached_mma".into(),
                        family: KernelFamily::Gemm, variant: LaunchVariant::Main, precision: PrecisionMode::FastDefault,
                        grid: [1; 3], block: [512, 1, 1], cluster: [1; 3], cta_group: 1, roles: roles_512,
                        views: vec![
                            rm(0, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, false),
                            rm(1, ScalarDType::Bf16, 64, 64, MemorySpace::Gmem, false),
                            rm(2, ScalarDType::F32, 128, 64, MemorySpace::Gmem, true),
                            rm(3, ScalarDType::Bf16, 128, 64, MemorySpace::Smem, false),
                            rm(4, ScalarDType::Bf16, 64, 64, MemorySpace::Smem, false),
                            rm(5, ScalarDType::F32, 128, 64, MemorySpace::Tmem, false),
                            rm(6, ScalarDType::F32, 128, 64, MemorySpace::Smem, false),
                        ],
                        barriers: vec![bar(0, true), bar(1, false), bar(2, false), bar(3, false)],
                        rings: vec![RingSpec {
                            id: 0, space: MemorySpace::Smem, stages: 1, bytes_per_stage: (ab + bb).next_multiple_of(128),
                            full_barrier: 0, empty_barrier: 1, producer_role: 3, consumer_role: 4,
                        }],
                        ops: vec![
                            ScheduleOp::BarrierInit { barrier: 0, role: 0 }, ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                            ScheduleOp::BarrierInit { barrier: 2, role: 0 }, ScheduleOp::BarrierInit { barrier: 3, role: 0 },
                            ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 3 },
                            arr(0, 3, ab + bb), cp(0, 3, Some(0), ab, 3), cp(1, 4, Some(0), bb, 3),
                            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 3 },
                            wait(0, 4), ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 4 },
                            ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 64, k: 64, cta_group: 1, role: 4 },
                            arr(2, 4, 0), ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 4 },
                            wait(2, 0), cp(5, 6, None, cb, 0), arr(3, 0, 0), wait(3, 5), cp(6, 2, None, cb, 5),
                            ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                        ],
                        requires_gradient_barrier: false,
                    },
                    grid_remap: GridRemap::Identity,
                    tile_maps: vec![
                        ViewTileMap { view_id: 0, global_shape: vec![128, 64], mappings: vec![] },
                        ViewTileMap { view_id: 1, global_shape: vec![64, 64], mappings: vec![] },
                        ViewTileMap { view_id: 2, global_shape: vec![128, 64], mappings: vec![] },
                    ],
                    op_attachments: BTreeMap::from([
                        (7, tma_st.clone()), (8, tma_st.clone()),
                        (12, TileOpAttachment::ProductAccum { transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true }),
                        (13, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 }),
                        (19, tma_st),
                    ]),
                    physical_layout: Some(PhysicalSmemLayout {
                        slabs: vec![SmemOverlaySlab {
                            name: "c_stage".into(), align_bytes: 128,
                            members: vec![SmemSlabMember { region: SmemRegion::View(6), byte_offset: 0, extent: cb }],
                        }],
                        compact_tail_packing: true,
                    }),
                    dynamic_work: None,
                });

                // (b) Two-WG gapped half-K TS-A (`0,8,16,24,64,72,80,88`) + ReleaseBeforeStore
                let gapped_pt = TmemSlicePlacement { alloc_id: 0, physical_base: 0, logical_columns: 64, layout: TmemColumnLayout::GappedHalfK { half_cols: 32, stride: 64 } };
                let contig = |base, cols| TmemSlicePlacement { alloc_id: 0, physical_base: base, logical_columns: cols, layout: TmemColumnLayout::Contiguous };
                sm_progs.push(TiledProgram {
                    schedule: KernelSchedule {
                        name: "cert_w2_two_wg_gapped_ts_a".into(),
                        family: KernelFamily::Attention, variant: LaunchVariant::Backward, precision: PrecisionMode::FastDefault,
                        grid: [1; 3], block: [256, 1, 1], cluster: [1; 3], cta_group: 1,
                        roles: vec![
                            RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: None },
                            RoleSpec { id: 1, kind: RoleKind::Producer, threads: 128, reg_target: None },
                        ],
                        views: vec![
                            rm(0, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, false),
                            rm(1, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, false),
                            rm(2, ScalarDType::Bf16, 128, 128, MemorySpace::Gmem, false),
                            rm(3, ScalarDType::F32, 128, 128, MemorySpace::Gmem, true),
                            rm(4, ScalarDType::Bf16, 128, 64, MemorySpace::Smem, false),
                            rm(5, ScalarDType::Bf16, 128, 64, MemorySpace::Smem, false),
                            rm(6, ScalarDType::Bf16, 128, 128, MemorySpace::Smem, false),
                            rm(7, ScalarDType::Bf16, 128, 64, MemorySpace::Tmem, false),
                            rm(8, ScalarDType::Bf16, 128, 64, MemorySpace::Tmem, false),
                            rm(9, ScalarDType::Bf16, 128, 128, MemorySpace::Tmem, false),
                            rm(10, ScalarDType::F32, 128, 128, MemorySpace::Tmem, false),
                        ],
                        barriers: vec![bar(0, false)], rings: Vec::new(),
                        ops: vec![
                            ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                            ScheduleOp::TmemAlloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
                            cp(0, 4, None, 16384, 0), cp(2, 6, None, 32768, 0), cp(4, 7, None, 16384, 0),
                            cp(1, 5, None, 16384, 1), cp(5, 8, None, 16384, 1), arr(0, 1, 0), wait(0, 0),
                            ScheduleOp::Product { lhs: 9, rhs: 6, acc: 10, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                            cp(10, 3, None, 65536, 0),
                            ScheduleOp::TmemDealloc { alloc_id: 0, columns: 256, cta_group: 1, role: 0 },
                        ],
                        requires_gradient_barrier: false,
                    },
                    grid_remap: GridRemap::Identity, tile_maps: Vec::new(),
                    op_attachments: BTreeMap::from([
                        (4, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(contig(0, 32)), product_flags: None }),
                        (6, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(contig(64, 32)), product_flags: None }),
                        (9, TileOpAttachment::TmemSliceSpec { src: Some(gapped_pt), dst: Some(contig(128, 128)), product_flags: None }),
                        (10, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
                    ]),
                    physical_layout: None,
                    dynamic_work: None,
                });

                // (c) Deferred TMA bulk panel store + TmaBulkWait + SMEM overlay + packed col-major BF16 LDTM/STTM
                let mut col_smem = rm(3, ScalarDType::Bf16, 128, 64, MemorySpace::Smem, false);
                col_smem.major_to_minor = vec![1, 0];
                let mut col_gmem = rm(1, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, true);
                col_gmem.major_to_minor = vec![1, 0];
                let tma_def = TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: true };
                sm_progs.push(TiledProgram {
                    schedule: KernelSchedule {
                        name: "cert_w2_deferred_panel_and_col_ldtm".into(),
                        family: KernelFamily::Attention, variant: LaunchVariant::Backward, precision: PrecisionMode::FastDefault,
                        grid: [1; 3], block: [128, 1, 1], cluster: [1; 3], cta_group: 1,
                        roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: 128, reg_target: None }],
                        views: vec![
                            rm(0, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, false),
                            col_gmem,
                            rm(2, ScalarDType::Bf16, 128, 64, MemorySpace::Smem, false),
                            col_smem,
                            rm(4, ScalarDType::Bf16, 128, 64, MemorySpace::Tmem, false),
                            rm(5, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, true),
                        ],
                        barriers: Vec::new(), rings: Vec::new(),
                        ops: vec![
                            ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                            cp(0, 2, None, 16384, 0),
                            cp(2, 4, None, 16384, 0),
                            cp(2, 5, None, 16384, 0),
                            ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 },
                            cp(4, 3, None, 16384, 0),
                            cp(3, 1, None, 16384, 0),
                            ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                        ],
                        requires_gradient_barrier: false,
                    },
                    grid_remap: GridRemap::Identity,
                    tile_maps: vec![
                        ViewTileMap { view_id: 0, global_shape: vec![128, 64], mappings: vec![] },
                        ViewTileMap { view_id: 1, global_shape: vec![128, 64], mappings: vec![] },
                        ViewTileMap { view_id: 5, global_shape: vec![128, 64], mappings: vec![] },
                    ],
                    op_attachments: BTreeMap::from([
                        (2, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(contig(0, 32)), product_flags: None }),
                        (3, tma_def),
                        (4, TileOpAttachment::TmaBulkWait { read_remaining: 0 }),
                        (5, TileOpAttachment::TmemSliceSpec { src: Some(contig(0, 32)), dst: None, product_flags: None }),
                    ]),
                    physical_layout: Some(PhysicalSmemLayout {
                        slabs: vec![SmemOverlaySlab {
                            name: "bf16_overlay".into(), align_bytes: 128,
                            members: vec![
                                SmemSlabMember { region: SmemRegion::View(2), byte_offset: 0, extent: 16384 },
                                SmemSlabMember { region: SmemRegion::View(3), byte_offset: 0, extent: 16384 },
                            ],
                        }],
                        compact_tail_packing: true,
                    }),
                    dynamic_work: None,
                });

                // (d) Partial-role 256t paired 2-CTA TS-A with pair-ready cluster mbarrier + TcgenCommit
                sm_progs.push(TiledProgram {
                    schedule: KernelSchedule {
                        name: "cert_w2_partial_paired_2cta".into(),
                        family: KernelFamily::Attention, variant: LaunchVariant::Backward, precision: PrecisionMode::FastDefault,
                        grid: [2, 1, 1], block: [256, 1, 1], cluster: [2, 1, 1], cta_group: 2,
                        roles: vec![
                            RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: None },
                            RoleSpec { id: 1, kind: RoleKind::Producer, threads: 128, reg_target: None },
                        ],
                        views: vec![
                            rm(0, ScalarDType::Bf16, 128, 64, MemorySpace::Gmem, false),
                            rm(1, ScalarDType::Bf16, 64, 128, MemorySpace::Gmem, false),
                            rm(2, ScalarDType::F32, 128, 256, MemorySpace::Gmem, true),
                            rm(3, ScalarDType::Bf16, 128, 64, MemorySpace::Smem, false),
                            rm(4, ScalarDType::Bf16, 64, 128, MemorySpace::Smem, false),
                            rm(5, ScalarDType::Bf16, 128, 64, MemorySpace::Tmem, false),
                            rm(6, ScalarDType::F32, 128, 256, MemorySpace::Tmem, false),
                        ],
                        barriers: vec![BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: false }],
                        rings: Vec::new(),
                        ops: vec![
                            ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                            ScheduleOp::TmemAlloc { alloc_id: 0, columns: 512, cta_group: 2, role: 0 },
                            cp(0, 3, None, 128 * 64 * 2, 0),
                            cp(1, 4, None, 64 * 128 * 2, 0),
                            cp(3, 5, None, 128 * 64 * 2, 0),
                            ScheduleOp::Product { lhs: 5, rhs: 4, acc: 6, m: 128, n: 256, k: 64, cta_group: 2, role: 0 },
                            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, tx_bytes: 0, masked_drain: false },
                            ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, phase: 0 },
                            cp(6, 2, None, 128 * 256 * 4, 0),
                            ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 0 },
                            ScheduleOp::TmemDealloc { alloc_id: 0, columns: 512, cta_group: 2, role: 0 },
                        ],
                        requires_gradient_barrier: false,
                    },
                    grid_remap: GridRemap::Identity,
                    tile_maps: vec![
                        ViewTileMap { view_id: 0, global_shape: vec![256, 64], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                        ViewTileMap { view_id: 1, global_shape: vec![64, 256], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                        ViewTileMap { view_id: 2, global_shape: vec![256, 256], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                    ],
                    op_attachments: BTreeMap::from([
                        (4, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(contig(384, 32)), product_flags: None }),
                        (5, TileOpAttachment::TmemSliceSpec { src: Some(contig(384, 32)), dst: Some(contig(0, 256)), product_flags: Some((false, false, false, true)) }),
                        (6, TileOpAttachment::TcgenCommit { cta_group: 2, multicast_mask: 0 }),
                        (8, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore)),
                    ]),
                    physical_layout: None,
                    dynamic_work: None,
                });
            }
            for prog in &sm_progs {
                cert_tiled_on(prog, sm);
            }
        }
    }

    report
}
