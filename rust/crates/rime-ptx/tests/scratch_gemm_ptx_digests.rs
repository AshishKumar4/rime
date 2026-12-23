//! Scratch, never landed: the blake3 of each GEMM kernel's PTX that runs no element program, printed for a
//! before/after diff of a change that must leave them byte for byte.

use rime_facts::TargetSm;
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest,
    GemmScaleMode, GroupedGemmSpec, Stage4GemmSpec, emit_grouped_gmm_ptx, emit_stage4_gemm_ptx,
};
use rime_ptx::codegen::ir::MmaDType;

fn line(label: &str, made: Result<String, String>) {
    match made {
        Ok(text) => println!("PTXDIGEST {label} {}", blake3::hash(text.as_bytes()).to_hex()),
        Err(error) => println!("PTXDIGEST {label} err:{error}"),
    }
}

#[test]
fn print_gemm_ptx_digests() {
    let base = GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype: MmaDType::Bf16,
        output_dtype: GemmOutputDType::Bf16,
        epilogue: GemmEpilogue::Plain,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: 512,
        n: 512,
        k: 512,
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
    };
    let epilogues = [
        GemmEpilogue::Plain,
        GemmEpilogue::Bias,
        GemmEpilogue::ResidualAdd,
        GemmEpilogue::BiasResidualAdd,
        GemmEpilogue::Silu,
        GemmEpilogue::Gelu,
        GemmEpilogue::ReluSq,
        GemmEpilogue::SwigluPacked,
        GemmEpilogue::GegluPacked,
    ];
    let outputs = [
        GemmOutputDType::Bf16,
        GemmOutputDType::F32,
        GemmOutputDType::F8E4M3,
        GemmOutputDType::MxFp8,
        GemmOutputDType::NvFp4,
    ];
    let inputs = [
        (MmaDType::Bf16, GemmScaleMode::None),
        (MmaDType::F8E4M3, GemmScaleMode::None),
        (MmaDType::F8E4M3, GemmScaleMode::StepScales1x128),
        (MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8),
        (MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4),
        (MmaDType::Bf16, GemmScaleMode::WeightOnlyMxFp8),
    ];
    let mut requests = Vec::new();
    for epilogue in epilogues {
        for output_dtype in outputs {
            for accurate in [false, true] {
                requests.push(GemmPlanRequest { epilogue, output_dtype, accurate, ..base });
            }
        }
        for (dtype, scale_mode) in inputs {
            requests.push(GemmPlanRequest { epilogue, dtype, scale_mode, ..base });
        }
    }
    for (persistent, uses_clc, splits) in [(false, false, 0), (true, true, 0), (true, false, 4), (false, false, 2)] {
        for epilogue in [GemmEpilogue::Plain, GemmEpilogue::Bias, GemmEpilogue::SwigluPacked] {
            requests.push(GemmPlanRequest {
                epilogue,
                persistent,
                uses_clc,
                requested_splits: splits,
                m: 256,
                n: 256,
                k: 4096,
                ..base
            });
        }
    }
    for accumulate_out in [GemmOutputDType::Bf16, GemmOutputDType::F32] {
        requests.push(GemmPlanRequest { accumulate: true, output_dtype: accumulate_out, ..base });
    }
    let targets = [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a];
    let mut count = 0usize;
    for target_sm in targets {
        for (i, req) in requests.iter().enumerate() {
            for b_kn in [false, true] {
                let dense = emit_stage4_gemm_ptx(Stage4GemmSpec {
                    target_sm,
                    req: GemmPlanRequest { kind: GemmKernelKind::Dense, ..*req },
                    b_kn,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                });
                line(&format!("dense/{target_sm:?}/{i}/{b_kn}"), dense.map(|k| k.ptx_text).map_err(|e| format!("{e:?}")));
                for gather_mode in [GemmGatherMode::None, GemmGatherMode::GatheredRows] {
                    let grouped = emit_grouped_gmm_ptx(GroupedGemmSpec {
                        target_sm,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::GroupedGmm,
                            groups: 8,
                            gather_mode,
                            m: if matches!(req.scale_mode, GemmScaleMode::WeightOnlyMxFp8) { 16 } else { req.m },
                            ..*req
                        },
                        b_kn,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    });
                    line(
                        &format!("grouped/{target_sm:?}/{i}/{b_kn}/{gather_mode:?}"),
                        grouped.map(|k| k.ptx_text).map_err(|e| format!("{e:?}")),
                    );
                    count += 1;
                }
                count += 1;
            }
        }
    }
    println!("PTXDIGEST count {count}");
}
