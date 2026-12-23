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
        Ok(text) => {
            for each in text.lines() {
                println!("PTXLINE {label} {each}");
            }
        }
        Err(error) => println!("PTXLINE {label} err:{error}"),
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
    let req = GemmPlanRequest {
        epilogue: GemmEpilogue::ResidualAdd,
        output_dtype: GemmOutputDType::F8E4M3,
        ..base
    };
    for target_sm in [TargetSm::Sm89, TargetSm::Sm90a] {
        let dense = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm,
            req: GemmPlanRequest { kind: GemmKernelKind::Dense, ..req },
            b_kn: false,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        });
        line(&format!("dense/{target_sm:?}"), dense.map(|k| k.ptx_text).map_err(|e| format!("{e:?}")));
    }
}
