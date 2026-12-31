use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use rime_facts::TargetSm;
use rime_ptx::codegen::cost::{PairMode, gemm_product_seconds_mode};
use rime_ptx::codegen::gemm::plan::is_blackwell_dense_swapped_ab;
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest, GemmScaleMode, Hooks, Stage4GemmSpec, emit_stage4_gemm_ptx_hooked,
    plan_stage4_gemm_hooked, plan_stage4_gemm_pair,
};
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::cubin::audit_sass;
use rime_ptx::ptxas::{
    assemble_ptx, ptxas_scratch_dir, resolve_nvdisasm_beside, resolve_ptxas_from_env,
};

const SHAPES: &[(u32, u32, u32, bool, f64, f64, f64)] = &[
    // (m, k, n, b_kn, a10_us, h100_us, b300_us)
    (64, 4096, 4096, true, 72.29, 8.481, 6.32),
    (64, 4096, 6144, true, 103.3, 20.96, 7.12),
    (64, 4096, 24576, true, 402.0, 68.43, 31.33),
    (128, 4096, 4096, true, 74.08, 13.79, 7.792),
    (128, 4096, 6144, true, 119.7, 19.97, 7.552),
    (128, 4096, 24576, true, 480.7, 71.65, 33.02),
    (256, 4096, 4096, true, 121.2, 18.27, 7.968),
    (256, 4096, 6144, true, 175.7, 22.94, 10.82),
    (256, 4096, 24576, true, 581.7, 78.91, 42.88),
    (512, 4096, 4096, true, 172.9, 23.46, 12.35),
    (512, 4096, 6144, true, 279.9, 34.37, 17.58),
    (512, 4096, 24576, true, 1221.0, 135.9, 63.36),
    (1024, 4096, 4096, true, 357.1, 43.65, 21.95),
    (1024, 4096, 6144, true, 554.8, 67.57, 32.29),
    (1024, 4096, 24576, true, 2590.0, 259.7, 118.9),
    (64, 12288, 4096, false, 237.2, 37.65, 19.12),
    (256, 12288, 4096, false, 282.2, 45.95, 28.54),
    (8256, 12288, 4096, false, 10460.0, 1012.0, 451.5),
    (1024, 4096, 512, true, 51.68, 10.21, 6.944),
    (1024, 8192, 512, false, 95.66, 18.56, 11.26),
    (512, 4096, 512, false, 30.7, 9.824, 6.464),
    (128, 8192, 2048, false, 80.5, 16.67, 9.696),
    (2048, 8192, 4096, false, 1493.0, 172.5, 79.36),
    (4096, 4096, 4096, true, 1743.0, 175.4, 77.07),
    (8192, 4096, 2048, true, 1484.0, 176.4, 77.91),
    (8192, 8192, 8192, true, 12538.0, 1351.0, 563.3),
    (16448, 4096, 4096, true, 6772.0, 670.9, 288.9),
    (16448, 4096, 24576, false, 42639.0, 4162.0, 1840.0),
    (32768, 1024, 512, false, 479.4, 47.94, 24.77),
];

fn make_spec(sm: TargetSm, m: u32, k: u32, n: u32, b_kn: bool) -> Stage4GemmSpec {
    Stage4GemmSpec {
        target_sm: sm,
        req: GemmPlanRequest {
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
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        },
        b_kn,
        b_parts: 1,
        epilogue_scales: GemmEpilogueScales::default(),
        input_tiled_scales: false,
        round_pre_act: false,
    }
}

#[test]
fn diag_all_four_gpus() {
    for (label, sm) in [
        ("H100", TargetSm::Sm90a),
        ("B300", TargetSm::Sm103a),
        ("A100", TargetSm::Sm80),
        ("A10", TargetSm::Sm86),
    ] {
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        println!("================ {label} ({sm:?}, SMs={}, SMEM={}) ================", facts.multiprocessors, facts.max_smem_bytes);
        for &(m, k, n, b_kn, a10_ref, h100_ref, b300_ref) in SHAPES {
            let ref_us = match sm {
                TargetSm::Sm90a => h100_ref,
                TargetSm::Sm103a => b300_ref,
                TargetSm::Sm86 => a10_ref,
                TargetSm::Sm80 => if m == 4096 && k == 4096 && n == 4096 { 531.0 } else { 0.0 },
                _ => 0.0,
            };
            let spec = make_spec(sm, m, k, n, b_kn);
            let planned = plan_stage4_gemm_hooked(spec, facts, Hooks::default()).unwrap();
            let lp = planned.launch_plan.unwrap();
            let w_us = gemm_product_seconds_mode(
                &spec.req,
                &lp,
                &facts,
                b_kn,
                Hooks::default(),
                GemmEpilogueScales::default(),
                PairMode::Whole,
            )
            .unwrap()
            .unwrap_or(0.0)
                * 1e6;
            let pair = plan_stage4_gemm_pair(spec, facts, Hooks::default()).unwrap();
            let pair_str = if let Some(p) = pair {
                let pl = p.sums.launch_plan.unwrap();
                let ordered = !p.zero_scratch;
                let mode = if ordered { PairMode::Ordered } else { PairMode::Atomic };
                let p_us = gemm_product_seconds_mode(
                    &spec.req,
                    &pl,
                    &facts,
                    b_kn,
                    Hooks::default(),
                    GemmEpilogueScales::default(),
                    mode,
                )
                .unwrap()
                .unwrap_or(0.0)
                    * 1e6;
                format!(
                    "{} {}x{}x{} c={} sp={} st={} {:.2}us",
                    if ordered { "Ord" } else { "Atm" },
                    pl.tile_m,
                    pl.tile_n,
                    pl.tile_k,
                    pl.cluster_ctas,
                    pl.splits,
                    pl.stages,
                    p_us
                )
            } else {
                "NONE".to_string()
            };
            let swap = is_blackwell_dense_swapped_ab(spec.req, lp);
            let lay = if b_kn { "kn" } else { "nk" };
            println!(
                "{label:4} {m:5}x{k:5}x{n:5} {lay} | W: {:3}x{:3}x{:3} st={:2} cl={} cg={} wg={} pp={} sw={} sm={:6} tm={:3}x{} {:7.2}us (ref={:7.2}us) | P: {pair_str}",
                lp.tile_m,
                lp.tile_n,
                lp.tile_k,
                lp.stages,
                lp.cluster_ctas,
                if lp.uses_cta_group_2 { 2 } else { 1 },
                lp.warpgroups,
                u8::from(lp.pingpong),
                u8::from(swap),
                lp.smem_bytes,
                lp.tmem_columns,
                lp.tmem_turns,
                w_us,
                ref_us,
            );
        }
    }

    let Ok(Some(ptxas)) = resolve_ptxas_from_env() else {
        println!("NO PTXAS FOUND");
        return;
    };
    let nvdisasm = resolve_nvdisasm_beside(&ptxas);
    let scratch = ptxas_scratch_dir(Path::new(".")).unwrap();
    let ptxas_cases: &[(&str, TargetSm, u32, u32, u32, bool)] = &[
        ("H100_4096kn", TargetSm::Sm90a, 4096, 4096, 4096, true),
        ("H100_8192x4096x2048kn", TargetSm::Sm90a, 8192, 4096, 2048, true),
        ("H100_8192cube", TargetSm::Sm90a, 8192, 8192, 8192, true),
        ("H100_256x4096x6144kn", TargetSm::Sm90a, 256, 4096, 6144, true),
        ("B300_8192cube", TargetSm::Sm103a, 8192, 8192, 8192, true),
        ("B300_4096cube", TargetSm::Sm103a, 4096, 4096, 4096, true),
        ("B300_8256x12288x4096nk", TargetSm::Sm103a, 8256, 12288, 4096, false),
        ("B300_64x4096x4096kn", TargetSm::Sm103a, 64, 4096, 4096, true),
        ("B300_256x4096x4096kn", TargetSm::Sm103a, 256, 4096, 4096, true),
        ("A100_4096kn", TargetSm::Sm80, 4096, 4096, 4096, true),
        ("A100_2048x8192x4096nk", TargetSm::Sm80, 2048, 8192, 4096, false),
        ("A10_4096kn", TargetSm::Sm86, 4096, 4096, 4096, true),
        ("A10_2048x8192x4096nk", TargetSm::Sm86, 2048, 8192, 4096, false),
        ("A10_64x4096x4096kn", TargetSm::Sm86, 64, 4096, 4096, true),
    ];
    println!("================ PTXAS + SASS AUDIT ================");
    for &(name, sm, m, k, n, b_kn) in ptxas_cases {
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let spec = make_spec(sm, m, k, n, b_kn);
        let kern = emit_stage4_gemm_ptx_hooked(spec, facts, Hooks::default()).unwrap();
        let asm = assemble_ptx(&kern.ptx_text, sm, &ptxas, &scratch, &[]).unwrap();
        let ki = &asm.info.kernels[0];
        let mut sass_summary = String::new();
        if let Ok(Some(ref dis)) = nvdisasm {
            let aud = audit_sass(&asm.cubin, dis, &scratch).unwrap();
            let tmp = scratch.join(format!("{name}.cubin"));
            std::fs::write(&tmp, &asm.cubin).unwrap();
            let out = Command::new(dis).arg(&tmp).output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            let txt = String::from_utf8_lossy(&out.stdout);
            let mut counts: BTreeMap<&str, u32> = BTreeMap::new();
            for line in txt.lines() {
                for key in [
                    "HMMA", "HGMMA", "UTCHMMA", "LDSM", "LDGSTS", "UTMALDG", "UTMASTG",
                    "STG", "STS", "LDS", "BAR.SYNC", "IADD3", "IMAD", "WARPGROUP.DEPBAR",
                ] {
                    if line.contains(key) {
                        *counts.entry(key).or_default() += 1;
                    }
                }
            }
            sass_summary = format!(
                "ld/st={}/{} ur={}/{} r2ur={} wgmma={} depbar={} tc5={} ops={:?}",
                aud.local_loads,
                aud.local_stores,
                aud.uniform_spills,
                aud.uniform_fills,
                aud.r2ur_ops,
                aud.wgmma_mma_ops,
                aud.warpgroup_depbars,
                aud.tcgen05_ops,
                counts
            );
        }
        println!(
            "{name:24} regs={:3} frame={:4} smem={:6} notes={} | {sass_summary}",
            ki.registers,
            ki.frame_bytes,
            ki.static_smem_bytes,
            asm.notes.len()
        );
    }
}
