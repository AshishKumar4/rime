#![cfg(not(miri))]

use std::path::Path;

use rime_ptx::codegen::abi::compute_ptx_blake3;
use rime_ptx::ptxas::{ptxas_scratch_dir, resolve_ptxas_from_env};
use rime_xla::compile::compile_kernel_with_abi;
use rime_xla::plan::{PlanOutcome, plan_region_standalone};
use rime_xla::wire::{
    ArchSuffix, AttrValue, CompileKernelRequest, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc,
};

fn target(sm_major: u16, sm_minor: u16, accelerated: bool, smem: u32, sms: u32) -> DeviceTarget {
    DeviceTarget {
        sm_major,
        sm_minor,
        arch_suffix: if accelerated { ArchSuffix::Accelerated } else { ArchSuffix::Base },
        sm_count: sms,
        clock_mhz: 2032,
        smem_per_block_optin: smem,
        l2_bytes: 132_120_576,
        driver_ptx_major: 0,
        driver_ptx_minor: 0,
    }
}

fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
    TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
}

fn hex64(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn cert_one(
    label: &str,
    gpu: &str,
    tgt: DeviceTarget,
    composite: &str,
    operands: Vec<TensorDesc>,
    results: Vec<TensorDesc>,
    attrs: Vec<(String, AttrValue)>,
    has_inplace_accumulator: bool,
    ptxas: &Path,
    scratch: &Path,
) {
    let req = RegionPlanRequest {
        composite_name: composite.to_owned(),
        composite_version: 1,
        target: tgt,
        operands: operands.clone(),
        results: results.clone(),
        attrs,
        has_inplace_accumulator,
    };
    let PlanOutcome::Accepted(plan) = plan_region_standalone(&req)
        .unwrap_or_else(|e| panic!("{label} ({gpu}): plan error: {e}"))
    else {
        panic!("{label} ({gpu}): plan was not Accepted");
    };
    let fin_ops: Vec<TensorDesc> = operands
        .iter()
        .zip(plan.operand_layouts.iter())
        .map(|(t, l)| TensorDesc { dtype: t.dtype, dims: t.dims.clone(), minor_to_major: l.clone() })
        .collect();
    let fin_rets: Vec<TensorDesc> = results
        .iter()
        .zip(plan.result_layouts.iter())
        .map(|(t, l)| TensorDesc { dtype: t.dtype, dims: t.dims.clone(), minor_to_major: l.clone() })
        .collect();
    let allow_aff_spill = !label.starts_with("canon_") && std::env::var("STAGE4_ALLOW_AFF_SPILL").is_ok();
    let compiled = match compile_kernel_with_abi(&CompileKernelRequest {
        target: tgt,
        backend_config: plan.backend_config.clone(),
        operands: fin_ops.clone(),
        results: fin_rets.clone(),
        output_aliases: plan.output_aliases.clone(),
        ptxas_path: Some(ptxas.to_string_lossy().into_owned()),
        scratch_dir: Some(scratch.to_string_lossy().into_owned()),
    }) {
        Ok(c) => c,
        Err(e) if allow_aff_spill => {
            eprintln!("S4CERT_ERR {label} {gpu} {e}");
            let ptx_only = compile_kernel_with_abi(&CompileKernelRequest {
                target: tgt,
                backend_config: plan.backend_config,
                operands: fin_ops,
                results: fin_rets,
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap_or_else(|e2| panic!("{label} ({gpu}): ptx-only compile error: {e2}"));
            for (idx, (em, launch)) in
                ptx_only.emitted.iter().zip(ptx_only.response.launches.iter()).enumerate()
            {
                let digest = compute_ptx_blake3(&em.kernel.ptx_text);
                eprintln!(
                    "S4CERT {label} {gpu} L{idx} blake3={} regs=SPILL frame=SPILL smem={} tpb={} grid={}x{}x{} tma={}",
                    hex64(&digest),
                    launch.shared_memory_bytes,
                    launch.block_dims[0],
                    launch.grid_dims[0],
                    launch.grid_dims[1],
                    launch.grid_dims[2],
                    launch.tma_descriptors.len(),
                );
            }
            return;
        }
        Err(e) => panic!("{label} ({gpu}): compile error: {e}"),
    };

    assert_eq!(compiled.emitted.len(), compiled.response.launches.len());
    for (idx, (em, launch)) in
        compiled.emitted.iter().zip(compiled.response.launches.iter()).enumerate()
    {
        let digest = compute_ptx_blake3(&em.kernel.ptx_text);
        assert_eq!(digest, em.kernel.formal_abi.ptx_blake3, "{label} ({gpu}) L{idx}: blake3 mismatch");
        let m = launch.metrics.expect("assembled CUBIN metrics");
        assert_eq!(m.frame_bytes, 0, "{label} ({gpu}) L{idx}: local spill {}B", m.frame_bytes);
        eprintln!(
            "S4CERT {label} {gpu} L{idx} blake3={} regs={} frame={} smem={} tpb={} grid={}x{}x{} tma={}",
            hex64(&digest),
            m.registers,
            m.frame_bytes,
            launch.shared_memory_bytes,
            launch.block_dims[0],
            launch.grid_dims[0],
            launch.grid_dims[1],
            launch.grid_dims[2],
            launch.tma_descriptors.len(),
        );
    }
}

#[test]
fn stage4_canonical_and_affected_ptx_cert() {
    let ptxas = resolve_ptxas_from_env().expect("resolve ptxas").expect("DEW_PTXAS must resolve");
    let scratch = ptxas_scratch_dir(Path::new(env!("CARGO_TARGET_TMPDIR"))).expect("scratch dir");
    let b300 = target(10, 3, true, 232_448, 148);
    let b200 = target(10, 0, true, 232_448, 148);
    let h100 = target(9, 0, true, 232_448, 132);
    let extra = std::env::var("STAGE4_EXTRA").unwrap_or_default();

    // 1. Canonical Stage-4 Scoreboard GEMM + Attention across B300 / B200 / H100
    for (gpu, tgt) in [("b300", b300), ("b200", b200), ("h100", h100)] {
        cert_one(
            "canon_gemm_dense_4096_tn",
            gpu,
            tgt,
            "rime.gemm",
            vec![tensor(Dtype::Bf16, &[4096, 4096]), tensor(Dtype::Bf16, &[4096, 4096])],
            vec![tensor(Dtype::Bf16, &[4096, 4096])],
            vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
            false,
            &ptxas,
            &scratch,
        );
        cert_one(
            "canon_gemm_dense_4096_kn",
            gpu,
            tgt,
            "rime.gemm",
            vec![tensor(Dtype::Bf16, &[4096, 4096]), tensor(Dtype::Bf16, &[4096, 4096])],
            vec![tensor(Dtype::Bf16, &[4096, 4096])],
            vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("b_layout".into(), AttrValue::Str("kn".into())),
            ],
            false,
            &ptxas,
            &scratch,
        );
        cert_one(
            "canon_gemm_grouped_8x128x2048x768",
            gpu,
            tgt,
            "rime.grouped_gmm",
            vec![
                tensor(Dtype::Bf16, &[1024, 768]),
                tensor(Dtype::Bf16, &[8, 2048, 768]),
                tensor(Dtype::S32, &[9]),
            ],
            vec![tensor(Dtype::Bf16, &[1024, 2048])],
            vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
            false,
            &ptxas,
            &scratch,
        );
        for d in [64u64, 128, 256] {
            let scale = 1.0 / (d as f64).sqrt();
            cert_one(
                &format!("canon_attn_fwd_2x8192_d{d}"),
                gpu,
                tgt,
                "rime.attention",
                vec![
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                ],
                vec![
                    tensor(Dtype::F32, &[2, 8192, 8, d]),
                    tensor(Dtype::F32, &[2, 8, 8192]),
                    tensor(Dtype::F32, &[2, 8, 8192]),
                ],
                vec![
                    ("direction".into(), AttrValue::Str("forward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(scale)),
                ],
                false,
                &ptxas,
                &scratch,
            );
            cert_one(
                &format!("canon_attn_bwd_2x8192_d{d}"),
                gpu,
                tgt,
                "rime.attention",
                vec![
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                    tensor(Dtype::Bf16, &[2, 8192, 8, d]),
                    tensor(Dtype::F32, &[2, 8, 8192]),
                    tensor(Dtype::F32, &[2, 8, 8192]),
                    tensor(Dtype::F32, &[2, 8, 8192]),
                    tensor(Dtype::F32, &[2, 8192, 8, d]),
                ],
                vec![
                    tensor(Dtype::F32, &[2, 8192, 8, d]),
                    tensor(Dtype::F32, &[2, 8192, 8, d]),
                    tensor(Dtype::F32, &[2, 8192, 8, d]),
                ],
                vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(scale)),
                ],
                false,
                &ptxas,
                &scratch,
            );
        }
    }

    // 2. Stage-4 sm_103a + sm_100a HLO & ptxas cert for affected composites
    for (gpu, tgt) in [("b300", b300), ("b200", b200)] {
        if extra == "all" || extra == "topk" || extra == "base" {
            for (dt, tag) in [(Dtype::F32, "f32"), (Dtype::Bf16, "bf16")] {
                cert_one(
                    &format!("aff_topk_{tag}_t512"),
                    gpu,
                    tgt,
                    "rime.top_k_mask",
                    vec![tensor(dt, &[4, 4096])],
                    vec![tensor(dt, &[4, 4096])],
                    vec![
                        ("top_k".into(), AttrValue::I64(64)),
                        ("threads_per_block".into(), AttrValue::I64(512)),
                    ],
                    false,
                    &ptxas,
                    &scratch,
                );
            }
            if extra == "topk" {
                cert_one(
                    "aff_topk_f32_t1024",
                    gpu,
                    tgt,
                    "rime.top_k_mask",
                    vec![tensor(Dtype::F32, &[4, 4096])],
                    vec![tensor(Dtype::F32, &[4, 4096])],
                    vec![
                        ("top_k".into(), AttrValue::I64(64)),
                        ("threads_per_block".into(), AttrValue::I64(1024)),
                    ],
                    false,
                    &ptxas,
                    &scratch,
                );
            }
        }
        if extra == "all" || extra == "mhc" || extra == "base" {
            cert_one(
                "aff_mhc_bwd_base_s4_d2560",
                gpu,
                tgt,
                "rime.mhc_stream_mix",
                vec![
                    tensor(Dtype::Bf16, &[16, 10240]),
                    tensor(Dtype::F32, &[16, 16]),
                    tensor(Dtype::F32, &[16, 4]),
                ],
                vec![tensor(Dtype::Bf16, &[16, 10240]), tensor(Dtype::Bf16, &[16, 2560])],
                vec![
                    ("kind".into(), AttrValue::Str("mhc_residual_mix".into())),
                    ("streams".into(), AttrValue::I64(4)),
                    ("backward".into(), AttrValue::Bool(true)),
                ],
                false,
                &ptxas,
                &scratch,
            );
            if extra == "mhc" {
                for (kind, ktag) in [("mhc_residual_mix", "mhcmix"), ("memory_blend", "memblend")] {
                    for (s, r, d) in [(4u64, 16u64, 2560u64), (6, 8, 256), (32, 4, 256)] {
                        cert_one(
                            &format!("aff_{ktag}_bwd_pg_tm_s{s}_d{d}"),
                            gpu,
                            tgt,
                            "rime.mhc_stream_mix",
                            vec![
                                tensor(Dtype::Bf16, &[r, s * d]),
                                tensor(Dtype::F32, &[r, s * s]),
                                tensor(Dtype::F32, &[r, s]),
                                tensor(Dtype::Bf16, &[r, s * d]),
                                tensor(Dtype::Bf16, &[r, d]),
                            ],
                            vec![
                                tensor(Dtype::Bf16, &[r, s * d]),
                                tensor(Dtype::Bf16, &[r, d]),
                                tensor(Dtype::F32, &[r, s * s]),
                                tensor(Dtype::F32, &[r, s]),
                            ],
                            vec![
                                ("kind".into(), AttrValue::Str(kind.into())),
                                ("streams".into(), AttrValue::I64(s as i64)),
                                ("backward".into(), AttrValue::Bool(true)),
                                ("transpose_mix".into(), AttrValue::Bool(true)),
                                ("emit_param_grads".into(), AttrValue::Bool(true)),
                            ],
                            false,
                            &ptxas,
                            &scratch,
                        );
                    }
                }
            }
        }
        if extra == "all" || extra == "chunk" || extra == "labrec" || extra == "base" {
            for (b, hv, hk, d) in [(2u64, 32u64, 16u64, 64u64), (2, 32, 16, 128), (1, 16, 8, 256)] {
                cert_one(
                    &format!("aff_rec_cfwd_h_b{b}_d{d}"),
                    gpu,
                    tgt,
                    "rime.recurrence_chunk_h",
                    vec![
                        tensor(Dtype::Bf16, &[b, 256, hk, d]),
                        tensor(Dtype::Bf16, &[b, 256, hv, d]),
                        tensor(Dtype::Bf16, &[b, 256, hv, d]),
                        tensor(Dtype::F32, &[b, 256, hv]),
                    ],
                    vec![
                        tensor(Dtype::F32, &[b, hv, 4, d, d]),
                        tensor(Dtype::Bf16, &[b, 256, hv, d]),
                    ],
                    vec![
                        ("decay".into(), AttrValue::Str("per_head".into())),
                        ("delta_rule".into(), AttrValue::Bool(true)),
                        ("requested_chunk_size".into(), AttrValue::I64(64)),
                    ],
                    false,
                    &ptxas,
                    &scratch,
                );
                cert_one(
                    &format!("aff_rec_cbwd_dqdh_b{b}_d{d}"),
                    gpu,
                    tgt,
                    "rime.recurrence_chunk_bwd_dq_dh",
                    vec![
                        tensor(Dtype::Bf16, &[b, 256, hk, d]),
                        tensor(Dtype::Bf16, &[b, 256, hk, d]),
                        tensor(Dtype::Bf16, &[b, 256, hv, d]),
                        tensor(Dtype::Bf16, &[b, 256, hv, d]),
                        tensor(Dtype::F32, &[b, 256, hv]),
                    ],
                    vec![
                        tensor(Dtype::F32, &[b, hv, 4, d, d]),
                        tensor(Dtype::F32, &[b, hv, d, d]),
                        tensor(Dtype::Bf16, &[b, 256, hv, d]),
                    ],
                    vec![
                        ("decay".into(), AttrValue::Str("per_head".into())),
                        ("delta_rule".into(), AttrValue::Bool(true)),
                        ("requested_chunk_size".into(), AttrValue::I64(64)),
                    ],
                    false,
                    &ptxas,
                    &scratch,
                );
            }
            if extra == "labrec" {
                cert_one(
                    "aff_short_conv_ring_step",
                    gpu,
                    tgt,
                    "rime.short_conv_ring_step",
                    vec![
                        tensor(Dtype::Bf16, &[4, 1, 2048]),
                        tensor(Dtype::Bf16, &[2, 4, 8, 2048]),
                        tensor(Dtype::F32, &[2048, 4]),
                        tensor(Dtype::S32, &[4]),
                        tensor(Dtype::S32, &[1]),
                        tensor(Dtype::S32, &[4, 1]),
                    ],
                    vec![
                        tensor(Dtype::Bf16, &[4, 1, 2048]),
                        tensor(Dtype::Bf16, &[2, 4, 8, 2048]),
                    ],
                    vec![
                        ("has_places".into(), AttrValue::Bool(true)),
                        ("scale".into(), AttrValue::F64(1.0)),
                    ],
                    true,
                    &ptxas,
                    &scratch,
                );
            }
        }
        if extra == "rows_harvest" {
            cert_one(
                "aff_l2_clip_stream2048",
                gpu,
                tgt,
                "rime.l2_clip",
                vec![tensor(Dtype::Bf16, &[64, 2048]), tensor(Dtype::F32, &[4, 2048])],
                vec![tensor(Dtype::Bf16, &[64, 2048])],
                vec![
                    ("threshold".into(), AttrValue::F64(1.0)),
                    ("eps".into(), AttrValue::F64(1e-6)),
                    ("has_scale".into(), AttrValue::Bool(true)),
                ],
                false,
                &ptxas,
                &scratch,
            );
            cert_one(
                "aff_pair_rms_norm",
                gpu,
                tgt,
                "rime.pair_rms_norm",
                vec![tensor(Dtype::Bf16, &[4, 32, 1024]), tensor(Dtype::Bf16, &[4, 32, 1024])],
                vec![tensor(Dtype::Bf16, &[4, 32, 2048]), tensor(Dtype::F32, &[4, 32])],
                vec![
                    ("eps".into(), AttrValue::F64(1e-5)),
                    ("emit_sigma".into(), AttrValue::Bool(true)),
                ],
                false,
                &ptxas,
                &scratch,
            );
            cert_one(
                "aff_cross_pass_blend_norm",
                gpu,
                tgt,
                "rime.cross_pass_blend",
                vec![
                    tensor(Dtype::Bf16, &[4, 32, 1024]),
                    tensor(Dtype::Bf16, &[4, 32, 1024]),
                    tensor(Dtype::Bf16, &[4, 32, 3072]),
                    tensor(Dtype::F32, &[4, 32]),
                    tensor(Dtype::Bf16, &[4, 1024]),
                ],
                vec![tensor(Dtype::Bf16, &[4, 32, 1024])],
                vec![
                    ("norm_eps".into(), AttrValue::F64(1e-5)),
                    ("additive".into(), AttrValue::Bool(true)),
                    ("has_sigma".into(), AttrValue::Bool(true)),
                    ("has_norm".into(), AttrValue::Bool(true)),
                    ("scale_offset".into(), AttrValue::Bool(true)),
                    ("scale_after_cast".into(), AttrValue::Bool(true)),
                    ("round_before_norm".into(), AttrValue::Bool(true)),
                ],
                false,
                &ptxas,
                &scratch,
            );
            cert_one(
                "aff_depth_read",
                gpu,
                tgt,
                "rime.depth_read",
                vec![tensor(Dtype::Bf16, &[32, 4, 1024]), tensor(Dtype::F32, &[1, 1024])],
                vec![tensor(Dtype::Bf16, &[32, 1, 1024])],
                vec![
                    ("norm_eps".into(), AttrValue::F64(1e-5)),
                    ("normalize_values".into(), AttrValue::Bool(true)),
                    ("scaled".into(), AttrValue::Bool(true)),
                ],
                false,
                &ptxas,
                &scratch,
            );
            cert_one(
                "aff_expert_order",
                gpu,
                tgt,
                "rime.expert_order",
                vec![tensor(Dtype::S32, &[512])],
                vec![
                    tensor(Dtype::S32, &[512]),
                    tensor(Dtype::S32, &[512]),
                    tensor(Dtype::S32, &[65]),
                    tensor(Dtype::S32, &[512]),
                ],
                vec![("experts".into(), AttrValue::I64(64))],
                false,
                &ptxas,
                &scratch,
            );
            cert_one(
                "aff_paged_kv_write",
                gpu,
                tgt,
                "rime.paged_kv_write",
                vec![
                    tensor(Dtype::Bf16, &[2, 4, 16, 16, 128]),
                    tensor(Dtype::Bf16, &[2, 4, 16, 16, 128]),
                    tensor(Dtype::Bf16, &[64, 4, 128]),
                    tensor(Dtype::Bf16, &[64, 4, 128]),
                    tensor(Dtype::S32, &[4, 4]),
                    tensor(Dtype::S32, &[64]),
                    tensor(Dtype::S32, &[64]),
                    tensor(Dtype::S32, &[1]),
                ],
                vec![
                    tensor(Dtype::Bf16, &[2, 4, 16, 16, 128]),
                    tensor(Dtype::Bf16, &[2, 4, 16, 16, 128]),
                ],
                vec![],
                true,
                &ptxas,
                &scratch,
            );
        }
        if extra == "all" || extra == "tile128" || extra == "base" {
            for (lbl, tr, dual) in [
                ("aff_bquant_mxfp8_row", false, false),
                ("aff_bquant_mxfp8_tr", true, false),
                ("aff_bquant_mxfp8_dual", false, true),
            ] {
                let rets = if dual {
                    vec![
                        tensor(Dtype::F8E4M3Fn, &[512, 512]),
                        tensor(Dtype::U8, &[4, 4, 32, 16]),
                        tensor(Dtype::F8E4M3Fn, &[512, 512]),
                        tensor(Dtype::U8, &[4, 4, 32, 16]),
                    ]
                } else {
                    vec![
                        tensor(Dtype::F8E4M3Fn, &[512, 512]),
                        tensor(Dtype::U8, &[4, 4, 32, 16]),
                    ]
                };
                cert_one(
                    lbl,
                    gpu,
                    tgt,
                    "rime.block_quantize",
                    vec![tensor(Dtype::Bf16, &[512, 512])],
                    rets,
                    vec![
                        ("format".into(), AttrValue::Str("mxfp8".into())),
                        ("transpose".into(), AttrValue::Bool(tr)),
                        ("tiled_scales".into(), AttrValue::Bool(true)),
                        ("dual_orientation".into(), AttrValue::Bool(dual)),
                        ("tiled_scales_col".into(), AttrValue::Bool(dual)),
                    ],
                    false,
                    &ptxas,
                    &scratch,
                );
            }
            if extra == "tile128" {
                cert_one(
                    "aff_bquant_mxfp8_gather_tr",
                    gpu,
                    tgt,
                    "rime.block_quantize",
                    vec![tensor(Dtype::Bf16, &[512, 512]), tensor(Dtype::S32, &[512])],
                    vec![
                        tensor(Dtype::F8E4M3Fn, &[512, 512]),
                        tensor(Dtype::U8, &[4, 4, 32, 16]),
                    ],
                    vec![
                        ("format".into(), AttrValue::Str("mxfp8".into())),
                        ("transpose".into(), AttrValue::Bool(true)),
                        ("tiled_scales".into(), AttrValue::Bool(true)),
                        ("has_gather".into(), AttrValue::Bool(true)),
                    ],
                    false,
                    &ptxas,
                    &scratch,
                );
            }
        }
    }
}
