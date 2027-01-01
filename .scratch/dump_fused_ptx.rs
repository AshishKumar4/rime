use std::path::PathBuf;

use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{compute_ptx_blake3, encode_formal_abi};
use rime_ptx::codegen::cute::schedule::NvidiaPtxLowerer;
use rime_ptx::codegen::hooks::{Builder, Dtype, Unary};
use rime_schedule::fused_dag::{
    BridgePlacement, BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot, FusedReadout,
    FusedRecurrenceKind, FusedStage, FusedStageKind, FusedTensorSlot, FusedValueRef,
    TILED_FUSED_DAG_VERSION, TiledFusedDag, build_tiled_fused_program,
};
use rime_schedule::ir::{ScalarDType, TargetCapabilities};
use rime_schedule::tile_graph::{RowReduceMode, TiledScheduleLowerer};

fn dump_case(dir: &PathBuf, name: &str, dag: &TiledFusedDag, sm: TargetSm, caps: &TargetCapabilities) {
    let prog = build_tiled_fused_program(name, dag, caps)
        .unwrap_or_else(|e| panic!("build {name} on {sm}: {e}"));
    let low = NvidiaPtxLowerer
        .lower_tiled(&prog, &sm)
        .unwrap_or_else(|e| panic!("lower {name} on {sm}: {e}"));
    let h = compute_ptx_blake3(&low.ptx_text);
    assert_eq!(h, low.abi.ptx_blake3);
    let hex: String = h[..8].iter().map(|b| format!("{b:02x}")).collect();
    let abi_bytes = encode_formal_abi(&low.abi).expect("encode_formal_abi");
    std::fs::write(dir.join(format!("{name}.ptx")), &low.ptx_text).unwrap();
    std::fs::write(dir.join(format!("{name}.abi")), &abi_bytes).unwrap();
    std::fs::write(dir.join(format!("{name}.sym")), &low.kernel.name).unwrap();
    eprintln!("FUSED_DUMP {sm} {name} blake3={hex} smem={} tmem={}", low.smem_bytes, low.peak_tmem_columns);
}

#[test]
fn dump_fused_dag_ptx_for_tsim() {
    let out_root = PathBuf::from(std::env::var("FUSED_DUMP_DIR").expect("FUSED_DUMP_DIR"));
    let silu_hook = {
        let mut b = Builder::new(1);
        let x = b.lane(0).unwrap();
        let y = b.unary(Unary::Silu, x).unwrap();
        b.output(y, Dtype::Bf16).unwrap();
        b.finish().unwrap().canonical()
    };
    let mk_g = |m, n, k, tb, operands, out_dt| FusedStage {
        kind: FusedStageKind::Gemm {
            m, n, k, batch: 1, transpose_a: false, transpose_b: tb,
            accum_dtype: ScalarDType::F32, cta_group: 1,
        },
        operands,
        result_dtypes: vec![out_dt],
        result_shapes: vec![vec![m, n]],
    };

    let gemm_chain = TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs: vec![
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
        ],
        outputs: vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: ScalarDType::F32, shape: vec![128, 64], escapes: true,
        }],
        stages: vec![
            mk_g(128, 64, 64, false, vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)], ScalarDType::Bf16),
            mk_g(128, 64, 64, false, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2)], ScalarDType::F32),
        ],
        bridges: vec![FusedBridge {
            producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Auto,
        }],
        accurate: false,
    };

    let gemm_silu_gemm = TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs: vec![
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
        ],
        outputs: vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 2, output: 0 },
            dtype: ScalarDType::Bf16, shape: vec![128, 64], escapes: true,
        }],
        stages: vec![
            mk_g(128, 64, 64, false, vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)], ScalarDType::Bf16),
            FusedStage {
                kind: FusedStageKind::Elementwise { hook_program: silu_hook },
                operands: vec![FusedValueRef::StageOutput { stage: 0, output: 0 }],
                result_dtypes: vec![ScalarDType::Bf16],
                result_shapes: vec![vec![128, 64]],
            },
            mk_g(128, 64, 64, false, vec![FusedValueRef::StageOutput { stage: 1, output: 0 }, FusedValueRef::ExternalInput(2)], ScalarDType::Bf16),
        ],
        bridges: vec![
            FusedBridge {
                producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
                handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Auto,
            },
            FusedBridge {
                producer_stage: 1, producer_output: 0, consumer_stage: 2, consumer_operand: 0,
                handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Auto,
            },
        ],
        accurate: false,
    };

    let rms_gemm = TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs: vec![
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
        ],
        outputs: vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: ScalarDType::Bf16, shape: vec![128, 64], escapes: true,
        }],
        stages: vec![
            FusedStage {
                kind: FusedStageKind::RowReduce {
                    mode: RowReduceMode::RmsNorm { eps_bits: 1e-5f32.to_bits() },
                    has_weight: true,
                },
                operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)],
                result_dtypes: vec![ScalarDType::Bf16],
                result_shapes: vec![vec![128, 64]],
            },
            mk_g(128, 64, 64, false, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2)], ScalarDType::Bf16),
        ],
        bridges: vec![FusedBridge {
            producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Auto,
        }],
        accurate: false,
    };

    let mk_attn = |sq: u64| TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs: vec![
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, sq, 2, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, sq, 2, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, sq, 2, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
        ],
        outputs: vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: ScalarDType::F32, shape: vec![sq, 64], escapes: true,
        }],
        stages: vec![
            FusedStage {
                kind: FusedStageKind::Attention {
                    heads_q: 2, heads_kv: 2, head_dim: 64, value_dim: 64,
                    scale_bits: (1.0f32 / 8.0).to_bits(), causal: true, softcap_bits: None,
                    window_left: None, window_right: None,
                    has_bias: false, has_mask: false, has_sinks: false, has_seg_ids: false,
                    bshd: true, lse_log2: false,
                },
                operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2)],
                result_dtypes: vec![ScalarDType::Bf16, ScalarDType::F32],
                result_shapes: vec![vec![1, sq, 2, 64], vec![1, 2, sq]],
            },
            mk_g(sq, 64, 128, false, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(3)], ScalarDType::F32),
        ],
        bridges: vec![FusedBridge {
            producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::ReduceAcrossGrid, space: BridgeSpace::Smem,
        }],
        accurate: false,
    };

    let chunk_o_gemm = TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs: vec![
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 128, 1, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 128, 1, 64] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 128, 1, 64] },
            FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![1, 1, 2, 64, 64] },
            FusedTensorSlot { dtype: ScalarDType::F32, shape: vec![1, 128, 1] },
            FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
        ],
        outputs: vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: ScalarDType::F32, shape: vec![128, 64], escapes: true,
        }],
        stages: vec![
            FusedStage {
                kind: FusedStageKind::Recurrence {
                    kind: FusedRecurrenceKind::ChunkO, chunk_size: 64,
                    heads_k: 1, heads_v: 1, head_dim: 64, value_dim: 64,
                    decay: FusedDecayKind::PerHead, delta_rule: true,
                    has_write_gate: false, has_chunks: false, has_own: false,
                    score_tape: false, query_tape: false, readout: FusedReadout::After,
                    ranks: 1, wide: false, whole: false, step_exponents: false,
                },
                operands: (0..5u32).map(FusedValueRef::ExternalInput).collect(),
                result_dtypes: vec![ScalarDType::Bf16],
                result_shapes: vec![vec![1, 128, 1, 64]],
            },
            mk_g(128, 64, 64, false, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(5)], ScalarDType::F32),
        ],
        bridges: vec![FusedBridge {
            producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Smem,
        }],
        accurate: false,
    };

    let attn64 = mk_attn(64);
    let attn128 = mk_attn(128);
    for (gpu, sm) in [("b300", TargetSm::Sm103a), ("b200", TargetSm::Sm100a), ("h100", TargetSm::Sm90a)] {
        let dir = out_root.join(gpu);
        std::fs::create_dir_all(&dir).unwrap();
        let spec = rime_facts::catalog::target_for_sm(sm).unwrap();
        let caps = TargetCapabilities::from_target_spec(&spec);
        dump_case(&dir, "fused_gemm_chain", &gemm_chain, sm, &caps);
        dump_case(&dir, "fused_gemm_silu_gemm", &gemm_silu_gemm, sm, &caps);
        dump_case(&dir, "fused_rms_gemm", &rms_gemm, sm, &caps);
        dump_case(&dir, "fused_attn_gemm_64", &attn64, sm, &caps);
        dump_case(&dir, "fused_attn_gemm_128", &attn128, sm, &caps);
        dump_case(&dir, "fused_chunk_o_gemm", &chunk_o_gemm, sm, &caps);
    }
}
