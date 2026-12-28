//! End-to-end `rewrite_graph_admitted` + `plan_region` + `compile_kernel` verification for Stage 5
//! cross-template boundary fusions (`rime_fusion::boundary_fusion`).

#![cfg(not(miri))]

use rime_fusion::RewriteOptions;
use rime_fusion::ir::{
    AttrVal, BinaryOp, DotDims, Dtype as FusionDtype, Graph, Op, ScalarConst, Shape, UnaryOp, ValueId,
};
use rime_xla::compile::compile_kernel;
use rime_xla::fusion_wire::{plan_replacement, rewrite_graph_admitted};
use rime_xla::wire::{ArchSuffix, CompileKernelRequest, DeviceTarget, Dtype as WireDtype, TensorDesc};

fn to_bhsd_3d(g: &mut Graph, x: ValueId, dt: FusionDtype, b: u64, s: u64, h: u64, d: u64) -> ValueId {
    let t = add_node(g, Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![x], vec![Shape::new(dt, [b, h, s, d])])[0];
    add_node(g, Op::Reshape, vec![t], vec![Shape::new(dt, [b * h, s, d])])[0]
}

fn to_bshd_4d(g: &mut Graph, x: ValueId, dt: FusionDtype, b: u64, s: u64, h: u64, d: u64) -> ValueId {
    let r = add_node(g, Op::Reshape, vec![x], vec![Shape::new(dt, [b, h, s, d])])[0];
    add_node(g, Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![r], vec![Shape::new(dt, [b, s, h, d])])[0]
}

fn add_causal_attn(g: &mut Graph, dir: &str, ops: Vec<ValueId>, res: Vec<Shape>) -> Vec<ValueId> {
    add_node(
        g,
        Op::Composite {
            name: "rime.attention".into(),
            version: 1,
            attrs: vec![
                ("direction".into(), AttrVal::Str(dir.into())),
                ("mask".into(), AttrVal::Str("causal".into())),
                ("scale".into(), AttrVal::F64(0.125)),
            ],
        },
        ops,
        res,
    )
}

fn add_param(g: &mut Graph, idx: u32, shape: Shape) -> ValueId {
    g.push_node(Op::Parameter(idx), vec![], vec![shape]).1[0]
}

fn add_node(g: &mut Graph, op: Op, ops: Vec<ValueId>, shapes: Vec<Shape>) -> Vec<ValueId> {
    g.push_node(op, ops, shapes).1
}

fn wire_dt(dt: FusionDtype) -> WireDtype {
    match dt {
        FusionDtype::Bf16 => WireDtype::Bf16,
        FusionDtype::F16 => WireDtype::F16,
        FusionDtype::F32 => WireDtype::F32,
        FusionDtype::F8E4M3Fn => WireDtype::F8E4M3Fn,
        FusionDtype::F8E8M0Fnu => WireDtype::F8E8M0Fnu,
        FusionDtype::U8 => WireDtype::U8,
        FusionDtype::S32 => WireDtype::S32,
        other => panic!("unexpected test dtype {other:?}"),
    }
}

fn compile_admitted_replacement(target: DeviceTarget, rep: &rime_fusion::ir::Replacement) {
    let plan = plan_replacement(target, rep)
        .unwrap_or_else(|e| panic!("plan_replacement failed for {} {:?}: {e}", rep.composite_name, rep.attrs))
        .unwrap_or_else(|| panic!("expected plan_region to admit {} {:?}", rep.composite_name, rep.attrs));
    let operands = rep
        .operands
        .iter()
        .zip(plan.operand_layouts.iter())
        .map(|(s, lay)| TensorDesc {
            dtype: wire_dt(s.dtype),
            dims: s.composite_dims.clone(),
            minor_to_major: lay.clone(),
        })
        .collect();
    let results = rep
        .results
        .iter()
        .zip(plan.result_layouts.iter())
        .map(|(s, lay)| TensorDesc {
            dtype: wire_dt(s.dtype),
            dims: s.composite_dims.clone(),
            minor_to_major: lay.clone(),
        })
        .collect();
    let compiled = compile_kernel(&CompileKernelRequest {
        backend_config: plan.backend_config,
        target,
        operands,
        results,
        output_aliases: plan.output_aliases,
        ptxas_path: None,
        scratch_dir: None,
    })
    .unwrap_or_else(|e| panic!("compile_kernel failed for {}: {e}", rep.composite_name));
    assert!(!compiled.launches.is_empty(), "{} emitted zero launches", rep.composite_name);
}

#[test]
fn boundary_fusion_admits_and_compiles_across_attention_gemm_swiglu_quant_and_recurrence() {
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions::default();

    // 1. Forward Attention BSHD transpose + sigmoid output gate + trailing BF16 narrow_output cast.
    {
        let mut g = Graph::default();
        let q = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [2, 128, 8, 64]));
        let k = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2, 128, 2, 64]));
        let v = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [2, 128, 2, 64]));
        let gate = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [2, 128, 8, 64]));
        let qr = to_bhsd_3d(&mut g, q, FusionDtype::Bf16, 2, 128, 8, 64);
        let kr = to_bhsd_3d(&mut g, k, FusionDtype::Bf16, 2, 128, 2, 64);
        let vr = to_bhsd_3d(&mut g, v, FusionDtype::Bf16, 2, 128, 2, 64);
        let attn = add_causal_attn(
            &mut g,
            "forward",
            vec![qr, kr, vr],
            vec![
                Shape::new(FusionDtype::F32, [16, 128, 64]),
                Shape::new(FusionDtype::F32, [16, 128]),
                Shape::new(FusionDtype::F32, [16, 128]),
            ],
        );
        let ob = to_bshd_4d(&mut g, attn[0], FusionDtype::F32, 2, 128, 8, 64);
        let gf = add_node(&mut g, Op::Convert, vec![gate], vec![Shape::new(FusionDtype::F32, [2, 128, 8, 64])])[0];
        let gs = add_node(&mut g, Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(FusionDtype::F32, [2, 128, 8, 64])])[0];
        let gated = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![ob, gs], vec![Shape::new(FusionDtype::F32, [2, 128, 8, 64])])[0];
        let narrow = add_node(&mut g, Op::Convert, vec![gated], vec![Shape::new(FusionDtype::Bf16, [2, 128, 8, 64])])[0];
        g.outputs = vec![narrow, attn[1], attn[2]];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit fwd attn bshd+gate+narrow");
        assert_eq!(plan.replacements.len(), 1);
        assert_eq!(plan.replacements[0].results[0].dtype, FusionDtype::Bf16);
        assert!(
            plan.replacements[0]
                .attrs
                .iter()
                .any(|(k, v)| k == "output_dtype" && matches!(v, AttrVal::Str(s) if s == "bf16")),
            "expected output_dtype=\"bf16\" on fused attention replacement"
        );
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 2. Dot + Weight Transpose + Packed SwiGLU + NVFP4 BlockQuantize -> single `rime.gemm`.
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let w = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [1024, 512]));
        let wt = add_node(&mut g, Op::Transpose { perm: vec![1, 0] }, vec![w], vec![Shape::new(FusionDtype::Bf16, [512, 1024])])[0];
        let dot = add_node(
            &mut g,
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![a, wt],
            vec![Shape::new(FusionDtype::F32, [256, 1024])],
        )[0];
        let sw = add_node(
            &mut g,
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![dot],
            vec![Shape::new(FusionDtype::F32, [256, 512])],
        )[0];
        let bq = add_node(
            &mut g,
            Op::Composite {
                name: "rime.block_quantize".into(), version: 1,
                attrs: vec![("format".into(), AttrVal::Str("nvfp4".into())), ("tensor_scale".into(), AttrVal::F64(0.5)), ("tiled_scales".into(), AttrVal::Bool(true))],
            },
            vec![sw],
            vec![Shape::new(FusionDtype::U8, [256, 256]), Shape::new(FusionDtype::F8E4M3Fn, [2, 8, 32, 16])],
        );
        g.outputs = bq;

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit dot+swiglu+nvfp4");
        assert_eq!(plan.replacements.len(), 1);
        assert_eq!(plan.replacements[0].composite_name, "rime.gemm");
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 3. Packed SwiGLU -> MXFP8 BlockQuantize with escaping activation (`keep_activation=true`).
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [128, 512]));
        let sw = add_node(
            &mut g,
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![x],
            vec![Shape::new(FusionDtype::Bf16, [128, 256])],
        )[0];
        let bq = add_node(
            &mut g,
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
            },
            vec![sw],
            vec![
                Shape::new(FusionDtype::F8E4M3Fn, [128, 256]),
                Shape::new(FusionDtype::F8E8M0Fnu, [128, 8]),
            ],
        );
        g.outputs = vec![bq[0], bq[1], sw];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit swiglu+mxfp8");
        assert_eq!(plan.replacements.len(), 1);
        assert_eq!(plan.replacements[0].composite_name, "rime.block_quantize");
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 4. Scaled elementwise prologue -> MXFP8 BlockQuantize.
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [128, 256]));
        let half = add_node(&mut g, Op::Constant(ScalarConst::from_f32(0.5)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
        let hb = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![half], vec![Shape::new(FusionDtype::F32, [128, 256])])[0];
        let xf = add_node(&mut g, Op::Convert, vec![x], vec![Shape::new(FusionDtype::F32, [128, 256])])[0];
        let scaled = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![xf, hb], vec![Shape::new(FusionDtype::F32, [128, 256])])[0];
        let x2 = add_node(&mut g, Op::Convert, vec![scaled], vec![Shape::new(FusionDtype::Bf16, [128, 256])])[0];
        let bq = add_node(
            &mut g,
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
            },
            vec![x2],
            vec![
                Shape::new(FusionDtype::F8E4M3Fn, [128, 256]),
                Shape::new(FusionDtype::F8E8M0Fnu, [128, 8]),
            ],
        );
        g.outputs = bq;

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit prologue+mxfp8");
        assert_eq!(plan.replacements.len(), 1);
        assert_eq!(plan.replacements[0].composite_name, "rime.block_quantize");
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 5. Forward Attention with upstream Q-norm (`rime.row_norm_fwd` -> `query_norm=true`).
    {
        let mut g = Graph::default();
        let q_raw = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [16, 128, 64]));
        let q_w = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [64]));
        let k = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [4, 128, 64]));
        let v = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [4, 128, 64]));
        let q_flat = add_node(&mut g, Op::Reshape, vec![q_raw], vec![Shape::new(FusionDtype::Bf16, [16 * 128, 64])])[0];
        let q_norm = add_node(
            &mut g,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![q_flat, q_w],
            vec![
                Shape::new(FusionDtype::Bf16, [16 * 128, 64]),
                Shape::new(FusionDtype::F32, [16 * 128]),
            ],
        );
        let q_3d = add_node(&mut g, Op::Reshape, vec![q_norm[0]], vec![Shape::new(FusionDtype::Bf16, [16, 128, 64])])[0];
        let attn = add_causal_attn(
            &mut g,
            "forward",
            vec![q_3d, k, v],
            vec![
                Shape::new(FusionDtype::F32, [16, 128, 64]),
                Shape::new(FusionDtype::F32, [16, 128]),
                Shape::new(FusionDtype::F32, [16, 128]),
            ],
        );
        g.outputs = attn;

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit attn query_norm");
        assert_eq!(plan.replacements.len(), 1);
        assert!(plan.replacements[0].attrs.iter().any(|(k, v)| k == "query_norm" && *v == AttrVal::Bool(true)));
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 6. Backward Attention BSHD<->BHSD input/output transpose absorption.
    {
        let mut g = Graph::default();
        let q = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [2, 128, 8, 64]));
        let k = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2, 128, 2, 64]));
        let v = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [2, 128, 2, 64]));
        let d_o = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [2, 128, 8, 64]));
        let lse = add_param(&mut g, 4, Shape::new(FusionDtype::F32, [16, 128]));
        let lse_tail = add_param(&mut g, 5, Shape::new(FusionDtype::F32, [16, 128]));
        let d_vec = add_param(&mut g, 6, Shape::new(FusionDtype::F32, [16, 128]));
        let z0 = add_node(&mut g, Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
        let dq_zeros = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![z0], vec![Shape::new(FusionDtype::F32, [16, 128, 64])])[0];

        let qr = to_bhsd_3d(&mut g, q, FusionDtype::Bf16, 2, 128, 8, 64);
        let kr = to_bhsd_3d(&mut g, k, FusionDtype::Bf16, 2, 128, 2, 64);
        let vr = to_bhsd_3d(&mut g, v, FusionDtype::Bf16, 2, 128, 2, 64);
        let dor = to_bhsd_3d(&mut g, d_o, FusionDtype::Bf16, 2, 128, 8, 64);

        let bwd = add_causal_attn(
            &mut g,
            "backward",
            vec![qr, kr, vr, dor, lse, lse_tail, d_vec, dq_zeros],
            vec![
                Shape::new(FusionDtype::F32, [16, 128, 64]),
                Shape::new(FusionDtype::F32, [4, 128, 64]),
                Shape::new(FusionDtype::F32, [4, 128, 64]),
            ],
        );
        let dq_bshd = to_bshd_4d(&mut g, bwd[0], FusionDtype::F32, 2, 128, 8, 64);
        let dk_bshd = to_bshd_4d(&mut g, bwd[1], FusionDtype::F32, 2, 128, 2, 64);
        let dv_bshd = to_bshd_4d(&mut g, bwd[2], FusionDtype::F32, 2, 128, 2, 64);
        g.outputs = vec![dq_bshd, dk_bshd, dv_bshd];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit bwd attn bshd");
        assert_eq!(plan.replacements.len(), 1);
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 7. `rime.recurrence_step_staged` + trailing gated RMSNorm (`rime.row_norm_fwd`) -> `has_gated_rmsnorm=true`.
    {
        let mut g = Graph::default();
        let staged_c = 2 * 2 * 128 + 4 * 128;
        let token = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [2, 4, staged_c]));
        let held_in = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2, 3, staged_c]));
        let taps = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [staged_c, 4]));
        let cbias = add_param(&mut g, 3, Shape::new(FusionDtype::F32, [staged_c]));
        let state_in = add_param(&mut g, 4, Shape::new(FusionDtype::Bf16, [2, 4, 128, 128]));
        let log_g = add_param(&mut g, 5, Shape::new(FusionDtype::F32, [2, 4, 4]));
        let beta = add_param(&mut g, 6, Shape::new(FusionDtype::F32, [2, 4, 4]));
        let active = add_param(&mut g, 7, Shape::new(FusionDtype::S32, [2, 4]));
        let z = add_param(&mut g, 8, Shape::new(FusionDtype::Bf16, [2, 4, 4, 128]));
        let norm_w = add_param(&mut g, 9, Shape::new(FusionDtype::F32, [128]));

        let staged = add_node(
            &mut g,
            Op::Composite {
                name: "rime.recurrence_step_staged".into(),
                version: 1,
                attrs: vec![
                    ("decay".into(), AttrVal::Str("per_head".into())),
                    ("delta_rule".into(), AttrVal::Bool(true)),
                    ("conv_width".into(), AttrVal::I64(4)),
                    ("conv_order".into(), AttrVal::Str("vqk".into())),
                    ("key_heads".into(), AttrVal::I64(2)),
                    ("has_bias".into(), AttrVal::Bool(true)),
                    ("has_silu".into(), AttrVal::Bool(true)),
                    ("has_active".into(), AttrVal::Bool(true)),
                    ("qk_l2norm".into(), AttrVal::Bool(true)),
                    ("stochastic_bf16_state".into(), AttrVal::Bool(true)),
                ],
            },
            vec![token, held_in, taps, cbias, state_in, log_g, beta, active],
            vec![
                Shape::new(FusionDtype::Bf16, [2, 4, 4, 128]),
                Shape::new(FusionDtype::Bf16, [4, 2, 4, 128, 128]),
                Shape::new(FusionDtype::Bf16, [4, 2, 3, staged_c]),
            ],
        );
        let out_2d = add_node(&mut g, Op::Reshape, vec![staged[0]], vec![Shape::new(FusionDtype::Bf16, [32, 128])])[0];
        let z_2d = add_node(&mut g, Op::Reshape, vec![z], vec![Shape::new(FusionDtype::Bf16, [32, 128])])[0];
        let normed = add_node(
            &mut g,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("gate_form".into(), AttrVal::Str("gate_after".into())),
                    ("gate_activation".into(), AttrVal::Str("silu".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![out_2d, norm_w, z_2d],
            vec![
                Shape::new(FusionDtype::Bf16, [32, 128]),
                Shape::new(FusionDtype::F32, [32]),
            ],
        );
        g.outputs = vec![normed[0], staged[1], staged[2]];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit staged+gated_rmsnorm");
        assert_eq!(plan.replacements.len(), 1);
        assert_eq!(plan.replacements[0].composite_name, "rime.recurrence_step_staged");
        assert!(plan.replacements[0].attrs.iter().any(|(k, v)| k == "has_gated_rmsnorm" && *v == AttrVal::Bool(true)));
        compile_admitted_replacement(target, &plan.replacements[0]);
    }

    // 8. Square `rime.gemm` with default `b_layout` absent ("nk") + private weight transpose -> `b_layout="kn"`.
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
        let w = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [256, 256]));
        let wt = add_node(&mut g, Op::Transpose { perm: vec![1, 0] }, vec![w], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        let gemm = add_node(
            &mut g,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("epilogue".into(), AttrVal::Str("silu".into()))],
            },
            vec![a, wt],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        )[0];
        g.outputs = vec![gemm];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit square gemm default nk transpose");
        assert_eq!(plan.replacements.len(), 1);
        assert!(plan.replacements[0].attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("kn".into())));
        compile_admitted_replacement(target, &plan.replacements[0]);
    }
}
