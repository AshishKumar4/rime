//! End-to-end `rewrite_graph_admitted` + `plan_region` + `compile_kernel` verification for Stage 5
//! cross-template boundary fusions (`rime_fusion::boundary_fusion`).

#![cfg(not(miri))]

use rime_fusion::RewriteOptions;
use rime_fusion::ir::{
    AttrVal, BinaryOp, CompareOp, DotDims, Dtype as FusionDtype, Graph, Op, ReduceKind,
    ScalarConst, Shape, UnaryOp, ValueId,
};
use rime_xla::compile::compile_kernel;
use rime_xla::fusion_wire::{plan_replacement, rewrite_graph_admitted, rewrite_graph_admitted_with};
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
        FusionDtype::F8E5M2 => WireDtype::F8E5M2,
        FusionDtype::F8E8M0Fnu => WireDtype::F8E8M0Fnu,
        FusionDtype::U8 => WireDtype::U8,
        FusionDtype::S32 => WireDtype::S32,
        other => panic!("unexpected test dtype {other:?}"),
    }
}

fn compile_planned_region(
    name: &str,
    target: DeviceTarget,
    plan: rime_xla::wire::RegionPlanResponse,
    operands: Vec<TensorDesc>,
    results: Vec<TensorDesc>,
) -> Vec<rime_xla::wire::KernelLaunchSpec> {
    let compiled = compile_kernel(&CompileKernelRequest {
        backend_config: plan.backend_config,
        target,
        operands,
        results,
        output_aliases: plan.output_aliases,
        ptxas_path: None,
        scratch_dir: None,
    })
    .unwrap_or_else(|e| panic!("compile_kernel failed for {name}: {e}"));
    assert!(!compiled.launches.is_empty(), "{name} emitted zero launches");
    compiled.launches
}

fn compile_admitted_replacement(
    target: DeviceTarget,
    rep: &rime_fusion::ir::Replacement,
) -> Vec<rime_xla::wire::KernelLaunchSpec> {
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
    compile_planned_region(&rep.composite_name, target, plan, operands, results)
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

/// Certify a structural alternative even when a library kernel wins in
/// post-fusion planning. The native plan still has to satisfy the full ABI.
fn compile_native(
    target: DeviceTarget, rep: &rime_fusion::ir::Replacement,
) -> Vec<rime_xla::wire::KernelLaunchSpec> {
    use rime_xla::fusion_wire::{FusionMode, plan_replacement_for, replacement_request};
    let req = replacement_request(target, rep).unwrap();
    let native = plan_replacement_for(target, rep, FusionMode::Standalone).unwrap().unwrap();
    compile_planned_region(&rep.composite_name, target, native, req.operands, req.results)
}

#[test]
fn stage5_column_factorized_residual_norm_existing_product_and_multi_transpose_e2e() {
    use rime_ptx::codegen::hooks::{Binary as HookBin, Builder as HookBuilder, Dtype as HookDt, Unary as HookUn};

    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions::default();

    // 1. Column-factorized `TileGrid` + `Op::Bitcast`: `rime.row_norm_bwd` [1024, 8192] ->
    //    `Bitcast([1, 1024, 4, 2048])` -> `Convert(F32)` -> `Neg` -> add `[1, 1024, 4]`
    //    (`col: Block(2048)`) -> mul `[2048]` (`col: Periodic(2048)`) -> `Convert(Bf16)`.
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [1024, 8192]));
        let dy = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [1024, 8192]));
        let stat = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [1024]));
        let w = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [8192]));
        let per_stream = add_param(&mut g, 4, Shape::new(FusionDtype::F32, [1, 1024, 4]));
        let per_chan = add_param(&mut g, 5, Shape::new(FusionDtype::Bf16, [2048]));
        let bwd = add_node(
            &mut g,
            Op::Composite {
                name: "rime.row_norm_bwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![x, dy, stat, w],
            vec![
                Shape::new(FusionDtype::Bf16, [1024, 8192]),
                Shape::new(FusionDtype::F32, [64, 8192]),
            ],
        );
        let dx4 = add_node(&mut g, Op::Bitcast, vec![bwd[0]], vec![Shape::new(FusionDtype::Bf16, [1, 1024, 4, 2048])])[0];
        let dxf = add_node(&mut g, Op::Convert, vec![dx4], vec![Shape::new(FusionDtype::F32, [1, 1024, 4, 2048])])[0];
        let neg = add_node(&mut g, Op::Unary(UnaryOp::Neg), vec![dxf], vec![Shape::new(FusionDtype::F32, [1, 1024, 4, 2048])])[0];
        let ps_b = add_node(
            &mut g,
            Op::Broadcast { dims: vec![0, 1, 2] },
            vec![per_stream],
            vec![Shape::new(FusionDtype::F32, [1, 1024, 4, 2048])],
        )[0];
        let pc_f = add_node(&mut g, Op::Convert, vec![per_chan], vec![Shape::new(FusionDtype::F32, [2048])])[0];
        let pc_b = add_node(
            &mut g,
            Op::Broadcast { dims: vec![3] },
            vec![pc_f],
            vec![Shape::new(FusionDtype::F32, [1, 1024, 4, 2048])],
        )[0];
        let added = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![neg, ps_b], vec![Shape::new(FusionDtype::F32, [1, 1024, 4, 2048])])[0];
        let scaled = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![added, pc_b], vec![Shape::new(FusionDtype::F32, [1, 1024, 4, 2048])])[0];
        let out = add_node(&mut g, Op::Convert, vec![scaled], vec![Shape::new(FusionDtype::Bf16, [1, 1024, 4, 2048])])[0];
        g.outputs = vec![out, bwd[1]];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit col-factorized row_norm_bwd hook");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.row_norm_bwd");
        assert_eq!(rep.operands.len(), 6, "4 base + [1024, 4] block side + [2048] periodic side");
        assert_eq!(rep.operands[4].composite_dims, vec![1024, 4]);
        assert_eq!(rep.operands[5].composite_dims, vec![2048]);
        assert!(rep.attrs.iter().any(|(k, v)| k == "omit_dx" && *v == AttrVal::Bool(true)));
        assert_eq!(rep.results.len(), 2, "omit_dx drops private dx slot -> [dw_partials, out]");
        assert_eq!(rep.results[1].value, Some(out));
        compile_admitted_replacement(target, rep);

        // 1b. `Reshape(Broadcast([2048] -> [1024, 4, 2048], dims=[2])) -> [1024, 8192]` uses the
        //     unified `broadcast_to_index` path to map directly to `col: Periodic(2048)`.
        let mut grb = Graph::default();
        let rbx = add_param(&mut grb, 0, Shape::new(FusionDtype::Bf16, [1024, 8192]));
        let rbdy = add_param(&mut grb, 1, Shape::new(FusionDtype::Bf16, [1024, 8192]));
        let rbstat = add_param(&mut grb, 2, Shape::new(FusionDtype::F32, [1024]));
        let rbw = add_param(&mut grb, 3, Shape::new(FusionDtype::Bf16, [8192]));
        let rb_chan = add_param(&mut grb, 4, Shape::new(FusionDtype::Bf16, [2048]));
        let rb_bwd = add_node(
            &mut grb,
            Op::Composite {
                name: "rime.row_norm_bwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![rbx, rbdy, rbstat, rbw],
            vec![
                Shape::new(FusionDtype::Bf16, [1024, 8192]),
                Shape::new(FusionDtype::F32, [64, 8192]),
            ],
        );
        let rb_b = add_node(
            &mut grb,
            Op::Broadcast { dims: vec![2] },
            vec![rb_chan],
            vec![Shape::new(FusionDtype::Bf16, [1024, 4, 2048])],
        )[0];
        let rb_r = add_node(&mut grb, Op::Reshape, vec![rb_b], vec![Shape::new(FusionDtype::Bf16, [1024, 8192])])[0];
        let rb_out = add_node(&mut grb, Op::Binary(BinaryOp::Add), vec![rb_bwd[0], rb_r], vec![Shape::new(FusionDtype::Bf16, [1024, 8192])])[0];
        grb.outputs = vec![rb_out, rb_bwd[1]];
        let rb_plan = rewrite_graph_admitted(&grb, target, &opts).expect("admit Reshape(Broadcast) periodic col");
        assert_eq!(rb_plan.replacements.len(), 1);
        assert_eq!(rb_plan.replacements[0].operands.len(), 5);
        assert_eq!(rb_plan.replacements[0].operands[4].value, Some(rb_chan));
        assert_eq!(rb_plan.replacements[0].operands[4].composite_dims, vec![2048]);
        compile_admitted_replacement(target, &rb_plan.replacements[0]);
    }

    // 2. Pre-norm residual `Add` -> `rime.row_norm_fwd(residual="add")` (escaping residual +
    //    Reshape bridge + mixed F32 branch + downstream epilogue hook, plus negative guards).
    {
        // 2a. Direct BF16 Add + Reshape([1, 1024, 2048] -> [1024, 2048]) -> escaping sum + y.
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [1, 1024, 2048]));
        let branch = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [1, 1024, 2048]));
        let w = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [2048]));
        let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![x, branch], vec![Shape::new(FusionDtype::Bf16, [1, 1024, 2048])])[0];
        let sum2d = add_node(&mut g, Op::Reshape, vec![sum], vec![Shape::new(FusionDtype::Bf16, [1024, 2048])])[0];
        let norm = add_node(
            &mut g,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("residual".into(), AttrVal::Str("none".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![sum2d, w],
            vec![
                Shape::new(FusionDtype::Bf16, [1024, 2048]),
                Shape::new(FusionDtype::F32, [1024]),
            ],
        );
        g.outputs = vec![norm[0], sum, norm[1]];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit pre-norm residual add");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.row_norm_fwd");
        assert!(rep.attrs.iter().any(|(k, v)| k == "residual" && *v == AttrVal::Str("add".into())));
        assert_eq!(rep.operands.len(), 3, "[x, w, branch]");
        assert_eq!(rep.operands[0].value, Some(x));
        assert_eq!(rep.operands[1].value, Some(w));
        assert_eq!(rep.operands[2].value, Some(branch));
        assert_eq!(rep.results.len(), 3, "[y, stream, stat0]");
        assert_eq!(rep.results[1].value, Some(sum), "escaping sum must bind p_stream");
        compile_admitted_replacement(target, rep);

        // 2b. Narrowed F32 Add (BF16 x + F32 branch -> BF16 sum) + downstream epilogue hook on y.
        let mut g2 = Graph::default();
        let x2 = add_param(&mut g2, 0, Shape::new(FusionDtype::Bf16, [1024, 2048]));
        let br_f32 = add_param(&mut g2, 1, Shape::new(FusionDtype::F32, [1024, 2048]));
        let w2 = add_param(&mut g2, 2, Shape::new(FusionDtype::Bf16, [2048]));
        let scale = add_param(&mut g2, 3, Shape::new(FusionDtype::Bf16, [2048]));
        let xf = add_node(&mut g2, Op::Convert, vec![x2], vec![Shape::new(FusionDtype::F32, [1024, 2048])])[0];
        let add_f = add_node(&mut g2, Op::Binary(BinaryOp::Add), vec![xf, br_f32], vec![Shape::new(FusionDtype::F32, [1024, 2048])])[0];
        let sum2 = add_node(&mut g2, Op::Convert, vec![add_f], vec![Shape::new(FusionDtype::Bf16, [1024, 2048])])[0];
        let norm2 = add_node(
            &mut g2,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![sum2, w2],
            vec![
                Shape::new(FusionDtype::Bf16, [1024, 2048]),
                Shape::new(FusionDtype::F32, [1024]),
            ],
        );
        let sc_b = add_node(&mut g2, Op::Broadcast { dims: vec![1] }, vec![scale], vec![Shape::new(FusionDtype::Bf16, [1024, 2048])])[0];
        let y_scaled = add_node(&mut g2, Op::Binary(BinaryOp::Mul), vec![norm2[0], sc_b], vec![Shape::new(FusionDtype::Bf16, [1024, 2048])])[0];
        g2.outputs = vec![y_scaled, norm2[1]];

        let plan2 = rewrite_graph_admitted(&g2, target, &opts).expect("admit mixed add + hook");
        assert_eq!(plan2.replacements.len(), 1);
        let rep2 = &plan2.replacements[0];
        assert!(rep2.attrs.iter().any(|(k, v)| k == "residual" && *v == AttrVal::Str("add".into())));
        assert!(rep2.attrs.iter().any(|(k, _)| k == "hook"));
        assert_eq!(rep2.operands.len(), 4, "[x, w, branch_f32, ep_scale]");
        assert_eq!(rep2.operands[2].dtype, FusionDtype::F32);
        assert!(rep2.results[1].value.is_none(), "private sum should use auxiliary stream");
        compile_admitted_replacement(target, rep2);

        // 2c. Pre-norm Add -> row_norm_fwd -> Dot (`[1024, 2048] x [2048, n_cols]`):
        //     - With `fuse_row_hooks=false`, declining the split leaves a standalone `Add` launch,
        //       so `rms_split_fusion` absorbs Add into `residual="add", epilogue="stats_only"` and
        //       feeds `p_stream` directly into the hooked `rime.gemm`.
        //     - With default `fuse_row_hooks=true`, `rms_split_fusion` compares honestly against
        //       `Plain+Add` (not `Plain + standalone Add`) so CM02 declines on B300 where losing
        //       TMA outweighs saving 4 MiB of `y`, letting `row_hook_fusion` absorb Add into
        //       `rime.row_norm_fwd(residual="add")` while preserving the unhooked TMA `Dot`.
        let build_add_norm_dot = |n_cols: u64| {
            let mut g = Graph::default();
            let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [1024, 2048]));
            let br = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [1024, 2048]));
            let nw = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [2048]));
            let gw = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [2048, n_cols]));
            let sum = add_node(
                &mut g,
                Op::Binary(BinaryOp::Add),
                vec![x, br],
                vec![Shape::new(FusionDtype::Bf16, [1024, 2048])],
            )[0];
            let norm = add_node(
                &mut g,
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("eps".into(), AttrVal::F64(1e-6)),
                    ],
                },
                vec![sum, nw],
                vec![
                    Shape::new(FusionDtype::Bf16, [1024, 2048]),
                    Shape::new(FusionDtype::F32, [1024]),
                ],
            );
            let dot = add_node(
                &mut g,
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![norm[0], gw],
                vec![Shape::new(FusionDtype::Bf16, [1024, n_cols])],
            )[0];
            g.outputs = vec![dot, sum, norm[1]];
            (g, sum)
        };
        let (g3, sum3) = build_add_norm_dot(256);
        let opts_no_row_hooks = RewriteOptions { fuse_row_hooks: false, ..opts.clone() };
        let plan3_split = rime_xla::fusion_wire::rewrite_graph_admitted_standalone_with(
            &g3, target, &RewriteOptions { use_cost_gate: false, ..opts_no_row_hooks }, |_, _| true,
        )
            .expect("admit split norm + residual add when row_hook_fusion is disabled");
        assert_eq!(plan3_split.replacements.len(), 2);
        let norm_rep = plan3_split.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").unwrap();
        let gemm_rep = plan3_split.replacements.iter().find(|r| r.composite_name == "rime.gemm").unwrap();
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "residual" && *v == AttrVal::Str("add".into())));
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
        assert_eq!(norm_rep.results[0].value, Some(sum3));
        assert_eq!(gemm_rep.operands[0].value, Some(sum3));
        compile_native(target, norm_rep);
        compile_native(target, gemm_rep);

        for n_cols in [256u64, 2048u64] {
            let (g3_honest, sum3_honest) = build_add_norm_dot(n_cols);
            let plan3_honest = rewrite_graph_admitted(&g3_honest, target, &opts)
                .expect("honest Plain+Add baseline keeps unhooked TMA dot");
            let mut norms = plan3_honest.replacements.iter().filter(|rep| rep.composite_name == "rime.row_norm_fwd");
            let keep_norm = norms.next().expect("the residual add is absorbed by the norm");
            assert!(norms.next().is_none());
            for product in plan3_honest.replacements.iter().filter(|rep| rep.composite_name != "rime.row_norm_fwd") {
                assert_eq!(product.composite_name, "rime.gemm");
                assert!(!product.attrs.iter().any(|(k, _)| k == "prologue_a"),
                    "n_cols={n_cols}: materialized norm must keep a bare TMA product");
                let launches = compile_admitted_replacement(target, product);
                assert!(launches.iter().any(|l| l.tma_descriptors.iter().any(|d| !d.is_result && d.buffer_index == 0)));
            }
            assert!(keep_norm.attrs.iter().any(|(k, v)| k == "residual" && *v == AttrVal::Str("add".into())));
            assert!(!keep_norm.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
            assert_eq!(keep_norm.results[1].value, Some(sum3_honest));
            compile_admitted_replacement(target, keep_norm);
        }

        // 2d. Negative guards: `has_total=true`, cycle (`gate` depends on `sum`), and private
        //     elementwise branch (`Mul(a, b)`) under cost gate must NOT absorb Add.
        let mut g_neg = Graph::default();
        let xn = add_param(&mut g_neg, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let bn = add_param(&mut g_neg, 1, Shape::new(FusionDtype::Bf16, [256, 512]));
        let wn = add_param(&mut g_neg, 2, Shape::new(FusionDtype::Bf16, [512]));
        let tot = add_param(&mut g_neg, 3, Shape::new(FusionDtype::F32, [256]));
        // Guard 1: has_total=true
        let s_tot = add_node(&mut g_neg, Op::Binary(BinaryOp::Add), vec![xn, bn], vec![Shape::new(FusionDtype::Bf16, [256, 512])])[0];
        let n_tot = add_node(
            &mut g_neg,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_total".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![s_tot, wn, tot],
            vec![Shape::new(FusionDtype::Bf16, [256, 512]), Shape::new(FusionDtype::F32, [256])],
        );
        // Guard 2: cycle through gate depending on sum
        let s_cyc = add_node(&mut g_neg, Op::Binary(BinaryOp::Add), vec![xn, bn], vec![Shape::new(FusionDtype::Bf16, [256, 512])])[0];
        let gate_dep = add_node(&mut g_neg, Op::Unary(UnaryOp::Neg), vec![s_cyc], vec![Shape::new(FusionDtype::Bf16, [256, 512])])[0];
        let n_cyc = add_node(
            &mut g_neg,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("gate_form".into(), AttrVal::Str("gate_after".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![s_cyc, wn, gate_dep],
            vec![Shape::new(FusionDtype::Bf16, [256, 512]), Shape::new(FusionDtype::F32, [256])],
        );
        // Guard 3: private elementwise branch (severed_cnt > 0) declined under cost gate
        let priv_br = add_node(&mut g_neg, Op::Binary(BinaryOp::Mul), vec![xn, bn], vec![Shape::new(FusionDtype::Bf16, [256, 512])])[0];
        let s_priv = add_node(&mut g_neg, Op::Binary(BinaryOp::Add), vec![xn, priv_br], vec![Shape::new(FusionDtype::Bf16, [256, 512])])[0];
        let n_priv = add_node(
            &mut g_neg,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![s_priv, wn],
            vec![Shape::new(FusionDtype::Bf16, [256, 512]), Shape::new(FusionDtype::F32, [256])],
        );
        // Guard 4: mistyped residual attribute (`I64(1)`) must NOT be treated as absent/overwritten.
        let s_bad = add_node(&mut g_neg, Op::Binary(BinaryOp::Add), vec![xn, bn], vec![Shape::new(FusionDtype::Bf16, [256, 512])])[0];
        let n_bad = add_node(
            &mut g_neg,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("residual".into(), AttrVal::I64(1)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![s_bad, wn],
            vec![Shape::new(FusionDtype::Bf16, [256, 512]), Shape::new(FusionDtype::F32, [256])],
        );
        g_neg.outputs = vec![n_tot[0], n_cyc[0], n_priv[0], n_bad[0]];
        let plan_neg = rewrite_graph_admitted(&g_neg, target, &opts).expect("negative residual add guards");
        assert!(plan_neg.replacements.is_empty(), "none of the guarded norms should fuse: {:?}", plan_neg.replacements);
    }

    // 3. Existing pre-prologued `rime.gemm` + column-factorized dead residual Add, plus
    //    `rime.grouped_gmm(gather_mode="gathered_rows", first=true)` epilogue, plus `scatter=true` guard.
    {
        let mut pb = HookBuilder::new(1);
        let l0 = pb.lane(0).unwrap();
        let q = pb.constant(0.25).unwrap();
        let scaled = pb.binary(HookBin::Mul, l0, q).unwrap();
        let act = pb.unary(HookUn::Silu, scaled).unwrap();
        pb.output(act, HookDt::Bf16).unwrap();
        let silu_pro = pb.finish().unwrap().canonical();

        // 3a. Existing `rime.gemm(prologue_a=silu(x/4))` -> Reshape([1024, 4, 2048]) -> Add(dead res)
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [1024, 320]));
        let w = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [8192, 320]));
        let res = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [1024, 4, 2048]));
        let gemm = add_node(
            &mut g,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("prologue_a".into(), AttrVal::Str(silu_pro.clone())),
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                ],
            },
            vec![a, w],
            vec![Shape::new(FusionDtype::Bf16, [1024, 8192])],
        )[0];
        let g4 = add_node(&mut g, Op::Reshape, vec![gemm], vec![Shape::new(FusionDtype::Bf16, [1024, 4, 2048])])[0];
        let out = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![g4, res], vec![Shape::new(FusionDtype::Bf16, [1024, 4, 2048])])[0];
        g.outputs = vec![out];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit pre-prologued gemm epilogue");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.gemm");
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook" || k == "accumulate"));
        assert_eq!(rep.operands.len(), 3);
        assert_eq!(rep.operands[2].value, Some(res));
        compile_admitted_replacement(target, rep);

        // 3b. Existing `rime.grouped_gmm(gather_mode="gathered_rows", first=true)` + bias Add ->
        //     epilogue side inserted strictly BEFORE trailing `first` operand.
        let mut gg = Graph::default();
        let ga = add_param(&mut gg, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let gw = add_param(&mut gg, 1, Shape::new(FusionDtype::Bf16, [8, 512, 512]));
        let goff = add_param(&mut gg, 2, Shape::new(FusionDtype::S32, [5]));
        let ggath = add_param(&mut gg, 3, Shape::new(FusionDtype::S32, [512]));
        let gfirst = add_param(&mut gg, 4, Shape::new(FusionDtype::S32, [1]));
        let gbias = add_param(&mut gg, 5, Shape::new(FusionDtype::Bf16, [512]));
        let gmm = add_node(
            &mut gg,
            Op::Composite {
                name: "rime.grouped_gmm".into(),
                version: 1,
                attrs: vec![
                    ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                    ("first".into(), AttrVal::Bool(true)),
                ],
            },
            vec![ga, gw, goff, ggath, gfirst],
            vec![Shape::new(FusionDtype::Bf16, [512, 512])],
        )[0];
        let gb_b = add_node(&mut gg, Op::Broadcast { dims: vec![1] }, vec![gbias], vec![Shape::new(FusionDtype::Bf16, [512, 512])])[0];
        let gout = add_node(&mut gg, Op::Binary(BinaryOp::Add), vec![gmm, gb_b], vec![Shape::new(FusionDtype::Bf16, [512, 512])])[0];
        gg.outputs = vec![gout];

        let gplan = rewrite_graph_admitted(&gg, target, &opts).expect("admit gathered+first gmm epilogue");
        assert_eq!(gplan.replacements.len(), 1);
        let grep = &gplan.replacements[0];
        assert_eq!(grep.composite_name, "rime.grouped_gmm");
        assert_eq!(grep.operands.len(), 6);
        assert_eq!(grep.operands[4].value, Some(gbias), "epilogue side must precede first");
        assert_eq!(grep.operands[5].value, Some(gfirst), "first must remain last operand");
        compile_admitted_replacement(target, grep);

        // 3c. Negative guard: `scatter=true` must NOT absorb post-scatter epilogue.
        let mut gs = Graph::default();
        let sa = add_param(&mut gs, 0, Shape::new(FusionDtype::Bf16, [512, 512]));
        let sw = add_param(&mut gs, 1, Shape::new(FusionDtype::Bf16, [4, 512, 512]));
        let soff = add_param(&mut gs, 2, Shape::new(FusionDtype::S32, [5]));
        let sidx = add_param(&mut gs, 3, Shape::new(FusionDtype::S32, [512]));
        let sres = add_param(&mut gs, 4, Shape::new(FusionDtype::Bf16, [512, 512]));
        let sgmm = add_node(
            &mut gs,
            Op::Composite {
                name: "rime.grouped_gmm".into(),
                version: 1,
                attrs: vec![("scatter".into(), AttrVal::Bool(true))],
            },
            vec![sa, sw, soff, sidx],
            vec![Shape::new(FusionDtype::Bf16, [512, 512])],
        )[0];
        let sout = add_node(&mut gs, Op::Binary(BinaryOp::Add), vec![sgmm, sres], vec![Shape::new(FusionDtype::Bf16, [512, 512])])[0];
        gs.outputs = vec![sout];
        let splan = rewrite_graph_admitted(&gs, target, &opts).expect("scatter guard");
        assert!(splan.replacements.is_empty(), "scatter=true must not absorb post-scatter epilogue");
    }

    // 4. Multi-consumer shared `Op::Transpose`, `b_parts=2` dual-transpose, and coordinate-free
    //    `prologue_b` transpose unwrapping (plus escape & coordinate-dependent negative guards).
    {
        // 4a. Shared `t = Transpose(W)` feeding TWO `rime.gemm` consumers (one also absorbing an
        //     epilogue in `product_fusion`, one unclaimed `rime.gemm`).
        let mut g = Graph::default();
        let a1 = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [1024, 320]));
        let a2 = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [1024, 320]));
        let w = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [320, 8192]));
        let res1 = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [1024, 8192]));
        let wt = add_node(&mut g, Op::Transpose { perm: vec![1, 0] }, vec![w], vec![Shape::new(FusionDtype::Bf16, [8192, 320])])[0];
        let g1 = add_node(
            &mut g,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("b_layout".into(), AttrVal::Str("nk".into()))],
            },
            vec![a1, wt],
            vec![Shape::new(FusionDtype::Bf16, [1024, 8192])],
        )[0];
        let g1_add = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![g1, res1], vec![Shape::new(FusionDtype::Bf16, [1024, 8192])])[0];
        let g2 = add_node(
            &mut g,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                    ("epilogue".into(), AttrVal::Str("silu".into())),
                ],
            },
            vec![a2, wt],
            vec![Shape::new(FusionDtype::Bf16, [1024, 8192])],
        )[0];
        g.outputs = vec![g1_add, g2];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("admit multi-consumer weight transpose");
        assert_eq!(plan.replacements.len(), 2);
        for rep in &plan.replacements {
            assert_eq!(rep.operands[1].value, Some(w), "both consumers must bind untransposed W");
            assert!(rep.attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("kn".into())));
            compile_admitted_replacement(target, rep);
        }

        // 4b. Escaping shared transpose must NOT unwrap when a non-GEMM/output reader still needs it.
        g.outputs.push(wt);
        let plan_esc = rewrite_graph_admitted(&g, target, &opts).expect("escaping transpose stays");
        assert!(
            plan_esc.replacements.iter().all(|r| r.operands[1].value == Some(wt)),
            "escaping transpose must not be unwrapped"
        );

        // 4c. `b_parts = 2` SwiGLU GEMM with two distinct private weight transposes.
        let mut gp = Graph::default();
        let pa = add_param(&mut gp, 0, Shape::new(FusionDtype::Bf16, [512, 512]));
        let wg = add_param(&mut gp, 1, Shape::new(FusionDtype::Bf16, [512, 1024]));
        let wu = add_param(&mut gp, 2, Shape::new(FusionDtype::Bf16, [512, 1024]));
        let wgt = add_node(&mut gp, Op::Transpose { perm: vec![1, 0] }, vec![wg], vec![Shape::new(FusionDtype::Bf16, [1024, 512])])[0];
        let wut = add_node(&mut gp, Op::Transpose { perm: vec![1, 0] }, vec![wu], vec![Shape::new(FusionDtype::Bf16, [1024, 512])])[0];
        let sw_gemm = add_node(
            &mut gp,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("epilogue".into(), AttrVal::Str("swiglu_packed".into())),
                    ("b_parts".into(), AttrVal::I64(2)),
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                ],
            },
            vec![pa, wgt, wut],
            vec![Shape::new(FusionDtype::Bf16, [512, 1024])],
        )[0];
        gp.outputs = vec![sw_gemm];
        let pplan = rewrite_graph_admitted(&gp, target, &opts).expect("admit b_parts=2 dual transpose");
        assert_eq!(pplan.replacements.len(), 1);
        assert_eq!(pplan.replacements[0].operands[1].value, Some(wg));
        assert_eq!(pplan.replacements[0].operands[2].value, Some(wu));
        assert!(pplan.replacements[0].attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("kn".into())));
        compile_admitted_replacement(target, &pplan.replacements[0]);

        // 4d. Coordinate-free `prologue_b` (`Convert(F32 -> Bf16)`) on transposed F32 master weight.
        let mut gf = Graph::default();
        let fa = add_param(&mut gf, 0, Shape::new(FusionDtype::Bf16, [512, 512]));
        let fw = add_param(&mut gf, 1, Shape::new(FusionDtype::F32, [1024, 512]));
        let fwt = add_node(&mut gf, Op::Transpose { perm: vec![1, 0] }, vec![fw], vec![Shape::new(FusionDtype::F32, [512, 1024])])[0];
        let fw_bf = add_node(&mut gf, Op::Convert, vec![fwt], vec![Shape::new(FusionDtype::Bf16, [512, 1024])])[0];
        let fdot = add_node(
            &mut gf,
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![fa, fw_bf],
            vec![Shape::new(FusionDtype::Bf16, [512, 1024])],
        )[0];
        gf.outputs = vec![fdot];
        let fplan = rewrite_graph_admitted(&gf, target, &opts).expect("admit f32 master transpose+cast");
        assert_eq!(fplan.replacements.len(), 1);
        assert_eq!(fplan.replacements[0].operands[1].value, Some(fw));
        assert!(fplan.replacements[0].attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("nk".into())));
        assert!(fplan.replacements[0].attrs.iter().any(|(k, _)| k == "prologue_b"));
        compile_admitted_replacement(target, &fplan.replacements[0]);

        // 4e. Invalid explicit `inplace_side=99` must NOT be stripped when flipping `b_layout`;
        //     the transpose unwrap declines so contract validation still rejects `inplace_side=99`.
        let mut hb = HookBuilder::new(1);
        let l0 = hb.lane(0).unwrap();
        let s0 = hb.side(HookDt::Bf16, rime_ptx::codegen::hooks::Index::ELEMENT).unwrap();
        let added = hb.binary(HookBin::Add, l0, s0).unwrap();
        hb.output(added, HookDt::Bf16).unwrap();
        let add_hook = hb.finish().unwrap().canonical();
        let mut g_bad_side = Graph::default();
        let ba = add_param(&mut g_bad_side, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
        let bw = add_param(&mut g_bad_side, 1, Shape::new(FusionDtype::Bf16, [256, 256]));
        let bres = add_param(&mut g_bad_side, 2, Shape::new(FusionDtype::Bf16, [256, 256]));
        let bwt = add_node(&mut g_bad_side, Op::Transpose { perm: vec![1, 0] }, vec![bw], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        let bg = add_node(
            &mut g_bad_side,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                    ("hook".into(), AttrVal::Str(add_hook)),
                    ("inplace_side".into(), AttrVal::I64(99)),
                ],
            },
            vec![ba, bwt, bres],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        )[0];
        g_bad_side.outputs = vec![bg];
        let bad_side_res = rewrite_graph_admitted(&g_bad_side, target, &opts);
        assert!(
            matches!(bad_side_res, Err(rime_xla::XlaError::InvalidContract { .. })),
            "invalid inplace_side=99 must surface InvalidContract rather than being stripped: {bad_side_res:?}"
        );

        // 4f. Conflicting native accumulator alias: `gemm(A, transpose(W), W, accumulate=true,
        //     inplace=true)` must decline so `W` is never overwritten in place, while the paired
        //     positive control with distinct `acc != W` is admitted and compiles cleanly; also
        //     exercise `b_parts=2` dual-transpose conflict + positive control under admissive
        //     `rewrite_graph` (since Stage 4's planner independently rejects `swiglu_packed +
        //     accumulate=true`).
        let mut g_acc_alias = Graph::default();
        let aa = add_param(&mut g_acc_alias, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
        let aw = add_param(&mut g_acc_alias, 1, Shape::new(FusionDtype::Bf16, [256, 256]));
        let acc_other = add_param(&mut g_acc_alias, 2, Shape::new(FusionDtype::Bf16, [256, 256]));
        let awt = add_node(&mut g_acc_alias, Op::Transpose { perm: vec![1, 0] }, vec![aw], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        let ag_ok = add_node(
            &mut g_acc_alias,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                    ("accumulate".into(), AttrVal::Bool(true)),
                    ("inplace".into(), AttrVal::Bool(true)),
                ],
            },
            vec![aa, awt, acc_other],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        )[0];
        g_acc_alias.outputs = vec![ag_ok];
        let acc_ok_plan = rewrite_graph_admitted(&g_acc_alias, target, &opts)
            .expect("distinct accumulator positive control");
        assert_eq!(acc_ok_plan.replacements.len(), 1);
        assert_eq!(acc_ok_plan.replacements[0].operands[1].value, Some(aw));
        compile_admitted_replacement(target, &acc_ok_plan.replacements[0]);

        let mut g_acc_conflict = Graph::default();
        let ca = add_param(&mut g_acc_conflict, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
        let cw = add_param(&mut g_acc_conflict, 1, Shape::new(FusionDtype::Bf16, [256, 256]));
        let cwt = add_node(&mut g_acc_conflict, Op::Transpose { perm: vec![1, 0] }, vec![cw], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        let cg = add_node(
            &mut g_acc_conflict,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                    ("accumulate".into(), AttrVal::Bool(true)),
                    ("inplace".into(), AttrVal::Bool(true)),
                ],
            },
            vec![ca, cwt, cw],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        )[0];
        g_acc_conflict.outputs = vec![cg];
        let acc_alias_plan = rewrite_graph_admitted(&g_acc_conflict, target, &opts)
            .expect("conflicting native accumulator alias must decline");
        assert!(acc_alias_plan.replacements.is_empty());

        let sm103 = rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm103a)
            .expect("sm103 facts");
        for (alias_w0, expect_rewrites) in [(false, 1usize), (true, 0usize)] {
            let mut gd = Graph::default();
            let da = add_param(&mut gd, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
            let dw0 = add_param(&mut gd, 1, Shape::new(FusionDtype::Bf16, [256, 256]));
            let dw1 = add_param(&mut gd, 2, Shape::new(FusionDtype::Bf16, [256, 256]));
            let dacc = add_param(&mut gd, 3, Shape::new(FusionDtype::Bf16, [256, 256]));
            let dw0t = add_node(&mut gd, Op::Transpose { perm: vec![1, 0] }, vec![dw0], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
            let dw1t = add_node(&mut gd, Op::Transpose { perm: vec![1, 0] }, vec![dw1], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
            let acc_op = if alias_w0 { dw0 } else { dacc };
            let dg = add_node(
                &mut gd,
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("epilogue".into(), AttrVal::Str("swiglu_packed".into())),
                        ("b_parts".into(), AttrVal::I64(2)),
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("accumulate".into(), AttrVal::Bool(true)),
                        ("inplace".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![da, dw0t, dw1t, acc_op],
                vec![Shape::new(FusionDtype::Bf16, [256, 256])],
            )[0];
            gd.outputs = vec![dg];
            let dplan = rime_fusion::rewrite_graph(&gd, sm103, &opts);
            assert_eq!(dplan.replacements.len(), expect_rewrites, "alias_w0={alias_w0}");
        }
    }
}

fn add_grouped_gmm(
    g: &mut Graph,
    attrs: Vec<(String, AttrVal)>,
    ops: Vec<ValueId>,
    m: u64,
    n: u64,
) -> ValueId {
    add_node(
        g,
        Op::Composite { name: "rime.grouped_gmm".into(), version: 1, attrs },
        ops,
        vec![Shape::new(FusionDtype::Bf16, [m, n])],
    )[0]
}

fn add_swiglu_composite(g: &mut Graph, layout: &str, ops: Vec<ValueId>, m: u64, n: u64) -> ValueId {
    add_node(
        g,
        Op::Composite {
            name: "rime.swiglu".into(),
            version: 1,
            attrs: vec![("layout".into(), AttrVal::Str(layout.into()))],
        },
        ops,
        vec![Shape::new(FusionDtype::Bf16, [m, n])],
    )[0]
}

#[test]
fn weight_only_and_gathered_grouped_gmm_swiglu_bparts2_fusion_e2e() {
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions::default();
    let add_raw_swiglu = |g: &mut Graph, gate: ValueId, up: ValueId, m: u64, n: u64| {
        let gf = add_node(g, Op::Convert, vec![gate], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
        let uf = add_node(g, Op::Convert, vec![up], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
        let silu = add_node(g, Op::Unary(UnaryOp::Silu), vec![gf], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
        let prod = add_node(g, Op::Binary(BinaryOp::Mul), vec![silu, uf], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
        add_node(g, Op::Convert, vec![prod], vec![Shape::new(FusionDtype::Bf16, [m, n])])[0]
    };

    let build_nvfp4_gathered_apart = |sfb_u_dt: FusionDtype,
                                      distinct_gather: bool,
                                      distinct_first: bool,
                                      scatter: bool| {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [128, 512]));
        let wg = add_param(&mut g, 1, Shape::new(FusionDtype::U8, [8, 256, 256]));
        let wu = add_param(&mut g, 2, Shape::new(FusionDtype::U8, [8, 256, 256]));
        let off = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [5]));
        let sfbg = add_param(&mut g, 4, Shape::new(FusionDtype::F8E4M3Fn, [8, 256, 32]));
        let sfbu = add_param(&mut g, 5, Shape::new(sfb_u_dt, [8, 256, 32]));
        let gath0 = add_param(&mut g, 6, Shape::new(FusionDtype::S32, [256]));
        let first0 = add_param(&mut g, 7, Shape::new(FusionDtype::S32, [1]));
        let mut attrs = vec![
            ("scale_mode".into(), AttrVal::Str("nvfp4_w".into())),
            ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
            ("first".into(), AttrVal::Bool(true)),
        ];
        let mut g_ops = vec![a, wg, off, sfbg, gath0, first0];
        let mut u_ops = vec![
            a,
            wu,
            off,
            sfbu,
            if distinct_gather {
                add_param(&mut g, 8, Shape::new(FusionDtype::S32, [256]))
            } else {
                gath0
            },
            if distinct_first {
                add_param(&mut g, 9, Shape::new(FusionDtype::S32, [1]))
            } else {
                first0
            },
        ];
        if scatter {
            let scat = add_param(&mut g, 10, Shape::new(FusionDtype::S32, [256]));
            attrs.push(("scatter".into(), AttrVal::Bool(true)));
            g_ops.push(scat);
            u_ops.push(scat);
        }
        let gate = add_grouped_gmm(&mut g, attrs.clone(), g_ops, 256, 256);
        let up = add_grouped_gmm(&mut g, attrs, u_ops, 256, 256);
        let sw = add_swiglu_composite(&mut g, "apart", vec![gate, up], 256, 256);
        g.outputs = vec![sw];
        (g, [a, wg, wu, off, sfbg, sfbu, gath0, first0])
    };

    // 1. Split (`b_parts=2`) weight-only NVFP4 `rime.grouped_gmm` with `gather_mode="gathered_rows"`
    //    and `first=true` feeding `rime.swiglu(layout="apart")` -> single fused `b_parts=2` launch.
    {
        let (g, expected_ops) = build_nvfp4_gathered_apart(FusionDtype::F8E4M3Fn, false, false, false);
        let plan = rewrite_graph_admitted(&g, target, &opts)
            .expect("admit b_parts=2 weight_only_nvfp4 gathered+first swiglu");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "scale_mode" && *v == AttrVal::Str("nvfp4_w".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "gather_mode" && *v == AttrVal::Str("gathered_rows".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "first" && *v == AttrVal::Bool(true)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "round_pre_act" && *v == AttrVal::Bool(true)));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            expected_ops.into_iter().map(Some).collect::<Vec<_>>()
        );
        assert_eq!(rep.operands[0].composite_dims, vec![128, 512]);
        compile_admitted_replacement(target, rep);
    }

    // 2. Split (`b_parts=2`) weight-only MXFP8 `rime.grouped_gmm` feeding raw `silu(gate) * up`.
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let wg = add_param(&mut g, 1, Shape::new(FusionDtype::F8E4M3Fn, [4, 256, 512]));
        let wu = add_param(&mut g, 2, Shape::new(FusionDtype::F8E4M3Fn, [4, 256, 512]));
        let off = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [5]));
        let sfbg = add_param(&mut g, 4, Shape::new(FusionDtype::F8E8M0Fnu, [4, 256, 16]));
        let sfbu = add_param(&mut g, 5, Shape::new(FusionDtype::F8E8M0Fnu, [4, 256, 16]));
        let attrs = vec![("scale_mode".into(), AttrVal::Str("mxfp8_w".into()))];
        let gate = add_grouped_gmm(&mut g, attrs.clone(), vec![a, wg, off, sfbg], 256, 256);
        let up = add_grouped_gmm(&mut g, attrs, vec![a, wu, off, sfbu], 256, 256);
        let out = add_raw_swiglu(&mut g, gate, up, 256, 256);
        g.outputs = vec![out];

        let plan = rewrite_graph_admitted(&g, target, &opts)
            .expect("admit b_parts=2 weight_only_mxfp8 raw swiglu");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "scale_mode" && *v == AttrVal::Str("mxfp8_w".into())));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "round_pre_act"));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(a), Some(wg), Some(wu), Some(off), Some(sfbg), Some(sfbu)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 3. Packed (`b_parts=1`) weight-only NVFP4 `rime.grouped_gmm` + explicit `rime.swiglu(layout="packed")`
    //    AND raw packed `silu(slice0) * slice1`.
    for raw_packed in [false, true] {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let w = add_param(&mut g, 1, Shape::new(FusionDtype::U8, [4, 512, 256]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
        let sfb = add_param(&mut g, 3, Shape::new(FusionDtype::F8E4M3Fn, [4, 512, 32]));
        let gmm = add_grouped_gmm(&mut g, vec![("scale_mode".into(), AttrVal::Str("nvfp4_w".into()))], vec![a, w, off, sfb], 256, 512);
        let out = if raw_packed {
            let s0 = add_node(&mut g, Op::Slice { starts: vec![0, 0], limits: vec![256, 256], strides: vec![1, 1] }, vec![gmm], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
            let s1 = add_node(&mut g, Op::Slice { starts: vec![0, 256], limits: vec![256, 512], strides: vec![1, 1] }, vec![gmm], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
            add_raw_swiglu(&mut g, s0, s1, 256, 256)
        } else {
            add_swiglu_composite(&mut g, "packed", vec![gmm], 256, 256)
        };
        g.outputs = vec![out];

        let plan = rewrite_graph_admitted(&g, target, &opts)
            .expect("admit packed weight_only_nvfp4 swiglu");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "scale_mode" && *v == AttrVal::Str("nvfp4_w".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
        if raw_packed {
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
            assert!(!rep.attrs.iter().any(|(k, _)| k == "round_pre_act"));
        } else {
            assert!(rep.attrs.iter().any(|(k, v)| k == "round_pre_act" && *v == AttrVal::Bool(true)));
        }
        compile_admitted_replacement(target, rep);
    }

    // 4. Negative guards:
    //    4a. Direct matcher checks via `rime_fusion::rewrite_graph` with `use_cost_gate=false` and
    //        unconditional admission so invalid contracts cannot silently disappear behind cost or
    //        Stage 4 admission filtering (paired with a positive control on the exact same harness).
    let sm103 = rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm103a)
        .expect("sm103 facts");
    let no_cost = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
    let build_contract_case = |extra_attr: Option<(&str, AttrVal)>,
                               off_dt: FusionDtype,
                               bank: u64,
                               k: u64| {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [128, k]));
        let wg = add_param(&mut g, 1, Shape::new(FusionDtype::U8, [bank, 256, k / 2]));
        let wu = add_param(&mut g, 2, Shape::new(FusionDtype::U8, [bank, 256, k / 2]));
        let off = add_param(&mut g, 3, Shape::new(off_dt, [5]));
        let sfbg = add_param(&mut g, 4, Shape::new(FusionDtype::F8E4M3Fn, [bank, 256, k / 16]));
        let sfbu = add_param(&mut g, 5, Shape::new(FusionDtype::F8E4M3Fn, [bank, 256, k / 16]));
        let first = add_param(&mut g, 6, Shape::new(FusionDtype::S32, [1]));
        let mut attrs = vec![
            ("scale_mode".into(), AttrVal::Str("nvfp4_w".into())),
            ("first".into(), AttrVal::Bool(true)),
        ];
        if let Some((ek, ev)) = extra_attr {
            attrs.push((ek.into(), ev));
        }
        let gate = add_grouped_gmm(&mut g, attrs.clone(), vec![a, wg, off, sfbg, first], 128, 256);
        let up = add_grouped_gmm(&mut g, attrs, vec![a, wu, off, sfbu, first], 128, 256);
        let sw = add_swiglu_composite(&mut g, "apart", vec![gate, up], 128, 256);
        g.outputs = vec![sw];
        g
    };
    let pos_g = build_contract_case(None, FusionDtype::S32, 8, 512);
    let pos_plan = rime_fusion::rewrite_graph(&pos_g, sm103, &no_cost);
    assert_eq!(pos_plan.replacements.len(), 1, "positive control must fuse without cost/admit");
    for (label, extra_attr, off_dt, bank, k) in [
        ("mismatched explicit output_dtype=f32", Some(("output_dtype", AttrVal::Str("f32".into()))), FusionDtype::S32, 8, 512),
        ("unknown explicit output_dtype=bogus", Some(("output_dtype", AttrVal::Str("bogus".into()))), FusionDtype::S32, 8, 512),
        ("duplicate scale_mode attr", Some(("scale_mode", AttrVal::Str("nvfp4_w".into()))), FusionDtype::S32, 8, 512),
        ("duplicate first attr", Some(("first", AttrVal::Bool(true))), FusionDtype::S32, 8, 512),
        ("non-S32 offsets", None, FusionDtype::S64, 8, 512),
        ("first=true bank < groups", None, FusionDtype::S32, 2, 512),
        ("weight-only K=16 not multiple of 32", None, FusionDtype::S32, 8, 16),
    ] {
        let g = build_contract_case(extra_attr, off_dt, bank, k);
        let plan = rime_fusion::rewrite_graph(&g, sm103, &no_cost);
        assert!(plan.replacements.is_empty(), "{label}: unexpected {:?}", plan.replacements);
    }

    //    4b. Admitted negative guards: mismatched scale_mode/sfb dtype/gather/first, `scatter=true`,
    //        and pre-Blackwell `sm_90a` declining `b_parts=2` weight-only.
    let assert_declined = |g: &Graph, tgt: DeviceTarget, label: &str| {
        let plan = rewrite_graph_admitted(g, tgt, &opts).expect(label);
        assert!(plan.replacements.is_empty(), "{label}: unexpected {:?}", plan.replacements);
    };
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let wg_fp4 = add_param(&mut g, 1, Shape::new(FusionDtype::U8, [4, 256, 256]));
        let wu_fp8 = add_param(&mut g, 2, Shape::new(FusionDtype::F8E4M3Fn, [4, 256, 512]));
        let off = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [5]));
        let sfbg = add_param(&mut g, 4, Shape::new(FusionDtype::F8E4M3Fn, [4, 256, 32]));
        let sfbu = add_param(&mut g, 5, Shape::new(FusionDtype::F8E8M0Fnu, [4, 256, 16]));
        let gate = add_grouped_gmm(&mut g, vec![("scale_mode".into(), AttrVal::Str("nvfp4_w".into()))], vec![a, wg_fp4, off, sfbg], 256, 256);
        let up = add_grouped_gmm(&mut g, vec![("scale_mode".into(), AttrVal::Str("mxfp8_w".into()))], vec![a, wu_fp8, off, sfbu], 256, 256);
        let sw = add_swiglu_composite(&mut g, "apart", vec![gate, up], 256, 256);
        g.outputs = vec![sw];
        assert_declined(&g, target, "mismatched scale_mode");
    }
    let sm90a = DeviceTarget {
        sm_major: 9, sm_minor: 0, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 132, clock_mhz: 1980, smem_per_block_optin: 232_448,
        l2_bytes: 52_428_800, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    for (label, sfb_u_dt, distinct_gather, distinct_first, scatter, tgt) in [
        ("mismatched sfb dtype", FusionDtype::U8, false, false, false, target),
        ("mismatched gather", FusionDtype::F8E4M3Fn, true, false, false, target),
        ("mismatched first", FusionDtype::F8E4M3Fn, false, true, false, target),
        ("scatter=true", FusionDtype::F8E4M3Fn, false, false, true, target),
        ("hopper sm_90a declines b_parts=2 weight_only", FusionDtype::F8E4M3Fn, false, false, false, sm90a),
    ] {
        let (g, _) = build_nvfp4_gathered_apart(sfb_u_dt, distinct_gather, distinct_first, scatter);
        assert_declined(&g, tgt, label);
    }
}

#[test]
fn batched_dot_narrow_transpose_and_existing_product_prologue_e2e() {
    use rime_ptx::codegen::hooks::{
        Binary as HookBin, Builder as HookBuilder, Dtype as HookDt, Index as HookIdx,
    };
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions::default();
    let dot_3d = |g: &mut Graph, a: ValueId, b: ValueId, out_dims: [u64; 3], lhs_c: usize, rhs_c: usize| {
        add_node(
            g,
            Op::Dot(DotDims {
                lhs_batch: vec![0],
                rhs_batch: vec![0],
                lhs_contract: vec![lhs_c],
                rhs_contract: vec![rhs_c],
            }),
            vec![a, b],
            vec![Shape::new(FusionDtype::F32, out_dims)],
        )[0]
    };

    let batched = |g: &Graph, target, options: &RewriteOptions| {
        use rime_xla::fusion_wire::{replacement_request, rewrite_graph_admitted_standalone_with};
        use rime_xla::plan::{PlanOutcome, plan_region};
        let plan = rewrite_graph_admitted_standalone_with(g, target, options, |_, _| true)?;
        let actual = rewrite_graph_admitted(g, target, options)?;
        let [rep] = &plan.replacements[..] else { panic!("expected one legal native product") };
        let request = replacement_request(target, rep).unwrap();
        match plan_region(&request).unwrap() {
            PlanOutcome::Reference(_) => assert!(!actual.replacements.iter().any(|r|
                r.composite_name == rep.composite_name && r.replaced_nodes == rep.replaced_nodes)),
            PlanOutcome::Accepted(_) => {
                let [chosen] = &actual.replacements[..] else { panic!("expected the admitted product") };
                assert_eq!(chosen.replaced_nodes, rep.replaced_nodes);
                assert_eq!(replacement_request(target, chosen).unwrap(), request);
                return Ok(actual);
            }
            PlanOutcome::Declined(reason) => panic!("legal batched product declined: {reason}"),
        }
        Ok::<_, rime_xla::XlaError>(plan)
    };

    // 1a. Batched `Op::Dot` with private trailing-axis A/B transposes + trailing `Convert(F32 -> Bf16)`
    //     fuses into ONE `rime.batched_gemm(a_layout="km", b_layout="kn", output_dtype="bf16")`.
    {
        let mut g = Graph::default();
        let a_src = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 128, 64]));
        let b_src = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [4, 128, 96]));
        let a_tr = add_node(&mut g, Op::Transpose { perm: vec![0, 2, 1] }, vec![a_src], vec![Shape::new(FusionDtype::Bf16, [4, 64, 128])])[0];
        let b_tr = add_node(&mut g, Op::Transpose { perm: vec![0, 2, 1] }, vec![b_src], vec![Shape::new(FusionDtype::Bf16, [4, 96, 128])])[0];
        let dot = dot_3d(&mut g, a_tr, b_tr, [4, 64, 96], 2, 2);
        let conv = add_node(&mut g, Op::Convert, vec![dot], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0];
        g.outputs = vec![conv];

        let plan = batched(&g, target, &opts).expect("batched tr + narrow cast");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.batched_gemm");
        assert_eq!(rep.replaced_nodes.len(), 4);
        assert!(rep.attrs.iter().any(|(k, v)| k == "a_layout" && *v == AttrVal::Str("km".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("kn".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(a_src), Some(b_src)]);
        compile_native(target, rep);
    }

    // 1b. Symmetric batched self-dot with private transpose + trailing narrow cast -> `rime.syrk`.
    {
        let mut g = Graph::default();
        let x_src = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 128, 64]));
        let x_tr = add_node(&mut g, Op::Transpose { perm: vec![0, 2, 1] }, vec![x_src], vec![Shape::new(FusionDtype::Bf16, [4, 64, 128])])[0];
        let dot = dot_3d(&mut g, x_tr, x_tr, [4, 64, 64], 2, 2);
        let conv = add_node(&mut g, Op::Convert, vec![dot], vec![Shape::new(FusionDtype::Bf16, [4, 64, 64])])[0];
        g.outputs = vec![conv];

        let plan = batched(&g, target, &opts).expect("batched syrk tr + narrow");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.syrk");
        assert_eq!(rep.replaced_nodes.len(), 3);
        assert!(rep.attrs.iter().any(|(k, v)| k == "a_layout" && *v == AttrVal::Str("km".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(x_src)]);
        compile_native(target, rep);
    }

    // 1c & 1d. Narrowed residual `Convert_bf16(dot_f32 + Convert_f32(res_bf16))` fuses to BF16
    //          residual, while `Convert_bf16(dot_f32 + raw_res_f32)` keeps exact FP32 residual.
    for raw_f32_res in [false, true] {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 64, 128]));
        let b = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [4, 96, 128]));
        let res_param = add_param(
            &mut g,
            2,
            Shape::new(if raw_f32_res { FusionDtype::F32 } else { FusionDtype::Bf16 }, [4, 64, 96]),
        );
        let res_f32 = if raw_f32_res {
            res_param
        } else {
            add_node(&mut g, Op::Convert, vec![res_param], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0]
        };
        let dot = dot_3d(&mut g, a, b, [4, 64, 96], 2, 2);
        let add = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dot, res_f32], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
        let conv = add_node(&mut g, Op::Convert, vec![add], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0];
        g.outputs = vec![conv];

        let plan = batched(&g, target, &opts).expect("batched residual narrow");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.batched_gemm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("residual".into())));
        let want_dt = if raw_f32_res { "f32" } else { "bf16" };
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str(want_dt.into())));
        assert_eq!(rep.replaced_nodes.len(), if raw_f32_res { 2 } else { 4 });
        assert_eq!(rep.operands[2].value, Some(res_param));
        compile_native(target, rep);
    }

    // 1e. Escaping transpose on B must NOT be deleted or flip `b_layout`.
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 64, 128]));
        let b_src = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [4, 128, 96]));
        let b_tr = add_node(&mut g, Op::Transpose { perm: vec![0, 2, 1] }, vec![b_src], vec![Shape::new(FusionDtype::Bf16, [4, 96, 128])])[0];
        let dot = dot_3d(&mut g, a, b_tr, [4, 64, 96], 2, 2);
        g.outputs = vec![dot, b_tr];
        let plan = batched(&g, target, &opts).expect("escaping batched transpose");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.operands[1].value, Some(b_tr));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "b_layout"));
    }

    // 1f. Batched `Bias` + `BiasResidualAdd` (narrowed BF16) + dead-intermediate `Bias` in-place
    //     `accumulate=true, inplace=true` compile cleanly through Stage 4 with exact `output_aliases`.
    {
        for (mode, expect_ep, expect_alias) in [
            ("bias_bf16", "bias", None),
            ("bias_res_bf16", "bias_residual", None),
            ("bias_inplace_acc", "bias", Some(3u32)),
        ] {
            let mut g = Graph::default();
            let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 64, 128]));
            let b = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [4, 96, 128]));
            let bias = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [4, 96]));
            let bbc = add_node(&mut g, Op::Broadcast { dims: vec![0, 2] }, vec![bias], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
            let dot = dot_3d(&mut g, a, b, [4, 64, 96], 2, 2);
            let biased = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dot, bbc], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
            let out = match mode {
                "bias_bf16" => add_node(&mut g, Op::Convert, vec![biased], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0],
                "bias_res_bf16" => {
                    let res = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [4, 64, 96]));
                    let rw = add_node(&mut g, Op::Convert, vec![res], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![biased, rw], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    add_node(&mut g, Op::Convert, vec![sum], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0]
                }
                "bias_inplace_acc" => {
                    let p3 = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [4, 64, 96]));
                    let dead = add_node(&mut g, Op::Unary(UnaryOp::Neg), vec![p3], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0];
                    let rw = add_node(&mut g, Op::Convert, vec![dead], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![biased, rw], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    add_node(&mut g, Op::Convert, vec![sum], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0]
                }
                _ => unreachable!(),
            };
            g.outputs = vec![out];
            let plan = batched(&g, target, &opts).expect(mode);
            let [rep] = &plan.replacements[..] else { panic!("{mode}: expected 1 replacement") };
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str(expect_ep.into())));
            assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
            let planned = rime_xla::fusion_wire::plan_replacement_for(
                target, rep, rime_xla::fusion_wire::FusionMode::Standalone,
            ).unwrap().unwrap();
            assert_eq!(
                planned.output_aliases,
                expect_alias.map_or_else(Vec::new, |op| vec![rime_xla::wire::OutputAlias { result_index: 0, operand_index: op }])
            );
            compile_native(target, rep);
        }
    }

    // 1g. Batched activations (`UnaryOp::Silu` + dead in-place `accumulate`, `Gelu`, `ReluSq`)
    //     and `rime.syrk` (`accumulate=true` out-of-place & dead in-place) all admit and compile.
    {
        for (mode, expect_ep) in [("silu_acc", "silu"), ("gelu", "gelu"), ("relu_sq", "relu_sq")] {
            let mut g = Graph::default();
            let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 64, 128]));
            let b = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [4, 96, 128]));
            let dot = dot_3d(&mut g, a, b, [4, 64, 96], 2, 2);
            let out = match mode {
                "silu_acc" => {
                    let act = add_node(&mut g, Op::Unary(UnaryOp::Silu), vec![dot], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    let p2 = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [4, 64, 96]));
                    let dead = add_node(&mut g, Op::Unary(UnaryOp::Neg), vec![p2], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0];
                    let acc_f32 = add_node(&mut g, Op::Convert, vec![dead], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![act, acc_f32], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    add_node(&mut g, Op::Convert, vec![sum], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0]
                }
                "gelu" => {
                    let act = add_node(&mut g, Op::Unary(UnaryOp::GeluTanh), vec![dot], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    add_node(&mut g, Op::Convert, vec![act], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0]
                }
                "relu_sq" => {
                    let c0 = add_node(&mut g, Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
                    let z = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![c0], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    let relu = add_node(&mut g, Op::Binary(BinaryOp::Max), vec![dot, z], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    let sq = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![relu, relu], vec![Shape::new(FusionDtype::F32, [4, 64, 96])])[0];
                    add_node(&mut g, Op::Convert, vec![sq], vec![Shape::new(FusionDtype::Bf16, [4, 64, 96])])[0]
                }
                _ => unreachable!(),
            };
            g.outputs = vec![out];
            let plan = batched(&g, target, &opts).expect(mode);
            let [rep] = &plan.replacements[..] else { panic!("{mode}: expected 1 replacement") };
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str(expect_ep.into())));
            let planned = rime_xla::fusion_wire::plan_replacement_for(
                target, rep, rime_xla::fusion_wire::FusionMode::Standalone,
            ).unwrap().unwrap();
            if mode == "silu_acc" {
                assert_eq!(planned.output_aliases, vec![rime_xla::wire::OutputAlias { result_index: 0, operand_index: 2 }]);
            } else {
                assert!(planned.output_aliases.is_empty());
            }
            compile_native(target, rep);
        }

        for dead_acc in [false, true] {
            let mut g = Graph::default();
            let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 64, 128]));
            let p1 = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [4, 64, 64]));
            let acc_bf = if dead_acc {
                add_node(&mut g, Op::Unary(UnaryOp::Neg), vec![p1], vec![Shape::new(FusionDtype::Bf16, [4, 64, 64])])[0]
            } else {
                p1
            };
            let dot = dot_3d(&mut g, x, x, [4, 64, 64], 2, 2);
            let acc_f32 = add_node(&mut g, Op::Convert, vec![acc_bf], vec![Shape::new(FusionDtype::F32, [4, 64, 64])])[0];
            let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dot, acc_f32], vec![Shape::new(FusionDtype::F32, [4, 64, 64])])[0];
            let out = add_node(&mut g, Op::Convert, vec![sum], vec![Shape::new(FusionDtype::Bf16, [4, 64, 64])])[0];
            g.outputs = vec![out];
            let plan = batched(&g, target, &opts).expect("syrk accumulate");
            let [rep] = &plan.replacements[..] else { panic!("syrk accumulate: expected 1 replacement") };
            assert_eq!(rep.composite_name, "rime.syrk");
            assert!(rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
            assert_eq!(rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)), dead_acc);
            let planned = rime_xla::fusion_wire::plan_replacement_for(
                target, rep, rime_xla::fusion_wire::FusionMode::Standalone,
            ).unwrap().unwrap();
            assert_eq!(
                planned.output_aliases,
                if dead_acc { vec![rime_xla::wire::OutputAlias { result_index: 0, operand_index: 1 }] } else { Vec::new() }
            );
            compile_native(target, rep);
        }
    }

    // 2a. Existing `rime.grouped_gmm(gather_mode="gathered_rows", first=true, epilogue="swiglu")`
    //     absorbs FP32->BF16 weight cast into `prologue_b` while preserving `swiglu`, `gather`, `first`.
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [64, 512]));
        let w_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [32, 1024, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [17]));
        let gath = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [64]));
        let first = add_param(&mut g, 4, Shape::new(FusionDtype::S32, [1]));
        let w_bf16 = add_node(&mut g, Op::Convert, vec![w_f32], vec![Shape::new(FusionDtype::Bf16, [32, 1024, 512])])[0];
        let gmm = add_grouped_gmm(
            &mut g,
            vec![
                ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                ("first".into(), AttrVal::Bool(true)),
                ("epilogue".into(), AttrVal::Str("swiglu".into())),
            ],
            vec![a, w_bf16, off, gath, first],
            64,
            512,
        );
        g.outputs = vec![gmm];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("existing gmm swiglu prologue_b");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(a), Some(w_f32), Some(off), Some(gath), Some(first)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 2b. Existing `rime.grouped_gmm(scatter=true)` absorbs FP32->BF16 weight cast (`prologue_b`)
    //     while still declining post-scatter epilogue fusion on the trailing residual add.
    {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [64, 512]));
        let w_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [16, 512, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [17]));
        let scat = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [64]));
        let res = add_param(&mut g, 4, Shape::new(FusionDtype::Bf16, [64, 512]));
        let w_bf16 = add_node(&mut g, Op::Convert, vec![w_f32], vec![Shape::new(FusionDtype::Bf16, [16, 512, 512])])[0];
        let gmm = add_grouped_gmm(
            &mut g,
            vec![("scatter".into(), AttrVal::Bool(true))],
            vec![a, w_bf16, off, scat],
            64,
            512,
        );
        let add = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![gmm, res], vec![Shape::new(FusionDtype::Bf16, [64, 512])])[0];
        g.outputs = vec![add];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("scatter prologue_b only");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert!(rep.attrs.iter().any(|(k, v)| k == "scatter" && *v == AttrVal::Bool(true)));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "hook"));
        assert_eq!(rep.results[0].value, Some(gmm));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(a), Some(w_f32), Some(off), Some(scat)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 2c. Existing `rime.grouped_gmm` with FP32 `A`, pre-existing `prologue_a` carrying a real side
    //     buffer (`scale[512]`), and `first=true` absorbs BOTH `prologue_b` AND epilogue `res` in
    //     exact ABI operand order `[A_f32, W_f32, off, gath, res (ep), scale (pro_a), first]`.
    {
        let mut g = Graph::default();
        let a_f32 = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [64, 512]));
        let w_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [32, 512, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [17]));
        let gath = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [64]));
        let scale = add_param(&mut g, 4, Shape::new(FusionDtype::Bf16, [512]));
        let first = add_param(&mut g, 5, Shape::new(FusionDtype::S32, [1]));
        let res = add_param(&mut g, 6, Shape::new(FusionDtype::Bf16, [64, 512]));
        let w_bf16 = add_node(&mut g, Op::Convert, vec![w_f32], vec![Shape::new(FusionDtype::Bf16, [32, 512, 512])])[0];
        let mut pb = HookBuilder::new(1);
        let l0 = pb.lane(0).unwrap();
        let s0 = pb.side(HookDt::Bf16, HookIdx::COL).unwrap();
        let prod = pb.binary(HookBin::Mul, l0, s0).unwrap();
        pb.output(prod, HookDt::Bf16).unwrap();
        let scaled_pro = pb.finish().unwrap().canonical();
        let gmm = add_grouped_gmm(
            &mut g,
            vec![
                ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                ("prologue_a".into(), AttrVal::Str(scaled_pro)),
                ("first".into(), AttrVal::Bool(true)),
            ],
            vec![a_f32, w_bf16, off, gath, scale, first],
            64,
            512,
        );
        let add = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![gmm, res], vec![Shape::new(FusionDtype::Bf16, [64, 512])])[0];
        g.outputs = vec![add, res];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("existing prologue_a side + prologue_b + epi");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(a_f32), Some(w_f32), Some(off), Some(gath), Some(res), Some(scale), Some(first)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 2d. Positive A-only `b_parts=2` + B-cast-retained control: `b_parts=2` `grouped_gmm` absorbs
    //     `prologue_a` (`A = Convert(A_f32 -> Bf16)`) while keeping `W0_bf16` and declining `prologue_b`.
    {
        let mut g = Graph::default();
        let a_f32 = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [64, 512]));
        let w0_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [16, 512, 512]));
        let w1 = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [16, 512, 512]));
        let off = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [17]));
        let a_bf16 = add_node(&mut g, Op::Convert, vec![a_f32], vec![Shape::new(FusionDtype::Bf16, [64, 512])])[0];
        let w0_bf16 = add_node(&mut g, Op::Convert, vec![w0_f32], vec![Shape::new(FusionDtype::Bf16, [16, 512, 512])])[0];
        let gmm = add_grouped_gmm(
            &mut g,
            vec![
                ("b_parts".into(), AttrVal::I64(2)),
                ("epilogue".into(), AttrVal::Str("swiglu".into())),
            ],
            vec![a_bf16, w0_bf16, w1, off],
            64,
            512,
        );
        g.outputs = vec![gmm];
        let no_cost = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let plan = rewrite_graph_admitted(&g, target, &no_cost).expect("b_parts=2 absorbs prologue_a only");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert_eq!(rep.operands[0].value, Some(a_f32));
        assert_eq!(rep.operands[1].value, Some(w0_bf16));
        compile_admitted_replacement(target, rep);
    }

    // 2e. Live-input alias guard paired with native-accumulate positive control:
    //     F32 `acc` -> `Convert_BF16(acc)` -> F32-output `grouped_gmm` + F32 dead residual.
    //     Distinct dead `res` admits native `accumulate=true, inplace=true`; aliasing `res == acc`
    //     declines BOTH native `accumulate`/`inplace` AND hook `inplace_side` (non-aliasing hook).
    for alias_input in [false, true] {
        let mut g = Graph::default();
        let acc = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [64, 512]));
        let w = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [16, 512, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [17]));
        let gath = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [64]));
        let add_rhs = if alias_input {
            acc
        } else {
            add_param(&mut g, 4, Shape::new(FusionDtype::F32, [64, 512]))
        };
        let a_bf = add_node(&mut g, Op::Convert, vec![acc], vec![Shape::new(FusionDtype::Bf16, [64, 512])])[0];
        let gmm = add_node(
            &mut g,
            Op::Composite {
                name: "rime.grouped_gmm".into(),
                version: 1,
                attrs: vec![("gather_mode".into(), AttrVal::Str("gathered_rows".into()))],
            },
            vec![a_bf, w, off, gath],
            vec![Shape::new(FusionDtype::F32, [64, 512])],
        )[0];
        let out = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![gmm, add_rhs], vec![Shape::new(FusionDtype::F32, [64, 512])])[0];
        g.outputs = vec![out];

        let no_cost = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let plan = rewrite_graph_admitted(&g, target, &no_cost).expect("f32 gmm(cast(acc), W) + rhs");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert_eq!(rep.operands[0].value, Some(acc));
        if alias_input {
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
            assert!(!rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
            assert!(!rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)));
            assert!(!rep.attrs.iter().any(|(k, _)| k == "inplace_side"));
        } else {
            assert!(rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)));
            assert!(!rep.attrs.iter().any(|(k, _)| k == "hook"));
        }
        compile_admitted_replacement(target, rep);
    }

    // 2f. Direct ungated `rime_fusion::rewrite_graph(..., use_cost_gate=false)` contract guards for
    //     `try_fuse_existing_product` and `reuse_add_operand` (paired with positive control).
    {
        let sm103 = rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm103a)
            .expect("sm103 facts");
        let no_cost = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let build_gathered_scatter = |gather_dt: FusionDtype,
                                      omit_scatter_op: bool,
                                      extra_op: bool,
                                      missing_col_scale: bool| {
            let mut g = Graph::default();
            let a = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [64, 512]));
            let w_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [16, 512, 512]));
            let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [17]));
            let gath = add_param(&mut g, 3, Shape::new(gather_dt, [64]));
            let w_bf16 = add_node(&mut g, Op::Convert, vec![w_f32], vec![Shape::new(FusionDtype::Bf16, [16, 512, 512])])[0];
            let mut attrs = vec![
                ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                ("scatter".into(), AttrVal::Bool(true)),
            ];
            let mut ops = vec![a, w_bf16, off, gath];
            if missing_col_scale {
                attrs.push(("has_b_column_scales".into(), AttrVal::Bool(true)));
            }
            if !omit_scatter_op {
                ops.push(add_param(&mut g, 4, Shape::new(FusionDtype::S32, [64])));
            }
            if extra_op {
                ops.push(add_param(&mut g, 5, Shape::new(FusionDtype::S32, [64])));
            }
            let gmm = add_grouped_gmm(&mut g, attrs, ops, 64, 512);
            g.outputs = vec![gmm];
            g
        };
        let pos = rime_fusion::rewrite_graph(
            &build_gathered_scatter(FusionDtype::S32, false, false, false),
            sm103,
            &no_cost,
        );
        assert_eq!(pos.replacements.len(), 1, "valid gathered+scatter control must fuse");
        for (label, g_dt, omit_scat, extra, miss_cs) in [
            ("overlapping gather+scatter 4-op slot", FusionDtype::S32, true, false, false),
            ("extra trailing operand", FusionDtype::S32, false, true, false),
            ("non-S32 gather operand", FusionDtype::F32, false, false, false),
            ("missing has_b_column_scales operand", FusionDtype::S32, false, false, true),
        ] {
            let plan = rime_fusion::rewrite_graph(
                &build_gathered_scatter(g_dt, omit_scat, extra, miss_cs),
                sm103,
                &no_cost,
            );
            assert!(plan.replacements.is_empty(), "{label}: unexpected {:?}", plan.replacements);
        }

        // Duplicate conflicting `hook` attrs must not be silently normalized by `reuse_add_operand`.
        let mut pb = HookBuilder::new(1);
        let l0 = pb.lane(0).unwrap();
        let s0 = pb.side(HookDt::Bf16, HookIdx::ELEMENT).unwrap();
        let sum = pb.binary(HookBin::Add, l0, s0).unwrap();
        pb.output(sum, HookDt::Bf16).unwrap();
        let add_hook = pb.finish().unwrap().canonical();
        let mut g_dup = Graph::default();
        let a = add_param(&mut g_dup, 0, Shape::new(FusionDtype::Bf16, [64, 512]));
        let w = add_param(&mut g_dup, 1, Shape::new(FusionDtype::Bf16, [512, 512]));
        let acc = add_param(&mut g_dup, 2, Shape::new(FusionDtype::Bf16, [64, 512]));
        let out = add_node(
            &mut g_dup,
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("hook".into(), AttrVal::Str(add_hook)),
                    ("hook".into(), AttrVal::Str("invalid".into())),
                ],
            },
            vec![a, w, acc],
            vec![Shape::new(FusionDtype::Bf16, [64, 512])],
        )[0];
        g_dup.outputs = vec![out];
        let dup_plan = rime_fusion::rewrite_graph(&g_dup, sm103, &no_cost);
        assert!(dup_plan.replacements.is_empty(), "duplicate hook attrs must not rewrite: {:?}", dup_plan.replacements);
    }
}

#[test]
fn rms_split_gathered_banked_grouped_gmm_swiglu_e2e() {
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions::default();
    let add_rms_reshaped = |g: &mut Graph, x: ValueId, w: ValueId, b: u64, s: u64, k: u64| {
        let rms = add_node(
            g,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![x, w],
            vec![
                Shape::new(FusionDtype::Bf16, [b, s, k]),
                Shape::new(FusionDtype::F32, [b, s]),
            ],
        );
        let y2d = add_node(g, Op::Reshape, vec![rms[0]], vec![Shape::new(FusionDtype::Bf16, [b * s, k])])[0];
        (y2d, rms[1])
    };
    fn split_pair<'a>(
        reps: &'a [rime_fusion::ir::Replacement],
        label: &str,
    ) -> (&'a rime_fusion::ir::Replacement, &'a rime_fusion::ir::Replacement) {
        let norm_rep = reps
            .iter()
            .find(|r| r.composite_name == "rime.row_norm_fwd")
            .unwrap_or_else(|| panic!("{label}: expected stats_only row_norm_fwd: {reps:?}"));
        let gmm_rep = reps
            .iter()
            .find(|r| r.composite_name == "rime.grouped_gmm")
            .unwrap_or_else(|| panic!("{label}: expected fused grouped_gmm: {reps:?}"));
        (norm_rep, gmm_rep)
    }

    // 1. EP-shaped rank-3 `row_norm_fwd` (`[4, 1024, 2048]` -> `Reshape([4096, 2048])`) feeding
    //    two unscaled gathered+banked `grouped_gmm` (`M_tok = 256` local routed tokens) ->
    //    `rime.swiglu(layout="apart")` wins under default CM02 `use_cost_gate=true` (`stats_only`
    //    + ONE `b_parts=2` `prologue_a` launch with `operands[0].composite_dims == [4096, 2048]`,
    //    distinct from both `x.dims[0]=4` and `M_tok=256`). Also verifies `M_tok > M_src`
    //    (`[2, 512, 2048]` -> `M_tok=1536`) binds `[1024, 2048]` cleanly under `use_cost_gate=false`
    //    while CM02 (`use_cost_gate=true`) retains Blackwell `a_gather4` TMA.
    for (b, s, m_tok, run_opts, expect_split) in [
        (4u64, 1024u64, 256u64, opts.clone(), true),
        (2, 512, 1536, RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() }, true),
        (2, 512, 1536, opts.clone(), false),
    ] {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [b, s, 2048]));
        let rw = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2048]));
        let wg = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [8, 256, 2048]));
        let wu = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [8, 256, 2048]));
        let off = add_param(&mut g, 4, Shape::new(FusionDtype::S32, [5]));
        let gath = add_param(&mut g, 5, Shape::new(FusionDtype::S32, [m_tok]));
        let first = add_param(&mut g, 6, Shape::new(FusionDtype::S32, [1]));
        let (y2d, msq) = add_rms_reshaped(&mut g, x, rw, b, s, 2048);
        let gmm_attrs = vec![
            ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
            ("first".into(), AttrVal::Bool(true)),
        ];
        let gate = add_grouped_gmm(&mut g, gmm_attrs.clone(), vec![y2d, wg, off, gath, first], m_tok, 256);
        let up = add_grouped_gmm(&mut g, gmm_attrs, vec![y2d, wu, off, gath, first], m_tok, 256);
        let sw = add_swiglu_composite(&mut g, "apart", vec![gate, up], m_tok, 256);
        g.outputs = vec![sw, msq];

        let plan = rewrite_graph_admitted(&g, target, &run_opts)
            .expect("rms_split gathered+banked b_parts=2 swiglu");
        if expect_split {
            let (norm_rep, gmm_rep) = split_pair(&plan.replacements, "b_parts=2 swiglu");
            assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
            assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
            assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
            assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "round_pre_act" && *v == AttrVal::Bool(true)));
            assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "gather_mode" && *v == AttrVal::Str("gathered_rows".into())));
            assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "first" && *v == AttrVal::Bool(true)));
            assert!(gmm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
            assert_eq!(
                gmm_rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                vec![Some(x), Some(wg), Some(wu), Some(off), Some(gath), Some(msq), Some(rw), Some(first)]
            );
            assert_eq!(gmm_rep.operands[0].composite_dims, vec![b * s, 2048]);
            compile_admitted_replacement(target, norm_rep);
            compile_admitted_replacement(target, gmm_rep);
        } else {
            assert!(!plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"));
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
            let launches = compile_admitted_replacement(target, rep);
            let a_tma = launches[0]
                .tma_descriptors
                .iter()
                .find(|d| !d.is_result && d.buffer_index == 0)
                .expect("expected Blackwell a_gather4 TMA descriptor on operand 0");
            assert_eq!(a_tma.box_dims[1], 1, "expected 1-row a_gather4 TMA box on operand 0: {a_tma:?}");
        }
    }

    // 2. Single `row_norm_fwd` (`[4, 1024, 2048]`) -> unscaled gathered+banked `grouped_gmm`
    //    (`M_tok = 256`) + trailing residual Add -> `stats_only` + ONE hooked `prologue_a` launch.
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 1024, 2048]));
        let rw = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2048]));
        let w = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [8, 256, 2048]));
        let off = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [5]));
        let gath = add_param(&mut g, 4, Shape::new(FusionDtype::S32, [256]));
        let first = add_param(&mut g, 5, Shape::new(FusionDtype::S32, [1]));
        let res = add_param(&mut g, 6, Shape::new(FusionDtype::Bf16, [256, 256]));
        let (y2d, msq) = add_rms_reshaped(&mut g, x, rw, 4, 1024, 2048);
        let gmm = add_grouped_gmm(
            &mut g,
            vec![
                ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                ("first".into(), AttrVal::Bool(true)),
            ],
            vec![y2d, w, off, gath, first],
            256,
            256,
        );
        let out = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![gmm, res], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        g.outputs = vec![out, msq, res];

        let plan = rewrite_graph_admitted(&g, target, &opts)
            .expect("rms_split gathered+banked gmm + epilogue");
        let (norm_rep, gmm_rep) = split_pair(&plan.replacements, "single gmm + epilogue");
        assert!(gmm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(gmm_rep.attrs.iter().any(|(k, _)| k == "hook"));
        assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "gather_mode" && *v == AttrVal::Str("gathered_rows".into())));
        assert!(gmm_rep.attrs.iter().any(|(k, v)| k == "first" && *v == AttrVal::Bool(true)));
        assert_eq!(
            gmm_rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(x), Some(w), Some(off), Some(gath), Some(res), Some(msq), Some(rw), Some(first)]
        );
        assert_eq!(gmm_rep.operands[0].composite_dims, vec![4096, 2048]);
        compile_admitted_replacement(target, norm_rep);
        compile_admitted_replacement(target, gmm_rep);
    }

    // 3. Cross-pass guard: weight-only NVFP4 gathered `grouped_gmm`s feeding `swiglu(apart)` after
    //    `row_norm_fwd` must NOT split `row_norm_fwd` into `prologue_a`, while still fusing into
    //    ONE `b_parts=2` weight-only SwiGLU launch via `boundary_fusion`.
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 1024, 2048]));
        let rw = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2048]));
        let wg = add_param(&mut g, 2, Shape::new(FusionDtype::U8, [8, 256, 1024]));
        let wu = add_param(&mut g, 3, Shape::new(FusionDtype::U8, [8, 256, 1024]));
        let off = add_param(&mut g, 4, Shape::new(FusionDtype::S32, [5]));
        let sfbg = add_param(&mut g, 5, Shape::new(FusionDtype::F8E4M3Fn, [8, 256, 128]));
        let sfbu = add_param(&mut g, 6, Shape::new(FusionDtype::F8E4M3Fn, [8, 256, 128]));
        let gath = add_param(&mut g, 7, Shape::new(FusionDtype::S32, [256]));
        let first = add_param(&mut g, 8, Shape::new(FusionDtype::S32, [1]));
        let (y2d, msq) = add_rms_reshaped(&mut g, x, rw, 4, 1024, 2048);
        let gmm_attrs = vec![
            ("scale_mode".into(), AttrVal::Str("nvfp4_w".into())),
            ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
            ("first".into(), AttrVal::Bool(true)),
        ];
        let gate = add_grouped_gmm(&mut g, gmm_attrs.clone(), vec![y2d, wg, off, sfbg, gath, first], 256, 256);
        let up = add_grouped_gmm(&mut g, gmm_attrs, vec![y2d, wu, off, sfbu, gath, first], 256, 256);
        let sw = add_swiglu_composite(&mut g, "apart", vec![gate, up], 256, 256);
        g.outputs = vec![sw, msq];

        let plan = rewrite_graph_admitted(&g, target, &opts)
            .expect("weight_only skips rms_split but keeps b_parts=2 swiglu");
        assert!(!plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"));
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "scale_mode" && *v == AttrVal::Str("nvfp4_w".into())));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        compile_admitted_replacement(target, rep);
    }

    // 4. Explicit dense `deterministic=true` survives RMS split + B-transpose/epilogue fusion
    //    even with global `opts.deterministic=false` (verified under an ungated control so every
    //    fusion step must fire), while duplicate dense `deterministic=[true, false]` and
    //    dense-only `deterministic=false` on `rime.grouped_gmm` are declined rather than
    //    fallen through or laundered.
    {
        let ungated = RewriteOptions { use_cost_gate: false, ..opts.clone() };
        let build_det_graph = |gemm_attrs: Vec<(String, AttrVal)>| {
            let mut g = Graph::default();
            let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [4, 256, 512]));
            let rw = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [512]));
            let w = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [256, 512]));
            let res = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [1024, 256]));
            let (y2d, msq) = add_rms_reshaped(&mut g, x, rw, 4, 256, 512);
            let wt = add_node(
                &mut g,
                Op::Transpose { perm: vec![1, 0] },
                vec![w],
                vec![Shape::new(FusionDtype::Bf16, [512, 256])],
            )[0];
            let gemm = add_node(
                &mut g,
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: gemm_attrs },
                vec![y2d, wt],
                vec![Shape::new(FusionDtype::Bf16, [1024, 256])],
            )[0];
            let out = add_node(
                &mut g,
                Op::Binary(BinaryOp::Add),
                vec![gemm, res],
                vec![Shape::new(FusionDtype::Bf16, [1024, 256])],
            )[0];
            g.outputs = vec![out, msq, res];
            (g, x, rw, w, res, msq, out)
        };
        let (g, x, rw, w, res, msq, out) = build_det_graph(vec![
            ("b_layout".into(), AttrVal::Str("kn".into())),
            ("deterministic".into(), AttrVal::Bool(true)),
        ]);
        let plan = rewrite_graph_admitted(&g, target, &ungated)
            .expect("explicit deterministic=true dense gemm must fuse cleanly");
        assert_eq!(
            plan.replacements.len(),
            2,
            "expected stats_only row_norm_fwd + fused rime.gemm: {:?}",
            plan.replacements,
        );
        let norm_rep = plan
            .replacements
            .iter()
            .find(|r| r.composite_name == "rime.row_norm_fwd")
            .expect("expected stats_only rime.row_norm_fwd");
        assert!(
            norm_rep
                .attrs
                .iter()
                .any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())),
            "row_norm_fwd must split to stats_only: {:?}",
            norm_rep.attrs,
        );
        let gemm_rep = plan
            .replacements
            .iter()
            .find(|r| r.composite_name == "rime.gemm")
            .expect("expected fused rime.gemm");
        assert!(
            gemm_rep.attrs.iter().any(|(k, v)| k == "deterministic" && *v == AttrVal::Bool(true)),
            "fused dense gemm must preserve deterministic=true: {:?}",
            gemm_rep.attrs,
        );
        assert!(
            gemm_rep.attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("nk".into())),
            "fused dense gemm must unwrap B transpose to nk: {:?}",
            gemm_rep.attrs,
        );
        assert!(
            gemm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"),
            "fused dense gemm must absorb RMS prologue_a: {:?}",
            gemm_rep.attrs,
        );
        assert!(
            gemm_rep.attrs.iter().any(|(k, _)| k == "hook"),
            "fused dense gemm must absorb residual Add epilogue hook: {:?}",
            gemm_rep.attrs,
        );
        assert_eq!(
            gemm_rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(x), Some(w), Some(res), Some(msq), Some(rw)],
            "fused dense gemm operand bindings mismatch",
        );
        assert_eq!(
            gemm_rep.results.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(out)],
            "fused dense gemm result binding mismatch",
        );
        compile_admitted_replacement(target, norm_rep);
        compile_admitted_replacement(target, gemm_rep);

        let (g_dup, ..) = build_det_graph(vec![
            ("b_layout".into(), AttrVal::Str("kn".into())),
            ("deterministic".into(), AttrVal::Bool(true)),
            ("deterministic".into(), AttrVal::Bool(false)),
        ]);
        let dup_plan = rewrite_graph_admitted(&g_dup, target, &ungated).unwrap();
        assert!(
            dup_plan.replacements.is_empty(),
            "duplicate deterministic=[true, false] must decline rather than fall through: {:?}",
            dup_plan.replacements,
        );

        let mut g_bad = Graph::default();
        let gx = add_param(&mut g_bad, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let gw = add_param(&mut g_bad, 1, Shape::new(FusionDtype::Bf16, [4, 256, 512]));
        let goff = add_param(&mut g_bad, 2, Shape::new(FusionDtype::S32, [5]));
        let gres = add_param(&mut g_bad, 3, Shape::new(FusionDtype::Bf16, [256, 256]));
        let ggmm = add_grouped_gmm(
            &mut g_bad,
            vec![("deterministic".into(), AttrVal::Bool(false))],
            vec![gx, gw, goff],
            256,
            256,
        );
        let gout = add_node(
            &mut g_bad,
            Op::Binary(BinaryOp::Add),
            vec![ggmm, gres],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        )[0];
        g_bad.outputs = vec![gout, gres];
        let bad_plan = rewrite_graph_admitted(&g_bad, target, &ungated).unwrap();
        assert!(
            bad_plan.replacements.is_empty(),
            "grouped_gmm carrying dense-only deterministic=false must not be laundered: {:?}",
            bad_plan.replacements,
        );
    }
}

fn mul_side_bf16_hook(idx: rime_ptx::codegen::hooks::Index) -> String {
    use rime_ptx::codegen::hooks::{Binary as HookBin, Builder as HookBuilder, Dtype as HookDt};
    let mut pb = HookBuilder::new(1);
    let l0 = pb.lane(0).unwrap();
    let s0 = pb.side(HookDt::Bf16, idx).unwrap();
    let prod = pb.binary(HookBin::Mul, l0, s0).unwrap();
    pb.output(prod, HookDt::Bf16).unwrap();
    pb.finish().unwrap().canonical()
}

#[test]
fn grouped_tgmm_prologues_and_scaled_epilogue_e2e() {
    use rime_ptx::codegen::hooks::Index as HookIdx;
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let no_cost = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
    let add_tgmm = |g: &mut Graph,
                    attrs: Vec<(String, AttrVal)>,
                    ops: Vec<ValueId>,
                    dt: FusionDtype,
                    out_dims: [u64; 3]| {
        add_node(
            g,
            Op::Composite { name: "rime.grouped_tgmm".into(), version: 1, attrs },
            ops,
            vec![Shape::new(dt, out_dims)],
        )[0]
    };

    let pro_b_col_scale = mul_side_bf16_hook(HookIdx::COL);
    let build_step128_tgmm = |x_dt: FusionDtype| {
        let mut g = Graph::default();
        let dy = add_param(&mut g, 0, Shape::new(FusionDtype::F8E4M3Fn, [256, 256]));
        let x = add_param(&mut g, 1, Shape::new(x_dt, [256, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
        let sfa = add_param(&mut g, 3, Shape::new(FusionDtype::F32, [2, 256]));
        let sfb = add_param(&mut g, 4, Shape::new(FusionDtype::F32, [2, 512]));
        let acc = add_param(&mut g, 5, Shape::new(FusionDtype::F32, [4, 256, 512]));
        let dw = add_tgmm(
            &mut g,
            vec![("scale_mode".into(), AttrVal::Str("step128".into()))],
            vec![dy, x, off, sfa, sfb],
            FusionDtype::F32,
            [4, 256, 512],
        );
        let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dw, acc], vec![Shape::new(FusionDtype::F32, [4, 256, 512])])[0];
        g.outputs = vec![sum];
        (g, [dy, x, off, sfa, sfb, acc])
    };

    let build_pre_pro_b_tgmm = |side_shape: Shape| {
        let mut g = Graph::default();
        let dy_f32 = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [256, 256]));
        let x_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [256, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
        let side = add_param(&mut g, 3, side_shape);
        let dy_bf = add_node(&mut g, Op::Convert, vec![dy_f32], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        let dw = add_tgmm(
            &mut g,
            vec![("prologue_b".into(), AttrVal::Str(pro_b_col_scale.clone()))],
            vec![dy_bf, x_f32, off, side],
            FusionDtype::Bf16,
            [4, 256, 512],
        );
        g.outputs = vec![dw];
        (g, [dy_f32, x_f32, off, side, dw])
    };

    // 1. Gathered `rime.grouped_tgmm` absorbing BOTH `prologue_a` (`Convert(dY_f32 -> Bf16)`) AND
    //    `prologue_b` (`Convert(X_f32 -> Bf16)`) + dead F32 accumulator `dW_acc += dW` into ONE
    //    native `accumulate=true, inplace=true` launch.
    {
        let mut g = Graph::default();
        let dy_f32 = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [256, 256]));
        let x_f32 = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [128, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
        let gath = add_param(&mut g, 3, Shape::new(FusionDtype::S32, [256]));
        let acc = add_param(&mut g, 4, Shape::new(FusionDtype::F32, [4, 256, 512]));
        let dy_bf = add_node(&mut g, Op::Convert, vec![dy_f32], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
        let x_bf = add_node(&mut g, Op::Convert, vec![x_f32], vec![Shape::new(FusionDtype::Bf16, [128, 512])])[0];
        let dw = add_tgmm(
            &mut g,
            vec![("gather_mode".into(), AttrVal::Str("gathered_steps".into()))],
            vec![dy_bf, x_bf, off, gath],
            FusionDtype::F32,
            [4, 256, 512],
        );
        let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dw, acc], vec![Shape::new(FusionDtype::F32, [4, 256, 512])])[0];
        g.outputs = vec![sum];

        let plan = rewrite_graph_admitted(&g, target, &no_cost)
            .expect("tgmm gathered prologue_a + prologue_b + inplace accumulate");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_tgmm");
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert!(rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(dy_f32), Some(x_f32), Some(off), Some(gath), Some(acc)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 2. Pre-existing `prologue_b` with a real `HookIdx::COL` side buffer (`scale[512]`) absorbs
    //    `prologue_a` (`dY_f32`) AND epilogue `res` in exact `[dY_f32, X_f32, off, res (ep), scale (pro_b)]` order.
    {
        let (mut g, [dy_f32, x_f32, off, scale, dw]) =
            build_pre_pro_b_tgmm(Shape::new(FusionDtype::Bf16, [512]));
        let res = add_param(&mut g, 4, Shape::new(FusionDtype::Bf16, [4, 256, 512]));
        let out = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dw, res], vec![Shape::new(FusionDtype::Bf16, [4, 256, 512])])[0];
        g.outputs = vec![out, res];

        let plan = rewrite_graph_admitted(&g, target, &no_cost)
            .expect("tgmm pre-existing prologue_b side + prologue_a + epilogue");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(dy_f32), Some(x_f32), Some(off), Some(res), Some(scale)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 3. `StepScales1x128` (`scale_mode="step128"`) `rime.grouped_tgmm` + dead F32 `dW_acc += dW` ->
    //    native in-place `accumulate=true` preserving `scale_mode="step128"` and `[dY, X, off, sfa, sfb, acc]`.
    {
        let (g, [dy, x, off, sfa, sfb, acc]) = build_step128_tgmm(FusionDtype::F8E4M3Fn);

        let plan = rewrite_graph_admitted(&g, target, &no_cost)
            .expect("tgmm step128 + inplace accumulate");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, v)| k == "scale_mode" && *v == AttrVal::Str("step128".into())));
        assert!(rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)));
        assert_eq!(
            rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(dy), Some(x), Some(off), Some(sfa), Some(sfb), Some(acc)]
        );
        compile_admitted_replacement(target, rep);
    }

    // 4. `requested_splits=2` `rime.grouped_tgmm` under default CM02 (`use_cost_gate=true`):
    //    bare, hooked epilogue, native paired accumulate, and prologue-only paths must all plan
    //    and price as 2-launch split-K pairs (`sums` + `finish`).
    {
        let cm02 = RewriteOptions::default();
        // 4a. BF16 `dw + acc` preserves BF16 rounding before add via `hook` + `inplace_side=0`
        //     on a 2-launch split-K pair (never silently turning BF16 into native pre-round accumulate).
        let mut g = Graph::default();
        let dy = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [1024, 256]));
        let x = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [1024, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
        let acc = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [4, 256, 512]));
        let dw = add_tgmm(
            &mut g,
            vec![
                ("requested_splits".into(), AttrVal::I64(2)),
                ("output_dtype".into(), AttrVal::Str("bf16".into())),
            ],
            vec![dy, x, off],
            FusionDtype::Bf16,
            [4, 256, 512],
        );
        let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dw, acc], vec![Shape::new(FusionDtype::Bf16, [4, 256, 512])])[0];
        g.outputs = vec![sum];

        let plan = rewrite_graph_admitted(&g, target, &cm02)
            .expect("requested_splits=2 BF16 tgmm + hooked inplace_side under CM02");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(2)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
        assert!(rep.attrs.iter().any(|(k, v)| k == "inplace_side" && *v == AttrVal::I64(0)));
        assert!(!rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
        assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(dy), Some(x), Some(off), Some(acc)]);
        assert_eq!(compile_admitted_replacement(target, rep).len(), 2, "BF16 split-K TGMM must emit sums + finish pair");

        // 4b. Native paired `accumulate=true, inplace=true` on `F32` dW + `has_a_tensor_scale=true`
        //     + `requested_splits=2` under CM02 (`epilogue_scales.any()` pairs both bare and acc).
        let mut ga = Graph::default();
        let dy_a = add_param(&mut ga, 0, Shape::new(FusionDtype::Bf16, [1024, 256]));
        let x_a = add_param(&mut ga, 1, Shape::new(FusionDtype::Bf16, [1024, 512]));
        let off_a = add_param(&mut ga, 2, Shape::new(FusionDtype::S32, [5]));
        let a_ts = add_param(&mut ga, 3, Shape::new(FusionDtype::F32, [1]));
        let acc_a = add_param(&mut ga, 4, Shape::new(FusionDtype::F32, [4, 256, 512]));
        let dw_a = add_tgmm(
            &mut ga,
            vec![
                ("requested_splits".into(), AttrVal::I64(2)),
                ("has_a_tensor_scale".into(), AttrVal::Bool(true)),
            ],
            vec![dy_a, x_a, off_a, a_ts],
            FusionDtype::F32,
            [4, 256, 512],
        );
        let sum_a = add_node(&mut ga, Op::Binary(BinaryOp::Add), vec![dw_a, acc_a], vec![Shape::new(FusionDtype::F32, [4, 256, 512])])[0];
        ga.outputs = vec![sum_a];

        let plan_a = rewrite_graph_admitted(&ga, target, &cm02)
            .expect("requested_splits=2 F32 scaled tgmm + native paired accumulate under CM02");
        assert_eq!(plan_a.replacements.len(), 1);
        let rep_a = &plan_a.replacements[0];
        assert!(rep_a.attrs.iter().any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(2)));
        assert!(rep_a.attrs.iter().any(|(k, v)| k == "has_a_tensor_scale" && *v == AttrVal::Bool(true)));
        assert!(rep_a.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
        assert!(rep_a.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)));
        assert_eq!(rep_a.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(dy_a), Some(x_a), Some(off_a), Some(a_ts), Some(acc_a)]);
        assert_eq!(compile_admitted_replacement(target, rep_a).len(), 2, "scaled F32 split-K TGMM accumulate must emit sums + finish pair");

        // 4c. Prologue-only (`Convert(dY_f32 -> Bf16)`) on `requested_splits=2` BF16 TGMM under CM02.
        let mut gp = Graph::default();
        let dy_f32 = add_param(&mut gp, 0, Shape::new(FusionDtype::F32, [1024, 256]));
        let x_bf = add_param(&mut gp, 1, Shape::new(FusionDtype::Bf16, [1024, 128]));
        let off_p = add_param(&mut gp, 2, Shape::new(FusionDtype::S32, [5]));
        let dy_bf = add_node(&mut gp, Op::Convert, vec![dy_f32], vec![Shape::new(FusionDtype::Bf16, [1024, 256])])[0];
        let dw_p = add_tgmm(
            &mut gp,
            vec![
                ("requested_splits".into(), AttrVal::I64(2)),
                ("output_dtype".into(), AttrVal::Str("bf16".into())),
            ],
            vec![dy_bf, x_bf, off_p],
            FusionDtype::Bf16,
            [4, 256, 128],
        );
        gp.outputs = vec![dw_p];

        let plan_p = rewrite_graph_admitted(&gp, target, &cm02)
            .expect("requested_splits=2 BF16 tgmm + prologue_a under CM02");
        assert_eq!(plan_p.replacements.len(), 1);
        let rep_p = &plan_p.replacements[0];
        assert!(rep_p.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(rep_p.attrs.iter().any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(2)));
        assert!(rep_p.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        assert_eq!(rep_p.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(dy_f32), Some(x_bf), Some(off_p)]);
        assert_eq!(compile_admitted_replacement(target, rep_p).len(), 2, "BF16 prologue-only split-K TGMM must emit sums + finish pair");
    }

    // 5. Narrowing `F32 -> F8E4M3Fn` epilogue on `rime.grouped_tgmm` emits `output_dtype="f8e4m3"`
    //    (matching `GemmOutputDType::F8E4M3::tag()`, not `"f8_e4m3fn"`), preserves non-saturating
    //    overflow inside `"hook"` (never eliding into saturating bare `output_dtype="f8e4m3"`),
    //    while non-saturating IEEE `F32 -> Bf16` still elides the redundant identity `"hook"`.
    {
        let mut g = Graph::default();
        let dy = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
        let x = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [256, 512]));
        let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
        let dw = add_tgmm(&mut g, vec![], vec![dy, x, off], FusionDtype::F32, [4, 256, 512]);
        let dw_fp8 = add_node(&mut g, Op::Convert, vec![dw], vec![Shape::new(FusionDtype::F8E4M3Fn, [4, 256, 512])])[0];
        g.outputs = vec![dw_fp8];

        let plan = rewrite_graph_admitted(&g, target, &RewriteOptions::default())
            .expect("tgmm f8e4m3 narrowing epilogue");
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("f8e4m3".into())));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"), "unclamped Convert->F8E4M3Fn must keep non-saturating hook");
        compile_admitted_replacement(target, rep);

        let mut g_bf = Graph::default();
        let dy = add_param(&mut g_bf, 0, Shape::new(FusionDtype::Bf16, [256, 256]));
        let x = add_param(&mut g_bf, 1, Shape::new(FusionDtype::Bf16, [256, 512]));
        let off = add_param(&mut g_bf, 2, Shape::new(FusionDtype::S32, [5]));
        let dw = add_tgmm(&mut g_bf, vec![], vec![dy, x, off], FusionDtype::F32, [4, 256, 512]);
        let dw_bf = add_node(&mut g_bf, Op::Convert, vec![dw], vec![Shape::new(FusionDtype::Bf16, [4, 256, 512])])[0];
        g_bf.outputs = vec![dw_bf];
        let plan_bf = rewrite_graph_admitted(&g_bf, target, &RewriteOptions::default())
            .expect("tgmm bf16 narrowing epilogue");
        assert_eq!(plan_bf.replacements.len(), 1);
        assert!(!plan_bf.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));
        compile_admitted_replacement(target, &plan_bf.replacements[0]);
    }

    // 6. Ungated `rime_fusion::rewrite_graph` contract guards (FormalKernelAbi + attr validation),
    //    each paired with its matching positive control.
    {
        let sm103 = rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm103a)
            .expect("sm103 facts");
        let build_tgmm_case = |dup_attr: bool, bad_gather_dt: bool, extra_op: bool, miss_scale: bool| {
            let mut g = Graph::default();
            let dy_f32 = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [256, 256]));
            let x = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [128, 512]));
            let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
            let gath = add_param(&mut g, 3, Shape::new(if bad_gather_dt { FusionDtype::F32 } else { FusionDtype::S32 }, [256]));
            let dy_bf = add_node(&mut g, Op::Convert, vec![dy_f32], vec![Shape::new(FusionDtype::Bf16, [256, 256])])[0];
            let mut attrs = vec![("gather_mode".into(), AttrVal::Str("gathered_steps".into()))];
            if dup_attr {
                attrs.push(("gather_mode".into(), AttrVal::Str("gathered_steps".into())));
            }
            if miss_scale {
                attrs.push(("has_a_tensor_scale".into(), AttrVal::Bool(true)));
            }
            let mut ops = vec![dy_bf, x, off, gath];
            if extra_op {
                ops.push(add_param(&mut g, 4, Shape::new(FusionDtype::S32, [256])));
            }
            let dw = add_tgmm(&mut g, attrs, ops, FusionDtype::F32, [4, 256, 512]);
            g.outputs = vec![dw];
            g
        };
        assert_eq!(
            rime_fusion::rewrite_graph(&build_tgmm_case(false, false, false, false), sm103, &no_cost).replacements.len(),
            1,
            "valid tgmm prologue_a control must fuse"
        );
        for (label, dup, bad_g, extra, miss_sc) in [
            ("duplicate gather_mode attr", true, false, false, false),
            ("non-S32 gather_steps operand", false, true, false, false),
            ("extra trailing operand", false, false, true, false),
            ("missing has_a_tensor_scale operand", false, false, false, true),
        ] {
            let plan = rime_fusion::rewrite_graph(&build_tgmm_case(dup, bad_g, extra, miss_sc), sm103, &no_cost);
            assert!(plan.replacements.is_empty(), "{label}: unexpected {:?}", plan.replacements);
        }

        // 6a. `Step128` malformed X dtype (`Bf16` vs `F8E4M3Fn`) on TGMM & malformed B dtype on dense GEMM.
        assert_eq!(rime_fusion::rewrite_graph(&build_step128_tgmm(FusionDtype::F8E4M3Fn).0, sm103, &no_cost).replacements.len(), 1);
        assert!(rime_fusion::rewrite_graph(&build_step128_tgmm(FusionDtype::Bf16).0, sm103, &no_cost).replacements.is_empty());

        let build_step128_dense = |b_dt: FusionDtype| {
            let mut g = Graph::default();
            let a = add_param(&mut g, 0, Shape::new(FusionDtype::F8E4M3Fn, [256, 256]));
            let b = add_param(&mut g, 1, Shape::new(b_dt, [512, 256]));
            let sfa = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [2, 256]));
            let sfb = add_param(&mut g, 3, Shape::new(FusionDtype::F32, [2, 512]));
            let acc = add_param(&mut g, 4, Shape::new(FusionDtype::F32, [256, 512]));
            let c = add_node(
                &mut g,
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![("scale_mode".into(), AttrVal::Str("step128".into()))] },
                vec![a, b, sfa, sfb],
                vec![Shape::new(FusionDtype::F32, [256, 512])],
            )[0];
            let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![c, acc], vec![Shape::new(FusionDtype::F32, [256, 512])])[0];
            g.outputs = vec![sum];
            g
        };
        assert_eq!(rime_fusion::rewrite_graph(&build_step128_dense(FusionDtype::F8E4M3Fn), sm103, &no_cost).replacements.len(), 1);
        assert!(rime_fusion::rewrite_graph(&build_step128_dense(FusionDtype::Bf16), sm103, &no_cost).replacements.is_empty());

        // 6b. Block-scaled `mxfp8` TGMM: valid tiled rank-4 `sfa[2, 2, 32, 16]` vs malformed rank-4 `[1, 1, 32, 16]`.
        let build_mxfp8_tgmm = |sfa_dims: [u64; 4]| {
            let mut g = Graph::default();
            let dy = add_param(&mut g, 0, Shape::new(FusionDtype::F8E4M3Fn, [256, 256]));
            let x = add_param(&mut g, 1, Shape::new(FusionDtype::F8E4M3Fn, [512, 256]));
            let off = add_param(&mut g, 2, Shape::new(FusionDtype::S32, [5]));
            let sfa = add_param(&mut g, 3, Shape::new(FusionDtype::F8E8M0Fnu, sfa_dims));
            let sfb = add_param(&mut g, 4, Shape::new(FusionDtype::F8E8M0Fnu, [4, 2, 32, 16]));
            let acc = add_param(&mut g, 5, Shape::new(FusionDtype::F32, [4, 256, 512]));
            let dw = add_tgmm(&mut g, vec![("scale_mode".into(), AttrVal::Str("mxfp8".into()))], vec![dy, x, off, sfa, sfb], FusionDtype::F32, [4, 256, 512]);
            let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![dw, acc], vec![Shape::new(FusionDtype::F32, [4, 256, 512])])[0];
            g.outputs = vec![sum];
            g
        };
        assert_eq!(rime_fusion::rewrite_graph(&build_mxfp8_tgmm([2, 2, 32, 16]), sm103, &no_cost).replacements.len(), 1);
        assert!(rime_fusion::rewrite_graph(&build_mxfp8_tgmm([1, 1, 32, 16]), sm103, &no_cost).replacements.is_empty());

        // 6c. Pre-existing `prologue_b` hook side buffer: valid `Bf16[512]` vs malformed `F32[16]`.
        assert_eq!(rime_fusion::rewrite_graph(&build_pre_pro_b_tgmm(Shape::new(FusionDtype::Bf16, [512])).0, sm103, &no_cost).replacements.len(), 1);
        assert!(rime_fusion::rewrite_graph(&build_pre_pro_b_tgmm(Shape::new(FusionDtype::F32, [16])).0, sm103, &no_cost).replacements.is_empty());
    }
}

#[test]
fn rows_gated_read_gather_row_and_channel_scan_e2e() {
    use rime_ptx::codegen::hooks::Index as HookIdx;
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let cm02 = RewriteOptions::default();

    // 1. `rime.gated_read`: contiguous backward `d_streams + d_res` -> native vectorized
    //    `has_other=true`; backward with existing `streams_prologue` side -> splices cotangent
    //    side before prologue side; forward `Convert(F32 -> Bf16)` -> `streams_prologue=`.
    {
        // 1a. Native `has_other=true` backward.
        let mut g = Graph::default();
        let up = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [128, 1024]));
        let st = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [128, 1024]));
        let dr = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [128, 256]));
        let oth = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [128, 4, 256]));
        let gr = add_node(
            &mut g,
            Op::Composite {
                name: "rime.gated_read".into(),
                version: 1,
                attrs: vec![("ways".into(), AttrVal::I64(4)), ("backward".into(), AttrVal::Bool(true))],
            },
            vec![up, st, dr],
            vec![Shape::new(FusionDtype::Bf16, [128, 1024]), Shape::new(FusionDtype::Bf16, [128, 1024])],
        );
        let ds3 = add_node(&mut g, Op::Reshape, vec![gr[1]], vec![Shape::new(FusionDtype::Bf16, [128, 4, 256])])[0];
        let sum = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![ds3, oth], vec![Shape::new(FusionDtype::Bf16, [128, 4, 256])])[0];
        g.outputs = vec![gr[0], sum];
        let plan = rewrite_graph_admitted(&g, target, &cm02).expect("gated_read bwd has_other");
        let [rep] = &plan.replacements[..] else { panic!("expected 1 replacement: {plan:?}") };
        assert!(rep.attrs.iter().any(|(k, v)| k == "has_other" && *v == AttrVal::Bool(true)));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "hook"));
        compile_admitted_replacement(target, rep);

        // 1b. Backward with existing `streams_prologue` side + cotangent side splices in ABI order.
        let pro_str = mul_side_bf16_hook(HookIdx::ELEMENT);
        let mut g2 = Graph::default();
        let up2 = add_param(&mut g2, 0, Shape::new(FusionDtype::Bf16, [64, 1024]));
        let st2 = add_param(&mut g2, 1, Shape::new(FusionDtype::Bf16, [64, 1024]));
        let dr2 = add_param(&mut g2, 2, Shape::new(FusionDtype::Bf16, [64, 256]));
        let pro_s = add_param(&mut g2, 3, Shape::new(FusionDtype::Bf16, [64, 1024]));
        let cot_s = add_param(&mut g2, 4, Shape::new(FusionDtype::Bf16, [64, 4, 256]));
        let gr2 = add_node(
            &mut g2,
            Op::Composite {
                name: "rime.gated_read".into(),
                version: 1,
                attrs: vec![
                    ("ways".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(true)),
                    ("streams_prologue".into(), AttrVal::Str(pro_str)),
                ],
            },
            vec![up2, st2, dr2, pro_s],
            vec![Shape::new(FusionDtype::Bf16, [64, 1024]), Shape::new(FusionDtype::Bf16, [64, 1024])],
        );
        let ds2 = add_node(&mut g2, Op::Reshape, vec![gr2[1]], vec![Shape::new(FusionDtype::Bf16, [64, 4, 256])])[0];
        let sum2 = add_node(&mut g2, Op::Binary(BinaryOp::Add), vec![ds2, cot_s], vec![Shape::new(FusionDtype::Bf16, [64, 4, 256])])[0];
        g2.outputs = vec![gr2[0], sum2];
        let plan2 = rewrite_graph_admitted(&g2, target, &cm02).expect("gated_read bwd cot+pro splice");
        let [rep2] = &plan2.replacements[..] else { panic!("expected 1 replacement: {plan2:?}") };
        assert_eq!(
            rep2.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![
                Some(up2), Some(st2), Some(dr2),
                Some(cot_s), Some(cot_s), Some(cot_s), Some(cot_s),
                Some(pro_s),
            ]
        );
        compile_admitted_replacement(target, rep2);

        // 1c. Forward `Convert(F32 -> Bf16)` absorbed into `streams_prologue=`.
        let mut gf = Graph::default();
        let upf = add_param(&mut gf, 0, Shape::new(FusionDtype::Bf16, [512, 1024]));
        let st_f32 = add_param(&mut gf, 1, Shape::new(FusionDtype::F32, [512, 1024]));
        let st_bf = add_node(&mut gf, Op::Convert, vec![st_f32], vec![Shape::new(FusionDtype::Bf16, [512, 1024])])[0];
        let outf = add_node(
            &mut gf,
            Op::Composite {
                name: "rime.gated_read".into(),
                version: 1,
                attrs: vec![("ways".into(), AttrVal::I64(4)), ("backward".into(), AttrVal::Bool(false))],
            },
            vec![upf, st_bf],
            vec![Shape::new(FusionDtype::Bf16, [512, 256])],
        )[0];
        gf.outputs = vec![outf];
        let planf = rewrite_graph_admitted(&gf, target, &cm02).expect("gated_read fwd streams_prologue");
        let [repf] = &planf.replacements[..] else { panic!("expected 1 replacement: {planf:?}") };
        assert!(repf.attrs.iter().any(|(k, _)| k == "streams_prologue"));
        compile_admitted_replacement(target, repf);
    }

    // 2. `rime.gather_row(kind="gather_sum")` + `Convert(Bf16, Add(out_f32, Convert(F32, init_bf16)))`
    //    -> `has_initial=true, output_dtype="bf16"` compiles cleanly through Stage 4.
    {
        let mut g = Graph::default();
        let rows = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [256, 512]));
        let tbl = add_param(&mut g, 1, Shape::new(FusionDtype::S32, [128, 4]));
        let wgt = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [128, 4]));
        let init_bf = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [128, 512]));
        let gs = add_node(
            &mut g,
            Op::Composite {
                name: "rime.gather_row".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("gather_sum".into())),
                    ("routes".into(), AttrVal::I64(4)),
                    ("output_dtype".into(), AttrVal::Str("f32".into())),
                ],
            },
            vec![rows, tbl, wgt],
            vec![Shape::new(FusionDtype::F32, [128, 512])],
        )[0];
        let init_f32 = add_node(&mut g, Op::Convert, vec![init_bf], vec![Shape::new(FusionDtype::F32, [128, 512])])[0];
        let sum_f32 = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![gs, init_f32], vec![Shape::new(FusionDtype::F32, [128, 512])])[0];
        let sum_bf = add_node(&mut g, Op::Convert, vec![sum_f32], vec![Shape::new(FusionDtype::Bf16, [128, 512])])[0];
        g.outputs = vec![sum_bf];

        let plan = rewrite_graph_admitted(&g, target, &cm02).expect("gather_row has_initial + narrow");
        let [rep] = &plan.replacements[..] else { panic!("expected 1 replacement: {plan:?}") };
        assert!(rep.attrs.iter().any(|(k, v)| k == "has_initial" && *v == AttrVal::Bool(true)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        compile_admitted_replacement(target, rep);
    }

    // 3. 3D `rime.chunked_prefix_scan` (forward & reverse) absorbing `addend`, `input_scale`,
    //    and `zero_mask` compiles cleanly through Stage 4.
    for reverse in [false, true] {
        let mut g = Graph::default();
        let a = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [8, 64, 128]));
        let b = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [8, 64, 128]));
        let mask = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [8, 64]));
        let add = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![a, b], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
        let sc = add_node(&mut g, Op::Constant(ScalarConst::from_f32(0.5)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
        let sc_bc = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![sc], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
        let scaled = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![add, sc_bc], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
        let mask_bc = add_node(&mut g, Op::Broadcast { dims: vec![0, 1] }, vec![mask], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
        let z0 = add_node(&mut g, Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
        let z_bc = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![z0], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
        let nz = add_node(&mut g, Op::Compare(CompareOp::Ne), vec![mask_bc, z_bc], vec![Shape::new(FusionDtype::Pred, [8, 64, 128])])[0];
        let scan_attrs = vec![
            ("op".into(), AttrVal::Str("add".into())),
            ("reverse".into(), AttrVal::Bool(reverse)),
        ];
        let out = if !reverse {
            let masked = add_node(&mut g, Op::Select, vec![nz, z_bc, scaled], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
            add_node(&mut g, Op::Composite { name: "rime.chunked_prefix_scan".into(), version: 1, attrs: scan_attrs }, vec![masked], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0]
        } else {
            let scanned = add_node(&mut g, Op::Composite { name: "rime.chunked_prefix_scan".into(), version: 1, attrs: scan_attrs }, vec![scaled], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0];
            add_node(&mut g, Op::Select, vec![nz, z_bc, scanned], vec![Shape::new(FusionDtype::F32, [8, 64, 128])])[0]
        };
        g.outputs = vec![out];
        let plan = rewrite_graph_admitted(&g, target, &cm02).expect("chunked_prefix_scan terms");
        let [rep] = &plan.replacements[..] else { panic!("expected 1 replacement: {plan:?}") };
        assert!(rep.attrs.iter().any(|(k, v)| k == "has_addend" && *v == AttrVal::Bool(true)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "has_zero_mask" && *v == AttrVal::Bool(true)));
        assert!(rep.attrs.iter().any(|(k, v)| k == "input_scale" && matches!(v, AttrVal::F64(x) if (*x as f32).to_bits() == 0.5f32.to_bits())));
        compile_admitted_replacement(target, rep);
    }

    // 4. `rime.mhc_collapsed_norm` `formed=` fusion E2E: forward parted elementwise + mixed F32
    //    weight, forward `jnp.stack`/`Concatenate` + `epilogue_hook=`, weightless forward `formed=`,
    //    and backward `formed=` + parted `hook=`/`hook_outs=` all admit and compile through Stage 4.
    {
        // 4a. Forward parted elementwise `formed=` + mixed F32 weight (`io_dtype="bf16"` pinned).
        let mut g = Graph::default();
        let prev = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [64, 4 * 256]));
        let delta = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [64, 4 * 256]));
        let pre = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [64, 4]));
        let w = add_param(&mut g, 3, Shape::new(FusionDtype::F32, [256]));
        let st = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![prev, delta], vec![Shape::new(FusionDtype::Bf16, [64, 4 * 256])])[0];
        let mhc = add_node(
            &mut g,
            Op::Composite {
                name: "rime.mhc_collapsed_norm".into(),
                version: 1,
                attrs: vec![
                    ("streams".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(false)),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![st, pre, w],
            vec![
                Shape::new(FusionDtype::Bf16, [64, 256]),
                Shape::new(FusionDtype::Bf16, [64, 256]),
                Shape::new(FusionDtype::F32, [64]),
            ],
        );
        g.outputs = mhc;
        let plan = rewrite_graph_admitted(&g, target, &cm02).expect("mhc fwd formed + mixed w");
        let [rep] = &plan.replacements[..] else { panic!("expected 1 replacement: {plan:?}") };
        assert!(rep.attrs.iter().any(|(k, _)| k == "formed"));
        assert!(rep.attrs.iter().any(|(k, v)| k == "io_dtype" && *v == AttrVal::Str("bf16".into())));
        compile_admitted_replacement(target, rep);

        // 4b. Forward `jnp.stack`/`Concatenate` `formed=` + `epilogue_hook=` (both weighted and weightless).
        for has_weight in [true, false] {
            let mut g2 = Graph::default();
            let s0 = add_param(&mut g2, 0, Shape::new(FusionDtype::Bf16, [64, 256]));
            let s1 = add_param(&mut g2, 1, Shape::new(FusionDtype::Bf16, [64, 256]));
            let pre2 = add_param(&mut g2, 2, Shape::new(FusionDtype::F32, [64, 2]));
            let ep_s = add_param(&mut g2, 3, Shape::new(FusionDtype::Bf16, [64, 256]));
            let r0 = add_node(&mut g2, Op::Reshape, vec![s0], vec![Shape::new(FusionDtype::Bf16, [64, 1, 256])])[0];
            let r1 = add_node(&mut g2, Op::Reshape, vec![s1], vec![Shape::new(FusionDtype::Bf16, [64, 1, 256])])[0];
            let cat = add_node(&mut g2, Op::Concatenate { dim: 1 }, vec![r0, r1], vec![Shape::new(FusionDtype::Bf16, [64, 2, 256])])[0];
            let flat = add_node(&mut g2, Op::Reshape, vec![cat], vec![Shape::new(FusionDtype::Bf16, [64, 2 * 256])])[0];
            let mut ops = vec![flat, pre2];
            if has_weight {
                ops.push(add_param(&mut g2, 4, Shape::new(FusionDtype::Bf16, [256])));
            }
            let mhc2 = add_node(
                &mut g2,
                Op::Composite {
                    name: "rime.mhc_collapsed_norm".into(),
                    version: 1,
                    attrs: vec![
                        ("streams".into(), AttrVal::I64(2)),
                        ("backward".into(), AttrVal::Bool(false)),
                        ("has_weight".into(), AttrVal::Bool(has_weight)),
                    ],
                },
                ops,
                vec![
                    Shape::new(FusionDtype::Bf16, [64, 256]),
                    Shape::new(FusionDtype::Bf16, [64, 256]),
                    Shape::new(FusionDtype::F32, [64]),
                ],
            );
            let out2 = add_node(&mut g2, Op::Binary(BinaryOp::Add), vec![mhc2[0], ep_s], vec![Shape::new(FusionDtype::Bf16, [64, 256])])[0];
            g2.outputs = vec![out2, mhc2[1], mhc2[2]];
            let plan2 = rewrite_graph_admitted(&g2, target, &cm02).expect("mhc concat formed + epilogue");
            let [rep2] = &plan2.replacements[..] else { panic!("expected 1 replacement: {plan2:?}") };
            assert!(rep2.attrs.iter().any(|(k, _)| k == "formed"));
            assert!(rep2.attrs.iter().any(|(k, _)| k == "epilogue_hook"));
            compile_admitted_replacement(target, rep2);
        }

        // 4c. Backward `formed=` + parted `hook=`/`hook_outs=` composed in exact ABI order.
        let mut gb = Graph::default();
        let s0 = add_param(&mut gb, 0, Shape::new(FusionDtype::Bf16, [64, 256]));
        let s1 = add_param(&mut gb, 1, Shape::new(FusionDtype::Bf16, [64, 256]));
        let pre_b = add_param(&mut gb, 2, Shape::new(FusionDtype::F32, [64, 2]));
        let dy_b = add_param(&mut gb, 3, Shape::new(FusionDtype::Bf16, [64, 256]));
        let msq_b = add_param(&mut gb, 4, Shape::new(FusionDtype::F32, [64]));
        let w_b = add_param(&mut gb, 5, Shape::new(FusionDtype::Bf16, [256]));
        let cot_res = add_param(&mut gb, 6, Shape::new(FusionDtype::Bf16, [64, 2 * 256]));
        let cat_b = add_node(&mut gb, Op::Concatenate { dim: 1 }, vec![s0, s1], vec![Shape::new(FusionDtype::Bf16, [64, 2 * 256])])[0];
        let mhc_b = add_node(
            &mut gb,
            Op::Composite {
                name: "rime.mhc_collapsed_norm".into(),
                version: 1,
                attrs: vec![
                    ("streams".into(), AttrVal::I64(2)),
                    ("backward".into(), AttrVal::Bool(true)),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![cat_b, pre_b, dy_b, msq_b, w_b],
            vec![
                Shape::new(FusionDtype::Bf16, [64, 2 * 256]),
                Shape::new(FusionDtype::F32, [64, 2]),
                Shape::new(FusionDtype::F32, [16, 256]),
            ],
        );
        let d_sum = add_node(&mut gb, Op::Binary(BinaryOp::Add), vec![mhc_b[0], cot_res], vec![Shape::new(FusionDtype::Bf16, [64, 2 * 256])])[0];
        gb.outputs = vec![d_sum, mhc_b[1], mhc_b[2]];
        let plan_b = rewrite_graph_admitted(&gb, target, &cm02).expect("mhc bwd formed + cotangent");
        let [rep_b] = &plan_b.replacements[..] else { panic!("expected 1 replacement: {plan_b:?}") };
        assert!(rep_b.attrs.iter().any(|(k, _)| k == "formed"));
        assert!(rep_b.attrs.iter().any(|(k, _)| k == "hook"));
        assert!(rep_b.attrs.iter().any(|(k, v)| k == "hook_outs" && *v == AttrVal::Str("parted".into())));
        assert_eq!(
            rep_b.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![
                Some(pre_b), Some(dy_b), Some(msq_b), Some(w_b),
                Some(s0), Some(s1),
                Some(cot_res), Some(cot_res),
            ]
        );
        compile_admitted_replacement(target, rep_b);

        // 4d. Existing weightless `formed` `mhc_collapsed_norm` (BF16 `y`/`read`, no explicit
        //     `io_dtype`) + F32 widening `epilogue_hook` must pin `io_dtype="bf16"` so `read`
        //     remains valid through Stage 4 planning & compilation.
        let formed_prog_str = {
            use rime_ptx::codegen::hooks::{Axis, Builder, Dtype as HookDtype, Index};
            let mut b = Builder::new(0);
            let s0 = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::EACH }).unwrap();
            let s1 = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::EACH }).unwrap();
            b.output(s0, HookDtype::Bf16).unwrap();
            b.output(s1, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        let mut gw = Graph::default();
        let pre_w = add_param(&mut gw, 0, Shape::new(FusionDtype::F32, [64, 2]));
        let fs0 = add_param(&mut gw, 1, Shape::new(FusionDtype::Bf16, [64, 256]));
        let fs1 = add_param(&mut gw, 2, Shape::new(FusionDtype::Bf16, [64, 256]));
        let ep_f32 = add_param(&mut gw, 3, Shape::new(FusionDtype::F32, [64, 256]));
        let mhc_w = add_node(
            &mut gw,
            Op::Composite {
                name: "rime.mhc_collapsed_norm".into(),
                version: 1,
                attrs: vec![
                    ("streams".into(), AttrVal::I64(2)),
                    ("backward".into(), AttrVal::Bool(false)),
                    ("has_weight".into(), AttrVal::Bool(false)),
                    ("formed".into(), AttrVal::Str(formed_prog_str)),
                ],
            },
            vec![pre_w, fs0, fs1],
            vec![
                Shape::new(FusionDtype::Bf16, [64, 256]),
                Shape::new(FusionDtype::Bf16, [64, 256]),
                Shape::new(FusionDtype::F32, [64]),
            ],
        );
        let y32 = add_node(&mut gw, Op::Convert, vec![mhc_w[0]], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let out_f32 = add_node(&mut gw, Op::Binary(BinaryOp::Add), vec![y32, ep_f32], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        gw.outputs = vec![out_f32, mhc_w[1], mhc_w[2]];
        let plan_w = rewrite_graph_admitted(&gw, target, &cm02).expect("existing weightless formed + f32 epilogue");
        let [rep_w] = &plan_w.replacements[..] else { panic!("expected 1 replacement: {plan_w:?}") };
        assert!(rep_w.attrs.iter().any(|(k, _)| k == "epilogue_hook"));
        assert!(rep_w.attrs.iter().any(|(k, v)| k == "io_dtype" && *v == AttrVal::Str("bf16".into())));
        compile_admitted_replacement(target, rep_w);
    }
}

#[test]
fn boundary_fusion_e2e_compiles_dq_dh_cast_decode_merge_and_routed_block_quantize() {
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions::default();

    // 1. `rime.recurrence_chunk_bwd_dq_dh(wide=true)` + BF16 cast on `results[2]` (`dV_new`).
    {
        let mut g = Graph::default();
        let q = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [2, 128, 4, 64]));
        let k = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [2, 128, 4, 64]));
        let do_v = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [2, 128, 4, 64]));
        let dec = add_param(&mut g, 3, Shape::new(FusionDtype::F32, [2, 128, 4]));
        let dhf = add_param(&mut g, 4, Shape::new(FusionDtype::F32, [2, 4, 64, 64]));
        let bwd = add_node(
            &mut g,
            Op::Composite {
                name: "rime.recurrence_chunk_bwd_dq_dh".into(),
                version: 1,
                attrs: vec![
                    ("decay".into(), AttrVal::Str("per_head".into())),
                    ("delta_rule".into(), AttrVal::Bool(false)),
                    ("has_state_out".into(), AttrVal::Bool(true)),
                    ("wide".into(), AttrVal::Bool(true)),
                ],
            },
            vec![q, k, do_v, dec, dhf],
            vec![
                Shape::new(FusionDtype::F32, [2, 4, 2, 64, 64]),
                Shape::new(FusionDtype::F32, [2, 4, 64, 64]),
                Shape::new(FusionDtype::F32, [2, 128, 4, 64]),
            ],
        );
        let cast = add_node(&mut g, Op::Convert, vec![bwd[2]], vec![Shape::new(FusionDtype::Bf16, [2, 128, 4, 64])])[0];
        g.outputs = vec![bwd[0], bwd[1], cast];
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("dq_dh trailing cast");
        let [rep] = &plan.replacements[..] else { panic!("expected 1 replacement: {plan:?}") };
        assert!(rep.attrs.iter().any(|(k, v)| k == "wide" && *v == AttrVal::Bool(false)));
        compile_admitted_replacement(target, rep);
    }

    // 2. Public BF16 BSHD split-decode native admission (`rime.attention_decode_split_kv` +
    //    typed gated `rime.attention_decode_merge` across the B300 `Sq=1` cell and `Sq=4`
    //    multi-query with head/query sinks, per-element & per-head gates, and symbol distinctness),
    //    plus Stage 5 FP32->BF16 narrowing and `Sq=1` BSHD gate fusion (never erasing BF16 rounding).
    {
        use std::collections::HashSet;
        use rime_xla::plan::{PlanOutcome, plan_region};
        use rime_xla::wire::{AttrValue, RegionPlanRequest};

        let desc = |dtype: WireDtype, dims: &[u64]| TensorDesc {
            dtype,
            minor_to_major: (0..dims.len() as u32).rev().collect(),
            dims: dims.to_vec(),
        };
        let plan_and_compile = |name: &str,
                                operands: Vec<TensorDesc>,
                                results: Vec<TensorDesc>,
                                attrs: Vec<(String, AttrValue)>|
         -> Vec<rime_xla::wire::KernelLaunchSpec> {
            let PlanOutcome::Accepted(plan) = plan_region(&RegionPlanRequest {
                composite_name: name.into(),
                composite_version: 1,
                target,
                operands: operands.clone(),
                results: results.clone(),
                attrs,
                has_inplace_accumulator: false,
            })
            .unwrap_or_else(|e| panic!("plan_region failed for {name}: {e}"))
            else {
                panic!("expected native admission for {name}");
            };
            compile_planned_region(name, target, plan, operands, results)
        };

        // 2a. B300 public BF16 BSHD split-decode cell (`B=1, Sq=1, Hq=16, Hkv=4, K=1024, D=128`)
        //     and multi-query (`B=2, Sq=4, Hq=4, Hkv=2, K=256, D=64`) with sinks and typed gates.
        let mut merge_symbols = HashSet::new();
        for (b, sq, hq, hkv, kv, d, splits, sink_kind, gate_act, per_head, scale) in [
            (1u64, 1u64, 16u64, 4u64, 1024u64, 128u64, 4u64, "head", None, false, None),
            (1u64, 1u64, 16u64, 4u64, 1024u64, 128u64, 4u64, "head", Some("sigmoid"), false, None),
            (2u64, 4u64, 4u64, 2u64, 256u64, 64u64, 4u64, "head", Some("silu"), false, Some(0.75f64)),
            (2u64, 4u64, 4u64, 2u64, 256u64, 64u64, 4u64, "query", Some("softplus2"), true, Some(1.25f64)),
        ] {
            let bh = b * hq;
            let _split = plan_and_compile(
                "rime.attention_decode_split_kv",
                vec![
                    desc(WireDtype::Bf16, &[b, sq, hq, d]),
                    desc(WireDtype::Bf16, &[b, kv, hkv, d]),
                    desc(WireDtype::Bf16, &[b, kv, hkv, d]),
                    desc(WireDtype::S32, &[b]),
                ],
                vec![
                    desc(WireDtype::F32, &[bh, sq, splits, d]),
                    desc(WireDtype::F32, &[bh, sq, splits]),
                ],
                vec![
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("scale".into(), AttrValue::F64((d as f64).sqrt().recip())),
                    ("requested_splits".into(), AttrValue::I64(splits as i64)),
                ],
            );
            let sink_desc = if sink_kind == "head" {
                desc(WireDtype::F32, &[hq])
            } else {
                desc(WireDtype::F32, &[b, sq, hq])
            };
            let mut m_ops = vec![
                desc(WireDtype::F32, &[bh, sq, splits, d]),
                desc(WireDtype::F32, &[bh, sq, splits]),
                sink_desc,
            ];
            let mut m_attrs = vec![("sinks".into(), AttrValue::Str(sink_kind.into()))];
            if let Some(act) = gate_act {
                m_ops.push(desc(WireDtype::Bf16, &[b, sq, hq, if per_head { 1 } else { d }]));
                m_attrs.push(("gate".into(), AttrValue::Str(act.into())));
                if let Some(sc) = scale {
                    m_attrs.push(("output_scale".into(), AttrValue::F64(sc)));
                }
            }
            let launches = plan_and_compile(
                "rime.attention_decode_merge",
                m_ops,
                vec![desc(WireDtype::Bf16, &[bh, sq, d]), desc(WireDtype::F32, &[bh, sq])],
                m_attrs,
            );
            assert!(
                merge_symbols.insert(launches[0].entry_symbol.clone()),
                "decode_merge entry_symbol collision for sq={sq} sink={sink_kind} gate={gate_act:?}: {}",
                launches[0].entry_symbol
            );
        }

        // 2b. Stage 5 FP32->BF16 narrowing (ungated and `Sq=1` BSHD gated), while declining
        //     already-BF16 merge -> BSHD -> gate so declared intermediate rounding is never erased.
        for (merge_dt, with_gate, expect_fuse) in [
            (FusionDtype::F32, false, true),
            (FusionDtype::F32, true, true),
            (FusionDtype::Bf16, true, false),
        ] {
            let mut g = Graph::default();
            let po = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [16, 1, 4, 128]));
            let plse = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [16, 1, 4]));
            let sinks = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [16]));
            let m = add_node(
                &mut g,
                Op::Composite {
                    name: "rime.attention_decode_merge".into(),
                    version: 1,
                    attrs: vec![("sinks".into(), AttrVal::Str("head".into()))],
                },
                vec![po, plse, sinks],
                vec![Shape::new(merge_dt, [16, 1, 128]), Shape::new(FusionDtype::F32, [16, 1])],
            );
            let out = if with_gate {
                let o_bshd = to_bshd_4d(&mut g, m[0], merge_dt, 1, 1, 16, 128);
                let gate4 = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [1, 1, 16, 128]));
                let gf = add_node(&mut g, Op::Convert, vec![gate4], vec![Shape::new(FusionDtype::F32, [1, 1, 16, 128])])[0];
                let gs = add_node(&mut g, Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(FusionDtype::F32, [1, 1, 16, 128])])[0];
                if merge_dt == FusionDtype::Bf16 {
                    let gs_bf = add_node(&mut g, Op::Convert, vec![gs], vec![Shape::new(FusionDtype::Bf16, [1, 1, 16, 128])])[0];
                    add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![o_bshd, gs_bf], vec![Shape::new(FusionDtype::Bf16, [1, 1, 16, 128])])[0]
                } else {
                    let mul = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![o_bshd, gs], vec![Shape::new(FusionDtype::F32, [1, 1, 16, 128])])[0];
                    add_node(&mut g, Op::Convert, vec![mul], vec![Shape::new(FusionDtype::Bf16, [1, 1, 16, 128])])[0]
                }
            } else {
                add_node(&mut g, Op::Convert, vec![m[0]], vec![Shape::new(FusionDtype::Bf16, [16, 1, 128])])[0]
            };
            g.outputs = vec![out, m[1]];
            let plan = rewrite_graph_admitted(&g, target, &opts).expect("decode_merge fusion");
            if expect_fuse {
                let [rep] = &plan.replacements[..] else { panic!("dt={merge_dt:?} gate={with_gate}: {plan:?}") };
                assert_eq!(rep.results[0].dtype, FusionDtype::Bf16);
                compile_admitted_replacement(target, rep);
            } else {
                assert!(plan.replacements.is_empty(), "BF16 merge must not erase declared rounding: {plan:?}");
            }
        }
    }

    // 3. Packed 2-part gated + routing-weight MoE quantization on NVFP4 `per_row_46_mae=true`
    //    (with `keep_activation=true, kept_dtype="f32"`) and MXFP8 `ceil_pow2_scale=true`, plus
    //    packed `rime.swiglu` -> NVFP4 `per_row_46_mae=true` and 3D `batched=true` prologue.
    for (is_nvfp4, accurate) in [(true, false), (true, true), (false, false)] {
        let mut g = Graph::default();
        let packed = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [64, 512]));
        let rw = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [64]));
        let s0 = add_node(
            &mut g,
            Op::Slice { starts: vec![0, 0], limits: vec![64, 256], strides: vec![1, 1] },
            vec![packed],
            vec![Shape::new(FusionDtype::Bf16, [64, 256])],
        )[0];
        let s1 = add_node(
            &mut g,
            Op::Slice { starts: vec![0, 256], limits: vec![64, 512], strides: vec![1, 1] },
            vec![packed],
            vec![Shape::new(FusionDtype::Bf16, [64, 256])],
        )[0];
        let gf = add_node(&mut g, Op::Convert, vec![s0], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let uf = add_node(&mut g, Op::Convert, vec![s1], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let silu = add_node(&mut g, Op::Unary(UnaryOp::Silu), vec![gf], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let prod = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![silu, uf], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let rw_b = add_node(&mut g, Op::Broadcast { dims: vec![0] }, vec![rw], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let act = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![prod, rw_b], vec![Shape::new(FusionDtype::F32, [64, 256])])[0];
        let (attrs, res_shapes) = if is_nvfp4 {
            (
                vec![
                    ("format".into(), AttrVal::Str("nvfp4".into())),
                    ("per_row_46_mae".into(), AttrVal::Bool(true)),
                ],
                vec![
                    Shape::new(FusionDtype::U8, [64, 128]),
                    Shape::new(FusionDtype::F8E4M3Fn, [64, 16]),
                    Shape::new(FusionDtype::F32, [64]),
                ],
            )
        } else {
            (
                vec![
                    ("format".into(), AttrVal::Str("mxfp8".into())),
                    ("ceil_pow2_scale".into(), AttrVal::Bool(true)),
                ],
                vec![
                    Shape::new(FusionDtype::F8E4M3Fn, [64, 256]),
                    Shape::new(FusionDtype::F8E8M0Fnu, [64, 8]),
                ],
            )
        };
        let bq = add_node(
            &mut g,
            Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs },
            vec![act],
            res_shapes,
        );
        g.outputs = if is_nvfp4 { vec![bq[0], bq[1], bq[2], act] } else { bq };
        let run_opts = RewriteOptions { accurate, ..opts };
        let plan = rewrite_graph_admitted(&g, target, &run_opts).expect("2-part routed block_quantize");
        let [rep] = &plan.replacements[..] else { panic!("is_nvfp4={is_nvfp4} accurate={accurate}: {plan:?}") };
        assert_eq!(rep.composite_name, "rime.block_quantize");
        assert!(rep.attrs.iter().any(|(k, v)| k == "input_parts" && *v == AttrVal::I64(2)));
        assert_eq!(
            rep.attrs.iter().any(|(k, v)| k == "accurate" && *v == AttrVal::Bool(true)),
            accurate
        );
        assert_eq!(rep.operands.len(), 2);
        assert_eq!(rep.operands[0].value, Some(packed));
        assert_eq!(rep.operands[1].value, Some(rw));
        let planned = plan_replacement(target, rep).unwrap().unwrap();
        let (rime_xla::stage4_rows::Stage4RowsPlan::BlockQuantize { spec, opts: bq_opts, .. }, _, _) =
            rime_xla::stage4_rows::Stage4RowsPlan::decode(&planned.backend_config).unwrap()
        else {
            panic!("expected BlockQuantize Stage4RowsPlan");
        };
        assert_eq!(spec.accurate, accurate);
        assert_eq!(bq_opts.input_parts, 2);
        assert_eq!(bq_opts.per_row_46_mae, is_nvfp4);
        assert_eq!(bq_opts.ceil_pow2_scale, !is_nvfp4);
        compile_admitted_replacement(target, rep);
    }
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [64, 512]));
        let sw = add_node(
            &mut g,
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![x],
            vec![Shape::new(FusionDtype::Bf16, [64, 256])],
        )[0];
        let bq = add_node(
            &mut g,
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![
                    ("format".into(), AttrVal::Str("nvfp4".into())),
                    ("per_row_46_mae".into(), AttrVal::Bool(true)),
                ],
            },
            vec![sw],
            vec![
                Shape::new(FusionDtype::U8, [64, 128]),
                Shape::new(FusionDtype::F8E4M3Fn, [64, 16]),
                Shape::new(FusionDtype::F32, [64]),
            ],
        );
        g.outputs = bq;
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("swiglu -> nvfp4 pr46");
        let [rep] = &plan.replacements[..] else { panic!("swiglu -> pr46: {plan:?}") };
        compile_admitted_replacement(target, rep);
    }
    {
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [2, 32, 128]));
        let y = add_node(&mut g, Op::Unary(UnaryOp::Silu), vec![x], vec![Shape::new(FusionDtype::Bf16, [2, 32, 128])])[0];
        let bq = add_node(
            &mut g,
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![
                    ("format".into(), AttrVal::Str("mxfp8".into())),
                    ("batched".into(), AttrVal::Bool(true)),
                ],
            },
            vec![y],
            vec![
                Shape::new(FusionDtype::F8E4M3Fn, [2, 32, 128]),
                Shape::new(FusionDtype::F8E8M0Fnu, [2, 32, 4]),
            ],
        );
        g.outputs = bq;
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("batched side-free prologue");
        let [rep] = &plan.replacements[..] else { panic!("batched prologue: {plan:?}") };
        compile_admitted_replacement(target, rep);
    }
}

/// Parses parameter names, optional extern shared symbol, and body statements from emitted PTX.
fn parse_entry_ptx(
    ptx: &str,
) -> (Vec<String>, Option<String>, Vec<rime_ptx::codegen::inst::PtxStmt>) {
    let lines = || ptx.lines().map(str::trim);
    let params = lines()
        .skip_while(|line| !(line.starts_with(".visible .entry") || line.starts_with(".entry")))
        .skip(1)
        .take_while(|line| !line.starts_with(')'))
        .filter(|line| line.starts_with(".param"))
        .map(|line| {
            let last = line.trim_end_matches([',', ')']).rsplit(' ').next().unwrap_or(line);
            last.split_once('[').map_or(last, |(name, _)| name).to_owned()
        })
        .collect();
    let shared = lines()
        .find_map(|line| line.strip_prefix(".extern .shared "))
        .and_then(|rest| rest.split_once('[')?.0.split_whitespace().last())
        .map(str::to_owned);
    let body_lines: Vec<&str> = lines()
        .skip_while(|line| *line != "{")
        .skip(1)
        .take_while(|line| *line != "}")
        .filter(|line| !line.is_empty() && !line.starts_with('.'))
        .collect();
    let stmts = rime_ptx::codegen::inst::parse_ptx_body(&body_lines)
        .unwrap_or_else(|why| panic!("parse_ptx_body failed: {why}"));
    (params, shared, stmts)
}

/// Executes a 1-lane `hooks::Program` over `[rows=1, cols]` through the real PTX emitter
/// (`hooks::emit::emit` + `declared`) and public `rime_ptx::codegen::numbers::run`, returning the
/// FP32 register outputs (and, for `F8E4M3` outputs, the stored OCP E4M3Fn bytes from
/// `cvt.rn.satfinite`).
fn eval_1lane_hook_ptx(
    prog: &rime_ptx::codegen::hooks::Program,
    lane0: &[f32],
    sides: Vec<Vec<u8>>,
) -> (Vec<f32>, Vec<u8>) {
    use rime_ptx::codegen::hooks::emit::{Site, declared, emit};
    use rime_ptx::codegen::ir::{
        KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
        audit_kernel_ir,
    };
    use rime_ptx::codegen::numbers::{Argument, Shape as LaunchShape, run};

    let cols = lane0.len();
    assert!(cols > 0 && cols <= 32);
    let mut params = vec![
        PtxParam { name: "p_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_out_f32".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_out_u8".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut side_regs: Vec<String> = Vec::with_capacity(sides.len());
    let mut body = vec![
        "ld.param.u64 %rd_in, [p_in];".to_string(),
        "cvta.to.global.u64 %rd_in, %rd_in;".into(),
        "ld.param.u64 %rd_out, [p_out_f32];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "ld.param.u64 %rd_out8, [p_out_u8];".into(),
        "cvta.to.global.u64 %rd_out8, %rd_out8;".into(),
        "mov.u32 %r_col, %tid.x;".into(),
        "mov.u32 %r_row, 0;".into(),
        format!("setp.ge.u32 %p_oob, %r_col, {cols};"),
        "@%p_oob bra L_END;".into(),
    ];
    for i in 0..sides.len() {
        let pname = format!("p_s{i}");
        let rname = format!("%rd_s{i}");
        params.push(PtxParam { name: pname.clone(), kind: PtxParamKind::Scalar(PtxType::U64) });
        body.push(format!("ld.param.u64 {rname}, [{pname}];"));
        body.push(format!("cvta.to.global.u64 {rname}, {rname};"));
        side_regs.push(rname);
    }
    body.extend([
        "mul.wide.u32 %rd_off, %r_col, 4;".into(),
        "add.u64 %rd_p, %rd_in, %rd_off;".into(),
        "ld.global.f32 %f_l0, [%rd_p];".into(),
    ]);
    let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
    let cols_lit = cols.to_string();
    let site = Site {
        lanes: &["%f_l0"],
        row: "%r_row",
        col: "%r_col",
        group: None,
        rows: "1",
        cols: &cols_lit,
        sides: &side_refs,
        accurate: false,
    };
    let outs = emit(&mut body, prog, &site).expect("hook emit");
    let out_reg = &outs[0];
    body.extend([
        "add.u64 %rd_p, %rd_out, %rd_off;".into(),
        format!("st.global.f32 [%rd_p], {out_reg};"),
    ]);
    match prog.outputs()[0].dtype {
        rime_ptx::codegen::hooks::Dtype::F8E4M3 => {
            body.extend([
                format!("cvt.rn.satfinite.e4m3x2.f32 %h_e8, 0f00000000, {out_reg};"),
                "mov.b16 %uh_e8, %h_e8;".into(),
                "cvt.u32.u16 %r_e8, %uh_e8;".into(),
                "and.b32 %r_e8, %r_e8, 255;".into(),
                "cvt.u64.u32 %rd_p, %r_col;".into(),
                "add.u64 %rd_p, %rd_out8, %rd_p;".into(),
                "st.global.u8 [%rd_p], %r_e8;".into(),
            ]);
        }
        rime_ptx::codegen::hooks::Dtype::F8E5M2 => {
            rime_ptx::codegen::hooks::emit::emit_e5m2_nonsat_byte(&mut body, out_reg, "%r_e8");
            body.extend([
                "cvt.u64.u32 %rd_p, %r_col;".into(),
                "add.u64 %rd_p, %rd_out8, %rd_p;".into(),
                "st.global.u8 [%rd_p], %r_e8;".into(),
            ]);
        }
        _ => {}
    }
    body.extend(["L_END:".into(), "ret;".into()]);
    let mut u64_regs: Vec<&str> = vec!["%rd_in", "%rd_out", "%rd_out8", "%rd_off", "%rd_p"];
    u64_regs.extend(side_refs.iter().copied());
    let kernel = declared(PtxKernel {
        name: "test_eval_hook".into(),
        params,
        directives: KernelDirectives {
            reqntid: Some([32, 1, 1]),
            maxntid: None,
            minnctapersm: None,
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls: vec![
            PtxRegDecl::named(PtxType::U64, &u64_regs),
            PtxRegDecl::named(PtxType::U32, &["%r_col", "%r_row", "%r_e8"]),
            PtxRegDecl::named(PtxType::F32, &["%f_l0"]),
            PtxRegDecl::named(PtxType::B16, &["%h_e8"]),
            PtxRegDecl::named(PtxType::U16, &["%uh_e8"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_oob"]),
        ],
        body: body.into(),
    })
    .expect("declare hook regs");
    audit_kernel_ir(&kernel).expect("hook PTX IR audit");
    let ptx = PtxModule {
        ptx_version: (8, 8),
        target_sm: rime_facts::TargetSm::Sm103a,
        kernels: vec![kernel],
        mma_throughput: false,
    }
    .emit_text()
    .expect("emit hook PTX");
    let (_, shared, stmts) = parse_entry_ptx(&ptx);

    let in_bytes: Vec<u8> = lane0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buffers = vec![in_bytes, vec![0u8; cols * 4], vec![0u8; cols]];
    let mut arg_names: Vec<String> = vec!["p_in".into(), "p_out_f32".into(), "p_out_u8".into()];
    let mut arg_vals: Vec<Argument> = vec![
        Argument::Buffer { buffer: 0, first: 0 },
        Argument::Buffer { buffer: 1, first: 0 },
        Argument::Buffer { buffer: 2, first: 0 },
    ];
    for (i, sb) in sides.into_iter().enumerate() {
        let bidx = buffers.len();
        buffers.push(sb);
        arg_names.push(format!("p_s{i}"));
        arg_vals.push(Argument::Buffer { buffer: bidx, first: 0 });
    }
    let arguments: Vec<(&str, Argument)> = arg_names
        .iter()
        .zip(arg_vals)
        .map(|(n, v)| (n.as_str(), v))
        .collect();
    let shape = LaunchShape {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        cluster: [1, 1, 1],
        shared_bytes: 0,
        turns: 0,
    };
    let res = run(&stmts, shared.as_deref(), shape, &arguments, buffers).expect("eval hook PTX");
    let f32s: Vec<f32> = res.buffers[1]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    (f32s, res.buffers[2].clone())
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes()).collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

/// Executes a compiled non-TMA Stage 4 launch directly through public
/// `rime_ptx::codegen::numbers::run` using its exact emitted `.param` header and `arg_bindings`.
fn run_compiled_launch(
    launch: &rime_xla::wire::KernelLaunchSpec,
    operand_bufs: Vec<Vec<u8>>,
    result_sizes: &[usize],
) -> Vec<Vec<u8>> {
    use rime_ptx::codegen::numbers::{Argument, Shape as LaunchShape, run};
    use rime_xla::wire::{CompiledKernelPayload, KernelArgBinding};

    let CompiledKernelPayload::Ptx(ptx) = &launch.payload else {
        panic!("expected PTX payload for interpreter execution");
    };
    assert!(launch.tma_descriptors.is_empty(), "non-TMA launch expected");
    let (param_names, shared, stmts) = parse_entry_ptx(ptx);
    assert_eq!(param_names.len(), launch.arg_bindings.len(), "param count vs arg_bindings");
    let res_base = operand_bufs.len();
    let mut buffers = operand_bufs;
    for &sz in result_sizes {
        buffers.push(vec![0u8; sz]);
    }
    let arguments: Vec<(&str, Argument)> = param_names
        .iter()
        .zip(&launch.arg_bindings)
        .map(|(name, b)| {
            let v = match *b {
                KernelArgBinding::Operand(i) => Argument::Buffer { buffer: i as usize, first: 0 },
                KernelArgBinding::Result(i) => {
                    Argument::Buffer { buffer: res_base + i as usize, first: 0 }
                }
                KernelArgBinding::ScalarU32(x) | KernelArgBinding::ScalarF32Bits(x) => {
                    Argument::Word(u64::from(x))
                }
                KernelArgBinding::ScalarU64(x) | KernelArgBinding::ScalarF64Bits(x) => {
                    Argument::Word(x)
                }
                other => panic!("unsupported arg binding {other:?}"),
            };
            (name.as_str(), v)
        })
        .collect();
    let shape = LaunchShape {
        grid: launch.grid_dims,
        block: launch.block_dims,
        cluster: launch.cluster_dims.map(|d| d.max(1)),
        shared_bytes: launch.shared_memory_bytes,
        turns: 0,
    };
    let out = run(&stmts, shared.as_deref(), shape, &arguments, buffers)
        .unwrap_or_else(|why| panic!("numbers::run failed for {}: {why}", launch.entry_symbol));
    out.buffers[res_base..].to_vec()
}

/// Compositional multi-round arbitrary cross-template fusion E2E witnesses on Blackwell B300:
/// 1. Raw HLO `RMSNorm -> Gate+Up Op::Dot -> raw SwiGLU -> rime.block_quantize(mxfp8)` collapses
///    across rounds into `stats_only` + ONE `rime.gemm(b_parts=2, epilogue="swiglu",
///    output_dtype="mxfp8", prologue_a=norm)` (plus negative control when Round 1 split is declined).
/// 2. Pre-prologued `(x * scale) @ Convert(W_f32 -> bf16) -> rime.block_quantize(mxfp8 | nvfp4)`
///    fuses `prologue_a` + `prologue_b` onto 2-result block-quantized `rime.gemm`.
/// 3. Raw HLO `SwiGLU -> rime.block_quantize(mxfp8 | nvfp4)` composes recognition + post-boundary
///    fusion into ONE `rime.block_quantize` kernel.
/// 4. Raw HLO `residual="add" RMSNorm -> post-norm elementwise epilogue` composes recognition +
///    row-hook fusion into ONE `rime.row_norm_fwd` kernel.
/// 5. `rime.row_norm_fwd(f32) -> Convert(bf16) -> Q/K/V Op::Dot(bf16)` splits across non-identity
///    float casts while preserving declared rounding sites.
#[test]
fn compositional_multi_round_cross_template_fusion_compiles_end_to_end() {
    let target = DeviceTarget {
        sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576, driver_ptx_major: 9, driver_ptx_minor: 0,
    };
    let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };

    let add_rmsnorm = |g: &mut Graph, x: ValueId, w: ValueId, rows: u64, cols: u64, y_dt: FusionDtype, eps: f64| -> Vec<ValueId> {
        add_node(
            g,
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(eps)),
                ],
            },
            vec![x, w],
            vec![Shape::new(y_dt, [rows, cols]), Shape::new(FusionDtype::F32, [rows])],
        )
    };
    let add_mxfp8_bq = |g: &mut Graph, input: ValueId, rows: u64, cols: u64| -> Vec<ValueId> {
        add_node(
            g,
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
            },
            vec![input],
            vec![
                Shape::new(FusionDtype::F8E4M3Fn, [rows, cols]),
                Shape::new(FusionDtype::F8E8M0Fnu, [rows, cols / 32]),
            ],
        )
    };

    let build_raw_rmsnorm = |g: &mut Graph, x: ValueId, w: ValueId, dims: &[u64]| -> (ValueId, ValueId) {
        let rank = dims.len();
        let cols = *dims.last().unwrap();
        let lead = &dims[..rank - 1];
        let lead_axes: Vec<usize> = (0..rank - 1).collect();
        let x_f32 = add_node(g, Op::Convert, vec![x], vec![Shape::new(FusionDtype::F32, dims)])[0];
        let sq = add_node(g, Op::Binary(BinaryOp::Mul), vec![x_f32, x_f32], vec![Shape::new(FusionDtype::F32, dims)])[0];
        let sum = add_node(g, Op::Reduce { dims: vec![rank - 1], kind: ReduceKind::Sum }, vec![sq], vec![Shape::new(FusionDtype::F32, lead)])[0];
        let c_cols = add_node(g, Op::Constant(ScalarConst::from_f32(cols as f32)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
        let c_cols_b = add_node(g, Op::Broadcast { dims: vec![] }, vec![c_cols], vec![Shape::new(FusionDtype::F32, lead)])[0];
        let mean = add_node(g, Op::Binary(BinaryOp::Div), vec![sum, c_cols_b], vec![Shape::new(FusionDtype::F32, lead)])[0];
        let eps = add_node(g, Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![Shape::new(FusionDtype::F32, [])])[0];
        let eps_b = add_node(g, Op::Broadcast { dims: vec![] }, vec![eps], vec![Shape::new(FusionDtype::F32, lead)])[0];
        let msq = add_node(g, Op::Binary(BinaryOp::Add), vec![mean, eps_b], vec![Shape::new(FusionDtype::F32, lead)])[0];
        let rsqrt = add_node(g, Op::Unary(UnaryOp::Rsqrt), vec![msq], vec![Shape::new(FusionDtype::F32, lead)])[0];
        let rsqrt_b = add_node(g, Op::Broadcast { dims: lead_axes }, vec![rsqrt], vec![Shape::new(FusionDtype::F32, dims)])[0];
        let xn = add_node(g, Op::Binary(BinaryOp::Mul), vec![x_f32, rsqrt_b], vec![Shape::new(FusionDtype::F32, dims)])[0];
        let w_f32 = add_node(g, Op::Convert, vec![w], vec![Shape::new(FusionDtype::F32, [cols])])[0];
        let w_b = add_node(g, Op::Broadcast { dims: vec![rank - 1] }, vec![w_f32], vec![Shape::new(FusionDtype::F32, dims)])[0];
        let y_f32 = add_node(g, Op::Binary(BinaryOp::Mul), vec![xn, w_b], vec![Shape::new(FusionDtype::F32, dims)])[0];
        let y = add_node(g, Op::Convert, vec![y_f32], vec![Shape::new(FusionDtype::Bf16, dims)])[0];
        (y, msq)
    };

    // 1. Raw RMSNorm -> Gate+Up Dot -> raw SwiGLU -> MXFP8 block_quantize -> 2 kernels total.
    {
        let (m, k, n_half) = (256u64, 256u64, 128u64);
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [m, k]));
        let w_norm = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [k]));
        let w_gate = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [n_half, k]));
        let w_up = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [n_half, k]));
        let (y, _) = build_raw_rmsnorm(&mut g, x, w_norm, &[m, k]);
        let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
        let g_out = add_node(&mut g, Op::Dot(ddims.clone()), vec![y, w_gate], vec![Shape::new(FusionDtype::F32, [m, n_half])])[0];
        let u_out = add_node(&mut g, Op::Dot(ddims), vec![y, w_up], vec![Shape::new(FusionDtype::F32, [m, n_half])])[0];
        let g_act = add_node(&mut g, Op::Unary(UnaryOp::Silu), vec![g_out], vec![Shape::new(FusionDtype::F32, [m, n_half])])[0];
        let sw = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![g_act, u_out], vec![Shape::new(FusionDtype::F32, [m, n_half])])[0];
        g.outputs = add_mxfp8_bq(&mut g, sw, m, n_half);
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("raw rmsnorm -> swiglu -> mxfp8");
        assert_eq!(plan.replacements.len(), 2, "expected stats_only + fused gemm: {plan:?}");
        let norm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").expect("stats_only");
        let gemm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("fused gemm");
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
        let msq_val = norm_rep.results.last().and_then(|s| s.value).expect("stats_only binds real add_eps_val");
        assert!(gemm_rep.operands.iter().any(|s| s.value == Some(msq_val)), "gemm reads stats_only msq");
        assert!(gemm_rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
        assert!(gemm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
        assert!(gemm_rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("mxfp8".into())));
        assert!(gemm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        for rep in &plan.replacements {
            compile_admitted_replacement(target, rep);
        }

        // Negative control: rejecting Round 1 `stats_only` preserves Round 0's recognized plain
        // `rime.row_norm_fwd` + fused `rime.gemm(b_parts=2, swiglu, mxfp8)` intact.
        let fallback = rewrite_graph_admitted_with(&g, target, &opts, |rep, _| {
            !(rep.composite_name == "rime.row_norm_fwd"
                && rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())))
        })
        .expect("declining Round 1 keeps Round 0");
        assert_eq!(fallback.replacements.len(), 2);
        let fb_norm = fallback.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").unwrap();
        let fb_gemm = fallback.replacements.iter().find(|r| r.composite_name == "rime.gemm").unwrap();
        assert!(fb_norm.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("plain".into())));
        assert!(!fb_gemm.attrs.iter().any(|(k, _)| k == "prologue_a"));
    }

    // 2. Pre-prologued `(x * scale) @ Convert(W_f32 -> bf16) -> block_quantize(mxfp8 | nvfp4)`
    //    composes `prologue_a` + `prologue_b` onto 2-result block-quantized `rime.gemm`.
    // 2. Multi-round prologue + block-quantize composition (both static scale & dynamic NVFP4
    //    `out_tscale_buf`, including F32-stored A/B -> BF16 prologues where prologue wins round 0
    //    and `try_fuse_prologued_gemm_quant` absorbs `block_quantize` in round 1 with
    //    `out_tscale_buf` ordered strictly before prologue sides).
    for (fmt, out_dt, sc_dt, sc_cols, a_dt, extra_attrs, has_dyn_scale) in [
        (
            "mxfp8",
            FusionDtype::F8E4M3Fn,
            FusionDtype::F8E8M0Fnu,
            256u64 / 32,
            FusionDtype::Bf16,
            vec![("format".into(), AttrVal::Str("mxfp8".into()))],
            false,
        ),
        (
            "nvfp4",
            FusionDtype::U8,
            FusionDtype::F8E4M3Fn,
            256u64 / 16,
            FusionDtype::Bf16,
            vec![
                ("format".into(), AttrVal::Str("nvfp4".into())),
                ("tensor_scale".into(), AttrVal::F64(1.0)),
            ],
            false,
        ),
        (
            "nvfp4",
            FusionDtype::U8,
            FusionDtype::F8E4M3Fn,
            256u64 / 16,
            FusionDtype::F32,
            vec![
                ("format".into(), AttrVal::Str("nvfp4".into())),
                ("dynamic_tensor_scale".into(), AttrVal::Bool(true)),
            ],
            true,
        ),
    ] {
        let (m, k, n) = (256u64, 256u64, 256u64);
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(a_dt, [m, k]));
        let scale = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [m]));
        let w_f32 = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [n, k]));
        let dyn_ts = has_dyn_scale.then(|| add_param(&mut g, 3, Shape::new(FusionDtype::F32, [1])));
        let x_f32 = if a_dt == FusionDtype::F32 {
            x
        } else {
            add_node(&mut g, Op::Convert, vec![x], vec![Shape::new(FusionDtype::F32, [m, k])])[0]
        };
        let s_b = add_node(&mut g, Op::Broadcast { dims: vec![0] }, vec![scale], vec![Shape::new(FusionDtype::F32, [m, k])])[0];
        let xs = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![x_f32, s_b], vec![Shape::new(FusionDtype::F32, [m, k])])[0];
        let a_bf16 = add_node(&mut g, Op::Convert, vec![xs], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0];
        let b_bf16 = add_node(&mut g, Op::Convert, vec![w_f32], vec![Shape::new(FusionDtype::Bf16, [n, k])])[0];
        let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
        let dot = add_node(&mut g, Op::Dot(ddims), vec![a_bf16, b_bf16], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
        let out_cols = if fmt == "nvfp4" { n / 2 } else { n };
        let mut bq_ops = vec![dot];
        if let Some(ts) = dyn_ts {
            bq_ops.push(ts);
        }
        let bq = add_node(
            &mut g,
            Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs: extra_attrs },
            bq_ops,
            vec![Shape::new(out_dt, [m, out_cols]), Shape::new(sc_dt, [m, sc_cols])],
        );
        g.outputs = bq;
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("prologued block-quant gemm");
        let [rep] = &plan.replacements[..] else { panic!("{fmt} expected 1 fused gemm: {plan:?}") };
        assert_eq!(rep.composite_name, "rime.gemm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str(fmt.into())));
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"), "{fmt} missing prologue_a");
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"), "{fmt} missing prologue_b");
        if let Some(ts) = dyn_ts {
            assert_eq!(rep.operands[2].value, Some(ts), "dynamic out_tscale_buf must precede prologue sides");
            assert_eq!(rep.operands[3].value, Some(scale));
        }
        assert_eq!(rep.results.len(), 2);
        compile_admitted_replacement(target, rep);
    }

    // 2b. Direct preexisting `rime.gemm(output_dtype="nvfp4")` isolating `try_fuse_existing_product`
    //     for both static `out_tensor_scale` (free scalar ABI binding) and dynamic
    //     `has_out_tensor_scale_buf` (verifying `out_tscale_buf` stays ordered before prologue sides).
    for dynamic_scale in [false, true] {
        let (m, k, n) = (256u64, 256u64, 256u64);
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [m, k]));
        let scale = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [m]));
        let w_f32 = add_param(&mut g, 2, Shape::new(FusionDtype::F32, [n, k]));
        let out_tscale_buf = dynamic_scale.then(|| add_param(&mut g, 3, Shape::new(FusionDtype::F32, [1])));
        let x_f32 = add_node(&mut g, Op::Convert, vec![x], vec![Shape::new(FusionDtype::F32, [m, k])])[0];
        let s_b = add_node(&mut g, Op::Broadcast { dims: vec![0] }, vec![scale], vec![Shape::new(FusionDtype::F32, [m, k])])[0];
        let xs = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![x_f32, s_b], vec![Shape::new(FusionDtype::F32, [m, k])])[0];
        let a_bf16 = add_node(&mut g, Op::Convert, vec![xs], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0];
        let b_bf16 = add_node(&mut g, Op::Convert, vec![w_f32], vec![Shape::new(FusionDtype::Bf16, [n, k])])[0];
        let mut gemm_ops = vec![a_bf16, b_bf16];
        let mut gemm_attrs = vec![
            ("output_dtype".into(), AttrVal::Str("nvfp4".into())),
            ("b_layout".into(), AttrVal::Str("nk".into())),
        ];
        if let Some(buf) = out_tscale_buf {
            gemm_ops.push(buf);
            gemm_attrs.push(("has_out_tensor_scale_buf".into(), AttrVal::Bool(true)));
        } else {
            gemm_attrs.push(("out_tensor_scale".into(), AttrVal::F64(2.5)));
        }
        let gemm_res = add_node(
            &mut g,
            Op::Composite { name: "rime.gemm".into(), version: 1, attrs: gemm_attrs },
            gemm_ops,
            vec![
                Shape::new(FusionDtype::U8, [m, n / 2]),
                Shape::new(FusionDtype::F8E4M3Fn, [m, n / 16]),
            ],
        );
        g.outputs = gemm_res;
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("preexisting nvfp4 gemm prologues");
        let [rep] = &plan.replacements[..] else { panic!("nvfp4 dynamic={dynamic_scale}: {plan:?}") };
        assert_eq!(rep.composite_name, "rime.gemm");
        assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("nvfp4".into())));
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
        assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
        assert_eq!(rep.results.len(), 2);
        let expected_ops: Vec<Option<ValueId>> = if let Some(buf) = out_tscale_buf {
            vec![Some(x), Some(w_f32), Some(buf), Some(scale)]
        } else {
            vec![Some(x), Some(w_f32), Some(scale)]
        };
        let actual_ops: Vec<Option<ValueId>> = rep.operands.iter().map(|s| s.value).collect();
        assert_eq!(actual_ops, expected_ops, "operand/scale/side order for dynamic={dynamic_scale}");
        compile_admitted_replacement(target, rep);
    }

    // 3. Raw SwiGLU -> rime.block_quantize(mxfp8) collapses across rounds into ONE block_quantize.
    {
        let (rows, half) = (64u64, 128u64);
        let mut g = Graph::default();
        let packed = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [rows, half * 2]));
        let gate = add_node(
            &mut g,
            Op::Slice { starts: vec![0, 0], limits: vec![rows, half], strides: vec![1, 1] },
            vec![packed],
            vec![Shape::new(FusionDtype::Bf16, [rows, half])],
        )[0];
        let up = add_node(
            &mut g,
            Op::Slice { starts: vec![0, half], limits: vec![rows, half * 2], strides: vec![1, 1] },
            vec![packed],
            vec![Shape::new(FusionDtype::Bf16, [rows, half])],
        )[0];
        let gf = add_node(&mut g, Op::Convert, vec![gate], vec![Shape::new(FusionDtype::F32, [rows, half])])[0];
        let gs = add_node(&mut g, Op::Unary(UnaryOp::Silu), vec![gf], vec![Shape::new(FusionDtype::F32, [rows, half])])[0];
        let gb = add_node(&mut g, Op::Convert, vec![gs], vec![Shape::new(FusionDtype::Bf16, [rows, half])])[0];
        let sw = add_node(&mut g, Op::Binary(BinaryOp::Mul), vec![gb, up], vec![Shape::new(FusionDtype::Bf16, [rows, half])])[0];
        g.outputs = add_mxfp8_bq(&mut g, sw, rows, half);
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("raw swiglu -> block_quantize");
        let [rep] = &plan.replacements[..] else { panic!("raw swiglu -> bq: {plan:?}") };
        assert_eq!(rep.composite_name, "rime.block_quantize");
        assert!(rep.attrs.iter().any(|(k, v)| k == "fused_gated_swiglu" && *v == AttrVal::Bool(true)));
        assert_eq!(rep.operands[0].value, Some(packed));
        compile_admitted_replacement(target, rep);
    }

    // 4. Raw residual-add RMSNorm -> post-norm elementwise epilogue collapses into ONE row_norm_fwd.
    {
        let (rows, cols) = (64u64, 256u64);
        let mut g = Graph::default();
        let x0 = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [rows, cols]));
        let br = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [rows, cols]));
        let w = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [cols]));
        let bias = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [cols]));
        let stream = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![x0, br], vec![Shape::new(FusionDtype::Bf16, [rows, cols])])[0];
        let (y, _) = build_raw_rmsnorm(&mut g, stream, w, &[rows, cols]);
        let b_bcast = add_node(&mut g, Op::Broadcast { dims: vec![1] }, vec![bias], vec![Shape::new(FusionDtype::Bf16, [rows, cols])])[0];
        let out = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![y, b_bcast], vec![Shape::new(FusionDtype::Bf16, [rows, cols])])[0];
        g.outputs = vec![out, stream];
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("raw residual rmsnorm + epilogue");
        let [rep] = &plan.replacements[..] else { panic!("raw rmsnorm + epilogue: {plan:?}") };
        assert_eq!(rep.composite_name, "rime.row_norm_fwd");
        assert!(rep.attrs.iter().any(|(k, v)| k == "residual" && *v == AttrVal::Str("add".into())));
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
        compile_admitted_replacement(target, rep);
    }

    // 5. `rime.row_norm_fwd(f32) -> Convert(f32 -> bf16) -> Q/K Op::Dot(bf16)` splits across
    //    non-identity float casts and compiles every replacement cleanly.
    {
        let (m, k, n) = (256u64, 256u64, 128u64);
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::F32, [m, k]));
        let w_norm = add_param(&mut g, 1, Shape::new(FusionDtype::F32, [k]));
        let w_q = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [n, k]));
        let w_k = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [n, k]));
        let norm_out = add_rmsnorm(&mut g, x, w_norm, m, k, FusionDtype::F32, 1e-6);
        let y_q = add_node(&mut g, Op::Convert, vec![norm_out[0]], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0];
        let y_k = add_node(&mut g, Op::Convert, vec![norm_out[0]], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0];
        let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
        let q = add_node(&mut g, Op::Dot(ddims.clone()), vec![y_q, w_q], vec![Shape::new(FusionDtype::Bf16, [m, n])])[0];
        let kv = add_node(&mut g, Op::Dot(ddims), vec![y_k, w_k], vec![Shape::new(FusionDtype::Bf16, [m, n])])[0];
        g.outputs = vec![q, kv, norm_out[1]];
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("f32 row_norm -> bf16 cast -> q/k dots");
        assert_eq!(plan.replacements.len(), 3, "expected stats_only + 2 fused gemms: {plan:?}");
        let norm_rep = plan
            .replacements
            .iter()
            .find(|r| r.composite_name == "rime.row_norm_fwd")
            .expect("stats_only norm");
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
        assert_eq!(norm_rep.results.last().and_then(|s| s.value), Some(norm_out[1]));
        let gemms: Vec<_> = plan.replacements.iter().filter(|r| r.composite_name == "rime.gemm").collect();
        assert_eq!(gemms.len(), 2, "expected 2 fused gemms");
        for rep in &gemms {
            assert_eq!(rep.operands[0].value, Some(x), "gemm must read raw F32 x");
            assert!(rep.operands.iter().any(|s| s.value == Some(norm_out[1])), "gemm must bind msq");
            assert!(rep.operands.iter().any(|s| s.value == Some(w_norm)), "gemm must bind w_norm");
            let pro_text = rep
                .attrs
                .iter()
                .find_map(|(k, v)| match (k.as_str(), v) {
                    ("prologue_a", AttrVal::Str(s)) => Some(s.as_str()),
                    _ => None,
                })
                .expect("gemm must carry prologue_a");
            let prog = rime_ptx::codegen::hooks::Program::parse(pro_text).expect("valid prologue_a");
            assert_eq!(prog.outputs()[0].dtype, rime_ptx::codegen::hooks::Dtype::Bf16);
        }
        for rep in &plan.replacements {
            compile_admitted_replacement(target, rep);
        }
    }

    // 5b. `rime.row_norm_fwd(bf16) -> Convert(bf16 -> f32) -> rime.block_quantize(mxfp8)` must
    //     preserve the intermediate BF16 rounding site inside the fused prologue before F32 output.
    {
        let (rows, cols) = (64u64, 256u64);
        let mut g = Graph::default();
        let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [rows, cols]));
        let w_norm = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [cols]));
        let norm_out = add_rmsnorm(&mut g, x, w_norm, rows, cols, FusionDtype::Bf16, 1e-6);
        let y_f32 = add_node(&mut g, Op::Convert, vec![norm_out[0]], vec![Shape::new(FusionDtype::F32, [rows, cols])])[0];
        let bq = add_mxfp8_bq(&mut g, y_f32, rows, cols);
        g.outputs = vec![bq[0], bq[1], norm_out[1]];
        let plan = rewrite_graph_admitted(&g, target, &opts).expect("bf16 norm -> f32 cast -> block_quantize");
        assert_eq!(plan.replacements.len(), 2, "expected stats_only + block_quantize: {plan:?}");
        let bq_rep = plan
            .replacements
            .iter()
            .find(|r| r.composite_name == "rime.block_quantize")
            .expect("fused block_quantize");
        assert_eq!(bq_rep.operands[0].value, Some(x));
        assert!(bq_rep.operands.iter().any(|s| s.value == Some(norm_out[1])));
        let pro_text = bq_rep
            .attrs
            .iter()
            .find_map(|(k, v)| match (k.as_str(), v) {
                ("prologue", AttrVal::Str(s)) => Some(s.as_str()),
                _ => None,
            })
            .expect("block_quantize must carry prologue");
        let prog = rime_ptx::codegen::hooks::Program::parse(pro_text).expect("valid prologue");
        assert_eq!(prog.outputs()[0].dtype, rime_ptx::codegen::hooks::Dtype::F32);
        // Execute the emitted prologue on the PTX interpreter at `x = 1.0`, `msq = 1.0`,
        // `w = 1.003` -> must preserve BF16 rounding (`bf16(1.003)`) before widening to F32.
        let mut x_vals = vec![1.0f32; 32];
        x_vals[0] = 1.003; // lane0 is already stored in BF16 in real kernel; test product rounding via w=1.0078125 * x=1.00390625
        let x_bf16_0 = f32::from_bits((f32_to_bf16_bits(1.0078125) as u32) << 16);
        let w_bf16_0 = f32::from_bits((f32_to_bf16_bits(1.0078125) as u32) << 16);
        x_vals[0] = x_bf16_0;
        let w_vals = vec![w_bf16_0; 32];
        let (got, _) = eval_1lane_hook_ptx(&prog, &x_vals, vec![f32_bytes(&[1.0f32]), bf16_bytes(&w_vals)]);
        let unrounded = x_bf16_0 * w_bf16_0;
        let want_bf16 = f32::from_bits((f32_to_bf16_bits(unrounded) as u32) << 16);
        assert_ne!(unrounded.to_bits(), want_bf16.to_bits(), "witness must distinguish F32 vs BF16 rounding");
        assert_eq!(got[0].to_bits(), want_bf16.to_bits(), "BF16 rounding site must be preserved before F32 widen");
        for rep in &plan.replacements {
            compile_admitted_replacement(target, rep);
        }
    }

    // 6. Rank-changing multi-result roundtrip: rank-3 raw `residual="add"` `RMSNorm`
    //    `[B=4, S=64, K=256]` (3 results `[Y, stream, msq]`, ALL rank-changed to `[256, 256]` /
    //    `[256]`, with BOTH `stream` and `msq` internal in Round 0) splitting across rounds into
    //    `stats_only` + rank-3 `Op::Dot([4, 64, 256] @ [256, 128])` reading BOTH `stream` and `msq`.
    {
        let (b, s, k, n) = (4u64, 64u64, 256u64, 128u64);
        let mut g = Graph::default();
        let x0 = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [b, s, k]));
        let br = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [b, s, k]));
        let w_norm = add_param(&mut g, 2, Shape::new(FusionDtype::Bf16, [k]));
        let w_q = add_param(&mut g, 3, Shape::new(FusionDtype::Bf16, [k, n]));
        let w_k = add_param(&mut g, 4, Shape::new(FusionDtype::Bf16, [k, n]));

        let stream = add_node(&mut g, Op::Binary(BinaryOp::Add), vec![x0, br], vec![Shape::new(FusionDtype::Bf16, [b, s, k])])[0];
        let (y, msq) = build_raw_rmsnorm(&mut g, stream, w_norm, &[b, s, k]);

        let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] };
        let q = add_node(&mut g, Op::Dot(ddims.clone()), vec![y, w_q], vec![Shape::new(FusionDtype::Bf16, [b, s, n])])[0];
        let kv = add_node(&mut g, Op::Dot(ddims), vec![y, w_k], vec![Shape::new(FusionDtype::Bf16, [b, s, n])])[0];
        g.outputs = vec![q, kv];

        let plan = rewrite_graph_admitted(&g, target, &opts).expect("rank-3 residual rmsnorm -> split gemms");
        assert_eq!(plan.replacements.len(), 3, "expected stats_only + 2 rank-3 gemms: {plan:?}");
        let norm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").expect("stats_only");
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "residual" && *v == AttrVal::Str("add".into())));
        assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
        // Both `stream` (result 0) and `msq` (result 2) MUST bind to their distinct exact original
        // `ValueId`s (never aliased to `y` across rank-changing adapter reshapes).
        assert_eq!(norm_rep.results[0].value, Some(stream), "result 0 must bind exact residual stream");
        assert_eq!(norm_rep.results[1].value, None, "result 1 (inv) must stay auxiliary");
        assert_eq!(norm_rep.results[2].value, Some(msq), "result 2 must bind exact msq");
        for rep in plan.replacements.iter().filter(|r| r.composite_name == "rime.gemm") {
            assert_eq!(rep.operands[0].value, Some(stream), "gemm operand 0 must read stats_only stream");
            assert!(rep.operands.iter().any(|s| s.value == Some(msq)), "gemm must read stats_only msq");
            assert!(!rep.operands.iter().any(|s| s.value == Some(y)), "gemm must never alias erased y");
        }
        for rep in &plan.replacements {
            compile_admitted_replacement(target, rep);
        }
    }

    // 7. Non-saturating FP8 `Op::Convert` overflow semantics vs explicitly clamped saturating
    //    quantize — verified by real PTX execution (`run_compiled_launch` + `eval_1lane_hook_ptx`):
    //    (a) BF16 `rime.row_norm_fwd` with weight `512` on unit inputs -> unclamped
    //        `Op::Convert(bf16 -> f8_e4m3fn)` MUST yield `NaN` (`0x7f`), NOT `448` (`0x7e`),
    //        both via `row_hook_fusion` (live compiled `row_norm_fwd` PTX) and `rms_split_fusion`
    //        (`rime.gemm(prologue_a)`), as well as ordinary `capture_prologue`;
    //    (b) Explicitly clamped `Clamp(-448, y, 448) -> Convert(f8_e4m3fn)` MUST saturate
    //        `512 -> +448 (0x7e)` and `-512 -> -448 (0xfe)` cleanly;
    //    (c) Both unclamped `Convert -> F8E5M2` (non-saturating `|x| >= 61440 -> ±Inf`, NaN -> NaN)
    //        and clamped `Clamp(-57344, x, 57344) -> Convert(f8_e5m2)` (saturating `±57344`) are
    //        admitted cleanly across `capture_prologue` and `row_norm_fwd` epilogue.
    {
        // 7a-i. Live compiled `rime.row_norm_fwd(bf16) -> Convert(bf16 -> f8_e4m3fn) -> Convert(f32)`
        //       vs explicitly clamped `Clamp(-448, y, 448) -> Convert(bf16 -> f8_e4m3fn) -> Convert(f32)`.
        let (rows, cols) = (1u64, 32u64);
        let mut weights = vec![1.0f32; cols as usize];
        weights[0] = 512.0;
        weights[1] = -512.0;
        weights[2] = 464.0; // exact RNE tie -> 448.0 (`0x7e`)
        weights[3] = 448.0;
        weights[4] = 1.0;
        let x_unit = vec![1.0f32; cols as usize];

        for clamped in [false, true] {
            let mut g = Graph::default();
            let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [rows, cols]));
            let w = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [cols]));
            let norm_out = add_rmsnorm(&mut g, x, w, rows, cols, FusionDtype::Bf16, 0.0);
            let pre_cvt = if clamped {
                let lo = add_node(&mut g, Op::Constant(ScalarConst::from_f32(-448.0)), vec![], vec![Shape::new(FusionDtype::Bf16, [])])[0];
                let hi = add_node(&mut g, Op::Constant(ScalarConst::from_f32(448.0)), vec![], vec![Shape::new(FusionDtype::Bf16, [])])[0];
                let lo_b = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![lo], vec![Shape::new(FusionDtype::Bf16, [rows, cols])])[0];
                let hi_b = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![hi], vec![Shape::new(FusionDtype::Bf16, [rows, cols])])[0];
                add_node(&mut g, Op::Clamp, vec![lo_b, norm_out[0], hi_b], vec![Shape::new(FusionDtype::Bf16, [rows, cols])])[0]
            } else {
                norm_out[0]
            };
            let fp8 = add_node(&mut g, Op::Convert, vec![pre_cvt], vec![Shape::new(FusionDtype::F8E4M3Fn, [rows, cols])])[0];
            let out_f32 = add_node(&mut g, Op::Convert, vec![fp8], vec![Shape::new(FusionDtype::F32, [rows, cols])])[0];
            g.outputs = vec![out_f32, norm_out[1]];
            let plan = rewrite_graph_admitted(&g, target, &opts).expect("norm -> fp8 -> f32 hook");
            let [rep] = &plan.replacements[..] else { panic!("norm->fp8->f32 clamped={clamped}: {plan:?}") };
            let launches = compile_admitted_replacement(target, rep);
            let outs = run_compiled_launch(
                &launches[0],
                vec![bf16_bytes(&x_unit), bf16_bytes(&weights)],
                &[(cols as usize) * 4, 4],
            );
            let got: Vec<f32> = outs[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            if clamped {
                assert_eq!(got[0], 448.0, "clamped +512 must saturate to +448.0");
                assert_eq!(got[1], -448.0, "clamped -512 must saturate to -448.0");
            } else {
                assert!(got[0].is_nan(), "unclamped +512 must overflow to E4M3Fn NaN, got {}", got[0]);
                assert!(got[1].is_nan(), "unclamped -512 must overflow to E4M3Fn NaN, got {}", got[1]);
            }
            assert_eq!(got[2], 448.0, "464.0 RNE tie must round to 448.0");
            assert_eq!(got[3], 448.0, "448.0 must stay 448.0");
            assert_eq!(got[4], 1.0, "1.0 must stay 1.0");
        }

        // 7a-ii. `rms_split_fusion` (`rime.row_norm_fwd(bf16) -> Convert(f8_e4m3fn) -> Op::Dot`)
        //        AND ordinary `capture_prologue` (`Convert(bf16 -> f8_e4m3fn) -> Op::Dot`).
        {
            let (m, k, n) = (256u64, 256u64, 256u64);
            let mut g = Graph::default();
            let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [m, k]));
            let w_norm = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [k]));
            let w_gemm = add_param(&mut g, 2, Shape::new(FusionDtype::F8E4M3Fn, [n, k]));
            let norm_out = add_rmsnorm(&mut g, x, w_norm, m, k, FusionDtype::Bf16, 0.0);
            let y_fp8 = add_node(&mut g, Op::Convert, vec![norm_out[0]], vec![Shape::new(FusionDtype::F8E4M3Fn, [m, k])])[0];
            let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
            let out = add_node(&mut g, Op::Dot(ddims), vec![y_fp8, w_gemm], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
            g.outputs = vec![out, norm_out[1]];
            let plan = rewrite_graph_admitted(&g, target, &opts).expect("norm -> fp8 -> dot split");
            let gemm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("fused fp8 gemm");
            let pro_text = gemm_rep.attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
                ("prologue_a", AttrVal::Str(s)) => Some(s.as_str()),
                _ => None,
            }).expect("fp8 gemm prologue_a");
            let prog = rime_ptx::codegen::hooks::Program::parse(pro_text).expect("valid prologue_a");
            let (out_f32, out_u8) = eval_1lane_hook_ptx(&prog, &x_unit, vec![f32_bytes(&[1.0f32]), bf16_bytes(&weights)]);
            assert!(out_f32[0].is_nan() && (out_u8[0] & 0x7f) == 0x7f, "split norm weight 512 must produce E4M3Fn NaN");
            assert!(out_f32[1].is_nan() && (out_u8[1] & 0x7f) == 0x7f, "split norm weight -512 must produce E4M3Fn NaN");
            assert_eq!(out_u8[2], 0x7e, "split norm 464 tie -> 448");
            assert_eq!(out_u8[3], 0x7e, "split norm 448 -> 448");
            for rep in &plan.replacements {
                compile_admitted_replacement(target, rep);
            }
        }
        {
            // Ordinary `capture_prologue`: unclamped `Convert(bf16 -> f8_e4m3fn) -> Op::Dot`.
            let (m, k, n) = (256u64, 256u64, 256u64);
            let mut g = Graph::default();
            let a_bf16 = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [m, k]));
            let b_fp8 = add_param(&mut g, 1, Shape::new(FusionDtype::F8E4M3Fn, [n, k]));
            let a_fp8 = add_node(&mut g, Op::Convert, vec![a_bf16], vec![Shape::new(FusionDtype::F8E4M3Fn, [m, k])])[0];
            let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
            let out = add_node(&mut g, Op::Dot(ddims), vec![a_fp8, b_fp8], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
            g.outputs = vec![out];
            let plan = rewrite_graph_admitted(&g, target, &opts).expect("prologue convert -> fp8 gemm");
            let [rep] = &plan.replacements[..] else { panic!("prologue fp8: {plan:?}") };
            let pro_text = rep.attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
                ("prologue_a", AttrVal::Str(s)) => Some(s.as_str()),
                _ => None,
            }).expect("prologue_a");
            let prog = rime_ptx::codegen::hooks::Program::parse(pro_text).expect("valid prologue_a");
            let (out_f32, out_u8) = eval_1lane_hook_ptx(&prog, &weights, vec![]);
            assert!(out_f32[0].is_nan() && (out_u8[0] & 0x7f) == 0x7f, "prologue Convert(512 -> E4M3Fn) must yield NaN");
            assert_eq!(out_u8[3], 0x7e, "prologue Convert(448 -> E4M3Fn) must yield 448");
            compile_admitted_replacement(target, rep);
        }

        // 7c. Admitted `Convert -> F8E5M2` (both unclamped non-saturating `|x| >= 61440 -> ±Inf`
        //     and explicitly clamped saturating `[-57344, +57344] -> ±57344`): verified on BOTH
        //     ordinary `capture_prologue` (`bf16 -> f8_e5m2 -> Op::Dot`) and live compiled
        //     `rime.row_norm_fwd(bf16) -> Convert(f8_e5m2) -> Convert(f32)` PTX execution.
        let mut e5_inputs = vec![1.0f32; cols as usize];
        e5_inputs[0] = 65536.0;
        e5_inputs[1] = -65536.0;
        e5_inputs[2] = 61440.0; // exact odd-LSB RNE tie -> +Inf (`0x7c`)
        e5_inputs[3] = 61439.5; // strictly below tie -> max finite `57344.0` (`0x7b`)
        e5_inputs[4] = 57344.0; // max finite E5M2 (`0x7b`)
        e5_inputs[5] = 1.0;
        e5_inputs[6] = f32::NAN; // NaN must stay NaN, never overwritten by ±Inf

        for clamped in [false, true] {
            let (m, k, n) = (256u64, 256u64, 256u64);
            let mut g = Graph::default();
            let a_bf16 = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [m, k]));
            let b_e5m2 = add_param(&mut g, 1, Shape::new(FusionDtype::F8E5M2, [n, k]));
            let pre = if clamped {
                let lo = add_node(&mut g, Op::Constant(ScalarConst::from_f32(-57344.0)), vec![], vec![Shape::new(FusionDtype::Bf16, [])])[0];
                let hi = add_node(&mut g, Op::Constant(ScalarConst::from_f32(57344.0)), vec![], vec![Shape::new(FusionDtype::Bf16, [])])[0];
                let lo_b = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![lo], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0];
                let hi_b = add_node(&mut g, Op::Broadcast { dims: vec![] }, vec![hi], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0];
                add_node(&mut g, Op::Clamp, vec![lo_b, a_bf16, hi_b], vec![Shape::new(FusionDtype::Bf16, [m, k])])[0]
            } else {
                a_bf16
            };
            let a_e5m2 = add_node(&mut g, Op::Convert, vec![pre], vec![Shape::new(FusionDtype::F8E5M2, [m, k])])[0];
            let ddims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
            let out = add_node(&mut g, Op::Dot(ddims), vec![a_e5m2, b_e5m2], vec![Shape::new(FusionDtype::F32, [m, n])])[0];
            g.outputs = vec![out];
            let plan = rewrite_graph_admitted(&g, target, &opts).expect("e5m2 prologue test");
            let [rep] = &plan.replacements[..] else { panic!("e5m2 prologue clamped={clamped}: {plan:?}") };
            let pro_text = rep
                .attrs
                .iter()
                .find_map(|(k, v)| match (k.as_str(), v) {
                    ("prologue_a", AttrVal::Str(s)) => Some(s.as_str()),
                    _ => None,
                })
                .expect("e5m2 prologue_a");
            let prog = rime_ptx::codegen::hooks::Program::parse(pro_text).expect("valid e5m2 prologue_a");
            let (out_f32, out_u8) = eval_1lane_hook_ptx(&prog, &e5_inputs, vec![]);
            if clamped {
                assert_eq!(out_u8[0], 0x7b, "clamped +65536 must saturate to +57344 (0x7b)");
                assert_eq!(out_u8[1], 0xfb, "clamped -65536 must saturate to -57344 (0xfb)");
                assert_eq!(out_u8[2], 0x7b, "clamped +61440 must saturate to +57344 (0x7b)");
            } else {
                assert!(out_f32[0].is_infinite() && out_f32[0].is_sign_positive() && out_u8[0] == 0x7c, "unclamped +65536 -> +Inf (0x7c)");
                assert!(out_f32[1].is_infinite() && out_f32[1].is_sign_negative() && out_u8[1] == 0xfc, "unclamped -65536 -> -Inf (0xfc)");
                assert!(out_f32[2].is_infinite() && out_f32[2].is_sign_positive() && out_u8[2] == 0x7c, "unclamped 61440 RNE tie -> +Inf (0x7c)");
                assert!(out_f32[6].is_nan() && (out_u8[6] & 0x7f) > 0x7c, "unclamped NaN must stay NaN (0x{:02x})", out_u8[6]);
            }
            assert_eq!(out_u8[3], 0x7b, "61439.5 below tie must round to 57344 (0x7b)");
            assert_eq!(out_u8[4], 0x7b, "57344 must stay 57344 (0x7b)");
            assert_eq!(out_u8[5], 0x3c, "1.0 must stay 1.0 (0x3c)");
            compile_admitted_replacement(target, rep);
        }

        // 7d. Live compiled `rime.row_norm_fwd(bf16) -> Convert(f8_e5m2) -> Convert(f32)` PTX
        //     execution witness verifying non-saturating E5M2 overflow inside a fused norm epilogue.
        {
            let mut e5_weights = vec![1.0f32; cols as usize];
            e5_weights[0] = 65536.0;
            e5_weights[1] = -65536.0;
            e5_weights[2] = 61440.0; // exact odd-LSB RNE tie -> +Inf
            e5_weights[3] = 61184.0; // BF16-exact value strictly below 61440 -> +57344.0
            e5_weights[4] = 57344.0;
            let mut g = Graph::default();
            let x = add_param(&mut g, 0, Shape::new(FusionDtype::Bf16, [rows, cols]));
            let w = add_param(&mut g, 1, Shape::new(FusionDtype::Bf16, [cols]));
            let norm_out = add_rmsnorm(&mut g, x, w, rows, cols, FusionDtype::Bf16, 0.0);
            let y_e5m2 = add_node(&mut g, Op::Convert, vec![norm_out[0]], vec![Shape::new(FusionDtype::F8E5M2, [rows, cols])])[0];
            let y_f32 = add_node(&mut g, Op::Convert, vec![y_e5m2], vec![Shape::new(FusionDtype::F32, [rows, cols])])[0];
            g.outputs = vec![y_f32, norm_out[1]];
            let plan = rewrite_graph_admitted(&g, target, &opts).expect("norm -> e5m2 -> f32");
            let [rep] = &plan.replacements[..] else { panic!("norm->e5m2->f32: {plan:?}") };
            let launches = compile_admitted_replacement(target, rep);
            let outs = run_compiled_launch(
                &launches[0],
                vec![bf16_bytes(&x_unit), bf16_bytes(&e5_weights)],
                &[(cols as usize) * 4, 4],
            );
            let got: Vec<f32> = outs[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert!(got[0].is_infinite() && got[0].is_sign_positive(), "norm+65536 -> +Inf, got {}", got[0]);
            assert!(got[1].is_infinite() && got[1].is_sign_negative(), "norm-65536 -> -Inf, got {}", got[1]);
            assert!(got[2].is_infinite() && got[2].is_sign_positive(), "norm+61440 tie -> +Inf, got {}", got[2]);
            assert_eq!(got[3], 57344.0, "norm+61184 -> 57344.0");
            assert_eq!(got[4], 57344.0, "norm+57344 -> 57344.0");
            assert_eq!(got[5], 1.0, "norm+1.0 -> 1.0");
        }
    }
}
