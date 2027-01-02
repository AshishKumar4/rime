use super::*;
use crate::codegen::abi::compute_ptx_blake3;
use crate::codegen::inst::{PtxBody, PtxInst, PtxStmt, ScalarOp};
use crate::codegen::ir::{KernelDirectives, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::numbers::{self, Argument, Shape};
use crate::ptxas::{assemble_ptx, probe_ptxas_version, ptxas_scratch_dir, ptxas_supports_target, resolve_ptxas_from_env};
use rime_facts::TargetSm;

const TARGETS: [TargetSm; 7] = [
    TargetSm::Sm80, TargetSm::Sm86, TargetSm::Sm89, TargetSm::Sm90a,
    TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a,
];

fn kernel(lines: &str) -> PtxKernel {
    PtxKernel {
        name: "transform".into(),
        params: vec![
            PtxParam { name: "out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        ],
        directives: KernelDirectives { reqntid: Some([64, 1, 1]), ..Default::default() },
        extern_shared_sym: Some("tile".into()),
        reg_decls: vec![
            PtxRegDecl::bank(PtxType::U32, "%r", 16),
            PtxRegDecl::bank(PtxType::U64, "%d", 4),
            PtxRegDecl::bank(PtxType::F32, "%f", 6),
            PtxRegDecl::bank(PtxType::Pred, "%p", 4),
            PtxRegDecl::bank(PtxType::U16, "%h", 4),
        ],
        body: PtxBody::from(vec![format!(
            "ld.param.u64 %d0, [out]; ld.param.u32 %r0, [n]; mov.u32 %r1, %tid.x;
             mad.wide.u32 %d1, %r1, 4, %d0; {lines} ret;"
        )]),
    }
}

fn execute(k: &PtxKernel) -> Vec<u8> {
    let arguments = [("out", Argument::Buffer { buffer: 0, first: 0 }), ("n", Argument::Word(7))];
    let shape = Shape { grid: [1; 3], block: [64, 1, 1], cluster: [1; 3], shared_bytes: 256, turns: 8 };
    numbers::run(k.body.stmts().unwrap(), Some("tile"), shape, &arguments, vec![vec![0; 256]])
        .unwrap().buffers.remove(0)
}

fn compare_all(lines: &str, check: impl Fn(&[PtxStmt])) {
    let raw = kernel(lines);
    let expected = execute(&raw);
    for sm in TARGETS {
        let optimized = optimize_kernel(raw.clone(), NvidiaTargetFacts::for_sm(sm).unwrap(), &[]).unwrap();
        audit_kernel_ir(&optimized).unwrap();
        assert_eq!(execute(&optimized), expected, "{sm:?}");
        check(optimized.body.stmts().unwrap());
    }
}

fn scalar_count(body: &[PtxStmt], kind: ScalarOp) -> usize {
    body.iter().filter(|stmt| matches!(stmt, PtxStmt::Op { inst: PtxInst::Scalar { op, .. }, .. } if *op == kind)).count()
}

#[test]
fn relaxed_conversion_and_bit_identities_preserve_storage_width_and_class() {
    use crate::codegen::ir::{MmaDType, PtxModule};
    use crate::codegen::legalize::{IsaRequest, legalize_nvidia_request_with_facts};

    let raw = kernel("
        cvt.u16.u32 %r2, 65537;
        setp.lt.u32 %p0, %r1, %r0;
        selp.u32 %r3, 65538, 131075, %p0;
        cvt.u16.u32 %r4, %r3;
        or.b32 %f0, %r0, 0;
        mov.b32 %r5, %f0;
        add.u32 %r6, %r4, %r2;
        add.u32 %r7, %r6, %r5;
        st.global.u32 [%d1], %r7;
    ");
    let expected = execute(&raw);
    let ptxas = resolve_ptxas_from_env().unwrap().map(|path| {
        let version = probe_ptxas_version(&path).unwrap().0;
        (path, version)
    });
    for sm in TARGETS {
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let result = optimize_kernel(raw.clone(), facts, &[]).unwrap();
        assert_eq!(execute(&result), expected);
        let body = result.body.stmts().unwrap();
        assert_eq!(scalar_count(body, ScalarOp::CvtU16U32), 2);
        assert_eq!(scalar_count(body, ScalarOp::OrB32), 0);
        if let Some((path, version)) = &ptxas && ptxas_supports_target(*version, sm) {
            let isa = legalize_nvidia_request_with_facts(IsaRequest {
                target_sm: sm, mma_dtype: MmaDType::Bf16, tile_m: 1, tile_n: 1, tile_k: 1,
                stages: 1, smem_bytes: 0, tmem_columns: 0, threads_per_block: 64,
                cluster_ctas: 1, allow_nonportable_cluster: false, uses_tma: false, uses_mma: false,
                uses_cta_group_2: false, uses_clc: false, uses_pdl: false,
            }, facts).unwrap();
            let module = PtxModule {
                ptx_version: isa.ptx_version,
                target_sm: sm, kernels: vec![result], mma_throughput: false,
            };
            let scratch = ptxas_scratch_dir(&std::env::current_dir().unwrap().join("target")).unwrap();
            assemble_ptx(&module.emit_text().unwrap(), sm, path, &scratch, &[]).unwrap();
        }
    }
}

#[test]
fn quotient_copy_does_not_reach_the_earlier_remainder() {
    // The two halfwords are independent live results of a warp split.
    let raw = kernel("
        mov.u32 %r2, 0;
        mov.u32 %r3, %tid.x;
        rem.u32 %r4, %r3, 32;
        mov.u32 %r2, %r3;
        div.u32 %r5, %r2, 32;
        st.global.u16 [%d1], %r4;
        st.global.u16 [%d1+2], %r5;
    ");
    let expected: Vec<u8> = (0..64u16).flat_map(|t| [t % 32, t / 32]).flat_map(u16::to_le_bytes).collect();
    assert_eq!(execute(&raw), expected);
    for sm in TARGETS {
        let optimized = optimize_kernel(raw.clone(), NvidiaTargetFacts::for_sm(sm).unwrap(), &[]).unwrap();
        assert_eq!(execute(&optimized), expected, "{sm:?}");
    }
}

#[test]
fn cross_warp_exchange_and_quotients_keep_a_cut() {
    compare_all("
        bar.sync 0;
        mov.u32 %r2, tile;
        mad.lo.u32 %r3, %r1, 4, %r2;
        st.shared.u32 [%r3], %r1;
        bar.sync 0;
        xor.b32 %r4, %r1, 32;
        mad.lo.u32 %r5, %r4, 4, %r2;
        bar.sync 0;
        ld.shared.u32 %r6, [%r5];
        ld.shared.u32 %r7, [%r5];
        div.u32 %r8, %r6, %r0;
        rem.u32 %r9, %r7, %r0;
        add.u32 %r10, %r8, %r9;
        st.global.u32 [%d1], %r10;
    ", |body| {
        assert_eq!(body.iter().filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::BarSync { .. }, .. })).count(), 1);
        assert_eq!(scalar_count(body, ScalarOp::RemU32), 0);
        assert_eq!(body.iter().filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Load { space: crate::codegen::inst::Space::Shared, .. }, .. })).count(), 1);
    });
}

#[test]
fn loop_back_edges_aliases_and_conditional_writes_are_observable() {
    compare_all("
        mov.u32 %r2, 0;
        mov.u32 %r3, %r1;
        L:
        mul.lo.u32 %r4, %r2, 13;
        mul.lo.u32 %r11, %r0, %r2;
        add.u32 %r12, %r4, %r11;
        add.u32 %r5, %r3, %r12;
        mov.u32 %r3, %r5;
        add.u32 %r2, %r2, 1;
        setp.lt.u32 %p0, %r2, %r0;
        @%p0 bra L;
        mov.u64 %d2, %d1;
        st.global.u32 [%d1], %r3;
        setp.lt.u32 %p1, %r1, %r0;
        @%p1 st.global.u32 [%d2], %r0;
        ld.global.u32 %r6, [%d1];
        mov.u32 %r7, %r6;
        @%p1 mov.u32 %r6, %r1;
        add.u32 %r8, %r7, %r6;
        st.global.u32 [%d2], %r8;
    ", |body| {
        let loop_body = body.iter().position(|s| matches!(s, PtxStmt::Label(_))).unwrap();
        assert_eq!(scalar_count(&body[loop_body..], ScalarOp::MulLoU32), 0);
    });
}

#[test]
fn double_swizzle_boolean_and_half_select() {
    compare_all("
        shl.b32 %r2, %r1, 5;
        shr.u32 %r3, %r2, 3;
        and.b32 %r4, %r3, 0x70;
        xor.b32 %r5, %r2, %r4;
        shr.u32 %r6, %r5, 3;
        and.b32 %r7, %r6, 0x70;
        xor.b32 %r8, %r5, %r7;
        setp.lt.u32 %p0, %r1, %r0;
        selp.u32 %r9, 1, 0, %p0;
        setp.ne.u32 %p1, %r9, 0;
        cvt.u16.u32 %h0, %r8;
        cvt.u32.u16 %r10, %h0;
        selp.u32 %r11, %r10, 0, %p1;
        cvt.u16.u32 %h1, %r11;
        st.global.u16 [%d1], %h1;
        st.global.u16 [%d1 + 2], %h0;
    ", |body| {
        assert_eq!(scalar_count(body, ScalarOp::XorB32), 0);
        assert_eq!(scalar_count(body, ScalarOp::SelpU32), 0);
        assert_eq!(scalar_count(body, ScalarOp::SelpU16), 1);
    });
}

#[test]
fn rounding_boundary_survives_exact_reciprocal() {
    compare_all("
        mov.f32 %f0, 0f3f800001;
        mov.f32 %f1, 0f3f7ffffe;
        mul.rn.f32 %f2, %f0, %f1;
        add.f32 %f3, %f2, 0fbf800000;
        div.rn.f32 %f4, %f3, 0f40000000;
        st.global.f32 [%d1], %f4;
    ", |body| {
        assert_eq!(scalar_count(body, ScalarOp::MulRnF32), 2);
        assert_eq!(scalar_count(body, ScalarOp::FmaF32), 0);
        assert_eq!(scalar_count(body, ScalarOp::DivF32), 0);
    });
}
#[test]
fn certified_artifacts_bind_the_optimized_body() {
    use crate::codegen::gemm::{GemmCodegenSpec, emit_gemm_ptx};
    use crate::codegen::ir::{MmaDType, SwizzleMode};
    use crate::codegen::reduction::{ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel};
    for sm in TARGETS {
        let reduction = emit_reduction_kernel(ReductionSpec {
            target_sm: sm, kind: ReductionKind::RmsNorm, io_dtype: ReductionIoDType::Bf16,
            epilogue: ReductionEpilogue::Plain, has_weight: true, has_bias: false,
            has_residual: false, accurate: false, uses_pdl: false, threads_per_block: 128, row_width_hint: 256,
        }).unwrap();
        let gemm = emit_gemm_ptx(&GemmCodegenSpec {
            symbol: "product".into(), target_sm: sm, dtype: MmaDType::Bf16,
            tile_m: 64, tile_n: 64, tile_k: 32, stages: 2, cluster_ctas: 1,
            swizzle: match sm {
                TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a => SwizzleMode::B64,
                _ => SwizzleMode::None,
            },
            uses_cta_group_2: false, uses_pdl: false, allow_nonportable_cluster: false,
        }).unwrap();
        for artifact in [gemm, reduction] {
            let text = artifact.module.emit_text().unwrap();
            assert_eq!(artifact.formal_abi.ptx_blake3, compute_ptx_blake3(&text));
            assert!(artifact.known_defects.is_empty());
            artifact.formal_abi.validate_self().unwrap();
            audit_kernel_ir(&artifact.module.kernels[0]).unwrap();
        }
    }
}

#[test]
fn accumulator_initialization_stays_in_the_consumer_role() {
    let k = PtxKernel {
        directives: KernelDirectives { reqntid: Some([256, 1, 1]), minnctapersm: Some(1), ..Default::default() },
        body: PtxBody::from(vec![String::from("
            ld.param.u64 %d0, [out];
            mov.u32 %r1, %tid.x;
            setp.lt.u32 %p0, %r1, 128;
            @%p0 bra producer;
            setmaxnreg.inc.sync.aligned.u32 232;
            setp.eq.u32 %p1, %r1, 128;
            @%p1 bra right;
            mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
            mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
            bra join;
            right:
            mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
            mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
            join:
            mov.u32 %r2, 0; mov.u32 %r3, 0; mov.u32 %r4, 0;
            mov.u32 %r5, 0; mov.u32 %r6, 0; mov.u32 %r7, 0;
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r2, %r3, %r4, %r5}, {%r6, %r7}, {%f0, %f1, %f2, %f3};
            mad.wide.u32 %d1, %r1, 4, %d0;
            st.global.f32 [%d1], %f0;
            ret;
            producer:
            setmaxnreg.dec.sync.aligned.u32 40;
            ret;
        ")]),
        ..kernel("")
    };
    let result = optimize_kernel(k, NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap(), &[]).unwrap();
    audit_kernel_ir(&result).unwrap();
    let body = result.body.stmts().unwrap();
    assert_eq!(scalar_count(body, ScalarOp::MovF32), 4);
    assert_eq!(body.iter().filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::SetMaxNReg { .. }, .. })).count(), 2);
}

#[test]
fn overwriting_one_packed_field_changes_the_word() {
    compare_all("
        mov.b32 {%h0, %h1}, %r1;
        cvt.u16.u32 %h1, %r0;
        mov.b32 %r2, {%h0, %h1};
        st.global.u32 [%d1], %r2;
    ", |body| assert!(body.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Pack { .. }, .. }))));
}

#[test]
fn narrow_load_can_feed_a_packed_result() {
    compare_all("
        mov.u32 %r2, tile;
        mad.lo.u32 %r3, %r1, 4, %r2;
        st.shared.u32 [%r3], %r1;
        bar.sync 0;
        ld.shared.u16 %r4, [%r3];
        cvt.u16.u32 %h0, %r4;
        cvt.u16.u32 %h1, %r0;
        mov.b32 %r5, {%h0, %h1};
        st.global.u32 [%d1], %r5;
    ", |body| assert_eq!(scalar_count(body, ScalarOp::CvtU16U32), 1));
}

#[test]
fn cached_global_accesses_preserve_memory_effects() {
    use crate::codegen::inst::{GlobalCache, Space, parse_ptx_body};
    let lines = [
        "ld.global.cs.v4.b32 {%r2,%r3,%r4,%r5}, [%d1];",
        "ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%d1];",
        "ld.global.cv.u32 %r6, [%d1];",
        "st.global.cs.v4.b32 [%d1], {%r2,%r3,%r4,%r5};",
    ];
    let ops = parse_ptx_body(&lines).unwrap();
    let printed: Vec<_> = ops.iter().map(ToString::to_string).collect();
    assert_eq!(parse_ptx_body(&printed).unwrap(), ops);
    for line in ["st.global.nc.b32 [%d1], %r2;", "st.global.cv.b32 [%d1], %r2;",
                 "ld.shared.cs.u32 %r2, [%r3];", "ld.global.wt.u32 %r2, [%d1];"] {
        assert!(parse_ptx_body(&[line]).is_err());
    }
    for (hint, effect) in [("cs", GlobalCache::Streaming), ("cv", GlobalCache::Refetch),
                            ("nc", GlobalCache::NonCoherent)] {
        compare_all(&format!("
            st.global.cs.u32 [%d1], %r1;
            ld.global.{hint}.u32 %r2, [%d1];
            ld.global.{hint}.u32 %r3, [%d1];
            ld.global.u32 %r4, [%d1];
            add.u32 %r5, %r2, %r3;
            add.u32 %r6, %r4, %r5;
            st.global.u32 [%d1], %r6;
        "), |body| {
            let reads = body.iter().filter_map(|s| match s {
                PtxStmt::Op { inst: PtxInst::Load { space, .. }, .. } if space.is_global() => Some(*space),
                _ => None,
            }).collect::<Vec<_>>();
            if effect == GlobalCache::Streaming {
                assert!(reads.is_empty());
            } else {
                assert_eq!(reads, [Space::Cached(effect), Space::Cached(effect), Space::Global]);
            }
        });
    }
}
