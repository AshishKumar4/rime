//! Unified, target-parameterized post-lowering PTX optimization pipeline (`#![forbid(unsafe_code)]`).
//!
//! Every kernel emitted by `rime-ptx` (`TiledProgram`/`cute/`, `gemm/`, `attention/`, `rows/`,
//! `recurrence/`, `loops/`, `reduction/`) flows through [`optimize_kernel`] at the single
//! [`crate::codegen::certify::certify_kernel_turning`] certification funnel right before
//! `audit_kernel_ir`, `static_buffer_starts`, `check_transactions`, and `audit_protocol`.
//!
//! Parameterized uniformly across ALL NVIDIA architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90a`,
//! `sm_100a`, `sm_103a`, `sm_120a`) through [`NvidiaTargetFacts`] and structured [`PtxInst`] traits.
//! Core `ptxas`-shaping algorithms adapted from MIT-licensed `rysana-os/ftlc`
//! (Copyright (c) 2026 Rysana, Inc.).

pub mod addresses;
pub mod analysis;
pub mod arith;
pub mod cfg;
pub mod coalesce;
pub mod convergence;
pub mod gvn;
pub mod ir;
pub mod memory;
pub mod placement;

use crate::codegen::ir::PtxKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::opt::analysis::split_local_webs;
use crate::codegen::opt::cfg::{CfgInfo, cleanup_cfg};
use crate::codegen::opt::ir::OptFunc;

/// Diagnostics summary returned by [`optimize_kernel_with_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptStats {
    pub stmts_before: usize,
    pub stmts_after: usize,
    pub regs_before: usize,
    pub regs_after: usize,
    pub rounds: usize,
}

/// Optimizes `kernel` in place for the target described by `facts`, returning the optimized
/// [`PtxKernel`] with minimal register declarations and preserved `rings` / `samples`.
///
/// If lifting fails (e.g., an already-malformed body whose parse error must travel to
/// `audit_kernel_ir`), returns the original kernel untouched so `audit_kernel_ir` reports the exact
/// emitter defect.
pub fn optimize_kernel(kernel: PtxKernel, facts: NvidiaTargetFacts) -> PtxKernel {
    optimize_kernel_with_stats(kernel, facts).0
}

/// Runs the full post-lowering PTX optimization pipeline and returns `(optimized_kernel, stats)`.
pub fn optimize_kernel_with_stats(
    kernel: PtxKernel,
    facts: NvidiaTargetFacts,
) -> (PtxKernel, OptStats) {
    let stmts_before = match kernel.body.stmts() {
        Ok(s) => s.len(),
        Err(_) => return (kernel, OptStats::default()),
    };
    let Ok(mut func) = OptFunc::lift(&kernel, facts) else {
        return (kernel, OptStats { stmts_before, stmts_after: stmts_before, ..OptStats::default() });
    };
    let regs_before = func.regs.len();

    // Stage 0: Initial CFG cleanup + block-local scratch web splitting (exposes SSA webs).
    cleanup_cfg(&mut func);
    let mut cfg = CfgInfo::compute(&mut func);
    split_local_webs(&mut func, &cfg);

    // Stage 1: Iterative scalar/GVN/boolean/arithmetic/memory/address convergence (bounded O(|IR|)).
    let mut rounds = 0usize;
    for _ in 0..2 {
        rounds += 1;
        let mut changed = false;
        changed |= gvn::propagate_and_fold(&mut func, &cfg);
        changed |= gvn::plan_booleans_and_flip_twins(&mut func, &cfg);
        changed |= gvn::dominator_gvn(&mut func, &cfg);
        changed |= arith::optimize_arithmetic(&mut func, &cfg);
        changed |= gvn::propagate_and_fold(&mut func, &cfg);
        changed |= memory::optimize_memory_and_barriers(&mut func, &cfg);
        changed |= addresses::optimize_addresses(&mut func, &cfg);
        changed |= gvn::eliminate_dead_code(&mut func, &cfg);
        if cleanup_cfg(&mut func) {
            cfg = CfgInfo::compute(&mut func);
            changed = true;
        }
        if !changed {
            break;
        }
    }

    // Stage 2: Register-pressure-aware placement (UR LICM, sinking, load-before-SFU, pred remat).
    if placement::optimize_placement(&mut func, &cfg) {
        gvn::propagate_and_fold(&mut func, &cfg);
        addresses::fold_addr_immediates(&mut func, &cfg);
        gvn::eliminate_dead_code(&mut func, &cfg);
    }

    // Stage 3: Convergence hygiene (`test_ahead`, operand grouping, meeting cleanup).
    if convergence::optimize_convergence(&mut func, &cfg) {
        cfg = CfgInfo::compute(&mut func);
    }

    // Stage 4: Unified MMA accumulator hoisting (`set_sums_early`), loop-register sharing,
    // 16-bit half-register narrowing (`HalfRegisters`), liveness/interference coalescing,
    // and synthetic temporary compaction.
    if coalesce::optimize_registers(&mut func, &cfg) {
        gvn::propagate_and_fold(&mut func, &cfg);
        gvn::eliminate_dead_code(&mut func, &cfg);
        if cleanup_cfg(&mut func) {
            let _ = CfgInfo::compute(&mut func);
        }
    }

    let lowered = func.lower(&kernel);
    let stmts_after = lowered.body.stmts().map_or(stmts_before, |s| s.len());
    let regs_after: usize = lowered
        .reg_decls
        .iter()
        .map(|d| match d {
            crate::codegen::ir::PtxRegDecl::Bank { count, .. } => *count as usize,
            crate::codegen::ir::PtxRegDecl::Named { names, .. } => names.len(),
        })
        .sum();

    (
        lowered,
        OptStats { stmts_before, stmts_after, regs_before, regs_after, rounds },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::inst::PtxBody;
    use crate::codegen::ir::{
        KernelDirectives, MmaDType, PtxParam, PtxParamKind, PtxRegDecl, PtxType, SwizzleMode,
        audit_kernel_ir,
    };
    use rime_facts::TargetSm;

    const ALL_SMS: [TargetSm; 7] = [
        TargetSm::Sm80,
        TargetSm::Sm86,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ];

    fn make_kernel(
        name: &str,
        directives: KernelDirectives,
        decls: Vec<PtxRegDecl>,
        lines: &[&str],
    ) -> PtxKernel {
        PtxKernel {
            name: name.into(),
            params: vec![
                PtxParam { name: "p_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            directives,
            extern_shared_sym: Some("smem".into()),
            reg_decls: decls,
            body: PtxBody::from(lines.iter().map(|l| (*l).to_string()).collect::<Vec<_>>()),
        }
    }

    #[test]
    fn pipeline_optimizes_uniformly_across_all_seven_architectures() {
        let decls = vec![
            PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_out", "%rd_a", "%rd_b", "%rd_c", "%rd_u"]),
            PtxRegDecl::named(
                PtxType::U32,
                &["%r_tid", "%r_cta", "%r_n", "%r_i", "%r_t0", "%r_t1", "%r_q", "%r_rem", "%r_copy"],
            ),
            PtxRegDecl::named(PtxType::F32, &["%f0", "%f1", "%f2", "%f3"]),
            PtxRegDecl::named(PtxType::Pred, &["%p0", "%p1", "%p2"]),
        ];
        let body = [
            "ld.param.u64 %rd_in, [p_in];",
            "ld.param.u64 %rd_out, [p_out];",
            "ld.param.u32 %r_n, [p_n];",
            "mov.u32 %r_tid, %tid.x;",
            "mov.u32 %r_cta, %ctaid.x;",
            // Redundant barrier before any shared/global access (IdleBarriers)
            "bar.sync 0;",
            // Boolean round-trip + copy chain + div/rem sharing + pow2 float div
            "setp.lt.u32 %p0, %r_tid, %r_n;",
            "selp.u32 %r_t0, 1, 0, %p0;",
            "setp.ne.u32 %p1, %r_t0, 0;",
            "mov.u32 %r_copy, %r_tid;",
            "div.u32 %r_q, %r_copy, %r_n;",
            "rem.u32 %r_rem, %r_copy, %r_n;",
            "add.u32 %r_t1, %r_q, %r_rem;",
            "cvt.u64.u32 %rd_a, %r_t1;",
            "add.u64 %rd_b, %rd_in, %rd_a;",
            "add.u64 %rd_c, %rd_b, 16;",
            "@%p1 ld.global.f32 %f0, [%rd_c];",
            "div.rn.f32 %f1, %f0, 0f40000000;", // exact / 2.0 -> * 0.5
            "mov.f32 %f2, %f1;",
            "st.global.f32 [%rd_out], %f2;",
            "ret;",
        ];
        let dirs = KernelDirectives { reqntid: Some([128, 1, 1]), ..KernelDirectives::default() };

        for sm in ALL_SMS {
            let facts = NvidiaTargetFacts::for_sm(sm).expect("facts");
            let k = make_kernel("opt_all_sms", dirs.clone(), decls.clone(), &body);
            let (opt_k, stats) = optimize_kernel_with_stats(k, facts);
            audit_kernel_ir(&opt_k).unwrap_or_else(|e| panic!("{sm:?}: {e}"));
            let stmts = opt_k.body.stmts().expect("stmts");
            // Idle barrier eliminated, rem turned into mul+sub, div.rn / 2.0 turned into mul.rn * 0.5,
            // [base + 16] folded, selp/setp round-trip eliminated, copies coalesced.
            assert!(stats.stmts_after < stats.stmts_before, "{sm:?}: {stats:?}");
            assert!(!stmts.iter().any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::BarSync { .. }, .. })), "{sm:?}: idle bar.sync 0 must be removed");
            assert!(!stmts.iter().any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::RemU32, .. }, .. })), "{sm:?}: rem should use quotient");
            assert!(!stmts.iter().any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::DivF32, .. }, .. })), "{sm:?}: div by 2.0 should become mul.rn.f32 0.5");
        }
    }

    #[test]
    fn respects_row_15029_never_contracts_rn_float_to_fma() {
        let decls = vec![
            PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_out"]),
            PtxRegDecl::named(PtxType::F32, &["%f0", "%f1", "%f2", "%f3", "%f4"]),
        ];
        let body = [
            "ld.param.u64 %rd_in, [p_in];",
            "ld.param.u64 %rd_out, [p_out];",
            "ld.global.f32 %f0, [%rd_in];",
            "ld.global.f32 %f1, [%rd_in + 4];",
            "ld.global.f32 %f2, [%rd_in + 8];",
            "mul.rn.f32 %f3, %f0, %f1;",
            "add.f32 %f4, %f3, %f2;",
            "st.global.f32 [%rd_out], %f4;",
            "ret;",
        ];
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("facts");
        let k = make_kernel("accurate_rn", KernelDirectives::default(), decls, &body);
        let opt_k = optimize_kernel(k, facts);
        audit_kernel_ir(&opt_k).expect("audit");
        let stmts = opt_k.body.stmts().expect("stmts");
        assert!(
            !stmts.iter().any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::FmaF32, .. }, .. })),
            "must NEVER contract mul.rn.f32 + add.f32 into fma.rn.f32 (Row 15029)"
        );
    }

    #[test]
    fn preserves_setmaxnreg_disjoint_segments_and_hoists_mma_sums_early() {
        let decls = vec![
            PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_out"]),
            PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1"]),
            PtxRegDecl::named(PtxType::F32, &["%f0", "%f1", "%f2", "%f3"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_role", "%p_branch"]),
        ];
        let body = [
            "ld.param.u64 %rd_in, [p_in];",
            "ld.param.u64 %rd_out, [p_out];",
            "mov.u32 %r_tid, %tid.x;",
            "setp.lt.u32 %p_role, %r_tid, 128;",
            "@%p_role bra L_PROD;",
            "setmaxnreg.inc.sync.aligned.u32 232;",
            "setp.eq.u32 %p_branch, %r_tid, 128;",
            "@%p_branch bra L_ARM1;",
            "mov.f32 %f0, 0f00000000;",
            "mov.f32 %f1, 0f00000000;",
            "mov.f32 %f2, 0f00000000;",
            "mov.f32 %f3, 0f00000000;",
            "bra L_JOIN;",
            "L_ARM1:",
            "mov.f32 %f0, 0f00000000;",
            "mov.f32 %f1, 0f00000000;",
            "mov.f32 %f2, 0f00000000;",
            "mov.f32 %f3, 0f00000000;",
            "L_JOIN:",
            "mov.u32 %r_a0, 0; mov.u32 %r_a1, 0; mov.u32 %r_a2, 0; mov.u32 %r_a3, 0;",
            "mov.u32 %r_b0, 0; mov.u32 %r_b1, 0;",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r_a0, %r_a1, %r_a2, %r_a3}, {%r_b0, %r_b1}, {%f0, %f1, %f2, %f3};",
            "st.global.f32 [%rd_out], %f0;",
            "ret;",
            "L_PROD:",
            "setmaxnreg.dec.sync.aligned.u32 40;",
            "ret;",
        ];
        let dirs = KernelDirectives {
            maxntid: Some([256, 1, 1]),
            minnctapersm: Some(1),
            ..KernelDirectives::default()
        };
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm90a");
        let k = make_kernel("ws_mma_early", dirs, decls, &body);
        let opt_k = optimize_kernel(k, facts);
        audit_kernel_ir(&opt_k).expect("setmaxnreg disjointness preserved");
        let zero_inits = opt_k
            .body
            .stmts()
            .unwrap()
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: PtxInst::Scalar { op: ScalarOp::MovF32, .. },
                        ..
                    }
                )
            })
            .count();
        assert_eq!(zero_inits, 4, "8 duplicate diamond MMA zero-inits must hoist into 4 shared inits");
    }

    #[test]
    fn cute_swizzle_involution_and_half_narrowing_fire_cleanly() {
        let decls = vec![
            PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_out"]),
            PtxRegDecl::named(PtxType::U32, &["%r_x", "%r_s1", "%r_m1", "%r_sw1", "%r_s2", "%r_m2", "%r_sw2", "%r_h0", "%r_h1"]),
            PtxRegDecl::named(PtxType::U16, &["%uh_in", "%uh_out"]),
            PtxRegDecl::named(PtxType::Pred, &["%p0"]),
        ];
        // Double B128 swizzle `swz(swz(x))` + 16-bit half value web in `.u32`.
        let body = [
            "ld.param.u64 %rd_in, [p_in];",
            "ld.param.u64 %rd_out, [p_out];",
            "mov.u32 %r_x, %tid.x;",
            "shr.u32 %r_s1, %r_x, 3;",
            "and.b32 %r_m1, %r_s1, 0x70;",
            "xor.b32 %r_sw1, %r_x, %r_m1;",
            "shr.u32 %r_s2, %r_sw1, 3;",
            "and.b32 %r_m2, %r_s2, 0x70;",
            "xor.b32 %r_sw2, %r_sw1, %r_m2;",
            "st.global.u32 [%rd_out], %r_sw2;",
            "ld.global.u16 %uh_in, [%rd_in];",
            "cvt.u32.u16 %r_h0, %uh_in;",
            "setp.eq.u32 %p0, %r_x, 0;",
            "selp.u32 %r_h1, %r_h0, 0, %p0;",
            "cvt.u16.u32 %uh_out, %r_h1;",
            "st.global.u16 [%rd_out + 4], %uh_out;",
            "ret;",
        ];
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).expect("sm80");
        let k = make_kernel("swz_and_half", KernelDirectives::default(), decls, &body);
        let opt_k = optimize_kernel(k, facts);
        audit_kernel_ir(&opt_k).expect("audit");
        let stmts = opt_k.body.stmts().unwrap();
        assert!(
            !stmts.iter().any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::XorB32, .. }, .. })),
            "swz(swz(x)) must cancel via rime_cute::Swizzle involution"
        );
        assert!(
            stmts.iter().any(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::SelpU16, .. }, .. })),
            "16-bit half web must narrow selp.u32 to selp.u16"
        );
    }

    #[test]
    fn idle_barriers_preserves_synchronization_cut_between_communicating_shared_ops() {
        // Witness for `st.shared -> bar.sync 0 -> reg-only arith -> bar.sync 0 -> ld.shared`:
        // sequential deletion may remove ONE redundant barrier, but MUST preserve EXACTLY ONE
        // `bar.sync 0` cut ordering the cross-warp shared write before the shared read!
        let decls = vec![
            PtxRegDecl::named(PtxType::U64, &["%rd_out"]),
            PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_sbase", "%r_w", "%r_peer", "%r_r", "%r_val", "%r_tmp"]),
            PtxRegDecl::named(PtxType::F32, &["%f0"]),
        ];
        let body = [
            "ld.param.u64 %rd_out, [p_out];",
            "mov.u32 %r_tid, %tid.x;",
            "mov.u32 %r_sbase, smem;",
            "shl.b32 %r_w, %r_tid, 2;",
            "add.u32 %r_w, %r_sbase, %r_w;",
            "st.shared.u32 [%r_w], %r_tid;",
            "bar.sync 0;",
            "xor.b32 %r_peer, %r_tid, 32;",
            "shl.b32 %r_r, %r_peer, 2;",
            "add.u32 %r_r, %r_sbase, %r_r;",
            "bar.sync 0;",
            "ld.shared.u32 %r_val, [%r_r];",
            "add.u32 %r_tmp, %r_val, 1;",
            "cvt.rn.f32.u32 %f0, %r_tmp;",
            "st.global.f32 [%rd_out], %f0;",
            "ret;",
        ];
        let dirs = KernelDirectives { reqntid: Some([64, 1, 1]), ..KernelDirectives::default() };
        for sm in ALL_SMS {
            let facts = NvidiaTargetFacts::for_sm(sm).expect("facts");
            let k = make_kernel("barrier_cut_witness", dirs.clone(), decls.clone(), &body);
            let opt_k = optimize_kernel(k, facts);
            audit_kernel_ir(&opt_k).unwrap_or_else(|e| panic!("{sm:?}: {e}"));
            let bar_count = opt_k
                .body
                .stmts()
                .unwrap()
                .iter()
                .filter(|s| matches!(s, crate::codegen::inst::PtxStmt::Op { inst: PtxInst::BarSync { id: 0, threads: None, aligned: true }, .. }))
                .count();
            assert_eq!(
                bar_count, 1,
                "{sm:?}: st.shared -> bar -> arith -> bar -> ld.shared must keep exactly 1 bar.sync 0 cut"
            );
        }
    }

    #[test]
    fn real_gemm_and_reduction_emitters_certify_through_opt_across_targets() {
        use crate::codegen::gemm::{GemmCodegenSpec, emit_gemm_ptx};
        use crate::codegen::reduction::{
            ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
        };
        for sm in [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let red = emit_reduction_kernel(ReductionSpec {
                target_sm: sm,
                kind: ReductionKind::RmsNorm,
                io_dtype: ReductionIoDType::Bf16,
                epilogue: ReductionEpilogue::Plain,
                has_weight: true,
                has_bias: false,
                has_residual: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 128,
                row_width_hint: 256,
            })
            .unwrap_or_else(|e| panic!("rmsnorm {sm:?}: {e}"));
            assert!(red.known_defects.is_empty(), "{sm:?}");

            let (tile_m, tile_n, tile_k, swizzle) = match sm {
                TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a => (128, 128, 64, SwizzleMode::B128),
                _ => (128, 128, 32, SwizzleMode::None),
            };
            let gemm = emit_gemm_ptx(&GemmCodegenSpec {
                symbol: format!("opt_smoke_{sm:?}"),
                target_sm: sm,
                dtype: MmaDType::Bf16,
                tile_m,
                tile_n,
                tile_k,
                stages: 2,
                cluster_ctas: 1,
                swizzle,
                uses_cta_group_2: false,
                uses_pdl: false,
                allow_nonportable_cluster: false,
            })
            .unwrap_or_else(|e| panic!("gemm {sm:?}: {e}"));
            assert!(gemm.known_defects.is_empty(), "{sm:?}");
        }
    }
}
