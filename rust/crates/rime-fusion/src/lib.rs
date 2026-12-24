//! Shared Rust HLO/StableHLO graph recognition, product/row hook fusion, and cost-guided lowering
//! (`#![forbid(unsafe_code)]`) for both Stage 5 (`rime-xla` in-process inside XLA:GPU) and Stage 6
//! (`rime-pjrt` standalone PJRT compiler).
//!
//! Both frontends adapt their native graph (`HloComputation` over the `rime-xla` wire protocol, or
//! `rime_pjrt::program::Body`) into [`ir::Graph`] and call [`rewrite_graph`]. The returned
//! [`RewritePlan`] names disjoint matched regions and their replacement `rime.*` composite calls
//! (including compiled canonical `rime_ptx::codegen::hooks::Program` prologues and epilogues),
//! priced against unfused execution with `rime-facts` CM02 and verified for target legality with
//! `rime-ptx` planners before emission.

#![forbid(unsafe_code)]

pub mod hook_build;
pub mod ir;
pub mod product_fusion;
pub mod recognize;
pub mod row_hook_fusion;

use std::collections::HashSet;

use rime_facts::catalog::target_for_sm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;

use crate::ir::{Graph, GraphIndex, NodeId, Replacement, RewritePlan};

/// Returns the catalog DRAM streaming bandwidth (bytes/s) for `facts.target_sm`.
pub(crate) fn dram_bytes_per_sec(facts: NvidiaTargetFacts) -> f64 {
    target_for_sm(facts.target_sm)
        .ok()
        .and_then(|spec| spec.memory_bandwidth)
        .filter(|&bw| bw > 0.0)
        .unwrap_or(1.5e12)
}

/// Controls which fusion and recognition passes [`rewrite_graph`] runs.
#[derive(Debug, Clone)]
pub struct RewriteOptions {
    /// Emit `accurate = true` contracts where exact numerics are requested.
    pub accurate: bool,
    /// Enable product-region prologue/epilogue fusion into `rime.gemm`.
    pub fuse_products: bool,
    /// Enable post-op hook absorption on `rime.row_norm_bwd` / `rime.mhc_collapsed_norm`.
    pub fuse_row_hooks: bool,
    /// Enable plain-HLO recognition of RMSNorm, LayerNorm, SwiGLU, and attention.
    pub recognize_patterns: bool,
    /// Require CM02 cost model non-regression before admitting a fused replacement.
    pub use_cost_gate: bool,
}

impl Default for RewriteOptions {
    fn default() -> Self {
        Self {
            accurate: false,
            fuse_products: true,
            fuse_row_hooks: true,
            recognize_patterns: true,
            use_cost_gate: true,
        }
    }
}

/// Runs recognition, product-region prologue/epilogue fusion, and row-hook fusion over `graph` for
/// `target`, returning disjoint, cycle-free composite replacements in topological order.
///
/// Order matches Dew's algebraic pass contract:
/// 1. Structural recognition (attention, RMSNorm/LayerNorm, SwiGLU) claims high-level patterns
///    first so a norm's or softmax's reductions are not partially torn apart by adjacent ops.
/// 2. Product-region fusion absorbs fusible entrywise/scale/norm-inv-rms prologues and
///    bias/activation/cast/residual epilogues into `rime.gemm` hooks, priced with CM02.
/// 3. Row-hook fusion absorbs fusible elementwise consumers of `rime.row_norm_bwd` and
///    `rime.mhc_collapsed_norm` outputs into their `hook=` programs.
pub fn rewrite_graph(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
) -> RewritePlan {
    rewrite_graph_with_admission(graph, target, options, |_| true)
}

/// Runs recognition, product-region fusion, and row-hook fusion over `graph` for `target`,
/// calling `admit(&candidate)` BEFORE claiming a candidate's nodes.
///
/// Any candidate declined by `admit` leaves its nodes unclaimed so downstream passes (or the
/// original unfused graph) can keep running without ever turning a valid program into a refusal.
/// Callers with a target composite planner (such as `rime-xla::plan::plan_region` or `rime-pjrt`)
/// pass their exact planner admission check here.
pub fn rewrite_graph_with_admission<F>(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: F,
) -> RewritePlan
where
    F: Fn(&Replacement) -> bool,
{
    let index = GraphIndex::build(graph);
    let mut claimed: HashSet<NodeId> = HashSet::new();
    let mut replacements: Vec<Replacement> = Vec::new();

    if options.recognize_patterns {
        for rep in recognize::recognize_all(graph, &index, target, options, &admit, &mut claimed) {
            replacements.push(rep);
        }
    }
    if options.fuse_products {
        for rep in product_fusion::fuse_products(graph, &index, target, options, &admit, &mut claimed) {
            replacements.push(rep);
        }
    }
    if options.fuse_row_hooks {
        for rep in row_hook_fusion::fuse_row_hooks(graph, &index, target, options, &admit, &mut claimed) {
            replacements.push(rep);
        }
    }

    // Sort replacements deterministically by anchor node order in the original graph.
    replacements.sort_by_key(|r| r.anchor);
    RewritePlan { replacements }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AttrVal, BinaryOp, DotDims, Dtype, Op, ReduceKind, ScalarConst, Shape, UnaryOp};
    use rime_facts::TargetSm;
    use rime_ptx::codegen::hooks::Program;

    fn sm103_facts() -> NvidiaTargetFacts {
        NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm_103a target facts")
    }

    #[test]
    fn fuses_stats_only_rmsnorm_prologue_and_bias_silu_epilogue_into_one_gemm() {
        // Real Dew pattern:
        //   stream [B=2, S=64, K=256] bf16 + inv_rms [2, 64, 4] f32 (from StatsOnly RMSNorm)
        //   + weight [256] bf16 -> a_in = bf16(f32(stream) * inv_rms * f32(weight))
        //   -> dot(a_in, W [256, 512] bf16) -> + bias [512] -> silu -> bf16
        let mut g = Graph::default();
        let (_, r_stream) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
        let (_, r_inv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [2, 64, 4])]);
        let (_, r_w_norm) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
        let (_, r_w_gemm) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [256, 512])]);
        let (_, r_bias) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [512])]);
        let (stream, inv_rms, w_norm, w_gemm, bias) = (r_stream[0], r_inv[0], r_w_norm[0], r_w_gemm[0], r_bias[0]);

        let (_, s_f32) = g.push_node(Op::Convert, vec![stream], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        let (_, scaled) = g.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![s_f32[0], inv_rms],
            vec![Shape::new(Dtype::F32, [2, 64, 256])],
        );
        let (_, wn_b) = g.push_node(
            Op::Broadcast { dims: vec![2] },
            vec![w_norm],
            vec![Shape::new(Dtype::Bf16, [2, 64, 256])],
        );
        let (_, normed) = g.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![scaled[0], wn_b[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 256])],
        );
        let (_, a_bf16) = g.push_node(Op::Convert, vec![normed[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);

        let (dot_id, dot_r) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
            vec![a_bf16[0], w_gemm],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, bias_b) = g.push_node(
            Op::Broadcast { dims: vec![2] },
            vec![bias],
            vec![Shape::new(Dtype::Bf16, [2, 64, 512])],
        );
        let (_, biased) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![dot_r[0], bias_b[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, act) = g.push_node(
            Op::Unary(UnaryOp::Silu),
            vec![biased[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, out) = g.push_node(Op::Convert, vec![act[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);
        g.outputs = vec![out[0]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.anchor, dot_id);
        assert_eq!(rep.composite_name, "rime.gemm");

        let epi_text = rep.attrs.iter().find(|(k, _)| k == "hook").expect("epilogue hook");
        let pro_text = rep.attrs.iter().find(|(k, _)| k == "prologue_a").expect("prologue_a hook");
        let AttrVal::Str(epi_s) = &epi_text.1 else { panic!("expected str") };
        let AttrVal::Str(pro_s) = &pro_text.1 else { panic!("expected str") };
        let epi_prog = Program::parse(epi_s).expect("valid epilogue program");
        let pro_prog = Program::parse(pro_s).expect("valid prologue program");
        assert_eq!(epi_prog.sides().len(), 1, "bias side");
        assert_eq!(pro_prog.sides().len(), 2, "inv_rms [128,4] + weight [256]");
        // Operands: [stream, w_gemm, bias, inv_rms, w_norm]
        assert_eq!(rep.operands.len(), 5);
        assert_eq!(rep.operands[0].value, Some(stream));
        assert_eq!(rep.operands[1].value, Some(w_gemm));
        assert_eq!(rep.operands[2].value, Some(bias));
        assert_eq!(rep.operands[3].value, Some(inv_rms));
        assert_eq!(rep.operands[3].composite_dims, vec![128, 4]);
        assert_eq!(rep.operands[4].value, Some(w_norm));
        assert_eq!(rep.results.len(), 1);
        assert_eq!(rep.results[0].value, Some(out[0]));
    }

    #[test]
    fn shared_prologue_node_is_replayed_not_deleted_and_epilogue_cycles_are_rejected() {
        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
        let (neg_id, neg_r) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, dot_r) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![neg_r[0], w[0]],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        );
        // External opaque node consumes dot_r and feeds back into `cyclic_add`: fusing `cyclic_add`
        // into the dot would create a cycle and MUST be rejected!
        let (_, opaque_r) = g.push_node(
            Op::Opaque { opcode: "all-reduce".into() },
            vec![dot_r[0]],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        );
        let (cyc_id, cyc_r) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![dot_r[0], opaque_r[0]],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        );
        // `neg_r` is ALSO a graph output -> shared prologue must NOT be erased!
        g.outputs = vec![neg_r[0], cyc_r[0]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(
            !rep.replaced_nodes.contains(&neg_id),
            "shared prologue node must stay in graph"
        );
        assert!(
            !rep.replaced_nodes.contains(&cyc_id),
            "cyclic epilogue consumer must be rejected"
        );
    }

    #[test]
    fn recognizes_rmsnorm_swiglu_and_hooks_row_norm_bwd_in_one_pass() {
        let mut g = Graph::default();
        // 1. Plain HLO RMSNorm: bf16 -> f32 -> sq -> sum -> /256 -> +1e-6 -> rsqrt -> *x -> *w -> bf16
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
        let (_, x32) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], x32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sum) = g.push_node(
            Op::Reduce { dims: vec![1], kind: ReduceKind::Sum },
            vec![sq[0]],
            vec![Shape::new(Dtype::F32, [64])],
        );
        let (_, c256) = g.push_node(Op::Constant(ScalarConst::from_f32(256.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, msq) = g.push_node(Op::Binary(BinaryOp::Div), vec![sum[0], c256[0]], vec![Shape::new(Dtype::F32, [64])]);
        let (_, ceps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, var) = g.push_node(Op::Binary(BinaryOp::Add), vec![msq[0], ceps[0]], vec![Shape::new(Dtype::F32, [64])]);
        let (_, inv) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![var[0]], vec![Shape::new(Dtype::F32, [64])]);
        let (_, inv_b) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![inv[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, normed) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], inv_b[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, w32) = g.push_node(Op::Convert, vec![w[0]], vec![Shape::new(Dtype::F32, [256])]);
        let (_, wb) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![w32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![normed[0], wb[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, norm_out) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);

        // 2. Plain HLO SwiGLU (packed slices + expanded g / (1 + exp(-g)) * u)
        let (_, packed) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]);
        let (_, gate_s) = g.push_node(
            Op::Slice { starts: vec![0, 0], limits: vec![64, 256], strides: vec![1, 1] },
            vec![packed[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256])],
        );
        let (_, up_s) = g.push_node(
            Op::Slice { starts: vec![0, 256], limits: vec![64, 512], strides: vec![1, 1] },
            vec![packed[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256])],
        );
        let (_, g32) = g.push_node(Op::Convert, vec![gate_s[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, u32) = g.push_node(Op::Convert, vec![up_s[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, ng) = g.push_node(Op::Unary(UnaryOp::Neg), vec![g32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, eg) = g.push_node(Op::Unary(UnaryOp::Exp), vec![ng[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, c1) = g.push_node(Op::Constant(ScalarConst::from_f32(1.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, denom) = g.push_node(Op::Binary(BinaryOp::Add), vec![c1[0], eg[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, silu) = g.push_node(Op::Binary(BinaryOp::Div), vec![g32[0], denom[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sw32) = g.push_node(Op::Binary(BinaryOp::Mul), vec![silu[0], u32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sw_out) = g.push_node(Op::Convert, vec![sw32[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);

        // 3. `rime.row_norm_bwd` + residual cotangent sum `dx + d_res` absorbed into `hook=`
        let (_, dy) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, d_res) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, bwd_r) = g.push_node(
            Op::Composite {
                name: "rime.row_norm_bwd".into(),
                version: 1,
                attrs: vec![("kind".into(), AttrVal::Str("rmsnorm".into()))],
            },
            vec![x[0], dy[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256]), Shape::new(Dtype::F32, [256])],
        );
        let (_, dx_sum) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![bwd_r[0], d_res[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256])],
        );

        g.outputs = vec![norm_out[0], sw_out[0], dx_sum[0], bwd_r[1]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        let names: Vec<&str> = plan.replacements.iter().map(|r| r.composite_name.as_str()).collect();
        assert_eq!(names, vec!["rime.row_norm_fwd", "rime.swiglu", "rime.row_norm_bwd"]);

        // Verify packed SwiGLU took the single packed operand.
        let sw = &plan.replacements[1];
        assert_eq!(sw.operands.len(), 1);
        assert_eq!(sw.operands[0].value, Some(packed[0]));
        assert!(sw.attrs.iter().any(|(k, v)| k == "layout" && *v == AttrVal::Str("packed".into())));

        // Verify row_norm_bwd absorbed `dx + d_res` into `hook=` with `d_res` as side 0 and
        // exact ABI result layout `[aux dx, dw, hook_out]`.
        let bwd = &plan.replacements[2];
        assert_eq!(bwd.operands.len(), 3);
        assert_eq!(bwd.operands[2].value, Some(d_res[0]));
        assert_eq!(bwd.results.len(), 3);
        assert_eq!(bwd.results[0].value, None);
        assert_eq!(bwd.results[1].value, Some(bwd_r[1]));
        assert_eq!(bwd.results[2].value, Some(dx_sum[0]));
        assert!(bwd.attrs.iter().any(|(k, _)| k == "hook"));
    }

    #[test]
    fn declined_candidates_leave_nodes_unclaimed_and_fall_back_cleanly() {
        // 1. A GEMM with bias+SiLU epilogue: when admission declines hooked variants,
        //    product_fusion falls back to bare `rime.gemm`; when all are declined, 0 nodes claimed.
        let mut g = Graph::default();
        let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
        let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
        let (dot_id, dot) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![a[0], b[0]],
            vec![Shape::new(Dtype::F32, [128, 256])],
        );
        let (_, bias_b) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![bias[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, biased) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bias_b[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
        let (_, out) = g.push_node(Op::Convert, vec![biased[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        g.outputs = vec![out[0]];

        let bare_only = rewrite_graph_with_admission(&g, sm103_facts(), &RewriteOptions::default(), |rep| {
            !rep.attrs.iter().any(|(k, _)| k == "hook")
        });
        assert_eq!(bare_only.replacements.len(), 1);
        assert_eq!(bare_only.replacements[0].anchor, dot_id);
        assert_eq!(bare_only.replacements[0].replaced_nodes, vec![dot_id]);
        assert!(!bare_only.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));

        let none_admitted = rewrite_graph_with_admission(&g, sm103_facts(), &RewriteOptions::default(), |_| false);
        assert!(none_admitted.replacements.is_empty());
    }

    #[test]
    fn unwraps_real_xla_widened_bias_and_reshape_broadcast_repeat_sides() {
        // Real XLA HLO emits:
        //   inv_rms [2, 64, 4] f32 -> broadcast [2, 64, 4, 64] -> reshape [2, 64, 256]
        //   bias [512] bf16 -> broadcast [2, 64, 512] bf16 -> convert [2, 64, 512] f32
        //   residual [2, 64, 512] bf16 -> convert [2, 64, 512] f32
        // Verify hook_build unwraps all three into compact side buffers (f32[128,4], bf16[512], bf16[128,512]).
        let mut g = Graph::default();
        let (_, stream) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
        let (_, inv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [2, 64, 4])]);
        let (_, w_gemm) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256, 512])]);
        let (_, bias) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [512])]);
        let (_, res) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);

        let (_, s32) = g.push_node(Op::Convert, vec![stream[0]], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        let (_, inv_b4) = g.push_node(
            Op::Broadcast { dims: vec![0, 1, 2] },
            vec![inv[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 4, 64])],
        );
        let (_, inv_rep) = g.push_node(Op::Reshape, vec![inv_b4[0]], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        // Put `inv_rep` first to prove commuted `inv_rms * stream` still follows `stream` as spine!
        let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![inv_rep[0], s32[0]], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        let (_, a_bf16) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);

        let (_, dot) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
            vec![a_bf16[0], w_gemm[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, bias_b) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![bias[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);
        let (_, bias_f32) = g.push_node(Op::Convert, vec![bias_b[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, biased) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bias_f32[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, res_f32) = g.push_node(Op::Convert, vec![res[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, added) = g.push_node(Op::Binary(BinaryOp::Add), vec![biased[0], res_f32[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, out) = g.push_node(Op::Convert, vec![added[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);
        g.outputs = vec![out[0]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        // Operands: [stream, w_gemm, bias (bf16[512]), res (bf16[128,512]), inv (f32[128,4])]
        assert_eq!(rep.operands.len(), 5);
        assert_eq!(rep.operands[2].value, Some(bias[0]));
        assert_eq!(rep.operands[2].dtype, Dtype::Bf16);
        assert_eq!(rep.operands[2].composite_dims, vec![512]);
        assert_eq!(rep.operands[3].value, Some(res[0]));
        assert_eq!(rep.operands[3].dtype, Dtype::Bf16);
        assert_eq!(rep.operands[3].composite_dims, vec![128, 512]);
        assert_eq!(rep.operands[4].value, Some(inv[0]));
        assert_eq!(rep.operands[4].dtype, Dtype::F32);
        assert_eq!(rep.operands[4].composite_dims, vec![128, 4]);
    }
}
