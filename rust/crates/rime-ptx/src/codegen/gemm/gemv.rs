//! Stage 4 Skinny-M / Decode Split-K GEMV & Routed-Expert Vector Decode Direct PTX Emitters
//! (`sm_80`..`sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Two warps a block, no shared memory, split along K where that is faster (`plan::gemv_resident` blocks a
//! multiprocessor at once), and one of two ways to multiply (`plan::gemv_rows`):
//! - The tensor cores (a dense W of the rows' type, bf16/f16): a block's 16 or 32 rows times its 64 columns (32 of a
//!   gated pair) by `mma.sync.aligned.m16n8k16`, W's fragments loaded straight from global in 16-byte words, so each
//!   of W's loads feeds every row ([`emit_tensor_gemv`]).
//! - The FMA lanes (a row a block: each row's own expert's W `[G, N, K]` with `routes[M]`, f32 rows, W made from MX FP8
//!   or NVFP4 codes or through its program): 16 columns a block, each thread's four columns' 16-byte W words loaded
//!   at once and reduced across its K-lanes by one warp butterfly; a gated pair's halves 8 K-lanes × 2 columns.
//!   Routed rows take zero-copy `src_row = m / slots`, a dropped route (`expert >= G`) sums nothing.
use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    PlannedGemmKernel, emit_epilogue_elem_f32, emit_epilogue_store_f32, emit_gelu_f32,
    legalize_gemm_aux_request,
};
use crate::codegen::gemm::hooked::{Declared, Element, Extents, Hooked, Hooks, Role, Stored};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan,
    GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmScaleMode, PARTS_MERGED_AT_ONCE, derive_gemm_plan,
    gemv_registers, gemv_resident,
};
use crate::codegen::gemm::staging::emit_read_lanes;
use crate::codegen::hooks::Extent;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl,
    PtxType,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    emit_branch_unless_vector_aligned, emit_gate_act_f32, emit_round_to_io_f32, emit_scalar_load_to_f32,
    emit_v4_global_store_from_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Complete specification for Stage 4 skinny-M / routed-vector Split-K GEMV and merge kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitKGemvSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: GemmPlanRequest,
    /// When true, rounds FP32 dot sums to `io_dtype` (BF16/F16) before gated activation
    /// (`SwigluPacked`/`GegluPacked`), preserving exact reference compute-dtype rounding points.
    pub round_pre_act: bool,
    /// Whether W lies N-minor, `W[K, N]` (`[G, K, N]` routed), as a framework's dense kernel does: its rows are read
    /// on the FMA lanes, a row a block, each thread's columns at a step of K one coalesced word.
    pub b_kn: bool,
}

fn gemv_output_mask(out: GemmOutputDType) -> u16 {
    match out {
        GemmOutputDType::F32 => dtype_bit(BufferDType::F32),
        GemmOutputDType::Bf16 => dtype_bit(BufferDType::Bf16),
        GemmOutputDType::F16 => dtype_bit(BufferDType::F16),
        GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8 => {
            dtype_bit(BufferDType::F8E4M3Fn) | dtype_bit(BufferDType::U8)
        }
        GemmOutputDType::NvFp4 => dtype_bit(BufferDType::U8),
    }
}

/// FMAs `vec_elems` (`8` BF16/F16 or `4` F32) elements of the 16 bytes of W in `w` (loaded beforehand, so a thread's
/// loads of all its columns are in flight at once) by X's in `%b_x0..3` into FP32 accumulator `acc_reg`.
fn emit_v4_dot_acc(body: &mut Vec<String>, io_dtype: ReductionIoDType, w: &[String], acc_reg: &str) {
    match io_dtype {
        ReductionIoDType::Bf16 => {
            for (i, word) in w.iter().enumerate() {
                body.push(format!("shl.b32 %r_tmp, %b_x{i}, 16;"));
                body.push("mov.b32 %f_x0, %r_tmp;".into());
                body.push(format!("and.b32 %r_tmp, %b_x{i}, 0xFFFF0000;"));
                body.push("mov.b32 %f_x1, %r_tmp;".into());
                body.push(format!("shl.b32 %r_tmp, {word}, 16;"));
                body.push("mov.b32 %f_w0, %r_tmp;".into());
                body.push(format!("and.b32 %r_tmp, {word}, 0xFFFF0000;"));
                body.push("mov.b32 %f_w1, %r_tmp;".into());
                body.push(format!("fma.rn.f32 {acc_reg}, %f_x0, %f_w0, {acc_reg};"));
                body.push(format!("fma.rn.f32 {acc_reg}, %f_x1, %f_w1, {acc_reg};"));
            }
        }
        ReductionIoDType::F16 => {
            for (i, word) in w.iter().enumerate() {
                body.push(format!("mov.b32 {{%h0, %h1}}, %b_x{i};"));
                body.push("cvt.f32.f16 %f_x0, %h0;".into());
                body.push("cvt.f32.f16 %f_x1, %h1;".into());
                body.push(format!("mov.b32 {{%h0, %h1}}, {word};"));
                body.push("cvt.f32.f16 %f_w0, %h0;".into());
                body.push("cvt.f32.f16 %f_w1, %h1;".into());
                body.push(format!("fma.rn.f32 {acc_reg}, %f_x0, %f_w0, {acc_reg};"));
                body.push(format!("fma.rn.f32 {acc_reg}, %f_x1, %f_w1, {acc_reg};"));
            }
        }
        ReductionIoDType::F32 => {
            for (i, word) in w.iter().enumerate() {
                body.push(format!("mov.b32 %f_x0, %b_x{i};"));
                body.push(format!("mov.b32 %f_w0, {word};"));
                body.push(format!("fma.rn.f32 {acc_reg}, %f_x0, %f_w0, {acc_reg};"));
            }
        }
    }
}

/// Element `lane` of the 32-bit `word` of `io_dtype` elements (two BF16/F16, one F32) as the FP32 `dst`.
fn emit_io_lane_to_f32(body: &mut Vec<String>, io_dtype: ReductionIoDType, word: &str, lane: u32, dst: &str) {
    match io_dtype {
        ReductionIoDType::Bf16 => {
            body.push(if lane == 0 {
                format!("shl.b32 %r_tmp, {word}, 16;")
            } else {
                format!("and.b32 %r_tmp, {word}, 0xFFFF0000;")
            });
            body.push(format!("mov.b32 {dst}, %r_tmp;"));
        }
        ReductionIoDType::F16 => {
            body.push(format!("mov.b32 {{%h0, %h1}}, {word};"));
            body.push(format!("cvt.f32.f16 {dst}, %h{lane};"));
        }
        ReductionIoDType::F32 => body.push(format!("mov.b32 {dst}, {word};")),
    }
}

/// The FMA lanes' K-loop over an N-minor W (`SplitKGemvSpec::b_kn`, `W[K, N]`): at each of its K positions a thread's
/// `cols` columns (a gated pair's gates, then its ups) are one run, one coalesced word of 16, 8 or 4 bytes, the
/// threads at a position reading the block's columns there whole. 16 bytes of X at a time where X, W and both their
/// rows start at a multiple of 16 bytes (every run then starts at a multiple of its own bytes, whole: N a multiple of
/// it), the rest an element at a time. Each K-lane takes every `lanes`-th run of `vec_elems` of X's elements, as the
/// K-minor loop does, so the one reduction after it sums the lanes alike.
fn emit_kn_k_loop(
    body: &mut Vec<String>,
    io_dtype: ReductionIoDType,
    paired: bool,
    (lanes, cols, vec_elems): (u32, u32, u32),
) {
    let elem_bytes = io_dtype.element_bytes();
    let per_word = 4 / elem_bytes;
    let run_words = cols * elem_bytes / 4;
    let mut runs = vec![("%rd_wg", "%f_g")];
    if paired {
        runs.push(("%rd_wu", "%f_u"));
    }
    body.push(format!("mul.lo.u32 %r_wnbytes, %r_N, {elem_bytes};"));
    body.push("cvt.u32.u64 %r_tmp, %rd_x;".into());
    body.push("cvt.u32.u64 %r_k, %rd_w;".into());
    body.push("or.b32 %r_tmp, %r_tmp, %r_k;".into());
    body.push("or.b32 %r_tmp, %r_tmp, %r_kbytes;".into());
    body.push("or.b32 %r_tmp, %r_tmp, %r_wnbytes;".into());
    body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
    body.push("setp.ne.u32 %p_unaligned, %r_tmp, 0;".into());
    body.push("@%p_unaligned bra L_KN_SCAL_INIT;".into());
    body.push("sub.u32 %r_tmp, %r_ke, %r_ks;".into());
    body.push(format!("and.b32 %r_tmp, %r_tmp, 0x{:08X};", !(vec_elems - 1)));
    body.push("add.u32 %r_k_vec_end, %r_ks, %r_tmp;".into());
    body.push("mov.u32 %r_k, %r_ks;".into());
    body.push(format!("mad.lo.u32 %r_k, %r_kl, {vec_elems}, %r_k;"));
    body.push("L_KN_VEC_LOOP:".into());
    body.push(".pragma \"nounroll\";".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_k_vec_end;".into());
    body.push("@%p_kdone bra L_KN_SCAL_TAIL;".into());
    body.push(format!("mul.wide.u32 %rd_koff, %r_k, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_xrow, %rd_koff;".into());
    body.push("ld.global.v4.b32 {%b_x0, %b_x1, %b_x2, %b_x3}, [%rd_ptr];".into());
    // Every run's words at each of the step's K positions in flight at once (the `%b_wv` bank, 16 words), then the FMAs.
    let word = |at: u32, run: usize, j: u32| {
        format!("%b_wv{}", (at as usize * runs.len() + run) * run_words as usize + j as usize)
    };
    for at in 0..vec_elems {
        body.push(format!("add.u32 %r_ki, %r_k, {at};"));
        body.push("mul.wide.u32 %rd_woff, %r_ki, %r_wnbytes;".into());
        for (run, (base, _)) in runs.iter().enumerate() {
            body.push(format!("add.u64 %rd_ptr, {base}0, %rd_woff;"));
            let words: Vec<String> = (0..run_words).map(|j| word(at, run, j)).collect();
            body.push(if run_words == 1 {
                format!("ld.global.b32 {}, [%rd_ptr];", words[0])
            } else {
                format!("ld.global.v{run_words}.b32 {{{}}}, [%rd_ptr];", words.join(", "))
            });
        }
    }
    for at in 0..vec_elems {
        emit_io_lane_to_f32(body, io_dtype, &format!("%b_x{}", at / per_word), at % per_word, "%f_x0");
        for (run, (_, acc)) in runs.iter().enumerate() {
            for c in 0..cols {
                emit_io_lane_to_f32(body, io_dtype, &word(at, run, c / per_word), c % per_word, "%f_w0");
                body.push(format!("fma.rn.f32 {acc}{c}, %f_x0, %f_w0, {acc}{c};"));
            }
        }
    }
    body.push(format!("add.u32 %r_k, %r_k, {};", lanes * vec_elems));
    body.push("bra L_KN_VEC_LOOP;".into());
    // An element of X at a time over `[k_vec_end, k_end)`, or all of it where anything starts off 16 bytes.
    body.push("L_KN_SCAL_TAIL:".into());
    body.push("add.u32 %r_k, %r_k_vec_end, %r_kl;".into());
    body.push("bra L_KN_SCAL_LOOP;".into());
    body.push("L_KN_SCAL_INIT:".into());
    body.push("add.u32 %r_k, %r_ks, %r_kl;".into());
    body.push("L_KN_SCAL_LOOP:".into());
    body.push(".pragma \"nounroll\";".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_ke;".into());
    body.push("@%p_kdone bra L_REDUCE;".into());
    body.push(format!("mul.wide.u32 %rd_koff, %r_k, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_xrow, %rd_koff;".into());
    emit_scalar_load_to_f32(body, "%f_x0", "%rd_ptr", io_dtype);
    body.push("mul.wide.u32 %rd_woff, %r_k, %r_wnbytes;".into());
    for c in 0..cols {
        for (base, acc) in &runs {
            body.push(format!("add.u64 %rd_ptr, {base}{c}, %rd_woff;"));
            emit_scalar_load_to_f32(body, "%f_w0", "%rd_ptr", io_dtype);
            body.push(format!("fma.rn.f32 {acc}{c}, %f_x0, %f_w0, {acc}{c};"));
        }
    }
    body.push(format!("add.u32 %r_k, %r_k, {lanes};"));
    body.push("bra L_KN_SCAL_LOOP;".into());
}

/// Decodes one unsigned/signed E4M3FN byte in `byte_u32` (`0..=255`) into exact FP32 `dst_f32`
/// without branches or memory tables (portable across `sm_80`..`sm_120a`), mapping `0x7F`/`0xFF`
/// to canonical quiet NaN (`0x7FC0_0000`) to match hardware `cvt.rn.f16x2.e4m3x2`.
pub(crate) fn emit_e4m3_byte_to_f32(body: &mut Vec<String>, byte_u32: &str, dst_f32: &str) {
    body.push(format!("and.b32 %r_nsgn, {byte_u32}, 0x80;"));
    body.push("shl.b32 %r_nsgn, %r_nsgn, 24;".into());
    body.push(format!("shr.u32 %r_nexp, {byte_u32}, 3;"));
    body.push("and.b32 %r_nexp, %r_nexp, 15;".into());
    body.push(format!("and.b32 %r_nman, {byte_u32}, 7;"));
    body.push("add.u32 %r_tmp, %r_nexp, 120;".into());
    body.push("shl.b32 %r_tmp, %r_tmp, 23;".into());
    body.push("shl.b32 %r_nbits, %r_nman, 20;".into());
    body.push("or.b32 %r_nbits, %r_nbits, %r_tmp;".into());
    body.push("cvt.rn.f32.u32 %f_wsub, %r_nman;".into());
    body.push("mul.f32 %f_wsub, %f_wsub, 0f3B000000;".into());
    body.push("mov.b32 %r_tmp, %f_wsub;".into());
    body.push("setp.eq.u32 %p_n0, %r_nexp, 0;".into());
    body.push("selp.u32 %r_nbits, %r_tmp, %r_nbits, %p_n0;".into());
    body.push("or.b32 %r_nbits, %r_nbits, %r_nsgn;".into());
    body.push(format!("and.b32 %r_tmp, {byte_u32}, 0x7f;"));
    body.push("setp.eq.u32 %p_n0, %r_tmp, 0x7f;".into());
    body.push("selp.u32 %r_nbits, 0x7fc00000, %r_nbits, %p_n0;".into());
    body.push(format!("mov.b32 {dst_f32}, %r_nbits;"));
}

/// Decodes one OCP MXFP8 UE8M0 scale byte in `byte_u32` (`0..=255`) into exact FP32 `dst_f32`,
/// mapping `0xFF` to canonical quiet NaN (`0x7FC0_0000`) to match hardware UE8M0 semantics.
pub(crate) fn emit_ue8m0_byte_to_f32(body: &mut Vec<String>, byte_u32: &str, dst_f32: &str) {
    body.push(format!("setp.eq.u32 %p_n0, {byte_u32}, 0;"));
    body.push(format!("shl.b32 %r_nbits, {byte_u32}, 23;"));
    body.push("selp.u32 %r_nbits, 0x00400000, %r_nbits, %p_n0;".into());
    body.push(format!("setp.eq.u32 %p_n0, {byte_u32}, 255;"));
    body.push("selp.u32 %r_nbits, 0x7fc00000, %r_nbits, %p_n0;".into());
    body.push(format!("mov.b32 {dst_f32}, %r_nbits;"));
}

/// Decodes one 4-bit E2M1 nibble in `nib_u32` (`0..=15`) into exact FP32 `dst_f32` without
/// branches or lookup tables (`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`).
fn emit_e2m1_nib_to_f32(body: &mut Vec<String>, nib_u32: &str, dst_f32: &str) {
    body.push(format!("and.b32 %r_nmag, {nib_u32}, 7;"));
    body.push(format!("and.b32 %r_nsgn, {nib_u32}, 8;"));
    body.push("shl.b32 %r_nsgn, %r_nsgn, 28;".into());
    body.push("shr.u32 %r_nexp, %r_nmag, 1;".into());
    body.push("add.u32 %r_nexp, %r_nexp, 126;".into());
    body.push("shl.b32 %r_nexp, %r_nexp, 23;".into());
    body.push("and.b32 %r_nman, %r_nmag, 1;".into());
    body.push("shl.b32 %r_nman, %r_nman, 22;".into());
    body.push("or.b32 %r_nbits, %r_nexp, %r_nman;".into());
    body.push("setp.eq.u32 %p_n0, %r_nmag, 0;".into());
    body.push("selp.u32 %r_nbits, 0, %r_nbits, %p_n0;".into());
    body.push("setp.eq.u32 %p_n1, %r_nmag, 1;".into());
    body.push("selp.u32 %r_nbits, 0x3F000000, %r_nbits, %p_n1;".into());
    body.push("or.b32 %r_nbits, %r_nbits, %r_nsgn;".into());
    body.push(format!("mov.b32 {dst_f32}, %r_nbits;"));
}

/// Loads 8 contiguous activation elements (`BF16`/`F16`/`F32`) from `x_ptr_reg` into `%f_x0..%f_x7`.
fn emit_load_8_x_f32(body: &mut Vec<String>, io_dtype: ReductionIoDType, x_ptr_reg: &str) {
    match io_dtype {
        ReductionIoDType::Bf16 => {
            body.push(format!(
                "ld.global.v4.b32 {{%b_x0, %b_x1, %b_x2, %b_x3}}, [{x_ptr_reg}];"
            ));
            for i in 0..4usize {
                body.push(format!("shl.b32 %r_tmp, %b_x{i}, 16;"));
                body.push(format!("mov.b32 %f_x{}, %r_tmp;", i * 2));
                body.push(format!("and.b32 %r_tmp, %b_x{i}, 0xFFFF0000;"));
                body.push(format!("mov.b32 %f_x{}, %r_tmp;", i * 2 + 1));
            }
        }
        ReductionIoDType::F16 => {
            body.push(format!(
                "ld.global.v4.b32 {{%b_x0, %b_x1, %b_x2, %b_x3}}, [{x_ptr_reg}];"
            ));
            for i in 0..4usize {
                body.push(format!("mov.b32 {{%h0, %h1}}, %b_x{i};"));
                body.push(format!("cvt.f32.f16 %f_x{}, %h0;", i * 2));
                body.push(format!("cvt.f32.f16 %f_x{}, %h1;", i * 2 + 1));
            }
        }
        ReductionIoDType::F32 => {
            body.push(format!(
                "ld.global.v4.b32 {{%b_x0, %b_x1, %b_x2, %b_x3}}, [{x_ptr_reg}];"
            ));
            for i in 0..4usize {
                body.push(format!("mov.b32 %f_x{i}, %b_x{i};"));
            }
            body.push(format!(
                "ld.global.v4.b32 {{%b_x0, %b_x1, %b_x2, %b_x3}}, [{x_ptr_reg} + 16];"
            ));
            for i in 0..4usize {
                body.push(format!("mov.b32 %f_x{}, %b_x{i};", i + 4));
            }
        }
    }
}

/// Loads 8 MXFP8 E4M3FN weight bytes (`2 × u32`) from `w_ptr_reg`, decodes to FP32, and FMAs
/// against `%f_x0..%f_x7` into `acc_reg`.
fn emit_mxfp8_8_dot_acc(
    body: &mut Vec<String>,
    w_ptr_reg: &str,
    acc_reg: &str,
    use_hw_e4m3_cvt: bool,
) {
    body.push(format!("ld.global.b32 %b_w0, [{w_ptr_reg}];"));
    body.push(format!("ld.global.b32 %b_w1, [{w_ptr_reg} + 4];"));
    for (wi, wreg) in [(0usize, "%b_w0"), (1usize, "%b_w1")] {
        let base = wi * 4;
        if use_hw_e4m3_cvt {
            body.push(format!("mov.b32 {{%h0, %h1}}, {wreg};"));
            body.push("cvt.rn.f16x2.e4m3x2 %b_qf16x2, %h0;".into());
            body.push("mov.b32 {%h0, %h2}, %b_qf16x2;".into());
            body.push("cvt.f32.f16 %f_w0, %h0;".into());
            body.push("cvt.f32.f16 %f_w1, %h2;".into());
            body.push(format!("fma.rn.f32 {acc_reg}, %f_x{base}, %f_w0, {acc_reg};"));
            body.push(format!("fma.rn.f32 {acc_reg}, %f_x{}, %f_w1, {acc_reg};", base + 1));
            body.push("cvt.rn.f16x2.e4m3x2 %b_qf16x2, %h1;".into());
            body.push("mov.b32 {%h0, %h2}, %b_qf16x2;".into());
            body.push("cvt.f32.f16 %f_w0, %h0;".into());
            body.push("cvt.f32.f16 %f_w1, %h2;".into());
            body.push(format!("fma.rn.f32 {acc_reg}, %f_x{}, %f_w0, {acc_reg};", base + 2));
            body.push(format!("fma.rn.f32 {acc_reg}, %f_x{}, %f_w1, {acc_reg};", base + 3));
        } else {
            body.push(format!("mov.b32 %r_w4, {wreg};"));
            for bi in 0..4usize {
                if bi == 0 {
                    body.push("and.b32 %r_sb, %r_w4, 0xFF;".into());
                } else {
                    body.push(format!("shr.u32 %r_sb, %r_w4, {};", bi * 8));
                    body.push("and.b32 %r_sb, %r_sb, 0xFF;".into());
                }
                emit_e4m3_byte_to_f32(body, "%r_sb", "%f_w0");
                body.push(format!("fma.rn.f32 {acc_reg}, %f_x{}, %f_w0, {acc_reg};", base + bi));
            }
        }
    }
}

/// Loads 8 packed NVFP4 E2M1 nibbles (`1 × u32` = 4 bytes) from `w_ptr_reg`, decodes to FP32, and
/// FMAs against `%f_x0..%f_x7` into `acc_reg`.
fn emit_nvfp4_8_dot_acc(body: &mut Vec<String>, w_ptr_reg: &str, acc_reg: &str) {
    body.push(format!("ld.global.u32 %r_w4, [{w_ptr_reg}];"));
    for ni in 0..8usize {
        if ni == 0 {
            body.push("and.b32 %r_sb, %r_w4, 15;".into());
        } else {
            body.push(format!("shr.u32 %r_sb, %r_w4, {};", ni * 4));
            body.push("and.b32 %r_sb, %r_sb, 15;".into());
        }
        emit_e2m1_nib_to_f32(body, "%r_sb", "%f_w0");
        body.push(format!("fma.rn.f32 {acc_reg}, %f_x{ni}, %f_w0, {acc_reg};"));
    }
}

/// Emits Stage 4 skinny-M / decode Split-K GEMV (`emit_splitk_gemv_ptx`) across `sm_80`..`sm_120a`.
///
/// Grid: `(ceil(out_n / tile_n), ceil(M_out / tile_m), splits)`, block: `(64, 1, 1)` (`num_warps = 2`, `smem = 0`).
/// When `splits == 1`, fuses gated SwiGLU/GeGLU + bias + residual + direct narrow-dtype store in
/// one launch; when `splits > 1`, emits FP32 partials consumed by [`emit_splitk_gemv_merge_ptx`].
pub fn emit_splitk_gemv_ptx(spec: SplitKGemvSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_splitk_gemv_ptx_with_facts(spec, facts)
}

fn gemv_uses_hw_e4m3_cvt(scale_mode: GemmScaleMode, facts: NvidiaTargetFacts) -> bool {
    matches!(scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8)
        && facts.supports_fp8
}

/// Plans Stage 4 skinny-M / decode Split-K GEMV under explicit [`NvidiaTargetFacts`] without
/// emitting PTX or running `audit_protocol`.
/// The request a vector product plans: `spec`'s, its rows on the FMA lanes, a row a block, where no tile is asked for
/// and each element of W is made apart (`read`: through W's program) or W lies N-minor (`b_kn`), whose rows the tensor
/// cores' fragments do not load. A merge plans its product's blocks by the same request.
fn gemv_request(spec: SplitKGemvSpec, read: bool) -> GemmPlanRequest {
    if (read || spec.b_kn) && spec.req.requested_tile_m == 0 {
        GemmPlanRequest { requested_tile_m: 1, ..spec.req }
    } else {
        spec.req
    }
}

pub fn plan_splitk_gemv_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    plan_splitk_gemv_hooked(spec, facts, Hooks::default())
}

/// [`plan_splitk_gemv_with_facts`], W read through its program where `hooks` names one (`hooked::Read`: W as it
/// lies, its elements or packed codes, each made the product's element), its sides the kernel's last arguments.
/// A GEMV runs W's program alone: one at A or at its output is declined, as one the product does not fit.
pub fn plan_splitk_gemv_hooked(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    if !matches!(spec.req.kind, GemmKernelKind::SplitKGemv) || facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if hooks.epilogue.is_some() || hooks.a.is_some() {
        return Err(GemmPlanError::ProgramUnfit);
    }
    hooks.admitted(spec.req, spec.round_pre_act, facts)?;
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(GemmPlanError::UnsupportedDTypeOnTarget);
    }
    // A W lying N-minor is its rows as they lie: no program reads it (as a dense product's B prologue lies K-minor),
    // and no block-scaled W, whose codes and scales run along K.
    if spec.b_kn && hooks.b.is_some() {
        return Err(GemmPlanError::ProgramUnfit);
    }
    if spec.b_kn && spec.req.scale_mode.is_block_scaled() {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let req = gemv_request(spec, hooks.b.is_some());
    let plan: GemmLaunchPlan = derive_gemm_plan(req, facts)?;
    let rows = plan.tile_m;
    if rows > 1 && hooks.b.is_some() {
        return Err(GemmPlanError::ProgramUnfit);
    }
    // The tensor cores' fragments load W's runs along K, which an N-minor W does not hold.
    if rows > 1 && spec.b_kn {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let fused_epilogue = splits == 1;
    let block_k = plan.tile_k;
    let block_n = plan.tile_n;
    let threads = plan.threads_per_block;

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        // `mma.sync` is the native product of the families that have no other; elsewhere it is an ordinary instruction.
        uses_mma: rows > 1
            && matches!(facts.family, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma),
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let is_mxfp8_w =
        matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8);
    let is_nvfp4_w = matches!(req.scale_mode, GemmScaleMode::BlockScaledNvFp4);
    let is_quant_w = is_mxfp8_w || is_nvfp4_w;
    let use_hw_e4m3_cvt = gemv_uses_hw_e4m3_cvt(req.scale_mode, facts);
    let isa_plan = legalize_gemm_aux_request(
        legalize_req,
        facts,
        if use_hw_e4m3_cvt {
            crate::codegen::ir::MmaDType::F8E4M3
        } else {
            req.dtype
        },
        req.output_dtype,
    )?;

    let kernel_name = format!(
        "rime_gemv_{}{}_{}_{}_bk{}_sp{}{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if is_quant_w {
            format!("_{}", req.scale_mode.tag())
        } else {
            String::new()
        },
        req.output_dtype.tag(),
        req.epilogue.tag(),
        block_k,
        splits,
        if rows > 1 { format!("_r{rows}") } else { String::new() },
        if has_routes { "_rout" } else { "_dense" },
        if spec.b_kn { "_kn" } else { "" },
        if spec.round_pre_act { "_rpa" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        hooks.tag(),
        arch,
    );

    let in_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_mask = gemv_output_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let u8_mask = dtype_bit(BufferDType::U8);
    let fp8_u8_mask = dtype_bit(BufferDType::F8E4M3Fn) | u8_mask;
    let d_any = DimConstraint::AnyPos;
    let x_k_rule = if let Some(planned) = hooks.packed_depth(req) {
        // A packed W's K is the planned one (`Hooks::packed_depth`).
        planned
    } else if is_mxfp8_w {
        DimConstraint::MultipleOf(32)
    } else if is_nvfp4_w {
        DimConstraint::MultipleOf(16)
    } else if rows > 1 {
        // The tensor cores' lanes read X and W in whole 16-byte words.
        DimConstraint::MultipleOf(8)
    } else {
        d_any
    };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let b_kn = spec.b_kn;
    // W read through its program lies as it is stored: its own type's elements, or packed words along K.
    let w_k_rule = match hooks.b {
        Some(read) => read.stored.depth_rule(0, 1).ok_or(GemmPlanError::ProgramUnfit)?,
        None if is_nvfp4_w => DimConstraint::DivArgDim { arg: 0, dim: 1, div: 2 },
        None => eq_k,
    };
    let (w_mask, w_same_dtype) = if let Some(read) = hooks.b {
        (read.stored.buffer_mask(), None)
    } else if is_mxfp8_w {
        (fp8_u8_mask, None)
    } else if is_nvfp4_w {
        (u8_mask, None)
    } else {
        (in_mask, Some(0))
    };
    // W's N: `[G, N, K]` / `[N, K]`, or after its K where it lies N-minor.
    let w_n_dim: u8 = u8::from(has_routes) + u8::from(b_kn);
    let eq_n = DimConstraint::EqArgDim { arg: 1, dim: w_n_dim };
    let out_n_dim = if paired {
        DimConstraint::DivArgDim { arg: 1, dim: w_n_dim, div: 2 }
    } else {
        eq_n
    };

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, x_k_rule, d_any, d_any, d_any], same_dtype_as_arg: None },
        match (has_routes, b_kn) {
            (true, false) => FormalBufferSpec { dtype_mask: w_mask, rank: Some(3), dims: [d_any, d_any, w_k_rule, d_any, d_any], same_dtype_as_arg: w_same_dtype },
            (true, true) => FormalBufferSpec { dtype_mask: w_mask, rank: Some(3), dims: [d_any, w_k_rule, d_any, d_any, d_any], same_dtype_as_arg: w_same_dtype },
            (false, false) => FormalBufferSpec { dtype_mask: w_mask, rank: Some(2), dims: [d_any, w_k_rule, d_any, d_any, d_any], same_dtype_as_arg: w_same_dtype },
            (false, true) => FormalBufferSpec { dtype_mask: w_mask, rank: Some(2), dims: [w_k_rule, d_any, d_any, d_any, d_any], same_dtype_as_arg: w_same_dtype },
        },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any; 2];
    let mut allowed_aliases = Vec::new();

    if has_routes {
        params.push(PtxParam { name: "p_routes".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::MultipleOfArgDim { arg: 0, dim: 0 }, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if is_quant_w {
        let sf_div: u16 = if is_nvfp4_w { 16 } else { 32 };
        let sf_mask = if is_nvfp4_w { fp8_u8_mask } else { u8_mask };
        let sf_k = DimConstraint::DivArgDim { arg: 0, dim: 1, div: sf_div };
        params.push(PtxParam { name: "p_wsf".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(if has_routes {
            FormalBufferSpec { dtype_mask: sf_mask, rank: Some(3), dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n, sf_k, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None }
        } else {
            FormalBufferSpec { dtype_mask: sf_mask, rank: Some(2), dims: [eq_n, sf_k, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None }
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    let m_out_arg: u8 = if has_routes { 2 } else { 0 };
    let eq_m_out = DimConstraint::EqArgDim { arg: m_out_arg, dim: 0 };

    if fused_epilogue && req.epilogue.has_bias() {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(if has_routes {
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None }
        } else {
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_n, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None }
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if fused_epilogue && req.epilogue.has_residual() {
        params.push(PtxParam { name: "p_residual".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_m_out, out_n_dim, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if fused_epilogue && req.accumulate {
        let acc_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_m_out, out_n_dim, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule { arg_index: acc_idx, ret_index: 0, required: false });
    }

    let mut ret_specs = if splits == 1 {
        vec![FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_m_out, out_n_dim, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        }]
    } else if paired {
        vec![FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(4),
            dims: [eq_m_out, DimConstraint::Fixed(splits.into()), DimConstraint::Fixed(2), out_n_dim, d_any],
            same_dtype_as_arg: None,
        }]
    } else {
        vec![FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(3),
            dims: [eq_m_out, DimConstraint::Fixed(splits.into()), out_n_dim, d_any, d_any],
            same_dtype_as_arg: None,
        }]
    };
    params.extend([
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_m_src".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_m_out".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: m_out_arg, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: w_n_dim },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        if has_routes {
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 }
        } else {
            ScalarParamRule::Fixed(1)
        },
    ]);
    if is_nvfp4_w {
        params.push(PtxParam { name: "p_w_tscale".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }
    // W's program's sides over W's `[N, K]` (K X's, however W lies), a routed W's expert the group.
    if let Some(read) = hooks.b {
        let mut declared = Declared {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        let groups = if has_routes { DimConstraint::EqArgDim { arg: 1, dim: 0 } } else { DimConstraint::AnyPos };
        let extents = Extents { rows: Extent::of(1, w_n_dim), cols: Extent::of(0, 1), groups };
        Hooked::of(read.program, Role::B).declare(&mut declared, extents)?;
    }

    let grid_n_div = if paired { block_n * 2 } else { block_n };
    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 1, dim: w_n_dim, div: grid_n_div, mul: 1 },
        if rows > 1 {
            GridDimRule::CeilDivArgDim { arg: m_out_arg, dim: 0, div: rows, mul: 1 }
        } else {
            GridDimRule::EqArgDim { arg: m_out_arg, dim: 0 }
        },
        GridDimRule::Fixed(splits),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family: plan.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits Stage 4 skinny-M / decode Split-K GEMV under explicit [`NvidiaTargetFacts`].
pub fn emit_splitk_gemv_ptx_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    emit_splitk_gemv_ptx_hooked(spec, facts, Hooks::default())
}

/// [`emit_splitk_gemv_ptx_with_facts`], W read through its program where `hooks` names one
/// ([`plan_splitk_gemv_hooked`]): each thread's depths of W loaded as W lies, run through the program at their
/// row and depth, and multiplied as the product's elements, as a tensor core multiplies them.
pub fn emit_splitk_gemv_ptx_hooked(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_splitk_gemv_hooked(spec, facts, hooks)?;
    let read = hooks.b;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    if plan.tile_m > 1 {
        return emit_tensor_gemv(spec, facts, planned, plan);
    }
    let req = spec.req;
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let fused_epilogue = splits == 1;
    let block_k = plan.tile_k;
    let block_n = plan.tile_n; // 16
    let threads = plan.threads_per_block; // 64
    let elem_bytes = spec.io_dtype.element_bytes();
    let vec_elems = 16 / elem_bytes; // 8 for BF16/F16, 4 for F32
    let k_lanes: u32 = if paired { 8 } else { 16 };
    let cols_per_thread: u32 = if paired { 2 } else { 4 };
    let vec_step_k = k_lanes * vec_elems; // 128 unpaired BF16, 64 paired BF16
    let is_mxfp8_w =
        matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8);
    let is_nvfp4_w = matches!(req.scale_mode, GemmScaleMode::BlockScaledNvFp4);
    let is_quant_w = is_mxfp8_w || is_nvfp4_w;
    let use_hw_e4m3_cvt = gemv_uses_hw_e4m3_cvt(req.scale_mode, facts);

    let mut body = Vec::with_capacity(288);
    body.push("// Stage 4 Skinny-M / Routed-Vector Split-K GEMV (LDG.E.128, 2 warps, 0 SMEM, 0 spills)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x];".into());
    body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_w, [p_w];".into());
    body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    if has_routes {
        body.push("ld.param.u64 %rd_routes, [p_routes];".into());
        body.push("cvta.to.global.u64 %rd_routes, %rd_routes;".into());
    }
    if is_quant_w {
        body.push("ld.param.u64 %rd_wsf, [p_wsf];".into());
        body.push("cvta.to.global.u64 %rd_wsf, %rd_wsf;".into());
    }
    if is_nvfp4_w {
        body.push("ld.param.f32 %f_wtscale, [p_w_tscale];".into());
    }
    if fused_epilogue && req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if fused_epilogue && req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if fused_epilogue && req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    hooks.loads(&mut body);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_m, %ctaid.y;".into());
    body.push("mov.u32 %r_sp, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_m, %r_M_out;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    if paired {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
        body.push("and.b32 %r_kl, %r_tid, 7;".into());
        body.push("shr.u32 %r_nl, %r_tid, 3;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
        body.push("and.b32 %r_kl, %r_tid, 15;".into());
        body.push("shr.u32 %r_nl, %r_tid, 4;".into());
    }
    body.push(format!("mul.lo.u32 %r_cbase, %r_nt, {block_n};"));
    body.push(format!("mad.lo.u32 %r_cbase, %r_nl, {cols_per_thread}, %r_cbase;"));

    // Resolve source token row and active expert bank (dropped routes `expert >= G` skip K-loop).
    body.push("mov.u32 %r_exp, 0;".into());
    body.push("setp.eq.u32 %p_dropped, %r_tid, 0xFFFFFFFF;".into()); // false
    if has_routes {
        // Shared launch ABI guarantees `M_out = slots * M_src` with integral `slots >= 1`, so
        // `0 <= src_row = m / slots < M_src` for every `m < M_out`.
        body.push("div.u32 %r_slots, %r_M_out, %r_M_src;".into());
        body.push("div.u32 %r_src_row, %r_m, %r_slots;".into());
        body.push("mul.wide.u32 %rd_off, %r_m, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_routes, %rd_off;".into());
        body.push("ld.global.u32 %r_exp, [%rd_ptr];".into());
        body.push("setp.ge.u32 %p_dropped, %r_exp, %r_G;".into());
    } else {
        body.push("mov.u32 %r_src_row, %r_m;".into());
    }

    emit_part_bounds(&mut body, block_k, splits);
    body.push("selp.u32 %r_ke, %r_ks, %r_ke, %p_dropped;".into());

    // Base pointers for `X[src_row, 0]` and `W[exp, 0, 0]` (+ optional `WSF` & `bias[exp, 0]`).
    body.push(format!("mul.lo.u32 %r_kbytes, %r_K, {elem_bytes};"));
    if is_mxfp8_w {
        body.push("mov.u32 %r_wkbytes, %r_K;".into());
        body.push("shr.u32 %r_wsfbytes, %r_K, 5;".into());
    } else if is_nvfp4_w {
        body.push("shr.u32 %r_wkbytes, %r_K, 1;".into());
        body.push("shr.u32 %r_wsfbytes, %r_K, 4;".into());
    } else if let Some(read) = read {
        read.emit_row_bytes(&mut body, "%r_K", "%r_wkbytes");
    } else {
        body.push("mov.u32 %r_wkbytes, %r_kbytes;".into());
    }
    body.push("mul.wide.u32 %rd_off, %r_src_row, %r_kbytes;".into());
    body.push("add.u64 %rd_xrow, %rd_x, %rd_off;".into());
    if has_routes {
        body.push("selp.u32 %r_exp_safe, 0, %r_exp, %p_dropped;".into());
        body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_wkbytes;".into());
        body.push("cvt.u64.u32 %rd_off, %r_exp_safe;".into());
        body.push("mul.lo.u64 %rd_off, %rd_off, %rd_w_stride;".into());
        body.push("add.u64 %rd_wg, %rd_w, %rd_off;".into());
        if is_quant_w {
            body.push("mul.wide.u32 %rd_wsf_stride, %r_N, %r_wsfbytes;".into());
            body.push("cvt.u64.u32 %rd_off, %r_exp_safe;".into());
            body.push("mul.lo.u64 %rd_off, %rd_off, %rd_wsf_stride;".into());
            body.push("add.u64 %rd_wsfg, %rd_wsf, %rd_off;".into());
        }
        if fused_epilogue && req.epilogue.has_bias() {
            body.push("mul.wide.u32 %rd_off, %r_exp_safe, %r_N;".into());
            body.push("shl.b64 %rd_off, %rd_off, 2;".into());
            body.push("add.u64 %rd_bias, %rd_bias, %rd_off;".into());
        }
    } else {
        body.push("mov.u64 %rd_wg, %rd_w;".into());
        if is_quant_w {
            body.push("mov.u64 %rd_wsfg, %rd_wsf;".into());
        }
    }

    // Precompute column valid predicates & W (+ WSF) row pointers once outside the K-loop.
    for c in 0..cols_per_thread {
        body.push(format!("mov.f32 %f_g{c}, 0f00000000;"));
        if paired {
            body.push(format!("mov.f32 %f_u{c}, 0f00000000;"));
        }
        body.push(format!("add.u32 %r_col, %r_cbase, {c};"));
        body.push(format!("setp.lt.u32 %p_c{c}, %r_col, %r_ldo;"));
        body.push(format!("selp.u32 %r_tmp, %r_col, 0, %p_c{c};"));
        // A column's elements K's elements apart (`[N, K]`), or its first element its own place along a row (N-minor).
        body.push(if spec.b_kn {
            format!("mul.wide.u32 %rd_off, %r_tmp, {elem_bytes};")
        } else {
            "mul.wide.u32 %rd_off, %r_tmp, %r_wkbytes;".into()
        });
        body.push(format!("add.u64 %rd_wg{c}, %rd_wg, %rd_off;"));
        if is_quant_w {
            body.push("mul.wide.u32 %rd_off, %r_tmp, %r_wsfbytes;".into());
            body.push(format!("add.u64 %rd_wsfg{c}, %rd_wsfg, %rd_off;"));
        }
        if paired {
            body.push("add.u32 %r_tmp, %r_tmp, %r_ldo;".into());
            body.push(if spec.b_kn {
                format!("mul.wide.u32 %rd_off, %r_tmp, {elem_bytes};")
            } else {
                "mul.wide.u32 %rd_off, %r_tmp, %r_wkbytes;".into()
            });
            body.push(format!("add.u64 %rd_wu{c}, %rd_wg, %rd_off;"));
            if is_quant_w {
                body.push("mul.wide.u32 %rd_off, %r_tmp, %r_wsfbytes;".into());
                body.push(format!("add.u64 %rd_wsfu{c}, %rd_wsfg, %rd_off;"));
            }
        }
    }

    if is_quant_w {
        // Weight-quantized block-scaled K-loop (`MXFP8`: 32 elems/blk, `NVFP4`: 16 elems/blk).
        // `K` and split boundaries `[r_ks, r_ke)` are exact multiples of `blk_elems`, so every
        // `X` 16B load and `W` 4B load is naturally aligned and scale loads hoist once per block.
        let (blk_shift, blk_elems, w_bytes_per_blk, subchunks, w_sub_bytes) = if is_nvfp4_w {
            (4u32, 16u32, 8u32, 2u32, 4u32)
        } else {
            (5u32, 32u32, 32u32, 4u32, 8u32)
        };
        body.push(format!("shr.u32 %r_kb, %r_ks, {blk_shift};"));
        body.push(format!("shr.u32 %r_kb_end, %r_ke, {blk_shift};"));
        body.push("add.u32 %r_kb, %r_kb, %r_kl;".into());
        body.push("L_QBLK_LOOP:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_kdone, %r_kb, %r_kb_end;".into());
        body.push("@%p_kdone bra L_REDUCE;".into());
        for c in 0..cols_per_thread {
            body.push(format!("mov.f32 %f_bg{c}, 0f00000000;"));
            if paired {
                body.push(format!("mov.f32 %f_bu{c}, 0f00000000;"));
            }
        }
        body.push("mov.u32 %r_sub, 0;".into());
        body.push("L_QSUB_LOOP:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_sub_done, %r_sub, {subchunks};"));
        body.push("@%p_sub_done bra L_QBLK_SCALE;".into());
        body.push(format!("mul.lo.u32 %r_k, %r_kb, {blk_elems};"));
        body.push("shl.b32 %r_tmp, %r_sub, 3;".into());
        body.push("add.u32 %r_k, %r_k, %r_tmp;".into());
        body.push(format!("mul.wide.u32 %rd_koff, %r_k, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_xrow, %rd_koff;".into());
        emit_load_8_x_f32(&mut body, spec.io_dtype, "%rd_ptr");
        body.push(format!("mul.lo.u32 %r_tmp, %r_kb, {w_bytes_per_blk};"));
        body.push(format!("mad.lo.u32 %r_tmp, %r_sub, {w_sub_bytes}, %r_tmp;"));
        body.push("cvt.u64.u32 %rd_woff, %r_tmp;".into());
        for c in 0..cols_per_thread {
            body.push(format!("add.u64 %rd_ptr, %rd_wg{c}, %rd_woff;"));
            if is_nvfp4_w {
                emit_nvfp4_8_dot_acc(&mut body, "%rd_ptr", &format!("%f_bg{c}"));
            } else {
                emit_mxfp8_8_dot_acc(&mut body, "%rd_ptr", &format!("%f_bg{c}"), use_hw_e4m3_cvt);
            }
            if paired {
                body.push(format!("add.u64 %rd_ptr, %rd_wu{c}, %rd_woff;"));
                if is_nvfp4_w {
                    emit_nvfp4_8_dot_acc(&mut body, "%rd_ptr", &format!("%f_bu{c}"));
                } else {
                    emit_mxfp8_8_dot_acc(&mut body, "%rd_ptr", &format!("%f_bu{c}"), use_hw_e4m3_cvt);
                }
            }
        }
        body.push("add.u32 %r_sub, %r_sub, 1;".into());
        body.push("bra L_QSUB_LOOP;".into());

        body.push("L_QBLK_SCALE:".into());
        body.push("cvt.u64.u32 %rd_kboff, %r_kb;".into());
        for c in 0..cols_per_thread {
            body.push(format!("add.u64 %rd_ptr, %rd_wsfg{c}, %rd_kboff;"));
            body.push("ld.global.u8 %r_sb, [%rd_ptr];".into());
            if is_nvfp4_w {
                emit_e4m3_byte_to_f32(&mut body, "%r_sb", "%f_wsc");
            } else {
                emit_ue8m0_byte_to_f32(&mut body, "%r_sb", "%f_wsc");
            }
            body.push(format!("fma.rn.f32 %f_g{c}, %f_bg{c}, %f_wsc, %f_g{c};"));
            if paired {
                body.push(format!("add.u64 %rd_ptr, %rd_wsfu{c}, %rd_kboff;"));
                body.push("ld.global.u8 %r_sb, [%rd_ptr];".into());
                if is_nvfp4_w {
                    emit_e4m3_byte_to_f32(&mut body, "%r_sb", "%f_wsc");
                } else {
                    emit_ue8m0_byte_to_f32(&mut body, "%r_sb", "%f_wsc");
                }
                body.push(format!("fma.rn.f32 %f_u{c}, %f_bu{c}, %f_wsc, %f_u{c};"));
            }
        }
        body.push(format!("add.u32 %r_kb, %r_kb, {k_lanes};"));
        body.push("bra L_QBLK_LOOP;".into());
    } else if let Some(read) = read {
        // W read through its program (`hooked::Read`): each thread's depths `k_lanes` apart, adjacent threads' at
        // adjacent depths (so at adjacent words of a packed W's streams), each element or its codes loaded as W
        // lies, made the product's element by the program at its row and depth, and multiplied by X's.
        let hooked = Hooked::of(read.program, Role::B);
        let lanes: Vec<String> = match read.stored {
            Stored::Elements(_) => vec!["%f_w1".into()],
            Stored::Packed(packing) => (0..packing.planes().count()).map(|p| format!("%r_sg_code{p}")).collect(),
        };
        let lanes: Vec<&str> = lanes.iter().map(String::as_str).collect();
        let group = has_routes.then_some("%r_exp_safe");
        let weighed = |body: &mut Vec<String>, row: &str, acc: &str| {
            emit_read_lanes(body, read.stored, "%rd_wg", (row, "%r_K"), "%r_k", &lanes);
            let element = Element { row, col: "%r_k", stored: row, group, rows: "%r_N", cols: "%r_K" };
            let made = hooked.element(body, &lanes, element, req.accurate);
            body.push(format!("mov.f32 %f_w0, {made};"));
            emit_round_to_io_f32(body, "%f_w0", spec.io_dtype);
            body.push(format!("fma.rn.f32 {acc}, %f_x0, %f_w0, {acc};"));
        };
        body.push("add.u32 %r_k, %r_ks, %r_kl;".into());
        body.push("L_READ_LOOP:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_kdone, %r_k, %r_ke;".into());
        body.push("@%p_kdone bra L_REDUCE;".into());
        body.push(format!("mul.wide.u32 %rd_koff, %r_k, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_xrow, %rd_koff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_x0", "%rd_ptr", spec.io_dtype);
        for c in 0..cols_per_thread {
            body.push(format!("@!%p_c{c} bra L_RC_{c};"));
            body.push(format!("add.u32 %r_col, %r_cbase, {c};"));
            weighed(&mut body, "%r_col", &format!("%f_g{c}"));
            if paired {
                body.push("add.u32 %r_col, %r_col, %r_ldo;".into());
                weighed(&mut body, "%r_col", &format!("%f_u{c}"));
            }
            body.push(format!("L_RC_{c}:"));
        }
        body.push(format!("add.u32 %r_k, %r_k, {k_lanes};"));
        body.push("bra L_READ_LOOP;".into());
    } else if spec.b_kn {
        emit_kn_k_loop(&mut body, spec.io_dtype, paired, (k_lanes, cols_per_thread, vec_elems));
    } else {
        // 16 bytes at a time (`LDG.E.128`) where X, W and all their rows start at a multiple of 16 bytes: `[k_start,
        // k_vec_end)` so, and the rest one by one.
        body.push("cvt.u32.u64 %r_tmp, %rd_x;".into());
        body.push("cvt.u32.u64 %r_k, %rd_w;".into());
        body.push("or.b32 %r_tmp, %r_tmp, %r_k;".into());
        body.push("or.b32 %r_tmp, %r_tmp, %r_kbytes;".into());
        body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
        body.push("setp.ne.u32 %p_unaligned, %r_tmp, 0;".into());
        body.push("@%p_unaligned bra L_SCAL_LOOP_INIT;".into());
        body.push("sub.u32 %r_tmp, %r_ke, %r_ks;".into());
        body.push(format!("and.b32 %r_tmp, %r_tmp, 0x{:08X};", !(vec_elems - 1)));
        body.push("add.u32 %r_k_vec_end, %r_ks, %r_tmp;".into());
        body.push("mov.u32 %r_k, %r_ks;".into());
        body.push(format!("mad.lo.u32 %r_k, %r_kl, {vec_elems}, %r_k;"));
        body.push("L_VEC_LOOP:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_kdone, %r_k, %r_k_vec_end;".into());
        body.push("@%p_kdone bra L_SCAL_TAIL_CHECK;".into());
        body.push(format!("mul.wide.u32 %rd_koff, %r_k, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_xrow, %rd_koff;".into());
        body.push("ld.global.v4.b32 {%b_x0, %b_x1, %b_x2, %b_x3}, [%rd_ptr];".into());
        // Every column's W words in flight at once (a column past N reads row 0, its sum not stored), then the FMAs.
        let rows_of_w: Vec<(String, String)> = (0..cols_per_thread)
            .flat_map(|c| {
                let gate = (format!("%rd_wg{c}"), format!("%f_g{c}"));
                let up = paired.then(|| (format!("%rd_wu{c}"), format!("%f_u{c}")));
                std::iter::once(gate).chain(up)
            })
            .collect();
        let words = |at: usize| -> Vec<String> { (0..4).map(|i| format!("%b_wv{}", at * 4 + i)).collect() };
        for (at, (row, _)) in rows_of_w.iter().enumerate() {
            let w = words(at);
            body.push(format!("add.u64 %rd_ptr, {row}, %rd_koff;"));
            body.push(format!("ld.global.v4.b32 {{{}, {}, {}, {}}}, [%rd_ptr];", w[0], w[1], w[2], w[3]));
        }
        for (at, (_, acc)) in rows_of_w.iter().enumerate() {
            emit_v4_dot_acc(&mut body, spec.io_dtype, &words(at), acc);
        }
        body.push(format!("add.u32 %r_k, %r_k, {vec_step_k};"));
        body.push("bra L_VEC_LOOP;".into());

        // Scalar tail covers strictly `[k_vec_end, k_end)` with zero double-counting of vector lanes.
        body.push("L_SCAL_TAIL_CHECK:".into());
        body.push("add.u32 %r_k, %r_k_vec_end, %r_kl;".into());
        body.push("bra L_SCAL_LOOP;".into());

        body.push("L_SCAL_LOOP_INIT:".into());
        body.push("add.u32 %r_k, %r_ks, %r_kl;".into());
        body.push("L_SCAL_LOOP:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_kdone, %r_k, %r_ke;".into());
        body.push("@%p_kdone bra L_REDUCE;".into());
        body.push(format!("mul.wide.u32 %rd_koff, %r_k, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_xrow, %rd_koff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_x0", "%rd_ptr", spec.io_dtype);
        for c in 0..cols_per_thread {
            body.push(format!("add.u64 %rd_ptr, %rd_wg{c}, %rd_koff;"));
            emit_scalar_load_to_f32(&mut body, "%f_w0", "%rd_ptr", spec.io_dtype);
            body.push(format!("fma.rn.f32 %f_g{c}, %f_x0, %f_w0, %f_g{c};"));
            if paired {
                body.push(format!("add.u64 %rd_ptr, %rd_wu{c}, %rd_koff;"));
                emit_scalar_load_to_f32(&mut body, "%f_w0", "%rd_ptr", spec.io_dtype);
                body.push(format!("fma.rn.f32 %f_u{c}, %f_x0, %f_w0, %f_u{c};"));
            }
        }
        body.push(format!("add.u32 %r_k, %r_k, {k_lanes};"));
        body.push("bra L_SCAL_LOOP;".into());
    }

    // ONE warp-butterfly reduction across `k_lanes` (all inside the same warp -> 0 SMEM, 0 bar.sync!).
    body.push("L_REDUCE:".into());
    let deltas: &[u32] = if paired { &[4, 2, 1] } else { &[8, 4, 2, 1] };
    for c in 0..cols_per_thread {
        for &d in deltas {
            body.push(format!("mov.b32 %b_si, %f_g{c};"));
            body.push(format!("shfl.sync.bfly.b32 %b_so, %b_si, {d}, 31, 0xffffffff;"));
            body.push("mov.b32 %f_tmp, %b_so;".into());
            body.push(format!("add.f32 %f_g{c}, %f_g{c}, %f_tmp;"));
        }
        if paired {
            for &d in deltas {
                body.push(format!("mov.b32 %b_si, %f_u{c};"));
                body.push(format!("shfl.sync.bfly.b32 %b_so, %b_si, {d}, 31, 0xffffffff;"));
                body.push("mov.b32 %f_tmp, %b_so;".into());
                body.push(format!("add.f32 %f_u{c}, %f_u{c}, %f_tmp;"));
            }
        }
    }

    // Only `k_lane == 0` writes the finalized output or split-K FP32 partials.
    body.push("setp.ne.u32 %p_not_k0, %r_kl, 0;".into());
    body.push("@%p_not_k0 bra L_EXIT;".into());
    if is_nvfp4_w {
        for c in 0..cols_per_thread {
            body.push(format!("mul.f32 %f_g{c}, %f_g{c}, %f_wtscale;"));
            if paired {
                body.push(format!("mul.f32 %f_u{c}, %f_u{c}, %f_wtscale;"));
            }
        }
    }
    let bias_ptr = (fused_epilogue && req.epilogue.has_bias()).then_some("%rd_bias");
    let res_ptr = (fused_epilogue && req.epilogue.has_residual()).then_some("%rd_res");
    let acc_in_ptr = (fused_epilogue && req.accumulate).then_some("%rd_acc_in");

    let in_fours = !paired && (splits > 1 || matches!(req.output_dtype, GemmOutputDType::F32));
    for c in 0..cols_per_thread {
        body.push(format!("@!%p_c{c} bra L_ST_{c};"));
        body.push(format!("add.u32 %r_col, %r_cbase, {c};"));
        if splits == 1 {
            if paired {
                emit_gated_store(&mut body, spec, &format!("%f_g{c}"), &format!("%f_u{c}"));
            } else {
                let reg = format!("%f_g{c}");
                if has_routes && req.epilogue.has_bias() {
                    body.push(format!("@%p_dropped bra L_SKIP_B_{c};"));
                    body.push("mul.wide.u32 %rd_ep_off, %r_col, 4;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_bias, %rd_ep_off;".into());
                    body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                    body.push(format!("add.f32 {reg}, {reg}, %f_ep_tmp;"));
                    body.push(format!("L_SKIP_B_{c}:"));
                }
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    if has_routes { None } else { bias_ptr },
                    res_ptr,
                    acc_in_ptr,
                    "%r_m",
                    "%r_col",
                    "%r_ldo",
                );
                if !in_fours {
                    emit_epilogue_store_f32(
                        &mut body,
                        &reg,
                        req.output_dtype,
                        "%rd_out",
                        "%r_m",
                        "%r_col",
                        "%r_ldo",
                    );
                }
            }
        } else if paired {
            emit_part_at(&mut body, splits, "%r_m", "%r_col");
            body.push(format!("st.global.f32 [%rd_ptr], %f_g{c};"));
            body.push("mul.wide.u32 %rd_off, %r_ldo, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
            body.push(format!("st.global.f32 [%rd_ptr], %f_u{c};"));
        }
        body.push(format!("L_ST_{c}:"));
    }

    if in_fours {
        body.push("@!%p_c0 bra L_EXIT;".into());
        emit_part_at(&mut body, splits, "%r_m", "%r_cbase");
        body.push("@!%p_c3 bra L_ONE_BY_ONE;".into());
        emit_branch_unless_vector_aligned(&mut body, "%rd_ptr", "L_ONE_BY_ONE");
        let four = ["%f_g0", "%f_g1", "%f_g2", "%f_g3"];
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &four, ReductionIoDType::F32);
        body.push("bra L_EXIT;".into());
        body.push("L_ONE_BY_ONE:".into());
        for c in 0..cols_per_thread {
            body.push(format!("@%p_c{c} st.global.f32 [%rd_ptr + {}], %f_g{c};", 4 * c));
        }
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut pred_names: Vec<String> = vec![
        "%p_oob".into(),
        "%p_dropped".into(),
        "%p_unaligned".into(),
        "%p_kdone".into(),
        "%p_not_k0".into(),
        "%p_sig_zero".into(),
        "%p_sub_done".into(),
        "%p_n0".into(),
        "%p_n1".into(),
        "%p_low".into(),
    ];
    let mut u64_names: Vec<String> = vec![
        "%rd_x".into(),
        "%rd_w".into(),
        "%rd_wsf".into(),
        "%rd_routes".into(),
        "%rd_bias".into(),
        "%rd_res".into(),
        "%rd_acc_in".into(),
        "%rd_out".into(),
        "%rd_xrow".into(),
        "%rd_wg".into(),
        "%rd_wsfg".into(),
        "%rd_w_stride".into(),
        "%rd_wsf_stride".into(),
        "%rd_off".into(),
        "%rd_koff".into(),
        "%rd_woff".into(),
        "%rd_kboff".into(),
        "%rd_ptr".into(),
        "%rd_ep_off".into(),
        "%rd_ep_ptr".into(),
    ];
    let mut f32_names: Vec<String> = vec![
        "%f_x0".into(),
        "%f_x1".into(),
        "%f_x2".into(),
        "%f_x3".into(),
        "%f_x4".into(),
        "%f_x5".into(),
        "%f_x6".into(),
        "%f_x7".into(),
        "%f_w0".into(),
        "%f_w1".into(),
        "%f_wsub".into(),
        "%f_wsc".into(),
        "%f_wtscale".into(),
        "%f_tmp".into(),
        "%f_ep_tmp".into(),
        "%f_ep_tmp2".into(),
        "%f_sig_tmp".into(),
        "%f_one_m_sig".into(),
        "%f_hk_x2".into(),
        "%f_hk_t0".into(),
        "%f_hk_t1".into(),
        "%f_hk_sig".into(),
    ];
    for c in 0..cols_per_thread {
        pred_names.push(format!("%p_c{c}"));
        u64_names.push(format!("%rd_wg{c}"));
        u64_names.push(format!("%rd_wsfg{c}"));
        f32_names.push(format!("%f_g{c}"));
        f32_names.push(format!("%f_bg{c}"));
        if paired {
            u64_names.push(format!("%rd_wu{c}"));
            u64_names.push(format!("%rd_wsfu{c}"));
            f32_names.push(format!("%f_u{c}"));
            f32_names.push(format!("%f_bu{c}"));
        }
    }

    let mut reg_decls = vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: pred_names },
        PtxRegDecl::bank(PtxType::B32, "%b_wv", cols_per_thread * if paired { 8 } else { 4 }),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_x0", "%b_x1", "%b_x2", "%b_x3", "%b_w0", "%b_w1", "%b_w2", "%b_w3",
                "%b_si", "%b_so", "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M_src", "%r_M_out", "%r_N", "%r_K", "%r_G", "%r_ldo", "%r_tid", "%r_m",
                "%r_nt", "%r_sp", "%r_kl", "%r_nl", "%r_low", "%r_cbase", "%r_col", "%r_exp", "%r_exp_safe",
                "%r_slots", "%r_src_row", "%r_ksteps", "%r_ks", "%r_ke", "%r_k_vec_end",
                "%r_kbytes", "%r_wkbytes", "%r_wnbytes", "%r_ki", "%r_wsfbytes", "%r_k", "%r_kb", "%r_kb_end",
                "%r_sub",
                "%r_w4", "%r_sb", "%r_nmag", "%r_nsgn", "%r_nexp", "%r_nman", "%r_nbits", "%r_tmp",
                "%r_cvt",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];
    if read.is_some() {
        // Where W's elements or codes lie in its rows (`staging::emit_read_lanes`), and a packed W's codes.
        reg_decls.extend([
            PtxRegDecl::named(PtxType::U32, &["%r_sg_gw", "%r_sg_in", "%r_sg_wi", "%r_sg_sh"]),
            PtxRegDecl::bank(PtxType::U32, "%r_sg_code", 2),
            PtxRegDecl::named(PtxType::U64, &["%rd_sg_off", "%rd_sg_at"]),
        ]);
    }

    let resident = gemv_resident(facts, threads, gemv_registers(1, block_k, paired));
    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(resident),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    certify_kernel(Emitter::SplitKGemv, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

/// The tensor cores' vector product ([`gemv_rows`] above 1, a dense W of the rows' own type): each warp's four m16n8
/// fragments of W (a gated pair's two of gates beside their two of ups), loaded straight from W in 16-byte words,
/// multiply all of the block's 16 or 32 rows (`mma.sync.aligned.m16n8k16`, FP32 sums), so each of W's loads feeds every
/// row. Lane `q` of a quad reads the 8-element words at `8q` and `32 + 8q` of each 64-element run of K, of its W row
/// and its X rows alike, as the fragments' depths in that order: each of X's elements meets its own of W's once. A word
/// past the part's end is zeros in both; rows past M and columns past N read row 0 and are not stored (a launch has one
/// of each). One part's sums take the epilogue; more parts' FP32 sums are each part's, `[M, splits, N]` (a gated pair
/// `[M, splits, 2, N/2]`), for [`emit_splitk_gemv_merge_ptx`]. X and W start at 16-byte boundaries, as its ABI
/// states (`BufferStarts`) and XLA lays every buffer out.
fn emit_tensor_gemv(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
    planned: PlannedGemmKernel,
    plan: GemmLaunchPlan,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let req = spec.req;
    let paired = req.epilogue.is_gated_packed();
    let rows = plan.tile_m;
    let fragments = rows / 16;
    let runs = plan.tile_k / 64;
    let splits = plan.splits;
    let fused = splits == 1;
    let warp_n = plan.tile_n / 2;
    let atoms: u32 = 4;
    let out_atoms: u32 = if paired { 2 } else { 4 };
    let eb = spec.io_dtype.element_bytes();
    let dt = req.dtype.ptx_elem();
    let x_word = |s: u32, i: u32, h: u32, w: u32| format!("%b_xa{}", ((s * fragments + i) * 2 + h) * 8 + w);
    let w_word = |s: u32, a: u32, w: u32| format!("%b_wb{}", (s * atoms + a) * 8 + w);
    let sum = |i: u32, a: u32, r: u32| format!("%f_c{}", (i * atoms + a) * 4 + r);

    let mut body: Vec<String> = Vec::with_capacity(512);
    body.push("// Skinny-M GEMV on the tensor cores: mma.sync m16n8k16 fragments straight from global, 0 SMEM".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [("%rd_x", "p_x"), ("%rd_w", "p_w"), ("%rd_out", "p_out")] {
        body.push(format!("ld.param.u64 {reg}, [{param}];"));
        body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
    }
    let bias_ptr = (fused && req.epilogue.has_bias()).then_some("%rd_bias");
    let res_ptr = (fused && req.epilogue.has_residual()).then_some("%rd_res");
    let acc_in_ptr = (fused && req.accumulate).then_some("%rd_acc_in");
    for (reg, param) in [(bias_ptr, "p_bias"), (res_ptr, "p_residual"), (acc_in_ptr, "p_acc_in")] {
        if let Some(reg) = reg {
            body.push(format!("ld.param.u64 {reg}, [{param}];"));
            body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
        }
    }
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push(if paired { "shr.u32 %r_ldo, %r_N, 1;" } else { "mov.u32 %r_ldo, %r_N;" }.into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("shr.u32 %r_g, %r_lane, 2;".into());
    body.push("and.b32 %r_q8, %r_lane, 3;".into());
    body.push("shl.b32 %r_q8, %r_q8, 3;".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("mov.u32 %r_sp, %ctaid.z;".into());
    body.push(format!("mul.lo.u32 %r_cbase, %r_nt, {};", plan.tile_n));
    body.push(format!("mad.lo.u32 %r_cbase, %r_warp, {warp_n}, %r_cbase;"));
    body.push(format!("mul.lo.u32 %r_mbase, %r_mt, {rows};"));
    body.push(format!("mul.lo.u32 %r_kbytes, %r_K, {eb};"));
    emit_part_bounds(&mut body, plan.tile_k, splits);

    // Each lane's rows of X (`g` and `g + 8` of each m16 fragment) and its row of W of each fragment (column `g`).
    for i in 0..fragments {
        for h in 0..2 {
            let at = i * 2 + h;
            body.push(format!("add.u32 %r_row, %r_mbase, {};", i * 16 + h * 8));
            body.push("add.u32 %r_row, %r_row, %r_g;".into());
            body.push(format!("setp.lt.u32 %p_xr{at}, %r_row, %r_M_out;"));
            body.push(format!("selp.u32 %r_row, %r_row, 0, %p_xr{at};"));
            body.push("mul.wide.u32 %rd_off, %r_row, %r_kbytes;".into());
            body.push(format!("add.u64 %rd_xr{at}, %rd_x, %rd_off;"));
        }
    }
    for a in 0..atoms {
        let (column, up) = if paired && a >= 2 { ((a - 2) * 8, true) } else { (a * 8, false) };
        body.push(format!("add.u32 %r_col, %r_cbase, {column};"));
        body.push("add.u32 %r_col, %r_col, %r_g;".into());
        body.push("setp.lt.u32 %p_st, %r_col, %r_ldo;".into());
        body.push("selp.u32 %r_col, %r_col, 0, %p_st;".into());
        if up {
            body.push("add.u32 %r_col, %r_col, %r_ldo;".into());
        }
        body.push("mul.wide.u32 %rd_off, %r_col, %r_kbytes;".into());
        body.push(format!("add.u64 %rd_wr{a}, %rd_w, %rd_off;"));
    }
    for i in 0..fragments {
        for a in 0..atoms {
            for r in 0..4 {
                body.push(format!("mov.f32 {}, 0f00000000;", sum(i, a, r)));
            }
        }
    }

    // A step's runs: every lane's words loaded, then the fragments multiplied. X and W start at 16-byte
    // boundaries, as the kernel's ABI states of each buffer it reads in 16-byte words (`BufferStarts`).
    body.push("mov.u32 %r_k, %r_ks;".into());
    let half_bytes = 32 * eb;
    body.push("L_TC_LOOP:".into());
    body.push(".pragma \"nounroll\";".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_ke;".into());
    body.push("@%p_kdone bra L_TC_SUMS;".into());
    for s in 0..runs {
        body.push(format!("add.u32 %r_kq, %r_k, {};", s * 64));
        body.push("add.u32 %r_kq, %r_kq, %r_q8;".into());
        body.push("setp.lt.u32 %p_k0, %r_kq, %r_ke;".into());
        body.push("add.u32 %r_tmp, %r_kq, 32;".into());
        body.push("setp.lt.u32 %p_k1, %r_tmp, %r_ke;".into());
        body.push(format!("mul.wide.u32 %rd_koff, %r_kq, {eb};"));
        let load = |body: &mut Vec<String>, words: [String; 8], base: &str, row_ok: Option<String>| {
            for word in &words {
                body.push(format!("mov.b32 {word}, 0;"));
            }
            body.push(format!("add.u64 %rd_ptr, {base}, %rd_koff;"));
            for (half, k_ok) in [(0u32, "%p_k0"), (1, "%p_k1")] {
                let ok = match &row_ok {
                    Some(row_ok) => {
                        body.push(format!("and.pred %p_ld, {row_ok}, {k_ok};"));
                        "%p_ld"
                    }
                    None => k_ok,
                };
                let four = &words[half as usize * 4..half as usize * 4 + 4];
                body.push(format!(
                    "@{ok} ld.global.v4.b32 {{{}, {}, {}, {}}}, [%rd_ptr + {}];",
                    four[0], four[1], four[2], four[3], half * half_bytes
                ));
            }
        };
        for i in 0..fragments {
            for h in 0..2 {
                let words = std::array::from_fn(|w| x_word(s, i, h, w as u32));
                load(&mut body, words, &format!("%rd_xr{}", i * 2 + h), Some(format!("%p_xr{}", i * 2 + h)));
            }
        }
        for a in 0..atoms {
            let words = std::array::from_fn(|w| w_word(s, a, w as u32));
            load(&mut body, words, &format!("%rd_wr{a}"), None);
        }
    }
    for s in 0..runs {
        for i in 0..fragments {
            for a in 0..atoms {
                let d = format!("{{{}, {}, {}, {}}}", sum(i, a, 0), sum(i, a, 1), sum(i, a, 2), sum(i, a, 3));
                for j in 0..4 {
                    let (lo, hi) = (2 * j, 2 * j + 1);
                    body.push(format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.{dt}.{dt}.f32 {d}, {{{}, {}, {}, {}}}, {{{}, {}}}, {d};",
                        x_word(s, i, 0, lo),
                        x_word(s, i, 1, lo),
                        x_word(s, i, 0, hi),
                        x_word(s, i, 1, hi),
                        w_word(s, a, lo),
                        w_word(s, a, hi),
                    ));
                }
            }
        }
    }
    body.push(format!("add.u32 %r_k, %r_k, {};", plan.tile_k));
    body.push("bra L_TC_LOOP;".into());

    // Each sum's row and column: `c0, c1` row `g`, `c2, c3` row `g + 8`, columns `2q, 2q + 1` of the fragment.
    body.push("L_TC_SUMS:".into());
    body.push("shr.u32 %r_q8, %r_q8, 2;".into());
    for i in 0..fragments {
        for a in 0..out_atoms {
            for r in 0..4 {
                let label = format!("L_TC_ST_{i}_{a}_{r}");
                body.push(format!("add.u32 %r_m, %r_mbase, {};", i * 16 + (r / 2) * 8));
                body.push("add.u32 %r_m, %r_m, %r_g;".into());
                body.push(format!("add.u32 %r_col, %r_cbase, {};", a * 8 + r % 2));
                body.push("add.u32 %r_col, %r_col, %r_q8;".into());
                body.push("setp.lt.u32 %p_st, %r_m, %r_M_out;".into());
                body.push("setp.lt.u32 %p_ld, %r_col, %r_ldo;".into());
                body.push("and.pred %p_st, %p_st, %p_ld;".into());
                body.push(format!("@!%p_st bra {label};"));
                let gate = sum(i, a, r);
                if !fused {
                    emit_part_at(&mut body, splits, "%r_m", "%r_col");
                    body.push(format!("st.global.f32 [%rd_ptr], {gate};"));
                    if paired {
                        body.push("mul.wide.u32 %rd_off, %r_ldo, 4;".into());
                        body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
                        body.push(format!("st.global.f32 [%rd_ptr], {};", sum(i, a + 2, r)));
                    }
                } else if paired {
                    emit_gated_store(&mut body, spec, &gate, &sum(i, a + 2, r));
                } else {
                    emit_epilogue_elem_f32(
                        &mut body,
                        &gate,
                        req.epilogue,
                        req.output_dtype,
                        req.accurate,
                        bias_ptr,
                        res_ptr,
                        acc_in_ptr,
                        "%r_m",
                        "%r_col",
                        "%r_ldo",
                    );
                    emit_epilogue_store_f32(&mut body, &gate, req.output_dtype, "%rd_out", "%r_m", "%r_col", "%r_ldo");
                }
                body.push(format!("{label}:"));
            }
        }
    }
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let row_lanes = fragments * 2;
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_kdone", "%p_low", "%p_k0", "%p_k1", "%p_ld", "%p_st", "%p_sig_zero"],
        ),
        PtxRegDecl::bank(PtxType::Pred, "%p_xr", row_lanes),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2"]),
        PtxRegDecl::bank(PtxType::B32, "%b_xa", runs * row_lanes * 8),
        PtxRegDecl::bank(PtxType::B32, "%b_wb", runs * atoms * 8),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M_out", "%r_N", "%r_K", "%r_ldo", "%r_tid", "%r_lane", "%r_warp", "%r_g", "%r_q8", "%r_nt",
                "%r_mt", "%r_sp", "%r_cbase", "%r_mbase", "%r_kbytes", "%r_ksteps", "%r_ks", "%r_ke", "%r_k", "%r_kq",
                "%r_row", "%r_col", "%r_m", "%r_tmp", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_w", "%rd_out", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_off", "%rd_koff", "%rd_ptr",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::U64, "%rd_xr", row_lanes),
        PtxRegDecl::bank(PtxType::U64, "%rd_wr", atoms),
        PtxRegDecl::bank(PtxType::F32, "%f_c", fragments * atoms * 4),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_tmp", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1",
                "%f_hk_sig",
            ],
        ),
    ];
    let resident = gemv_resident(facts, plan.threads_per_block, gemv_registers(rows, plan.tile_k, paired));
    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(resident),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    certify_kernel(Emitter::SplitKGemv, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

/// The steps `[%r_ks, %r_ke)` of part `%r_sp` of `splits`, in elements, of `%r_K` in steps of `block_k`: the first
/// `ksteps % splits` parts take one more step than the others, the last ends at K.
fn emit_part_bounds(body: &mut Vec<String>, block_k: u32, splits: u32) {
    body.push(format!("add.u32 %r_ksteps, %r_K, {};", block_k - 1));
    body.push(format!("div.u32 %r_ksteps, %r_ksteps, {block_k};"));
    if splits == 1 {
        body.push("mov.u32 %r_ks, 0;".into());
        body.push("mov.u32 %r_ke, %r_K;".into());
    } else {
        body.push(format!("div.u32 %r_tmp, %r_ksteps, {splits};"));
        body.push(format!("rem.u32 %r_ke, %r_ksteps, {splits};"));
        body.push("setp.lt.u32 %p_low, %r_sp, %r_ke;".into());
        body.push("min.u32 %r_ke, %r_sp, %r_ke;".into());
        body.push("mad.lo.u32 %r_ks, %r_sp, %r_tmp, %r_ke;".into());
        body.push("add.u32 %r_ke, %r_ks, %r_tmp;".into());
        body.push("@%p_low add.u32 %r_ke, %r_ke, 1;".into());
        body.push(format!("mul.lo.u32 %r_ks, %r_ks, {block_k};"));
        body.push(format!("mul.lo.u32 %r_ke, %r_ke, {block_k};"));
        body.push("min.u32 %r_ks, %r_ks, %r_K;".into());
        body.push("min.u32 %r_ke, %r_ke, %r_K;".into());
    }
}

/// `%rd_ptr` at part `%r_sp`'s result for `row` and `column`: the `splits` parts lie side by side as FP32,
/// `[M_out, splits, N]` (a gated pair's halves `N/2` apart in each).
fn emit_part_at(body: &mut Vec<String>, splits: u32, row: &str, column: &str) {
    body.push(format!("mul.wide.u32 %rd_off, {row}, {splits};"));
    body.push("cvt.u64.u32 %rd_ptr, %r_sp;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
    body.push("cvt.u64.u32 %rd_ptr, %r_N;".into());
    body.push("mul.lo.u64 %rd_off, %rd_off, %rd_ptr;".into());
    body.push(format!("cvt.u64.u32 %rd_ptr, {column};"));
    body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_out, %rd_off;".into());
}

/// A gated pair's output at `[%r_m, %r_col]`: its gate's activation (SiLU, or GELU) times its up, each rounded to the
/// rows' type first where `round_pre_act` asks, stored as the output's type.
fn emit_gated_store(body: &mut Vec<String>, spec: SplitKGemvSpec, gate: &str, up: &str) {
    let req = spec.req;
    if spec.round_pre_act {
        emit_round_to_io_f32(body, gate, spec.io_dtype);
        emit_round_to_io_f32(body, up, spec.io_dtype);
    }
    match req.epilogue {
        GemmEpilogue::GegluPacked => emit_gelu_f32(body, gate, "%f_ep_tmp", None, req.accurate),
        _ => emit_gate_act_f32(body, gate, "%f_ep_tmp", None, GateActivation::Silu, req.accurate),
    }
    if spec.round_pre_act {
        emit_round_to_io_f32(body, "%f_ep_tmp", spec.io_dtype);
    }
    body.push(format!("mul.f32 %f_ep_tmp, %f_ep_tmp, {up};"));
    emit_epilogue_store_f32(body, "%f_ep_tmp", req.output_dtype, "%rd_out", "%r_m", "%r_col", "%r_ldo");
}

/// Emits the companion Split-K GEMV reduction + fused gated activation + direct narrow-dtype
/// store kernel (`emit_splitk_gemv_merge_ptx`) when `splits > 1`.
pub fn emit_splitk_gemv_merge_ptx(spec: SplitKGemvSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_splitk_gemv_merge_ptx_with_facts(spec, facts)
}

/// Plans the companion Split-K GEMV reduction kernel under explicit [`NvidiaTargetFacts`]
/// without emitting PTX or running `audit_protocol`.
pub fn plan_splitk_gemv_merge_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    // Its product's blocks as that product plans them (`gemv_request`: an N-minor W's rows on the FMA lanes).
    let merge_req = GemmPlanRequest {
        kind: GemmKernelKind::SplitKGemvMerge,
        ..gemv_request(spec, false)
    };
    let plan = derive_gemm_plan(merge_req, facts)?;
    let req = merge_req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let threads = plan.threads_per_block; // 128

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_gemm_aux_request(legalize_req, facts, req.dtype, req.output_dtype)?;

    let kernel_name = format!(
        "rime_gemv_merge_{}_{}_{}_sp{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        req.output_dtype.tag(),
        req.epilogue.tag(),
        splits,
        if has_routes { "_rout" } else { "_dense" },
        if spec.round_pre_act { "_rpa" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let out_mask = gemv_output_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let out_n_dim_idx: u8 = if paired { 3 } else { 2 };
    let eq_out_n = DimConstraint::EqArgDim { arg: 0, dim: out_n_dim_idx };

    let mut params = vec![PtxParam { name: "p_partials".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![if paired {
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(4),
            dims: [d_any, DimConstraint::Fixed(splits.into()), DimConstraint::Fixed(2), d_any, d_any],
            same_dtype_as_arg: None,
        }
    } else {
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(3),
            dims: [d_any, DimConstraint::Fixed(splits.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        }
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];
    let mut allowed_aliases = Vec::new();

    if has_routes && req.epilogue.has_bias() {
        params.push(PtxParam { name: "p_routes".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_m, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    let mut bias_arg_idx: Option<u8> = None;
    if req.epilogue.has_bias() {
        let idx = arg_specs.len() as u8;
        bias_arg_idx = Some(idx);
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(idx));
        arg_specs.push(if has_routes {
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, eq_out_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None }
        } else {
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_out_n, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None }
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.epilogue.has_residual() {
        params.push(PtxParam { name: "p_residual".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_m, eq_out_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.accumulate {
        let acc_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_m, eq_out_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule { arg_index: acc_idx, ret_index: 0, required: false });
    }

    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [eq_m, eq_out_n, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.extend([
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_out_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: out_n_dim_idx },
    ]);
    if has_routes && req.epilogue.has_bias() {
        let b_arg = bias_arg_idx.unwrap_or(2);
        params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: b_arg, dim: 0 });
    }

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 0, dim: out_n_dim_idx, div: threads, mul: 1 },
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family: plan.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits the companion Split-K GEMV reduction kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_splitk_gemv_merge_ptx_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_splitk_gemv_merge_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let req = GemmPlanRequest {
        kind: GemmKernelKind::SplitKGemvMerge,
        ..spec.req
    };
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let threads = plan.threads_per_block; // 128

    let mut body = Vec::with_capacity(144);
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_part, [p_partials];".into());
    body.push("cvta.to.global.u64 %rd_part, %rd_part;".into());
    if has_routes && req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_routes, [p_routes];".into());
        body.push("cvta.to.global.u64 %rd_routes, %rd_routes;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_ldo, [p_out_n];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u32 %r_m, %ctaid.y;".into());
    body.push(format!("mad.lo.u32 %r_col, %r_cx, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_m, %r_M;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_col, %r_ldo;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    if has_routes && req.epilogue.has_bias() {
        body.push("ld.param.u32 %r_G, [p_groups];".into());
        body.push("mul.wide.u32 %rd_off, %r_m, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_routes, %rd_off;".into());
        body.push("ld.global.u32 %r_exp, [%rd_ptr];".into());
        body.push("setp.ge.u32 %p_dropped, %r_exp, %r_G;".into());
        body.push("selp.u32 %r_tmp, 0, %r_exp, %p_dropped;".into());
        body.push("mul.wide.u32 %rd_off, %r_tmp, %r_ldo;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias, %rd_off;".into());
    }

    body.push("mov.f32 %f_g, 0f00000000;".into());
    if paired {
        body.push("mov.f32 %f_u, 0f00000000;".into());
    }
    // An element's parts lie rows of `out_n` apart, or two for the halves of a gated one, and are added in their order.
    let halves = if paired { 2 } else { 1 };
    body.push(format!("mul.wide.u32 %rd_ptr, %r_m, {};", splits * halves));
    body.push("cvt.u64.u32 %rd_row, %r_ldo;".into());
    body.push("mul.lo.u64 %rd_ptr, %rd_ptr, %rd_row;".into());
    body.push("cvt.u64.u32 %rd_off, %r_col;".into());
    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
    body.push("shl.b64 %rd_ptr, %rd_ptr, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_part, %rd_ptr;".into());
    body.push("shl.b64 %rd_row, %rd_row, 2;".into());
    let add_parts = |body: &mut Vec<String>, parts: u32| {
        for i in 0..parts * halves {
            body.push(format!("ld.global.f32 %f_v{i}, [%rd_ptr];"));
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_row;".into());
        }
        for i in 0..parts * halves {
            let sum = if paired && i % 2 == 1 { "%f_u" } else { "%f_g" };
            body.push(format!("add.f32 {sum}, {sum}, %f_v{i};"));
        }
    };
    if splits >= PARTS_MERGED_AT_ONCE {
        body.push("mov.u32 %r_sp, 0;".into());
        body.push("L_SP:".into());
        add_parts(&mut body, PARTS_MERGED_AT_ONCE);
        body.push("add.u32 %r_sp, %r_sp, 1;".into());
        body.push(format!("setp.lt.u32 %p_more, %r_sp, {};", splits / PARTS_MERGED_AT_ONCE));
        body.push("@%p_more bra L_SP;".into());
    }
    add_parts(&mut body, splits % PARTS_MERGED_AT_ONCE);

    if paired {
        if spec.round_pre_act {
            emit_round_to_io_f32(&mut body, "%f_g", spec.io_dtype);
            emit_round_to_io_f32(&mut body, "%f_u", spec.io_dtype);
        }
        match req.epilogue {
            GemmEpilogue::GegluPacked => {
                emit_gelu_f32(&mut body, "%f_g", "%f_ep_tmp", None, req.accurate);
            }
            _ => {
                emit_gate_act_f32(&mut body, "%f_g", "%f_ep_tmp", None, GateActivation::Silu, req.accurate);
            }
        }
        if spec.round_pre_act {
            emit_round_to_io_f32(&mut body, "%f_ep_tmp", spec.io_dtype);
        }
        body.push("mul.f32 %f_g, %f_ep_tmp, %f_u;".into());
    } else {
        if has_routes && req.epilogue.has_bias() {
            body.push("@%p_dropped bra L_SKIP_B;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_col, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_bias, %rd_ep_off;".into());
            body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
            body.push("add.f32 %f_g, %f_g, %f_ep_tmp;".into());
            body.push("L_SKIP_B:".into());
        }
        let bias_ptr = (!has_routes && req.epilogue.has_bias()).then_some("%rd_bias");
        let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
        let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
        emit_epilogue_elem_f32(
            &mut body,
            "%f_g",
            req.epilogue,
            req.output_dtype,
            req.accurate,
            bias_ptr,
            res_ptr,
            acc_in_ptr,
            "%r_m",
            "%r_col",
            "%r_ldo",
        );
    }
    emit_epilogue_store_f32(&mut body, "%f_g", req.output_dtype, "%rd_out", "%r_m", "%r_col", "%r_ldo");

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_more", "%p_dropped", "%p_sig_zero"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_M", "%r_ldo", "%r_G", "%r_tid", "%r_cx", "%r_m", "%r_col", "%r_exp", "%r_sp", "%r_tmp", "%r_cvt"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_part", "%rd_routes", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_off", "%rd_ptr", "%rd_row", "%rd_ep_off", "%rd_ep_ptr"],
        ),
        PtxRegDecl::Named {
            ty: PtxType::F32,
            names: (0..halves * PARTS_MERGED_AT_ONCE).map(|i| format!("%f_v{i}")).collect(),
        },
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_g", "%f_u", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];

    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    certify_kernel(
        Emitter::SplitKGemvMerge,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )
}
