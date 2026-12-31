//! Kernels `rime-ptx` emits, for both test programs.

use std::path::PathBuf;

use rime_facts::TargetSm;
use rime_ffi::bundle::ImageEntry;
use rime_ptx::codegen::abi::encode_formal_abi;
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest, GemmScaleMode, Stage4GemmSpec, emit_stage4_gemm_ptx,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    GateActivation, GateForm, ResidualMode, RowChainOp, RowChainReduce, RowChainSpec,
    RowNormEpilogue, RowNormKind, RowNormSpec, emit_row_chain_ptx, emit_row_norm_fwd_ptx,
};
use rime_ptx::ptxas::assemble_ptx;
use rime_runtime::{Gpu, Kernel};

pub mod ranks;

/// A GEMM long enough in `K` that its blocks each add part of the sum into a zeroed result.
pub const SPLIT_K: [u64; 3] = [128, 128, 8192];
/// A GEMM tall enough that its blocks launch in clusters of two.
pub const CLUSTERED: [u64; 3] = [256, 128, 64];

/// `y, mean_square = rmsnorm(x)` over rows of `dtype`, `mean_square` including the epsilon.
pub fn rmsnorm(target_sm: TargetSm, io_dtype: ReductionIoDType, cols: u32) -> GeneratedKernel {
    rmsnorm_with_pdl(target_sm, io_dtype, cols, false)
}

/// As [`rmsnorm`], toggling Hopper/Blackwell Programmatic Dependent Launch (`griddepcontrol`).
#[allow(dead_code, reason = "only launch tests use it")]
pub fn rmsnorm_with_pdl(
    target_sm: TargetSm,
    io_dtype: ReductionIoDType,
    cols: u32,
    uses_pdl: bool,
) -> GeneratedKernel {
    emit_row_norm_fwd_ptx(RowNormSpec {
        target_sm,
        kind: RowNormKind::RmsNorm,
        io_dtype,
        residual: ResidualMode::None,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: false,
        has_bias: false,
        weight_offset: false,
        after_cast: false,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        inject_group_size: 1,
        has_stream_cotangent: false,
        accurate: false,
        uses_pdl,
        threads_per_block: 0,
        row_width_hint: cols,
    })
    .unwrap()
}

/// `y = a @ b.T` for BF16 `a[M, K]` and `b[N, K]` and F32 `y[M, N]`.
pub fn gemm(target_sm: TargetSm, shape: [u64; 3]) -> GeneratedKernel {
    gemm_of(target_sm, dense(MmaDType::Bf16, shape))
}

/// The product of `a[M, K]` and `b[N, K]` of `dtype` in F32, with everything about its kernel left to the planner.
pub fn dense(dtype: MmaDType, [m, n, k]: [u64; 3]) -> GemmPlanRequest {
    GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype,
        output_dtype: GemmOutputDType::F32,
        epilogue: GemmEpilogue::Plain,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: m as u32,
        n: n as u32,
        k: k as u32,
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
    }
}

pub fn gemm_of(target_sm: TargetSm, req: GemmPlanRequest) -> GeneratedKernel {
    emit_stage4_gemm_ptx(Stage4GemmSpec {
        target_sm,
        req,
        b_kn: false,
        b_parts: 1,
        epilogue_scales: GemmEpilogueScales::default(),
        input_tiled_scales: false,
        round_pre_act: false,
    })
    .unwrap()
}

/// `y = x / 2 + 1` over rows of F32.
#[allow(dead_code, reason = "only the numeric tests use it")]
pub fn epilogue(target_sm: TargetSm, cols: u32) -> GeneratedKernel {
    let spec = RowChainSpec {
        target_sm,
        io_dtype: ReductionIoDType::F32,
        out_dtype: ReductionIoDType::F32,
        reduce: RowChainReduce::None,
        num_sides: 0,
        num_aux_outs: 0,
        eps_bits: 0,
        accurate: false,
        uses_pdl: false,
        threads_per_block: 0,
        row_width_hint: cols,
    };
    let ops = [
        RowChainOp::ScaleConst(0.5f32.to_bits()),
        RowChainOp::BiasConst(1f32.to_bits()),
    ];
    emit_row_chain_ptx(spec, &ops, &[]).unwrap()
}

pub fn load(gpu: &Gpu, kernel: &GeneratedKernel) -> Kernel {
    // SAFETY: rime-ptx emitted the PTX and its ABI together.
    unsafe { Kernel::load_ptx(gpu, &kernel.ptx_text, &kernel.symbol, &kernel.formal_abi, kernel.module.target_sm) }
        .unwrap()
}

/// `kernel` compiled by the ptxas `DEW_PTXAS` names, as a bundle holds it, carrying verified
/// producer/consumer PDL roles derived directly from the emitted PTX entry.
pub fn image(kernel: &GeneratedKernel) -> ImageEntry {
    let target = kernel.module.target_sm;
    let ptxas = PathBuf::from(std::env::var_os("DEW_PTXAS").expect("DEW_PTXAS names a ptxas"));
    let built = assemble_ptx(&kernel.ptx_text, target, &ptxas, &std::env::temp_dir(), &[]).unwrap();
    let pdl_roles = if rime_ptx::codegen::abi::target_supports_pdl(target) {
        rime_ptx::codegen::abi::ptx_entry_pdl_roles(&kernel.ptx_text, &kernel.symbol)
    } else {
        rime_ptx::codegen::abi::PdlRoles::NONE
    };
    ImageEntry::new_with_abi_and_pdl(
        built.cubin,
        [0; 32],
        target,
        kernel.symbol.clone(),
        kernel.smem_bytes,
        pdl_roles,
        0,
        0,
        0,
        encode_formal_abi(&kernel.formal_abi).unwrap(),
    )
}
