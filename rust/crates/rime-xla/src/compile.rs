//! Finalized-layout kernel emission for XLA's native `"__rime$kernel"` handler.
//!
//! Translates a canonical [`KernelPlan`] plus finalized XLA `minor_to_major` layouts into either
//! verified PTX or a verified `ET_EXEC` zero-spill CUBIN plus `xla::gpu::CustomKernelThunk`
//! launch metadata.

#![forbid(unsafe_code)]

use std::path::Path;

use rime_canon::framing::{DigestWriter, to_hex};
use rime_facts::TargetSm;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::tma::BufferContract;
use rime_ptx::leaf::{
    FLAG_ACCUMULATE_BF16_ROUNDED, FLAG_ACCUMULATE_INPLACE, FLAG_TRANSPOSE_A, FLAG_TRANSPOSE_B,
    GEMM_LEAF_SMEM_BYTES, GEMM_LEAF_TILE, GemmLeafMeta, emit_gemm_bf16_leaf_specialized_ptx,
};
use rime_ptx::ptxas::assemble_ptx;

use crate::plan::{
    COMPOSITE_GEMM_BF16_LEAF, check_bf16_matrix_byte_bounds, driver_ptx_supports_target,
    supports_bf16_gemm_leaf, validated_gemm_leaf_grid_dims,
};
use crate::stage4_families::{MAGIC_STAGE4_FAMILIES_PLAN, compile_stage4_family_kernel};
use crate::stage4_gemm::{MAGIC_STAGE4_GEMM_PLAN, compile_stage4_gemm_kernel};
use crate::stage4_gemm_ext::{MAGIC_STAGE4_GEMM_EXT_PLAN, compile_stage4_gemm_ext_kernel};
use crate::stage4_rows::{MAGIC_STAGE4_ROWS_PLAN, compile_rows_kernel};
use crate::XlaError;
use crate::wire::{
    AccumulateMode, CompileKernelRequest, CompileKernelResponse, CompiledKernelPayload, Dtype,
    KernelArgBinding, KernelMetrics, KernelPlan, OutputAlias, TensorDesc, TmaDescriptorBinding,
};

/// Validated physical layouts for finalized BF16 GEMM operands `A` and `B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FinalizedGemmLayouts {
    pub a_col_major: bool,
    pub b_col_major: bool,
}

/// Allocation-free fault returned by [`validate_finalized_gemm_contract`] (shared by production
/// compilation and Aeneas Lean 4 soundness proofs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmContractFault {
    OperandCountMismatch,
    ResultCountMismatch,
    OperandAMismatch,
    OperandBMismatch,
    ResultCMismatch,
    OperandCinMismatch,
    MissingOrInvalidAccumulateAlias,
    ForbiddenNonAccumulateAlias,
    UnsupportedLayoutA,
    UnsupportedLayoutB,
    UnsupportedLayoutC,
    UnsupportedLayoutCin,
}

/// Parses a finalized 2D `minor_to_major` layout: `[1, 0]` => row-major (`false`),
/// `[0, 1]` => column-major (`true`).
pub const fn parse_2d_col_major_opt(layout: &[u32]) -> Option<bool> {
    if layout.len() == 2 {
        if layout[0] == 1 && layout[1] == 0 {
            Some(false)
        } else if layout[0] == 0 && layout[1] == 1 {
            Some(true)
        } else {
            None
        }
    } else {
        None
    }
}

fn tensor_matches_bf16_2d(desc: &TensorDesc, rows: u64, cols: u64) -> bool {
    match desc.dtype {
        Dtype::Bf16 => desc.dims.len() == 2 && desc.dims[0] == rows && desc.dims[1] == cols,
        _ => false,
    }
}

/// Pure finalized-tensor and buffer-alias contract verifier for `GemmBf16Leaf`.
#[allow(clippy::too_many_arguments)]
pub fn validate_finalized_gemm_contract(
    operands: &[TensorDesc],
    results: &[TensorDesc],
    output_aliases: &[OutputAlias],
    m: u64,
    n: u64,
    k: u64,
    transpose_a: bool,
    transpose_b: bool,
    accumulate: AccumulateMode,
) -> Result<FinalizedGemmLayouts, GemmContractFault> {
    let has_acc = !matches!(accumulate, AccumulateMode::None);
    let expected_operands = if has_acc { 3usize } else { 2usize };
    if operands.len() != expected_operands {
        return Err(GemmContractFault::OperandCountMismatch);
    }
    if results.len() != 1 {
        return Err(GemmContractFault::ResultCountMismatch);
    }

    let (a_rows, a_cols) = if transpose_a { (k, m) } else { (m, k) };
    let (b_rows, b_cols) = if transpose_b { (n, k) } else { (k, n) };
    if !tensor_matches_bf16_2d(&operands[0], a_rows, a_cols) {
        return Err(GemmContractFault::OperandAMismatch);
    }
    if !tensor_matches_bf16_2d(&operands[1], b_rows, b_cols) {
        return Err(GemmContractFault::OperandBMismatch);
    }
    if !tensor_matches_bf16_2d(&results[0], m, n) {
        return Err(GemmContractFault::ResultCMismatch);
    }

    if has_acc {
        if !tensor_matches_bf16_2d(&operands[2], m, n) {
            return Err(GemmContractFault::OperandCinMismatch);
        }
        if output_aliases.len() != 1
            || output_aliases[0].result_index != 0
            || output_aliases[0].operand_index != 2
        {
            return Err(GemmContractFault::MissingOrInvalidAccumulateAlias);
        }
    } else if !output_aliases.is_empty() {
        return Err(GemmContractFault::ForbiddenNonAccumulateAlias);
    }

    let a_col_major = match parse_2d_col_major_opt(&operands[0].minor_to_major) {
        Some(v) => v,
        None => return Err(GemmContractFault::UnsupportedLayoutA),
    };
    let b_col_major = match parse_2d_col_major_opt(&operands[1].minor_to_major) {
        Some(v) => v,
        None => return Err(GemmContractFault::UnsupportedLayoutB),
    };
    match parse_2d_col_major_opt(&results[0].minor_to_major) {
        Some(false) => {}
        _ => return Err(GemmContractFault::UnsupportedLayoutC),
    }
    if has_acc {
        match parse_2d_col_major_opt(&operands[2].minor_to_major) {
            Some(false) => {}
            _ => return Err(GemmContractFault::UnsupportedLayoutCin),
        }
    }

    Ok(FinalizedGemmLayouts {
        a_col_major,
        b_col_major,
    })
}

/// Derives the 64-byte zero-padded [`GemmLeafMeta`] by folding physical col-major layouts XOR
/// logical transposes into mutually-exclusive accumulation/transpose flags.
#[allow(clippy::too_many_arguments)]
pub const fn derive_gemm_leaf_meta(
    m: u64,
    n: u64,
    k: u64,
    transpose_a: bool,
    transpose_b: bool,
    accumulate: AccumulateMode,
    a_col_major: bool,
    b_col_major: bool,
) -> GemmLeafMeta {
    let phys_trans_a = transpose_a ^ a_col_major;
    let phys_trans_b = transpose_b ^ b_col_major;
    let acc_flag = match accumulate {
        AccumulateMode::None => 0u32,
        AccumulateMode::InplaceFp32 => FLAG_ACCUMULATE_INPLACE,
        AccumulateMode::ResidualBf16 => FLAG_ACCUMULATE_BF16_ROUNDED,
    };
    let ta_flag = if phys_trans_a { FLAG_TRANSPOSE_A } else { 0u32 };
    let tb_flag = if phys_trans_b { FLAG_TRANSPOSE_B } else { 0u32 };
    GemmLeafMeta {
        m,
        n,
        k,
        lda: if phys_trans_a { m } else { k },
        ldb: if phys_trans_b { k } else { n },
        ldc: n,
        flags: acc_flag | ta_flag | tb_flag,
        _pad: [0, 0, 0],
    }
}

/// A kernel compiled for finalized tensors.
#[derive(Debug, Clone)]
pub struct CompiledKernel {
    /// Its code and how XLA launches it on those tensors.
    pub response: CompileKernelResponse,
    /// What a runtime of Rime's own launches. The hand-written leaf has none.
    pub emitted: Option<EmittedKernel>,
}

/// A kernel with the ABI its launches follow, on any tensors that ABI accepts.
#[derive(Debug, Clone)]
pub struct EmittedKernel {
    pub kernel: GeneratedKernel,
    /// The tensors it was compiled for, as the ABI sees them.
    pub args: Vec<BufferContract>,
    pub rets: Vec<BufferContract>,
    /// The bits of the F32 parameters that the ABI leaves to the caller, in its order.
    pub scalars: Vec<u32>,
}

/// Compiles a planned `"__rime$kernel"` call after XLA `LayoutAssignment`.
pub fn compile_kernel(req: &CompileKernelRequest) -> Result<CompileKernelResponse, XlaError> {
    compile_kernel_with_abi(req).map(|compiled| compiled.response)
}

/// Compiles as [`compile_kernel`] does, for whoever launches the kernel by its own ABI.
pub fn compile_kernel_with_abi(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    if req.backend_config.starts_with(MAGIC_STAGE4_ROWS_PLAN) {
        return compile_rows_kernel(req);
    }
    if req.backend_config.starts_with(MAGIC_STAGE4_FAMILIES_PLAN) {
        return compile_stage4_family_kernel(req);
    }
    if req.backend_config.starts_with(MAGIC_STAGE4_GEMM_PLAN) {
        return compile_stage4_gemm_kernel(req);
    }
    if req.backend_config.starts_with(MAGIC_STAGE4_GEMM_EXT_PLAN) {
        return compile_stage4_gemm_ext_kernel(req);
    }
    if req
        .backend_config
        .starts_with(crate::stage4_attention::MAGIC_STAGE4_ATTENTION_PLAN)
    {
        return crate::stage4_attention::compile_stage4_attention_kernel(req);
    }
    if req
        .backend_config
        .starts_with(crate::stage4_recurrence::MAGIC_STAGE4_RECURRENCE_PLAN)
    {
        return crate::stage4_recurrence::compile_stage4_recurrence_kernel(req);
    }
    let target_sm = req.target.to_target_sm().ok_or_else(|| {
        XlaError::Verification(format!(
            "unsupported CUDA target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ))
    })?;
    let plan = KernelPlan::decode(&req.backend_config)?;
    match plan {
        KernelPlan::GemmBf16Leaf {
            m,
            n,
            k,
            transpose_a,
            transpose_b,
            accumulate,
        } => {
            let response = compile_gemm_bf16_leaf(
                req,
                target_sm,
                m,
                n,
                k,
                transpose_a,
                transpose_b,
                accumulate,
            )?;
            Ok(CompiledKernel { response, emitted: None })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_gemm_bf16_leaf(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    m: u64,
    n: u64,
    k: u64,
    transpose_a: bool,
    transpose_b: bool,
    accumulate: AccumulateMode,
) -> Result<CompileKernelResponse, XlaError> {
    if !supports_bf16_gemm_leaf(target_sm) {
        return Err(XlaError::Verification(format!(
            "target {target_sm} does not support bf16 GEMM leaf (requires sm_80+)"
        )));
    }
    check_bf16_matrix_byte_bounds(m, n, k, COMPOSITE_GEMM_BF16_LEAF)?;
    let grid_dims = validated_gemm_leaf_grid_dims(m, n).map_err(XlaError::Verification)?;
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_target(
            target_sm,
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
        )
    {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }
    let layouts = validate_finalized_gemm_contract(
        &req.operands,
        &req.results,
        &req.output_aliases,
        m,
        n,
        k,
        transpose_a,
        transpose_b,
        accumulate,
    )
    .map_err(|fault| map_contract_fault(fault, req, m, n, k, transpose_a, transpose_b, accumulate))?;

    let meta = derive_gemm_leaf_meta(
        m,
        n,
        k,
        transpose_a,
        transpose_b,
        accumulate,
        layouts.a_col_major,
        layouts.b_col_major,
    );

    let symbol_hash = gemm_symbol_digest(target_sm, meta);
    let symbol_hex = to_hex(&symbol_hash);
    let entry_symbol = format!("rime_gemm_bf16_xla_{}", &symbol_hex[..16]);

    let ptx = emit_gemm_bf16_leaf_specialized_ptx(target_sm, &entry_symbol, meta)?;
    let (payload, metrics) = assemble_or_wrap_ptx(ptx, target_sm, &entry_symbol, req)?;

    let block_dims = [GEMM_LEAF_TILE, GEMM_LEAF_TILE, 1];
    let cluster_dims = [0, 0, 0];
    let shared_memory_bytes = GEMM_LEAF_SMEM_BYTES;
    let arg_bindings = vec![
        KernelArgBinding::Operand(0),
        KernelArgBinding::Operand(1),
        KernelArgBinding::Result(0),
    ];
    let zeroed_output_indices = Vec::new();
    let use_pdl = false;

    let kernel_digest = compute_kernel_digest(
        target_sm,
        &entry_symbol,
        &payload,
        grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        &arg_bindings,
        &[],
        &zeroed_output_indices,
        use_pdl,
    );

    Ok(CompileKernelResponse {
        kernel_digest,
        entry_symbol,
        payload,
        grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        arg_bindings,
        tma_descriptors: Vec::new(),
        zeroed_output_indices,
        use_pdl,
        metrics,
    })
}

pub(crate) fn assemble_or_wrap_ptx(
    ptx: String,
    target_sm: TargetSm,
    entry_symbol: &str,
    req: &CompileKernelRequest,
) -> Result<(CompiledKernelPayload, Option<KernelMetrics>), XlaError> {
    match (&req.ptxas_path, &req.scratch_dir) {
        (None, _) => Ok((CompiledKernelPayload::Ptx(ptx), None)),
        (Some(_), None) => Err(XlaError::Verification(
            "ptxas_path requires an explicit scratch_dir".into(),
        )),
        (Some(ptxas_path), Some(scratch_dir)) => {
            let assembled = assemble_ptx(
                &ptx,
                target_sm,
                Path::new(ptxas_path),
                Path::new(scratch_dir),
                &[],
            )?;
            if !assembled.info.is_executable() {
                return Err(XlaError::Verification(format!(
                    "assembled CUBIN for {entry_symbol} is not ET_EXEC (e_type={})",
                    assembled.info.elf_type
                )));
            }
            let Some(kinfo) = assembled
                .info
                .kernels
                .iter()
                .find(|k| k.name == entry_symbol)
            else {
                return Err(XlaError::Verification(format!(
                    "assembled CUBIN missing entry symbol {entry_symbol}"
                )));
            };
            if !kinfo.is_kernel_entry || !kinfo.has_text {
                return Err(XlaError::Verification(format!(
                    "symbol {entry_symbol} is not a launchable STO_CUDA_ENTRY kernel with text"
                )));
            }
            if kinfo.frame_bytes != 0 || kinfo.min_stack_bytes != 0 {
                return Err(XlaError::Verification(format!(
                    "kernel {entry_symbol} spilled frame_bytes={} min_stack_bytes={}",
                    kinfo.frame_bytes, kinfo.min_stack_bytes
                )));
            }
            if let Some(note) = assembled.notes.iter().find(|n| n.code == "C7507") {
                return Err(XlaError::Verification(format!(
                    "kernel {entry_symbol} triggered ptxas C7507 IGNORED_RAISE: {}",
                    note.message
                )));
            }
            Ok((
                CompiledKernelPayload::Cubin(assembled.cubin),
                Some(KernelMetrics {
                    registers: kinfo.registers,
                    frame_bytes: kinfo.frame_bytes,
                }),
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn map_contract_fault(
    fault: GemmContractFault,
    req: &CompileKernelRequest,
    m: u64,
    n: u64,
    k: u64,
    transpose_a: bool,
    transpose_b: bool,
    accumulate: AccumulateMode,
) -> XlaError {
    let expected_operands = if accumulate != AccumulateMode::None { 3 } else { 2 };
    let expected_a = if transpose_a { [k, m] } else { [m, k] };
    let expected_b = if transpose_b { [n, k] } else { [k, n] };
    let expected_c = [m, n];
    match fault {
        GemmContractFault::OperandCountMismatch => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "expected {expected_operands} finalized operands (accumulate={accumulate:?}), got {}",
                req.operands.len()
            ),
        },
        GemmContractFault::ResultCountMismatch => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!("expected 1 finalized result, got {}", req.results.len()),
        },
        GemmContractFault::OperandAMismatch => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "finalized operand 0 (A) ({:?} {:?}) does not match plan (Bf16 {:?})",
                req.operands[0].dtype, req.operands[0].dims, expected_a
            ),
        },
        GemmContractFault::OperandBMismatch => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "finalized operand 1 (B) ({:?} {:?}) does not match plan (Bf16 {:?})",
                req.operands[1].dtype, req.operands[1].dims, expected_b
            ),
        },
        GemmContractFault::ResultCMismatch => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "finalized result 0 (C) ({:?} {:?}) does not match plan (Bf16 {:?})",
                req.results[0].dtype, req.results[0].dims, expected_c
            ),
        },
        GemmContractFault::OperandCinMismatch => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "finalized operand 2 (C_in) ({:?} {:?}) does not match plan (Bf16 {:?})",
                req.operands[2].dtype, req.operands[2].dims, expected_c
            ),
        },
        GemmContractFault::MissingOrInvalidAccumulateAlias => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "in-place accumulation requires exact alias [result 0 -> operand 2], got {:?}",
                req.output_aliases
            ),
        },
        GemmContractFault::ForbiddenNonAccumulateAlias => XlaError::InvalidContract {
            composite: COMPOSITE_GEMM_BF16_LEAF.into(),
            detail: format!(
                "non-accumulating kernel forbids output aliases, got {:?}",
                req.output_aliases
            ),
        },
        GemmContractFault::UnsupportedLayoutA => XlaError::UnsupportedLayout(format!(
            "operand 0 (A) requires 2D layout [1, 0] or [0, 1], got {:?}",
            req.operands[0].minor_to_major
        )),
        GemmContractFault::UnsupportedLayoutB => XlaError::UnsupportedLayout(format!(
            "operand 1 (B) requires 2D layout [1, 0] or [0, 1], got {:?}",
            req.operands[1].minor_to_major
        )),
        GemmContractFault::UnsupportedLayoutC => {
            if req.results[0].minor_to_major == [0, 1] {
                XlaError::UnsupportedLayout("result 0 (C) requires row-major [1, 0] layout".into())
            } else {
                XlaError::UnsupportedLayout(format!(
                    "result 0 (C) requires 2D layout [1, 0] or [0, 1], got {:?}",
                    req.results[0].minor_to_major
                ))
            }
        }
        GemmContractFault::UnsupportedLayoutCin => {
            if req.operands[2].minor_to_major == [0, 1] {
                XlaError::UnsupportedLayout(
                    "aliased operand 2 (C_in) must match result 0 row-major [1, 0] layout".into(),
                )
            } else {
                XlaError::UnsupportedLayout(format!(
                    "operand 2 (C_in) requires 2D layout [1, 0] or [0, 1], got {:?}",
                    req.operands[2].minor_to_major
                ))
            }
        }
    }
}

fn gemm_symbol_digest(target_sm: TargetSm, meta: GemmLeafMeta) -> [u8; 32] {
    let mut dw = DigestWriter::new(b"rime.xla.gemm_bf16_symbol.v1");
    dw.write_u16(target_sm.as_u16());
    dw.write_u64(meta.m);
    dw.write_u64(meta.n);
    dw.write_u64(meta.k);
    dw.write_u64(meta.lda);
    dw.write_u64(meta.ldb);
    dw.write_u64(meta.ldc);
    dw.write_u32(meta.flags);
    dw.finalize().0
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_kernel_digest(
    target_sm: TargetSm,
    entry_symbol: &str,
    payload: &CompiledKernelPayload,
    grid_dims: [u32; 3],
    block_dims: [u32; 3],
    cluster_dims: [u32; 3],
    shared_memory_bytes: u32,
    arg_bindings: &[KernelArgBinding],
    tma_descriptors: &[TmaDescriptorBinding],
    zeroed_output_indices: &[u32],
    use_pdl: bool,
) -> [u8; 32] {
    let mut dw = DigestWriter::new(b"rime.xla.kernel.v2");
    dw.write_u16(target_sm.as_u16());
    dw.write_str(entry_symbol);
    match payload {
        CompiledKernelPayload::Ptx(ptx) => {
            dw.write_u8(0);
            dw.write_bytes(ptx.as_bytes());
        }
        CompiledKernelPayload::Cubin(cubin) => {
            dw.write_u8(1);
            dw.write_bytes(cubin);
        }
    }
    for d in grid_dims {
        dw.write_u32(d);
    }
    for d in block_dims {
        dw.write_u32(d);
    }
    for d in cluster_dims {
        dw.write_u32(d);
    }
    dw.write_u32(shared_memory_bytes);
    dw.write_u32(arg_bindings.len() as u32);
    for b in arg_bindings {
        match *b {
            KernelArgBinding::Operand(i) => {
                dw.write_u8(0);
                dw.write_u32(i);
            }
            KernelArgBinding::Result(i) => {
                dw.write_u8(1);
                dw.write_u32(i);
            }
            KernelArgBinding::ScalarU32(v) => {
                dw.write_u8(2);
                dw.write_u32(v);
            }
            KernelArgBinding::ScalarU64(v) => {
                dw.write_u8(3);
                dw.write_u64(v);
            }
            KernelArgBinding::ScalarF32Bits(v) => {
                dw.write_u8(4);
                dw.write_u32(v);
            }
            KernelArgBinding::ScalarF64Bits(v) => {
                dw.write_u8(5);
                dw.write_u64(v);
            }
        }
    }
    dw.write_u32(tma_descriptors.len() as u32);
    for tma in tma_descriptors {
        let rank = usize::from(tma.rank).min(5);
        dw.write_u8(u8::from(tma.is_result));
        dw.write_u32(tma.buffer_index);
        dw.write_u8(tma.rank);
        dw.write_u8(tma.element_byte_width);
        for &d in &tma.global_dims[..rank] {
            dw.write_u64(d);
        }
        for &s in &tma.global_strides[..rank.saturating_sub(1)] {
            dw.write_u64(s);
        }
        for &b in &tma.box_dims[..rank] {
            dw.write_u32(b);
        }
        for &es in &tma.element_strides[..rank] {
            dw.write_u32(es);
        }
        dw.write_u8(tma.interleave);
        dw.write_u8(tma.swizzle);
        dw.write_u8(tma.l2_promotion);
        dw.write_u8(tma.float_oob_fill);
    }
    dw.write_u32(zeroed_output_indices.len() as u32);
    for &idx in zeroed_output_indices {
        dw.write_u32(idx);
    }
    dw.write_bool(use_pdl);
    dw.finalize().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{ArchSuffix, DeviceTarget, TensorDesc};

    fn sm_target(sm_major: u16, sm_minor: u16, ptx_maj: u16, ptx_min: u16) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 132,
            clock_mhz: 1830,
            smem_per_block_optin: 232_448,
            l2_bytes: 52_428_800,
            driver_ptx_major: ptx_maj,
            driver_ptx_minor: ptx_min,
        }
    }

    fn sm90a_target() -> DeviceTarget {
        sm_target(9, 0, 8, 5)
    }

    fn bf16_desc(dims: Vec<u64>, minor_to_major: Vec<u32>) -> TensorDesc {
        TensorDesc {
            dtype: Dtype::Bf16,
            dims,
            minor_to_major,
        }
    }

    #[test]
    fn rejects_invalid_layouts_stale_plan_missing_alias_and_unsupported_target() {
        let plan_bytes = KernelPlan::GemmBf16Leaf {
            m: 32,
            n: 48,
            k: 64,
            transpose_a: false,
            transpose_b: false,
            accumulate: AccumulateMode::ResidualBf16,
        }
        .encode()
        .unwrap();

        let alias_c = vec![OutputAlias {
            result_index: 0,
            operand_index: 2,
        }];
        let base_operands = vec![
            bf16_desc(vec![32, 64], vec![1, 0]),
            bf16_desc(vec![64, 48], vec![1, 0]),
            bf16_desc(vec![32, 48], vec![1, 0]),
        ];

        // PTX-only compile reports `metrics: None` (never bogus zeros).
        let ok_ptx = CompileKernelRequest {
            backend_config: plan_bytes.clone(),
            target: sm90a_target(),
            operands: base_operands.clone(),
            results: vec![bf16_desc(vec![32, 48], vec![1, 0])],
            output_aliases: alias_c.clone(),
            ptxas_path: None,
            scratch_dir: None,
        };
        let ok_resp = compile_kernel(&ok_ptx).unwrap();
        assert_eq!(ok_resp.metrics, None);

        // Stale same-rank plan with different finalized dimensions is rejected.
        let mut stale_dims = ok_ptx.clone();
        stale_dims.operands[0] = bf16_desc(vec![16, 64], vec![1, 0]);
        assert!(matches!(
            compile_kernel(&stale_dims),
            Err(XlaError::InvalidContract { .. })
        ));

        // Missing or conflicting aliases (`[(0,0), (0,2)]` for A @ B + A) are rejected.
        let mut no_alias = ok_ptx.clone();
        no_alias.output_aliases.clear();
        assert!(matches!(
            compile_kernel(&no_alias),
            Err(XlaError::InvalidContract { .. })
        ));
        let mut conflicting_alias = ok_ptx.clone();
        conflicting_alias.output_aliases = vec![
            OutputAlias {
                result_index: 0,
                operand_index: 0,
            },
            OutputAlias {
                result_index: 0,
                operand_index: 2,
            },
        ];
        assert!(matches!(
            compile_kernel(&conflicting_alias),
            Err(XlaError::InvalidContract { .. })
        ));
        // Unexpected alias on non-accumulating call is rejected.
        let non_acc_plan = KernelPlan::GemmBf16Leaf {
            m: 32,
            n: 48,
            k: 64,
            transpose_a: false,
            transpose_b: false,
            accumulate: AccumulateMode::None,
        }
        .encode()
        .unwrap();
        let unexpected_alias = CompileKernelRequest {
            backend_config: non_acc_plan,
            target: sm90a_target(),
            operands: vec![
                bf16_desc(vec![32, 64], vec![1, 0]),
                bf16_desc(vec![64, 48], vec![1, 0]),
            ],
            results: vec![bf16_desc(vec![32, 48], vec![1, 0])],
            output_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 0,
            }],
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(
            compile_kernel(&unexpected_alias),
            Err(XlaError::InvalidContract { .. })
        ));

        // Col-major output C is rejected.
        let mut bad_c = ok_ptx.clone();
        bad_c.results = vec![bf16_desc(vec![32, 48], vec![0, 1])];
        assert!(matches!(
            compile_kernel(&bad_c),
            Err(XlaError::UnsupportedLayout(_))
        ));

        // Mismatched aliased C_in layout is rejected.
        let mut bad_cin = ok_ptx.clone();
        bad_cin.operands[2] = bf16_desc(vec![32, 48], vec![0, 1]);
        assert!(matches!(
            compile_kernel(&bad_cin),
            Err(XlaError::UnsupportedLayout(_))
        ));

        // ptxas_path without explicit scratch_dir is rejected.
        let mut no_scratch = ok_ptx.clone();
        no_scratch.ptxas_path = Some("/usr/local/cuda/bin/ptxas".into());
        assert!(matches!(
            compile_kernel(&no_scratch),
            Err(XlaError::Verification(_))
        ));

        // sm_75 target rejected at compile boundary as well as plan boundary.
        let mut sm75 = sm90a_target();
        sm75.sm_major = 7;
        sm75.sm_minor = 5;
        sm75.arch_suffix = ArchSuffix::Base;
        let mut bad_sm = ok_ptx;
        bad_sm.target = sm75;
        assert!(matches!(
            compile_kernel(&bad_sm),
            Err(XlaError::Verification(_))
        ));
    }

    #[test]
    fn assembles_zero_spill_executable_cubin_for_hopper_and_blackwell() {
        let required = std::env::var("RIME_REQUIRE_PTXAS").as_deref() == Ok("1");
        let ptxas_path = match std::env::var("RIME_TEST_PTXAS") {
            Ok(p) => p,
            Err(_) if required => panic!("RIME_TEST_PTXAS required when RIME_REQUIRE_PTXAS=1"),
            Err(_) => return,
        };
        let scratch_dir = match std::env::var("RIME_TEST_SCRATCH") {
            Ok(p) => p,
            Err(_) if required => panic!("RIME_TEST_SCRATCH required when RIME_REQUIRE_PTXAS=1"),
            Err(_) => return,
        };
        let plan_bytes = KernelPlan::GemmBf16Leaf {
            m: 17,
            n: 33,
            k: 19,
            transpose_a: false,
            transpose_b: true,
            accumulate: AccumulateMode::ResidualBf16,
        }
        .encode()
        .unwrap();
        for target in [
            sm_target(9, 0, 8, 5),
            sm_target(10, 0, 8, 8),
            sm_target(10, 3, 8, 8),
        ] {
            let req = CompileKernelRequest {
                backend_config: plan_bytes.clone(),
                target,
                operands: vec![
                    bf16_desc(vec![17, 19], vec![1, 0]),
                    bf16_desc(vec![33, 19], vec![0, 1]),
                    bf16_desc(vec![17, 33], vec![1, 0]),
                ],
                results: vec![bf16_desc(vec![17, 33], vec![1, 0])],
                output_aliases: vec![OutputAlias {
                    result_index: 0,
                    operand_index: 2,
                }],
                ptxas_path: Some(ptxas_path.clone()),
                scratch_dir: Some(scratch_dir.clone()),
            };
            let resp = compile_kernel(&req).unwrap();
            let metrics = resp.metrics.expect("CUBIN compile must report hardware metrics");
            assert_eq!(metrics.frame_bytes, 0);
            assert!(metrics.registers > 0);
            let CompiledKernelPayload::Cubin(cubin) = &resp.payload else {
                panic!("expected Cubin payload");
            };
            assert!(cubin.starts_with(b"\x7fELF"));
            eprintln!(
                "rime-xla ptxas sm_{}{}a: registers={} frame_bytes={}",
                target.sm_major, target.sm_minor, metrics.registers, metrics.frame_bytes
            );
        }
    }
}
