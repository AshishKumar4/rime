//! Finalized-layout kernel emission for XLA's native `"__rime$kernel"` handler.
//!
//! Dispatches canonical Stage 4 family plan payloads (`RXR1`, `RXF4`, `RXG4`, `RXE4`, `RXA4`,
//! `RXR4`) plus finalized XLA `minor_to_major` layouts into either verified PTX or a verified
//! `ET_EXEC` zero-spill CUBIN plus `xla::gpu::CustomKernelThunk` launch metadata.

#![forbid(unsafe_code)]

use std::path::Path;

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::tma::BufferContract;
use rime_ptx::ptxas::assemble_ptx;

use crate::stage4_families::{MAGIC_STAGE4_FAMILIES_PLAN, compile_stage4_family_kernel};
use crate::stage4_gemm::{MAGIC_STAGE4_GEMM_PLAN, compile_stage4_gemm_kernel};
use crate::stage4_gemm_ext::{MAGIC_STAGE4_GEMM_EXT_PLAN, compile_stage4_gemm_ext_kernel};
use crate::stage4_rows::{MAGIC_STAGE4_ROWS_PLAN, compile_rows_kernel};
use crate::wire::{
    CompileKernelRequest, CompileKernelResponse, CompiledKernelPayload, KernelArgBinding,
    KernelLaunchSpec, KernelMetrics, ScratchBufferSpec, ScratchZeroRegion,
};
use crate::XlaError;

/// A composite compiled for finalized tensors (one or more ordered kernel launches).
#[derive(Debug, Clone)]
pub struct CompiledKernel {
    /// Its code and how XLA launches it on those tensors.
    pub response: CompileKernelResponse,
    /// What a runtime of Rime's own launches (one entry per launch in `response.launches`).
    pub emitted: Vec<EmittedKernel>,
}

/// A kernel with the ABI its launches follow, on any tensors that ABI accepts: one launch of a composite.
#[derive(Debug, Clone)]
pub struct EmittedKernel {
    pub kernel: GeneratedKernel,
    /// The tensors it was compiled for, as the ABI sees them.
    pub args: Vec<BufferContract>,
    pub rets: Vec<BufferContract>,
    /// The bits of the F32 parameters that the ABI leaves to the caller, in its order.
    pub scalars: Vec<u32>,
    /// The composite's operand that each of its arguments is, and its result that each of its results is.
    pub operands: Vec<u32>,
    pub results: Vec<u32>,
    /// The composite's scratch buffer that each of its scratch parameters is in, and the byte that it starts at.
    pub scratch: Vec<(u32, u64)>,
    /// What of the scratch buffers holds zeros when it starts.
    pub zeroed_scratch: Vec<ScratchZeroRegion>,
}

/// Compiles a planned `"__rime$kernel"` call after XLA `LayoutAssignment`.
pub fn compile_kernel(req: &CompileKernelRequest) -> Result<CompileKernelResponse, XlaError> {
    compile_kernel_with_abi(req).map(|compiled| compiled.response)
}

/// The selected family plan and its temporary buffers. A single source
/// composite can use distinct plan families on different targets.
pub fn plan_config(config: &[u8]) -> Result<(&[u8], Vec<ScratchBufferSpec>), XlaError> {
    Ok(match crate::stage4_bridge::decode_scratch_envelope(config)? {
        Some(plan) => (plan.inner_config, plan.scratch_buffers),
        None => (config, Vec::new()),
    })
}

/// Compiles as [`compile_kernel`] does, for whoever launches the kernel by its own ABI.
pub fn compile_kernel_with_abi(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let (inner, expected_scratch) = plan_config(&req.backend_config)?;
    let compiled = if inner.starts_with(MAGIC_STAGE4_ROWS_PLAN) {
        compile_rows_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_FAMILIES_PLAN) {
        compile_stage4_family_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_GEMM_PLAN) {
        compile_stage4_gemm_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_GEMM_EXT_PLAN) {
        compile_stage4_gemm_ext_kernel(req)?
    } else if inner.starts_with(crate::stage4_attention::MAGIC_STAGE4_ATTENTION_PLAN) {
        crate::stage4_attention::compile_stage4_attention_kernel(req)?
    } else if inner.starts_with(crate::stage4_recurrence::MAGIC_STAGE4_RECURRENCE_PLAN) {
        crate::stage4_recurrence::compile_stage4_recurrence_kernel(req)?
    } else if inner.starts_with(crate::stage4_walk::MAGIC_STAGE4_WALK_PLAN) {
        crate::stage4_walk::compile_stage4_walk_kernel(req)?
    } else if inner.starts_with(crate::stage4_bits::MAGIC_STAGE4_BITS_PLAN) {
        crate::stage4_bits::compile_stage4_bits_kernel(req)?
    } else {
        return Err(XlaError::Wire(
            "unknown Rime backend_config plan magic header".into(),
        ));
    };
    if compiled.response.scratch_buffers != expected_scratch {
        return Err(XlaError::Verification(format!(
            "compiled scratch_buffers {:?} != planned {:?}",
            compiled.response.scratch_buffers, expected_scratch
        )));
    }
    Ok(compiled)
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

pub(crate) fn compute_kernel_digest(
    target_sm: TargetSm,
    scratch_buffers: &[ScratchBufferSpec],
    launches: &[KernelLaunchSpec],
) -> [u8; 32] {
    let mut dw = DigestWriter::new(b"rime.xla.kernel.v4");
    dw.write_u16(target_sm.as_u16());
    dw.write_u32(scratch_buffers.len() as u32);
    for s in scratch_buffers {
        dw.write_u64(s.size_bytes);
        dw.write_u32(s.align_bytes);
    }
    dw.write_u32(launches.len() as u32);
    for launch in launches {
        dw.write_str(&launch.entry_symbol);
        match &launch.payload {
            CompiledKernelPayload::Ptx(ptx) => {
                dw.write_u8(0);
                dw.write_bytes(ptx.as_bytes());
            }
            CompiledKernelPayload::Cubin(cubin) => {
                dw.write_u8(1);
                dw.write_bytes(cubin);
            }
        }
        for d in launch.grid_dims {
            dw.write_u32(d);
        }
        for d in launch.block_dims {
            dw.write_u32(d);
        }
        for d in launch.cluster_dims {
            dw.write_u32(d);
        }
        dw.write_u32(launch.shared_memory_bytes);
        dw.write_u32(launch.arg_bindings.len() as u32);
        for b in &launch.arg_bindings {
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
                KernelArgBinding::Scratch { index, byte_offset } => {
                    dw.write_u8(6);
                    dw.write_u32(index);
                    dw.write_u64(byte_offset);
                }
            }
        }
        dw.write_u32(launch.tma_descriptors.len() as u32);
        for tma in &launch.tma_descriptors {
            let rank = usize::from(tma.rank).min(5);
            dw.write_u8(u8::from(tma.is_result));
            dw.write_u32(tma.buffer_index);
            dw.write_u8(tma.rank);
            dw.write_u8(tma.element_byte_width);
            dw.write_u8(tma.data_type);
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
        dw.write_u32(launch.zeroed_output_indices.len() as u32);
        for &idx in &launch.zeroed_output_indices {
            dw.write_u32(idx);
        }
        dw.write_u32(launch.zeroed_scratch_regions.len() as u32);
        for zr in &launch.zeroed_scratch_regions {
            dw.write_u32(zr.scratch_index);
            dw.write_u64(zr.offset_bytes);
            dw.write_u64(zr.size_bytes);
        }
        dw.write_bool(launch.use_pdl);
    }
    dw.finalize().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{PlanOutcome, plan_region};
    use crate::stage4_rows::COMPOSITE_SWIGLU;
    use crate::wire::{
        ArchSuffix, AttrValue, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc,
    };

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

    fn bf16_desc(dims: Vec<u64>, minor_to_major: Vec<u32>) -> TensorDesc {
        TensorDesc {
            dtype: Dtype::Bf16,
            dims,
            minor_to_major,
        }
    }

    #[test]
    fn rejects_unknown_plan_header_and_no_scratch_ptxas() {
        let bad = CompileKernelRequest {
            backend_config: b"NOPE1234".to_vec(),
            target: sm_target(10, 3, 8, 8),
            operands: vec![bf16_desc(vec![64, 256], vec![1, 0])],
            results: vec![bf16_desc(vec![64, 128], vec![1, 0])],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad), Err(XlaError::Wire(_))));

        let target = sm_target(10, 3, 8, 8);
        let plan_req = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target,
            operands: vec![bf16_desc(vec![64, 256], vec![1, 0])],
            results: vec![bf16_desc(vec![64, 128], vec![1, 0])],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&plan_req).unwrap() else {
            panic!("expected accepted Stage 4 SwiGLU plan");
        };
        let creq = CompileKernelRequest {
            backend_config: plan.backend_config,
            target,
            operands: plan_req.operands,
            results: plan_req.results,
            output_aliases: Vec::new(),
            ptxas_path: Some("/usr/local/cuda/bin/ptxas".into()),
            scratch_dir: None,
        };
        assert!(matches!(
            compile_kernel(&creq),
            Err(XlaError::Verification(_))
        ));
    }
}
