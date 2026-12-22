//! The ONE path from an emitted kernel body to a launchable artifact (`#![forbid(unsafe_code)]`).
//!
//! Every Stage 4 emitter ends in [`certify_kernel`], so no kernel reaches `ptxas` or a launch
//! without the same static ([`audit_kernel_ir`]) and executed ([`audit_protocol`]) audits. A kernel
//! an audit rejects is always reported as the codegen defect it is ([`EmitError::Internal`]), never as
//! a shape the target does not support.

use rime_facts::TargetSm;

use crate::codegen::abi::{FormalKernelAbi, compute_ptx_blake3, verify_ptx_header_matches_abi};
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxModule, audit_kernel_ir};
use crate::codegen::legalize::LegalizedIsaPlan;
use crate::codegen::protocol::audit_protocol;

/// Why an emitter returned no kernel. `P` is the family's own `Copy`, Aeneas-extractable planning
/// error; an audit's diagnosis is text, so it lives here and never in the planner's error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitError<P> {
    /// The planner or ISA legalizer rejects this request on this target: a caller may fall back.
    Plan(P),
    /// The emitter produced a kernel its audit rejects: a defect no caller may treat as a fallback.
    Internal(String),
}

impl<P> From<P> for EmitError<P> {
    fn from(error: P) -> Self {
        Self::Plan(error)
    }
}

impl<P: std::fmt::Debug> std::fmt::Display for EmitError<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(error) => write!(f, "unsupported request: {error:?}"),
            Self::Internal(diagnosis) => write!(f, "internal codegen defect: {diagnosis}"),
        }
    }
}

/// Audits `kernel`, prints it, and binds the printed text to `formal_abi`.
///
/// `formal_abi.ptx_blake3` is computed here from the exact bytes returned, whatever the emitter
/// left in it; shared memory, block and TMA use are the ABI's, so the artifact cannot disagree
/// with the launch rules it ships with.
pub fn certify_kernel<P>(
    target_sm: TargetSm,
    plan: LegalizedIsaPlan,
    tmem_columns: u32,
    kernel: PtxKernel,
    mut formal_abi: FormalKernelAbi,
) -> Result<GeneratedKernel, EmitError<P>> {
    audit_kernel_ir(&kernel).map_err(EmitError::<P>::Internal)?;
    audit_protocol(&kernel, &formal_abi, target_sm).map_err(EmitError::<P>::Internal)?;
    let symbol = kernel.name.clone();
    let module = PtxModule {
        ptx_version: plan.ptx_version,
        target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module.emit_text().map_err(EmitError::<P>::Internal)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &symbol, &formal_abi).map_err(EmitError::<P>::Internal)?;
    Ok(GeneratedKernel {
        symbol,
        plan,
        smem_bytes: formal_abi.smem_bytes,
        tmem_columns,
        threads_per_block: formal_abi.required_block.iter().product(),
        uses_tma: !formal_abi.tma_expectations.is_empty(),
        formal_abi,
        module,
        ptx_text,
    })
}
