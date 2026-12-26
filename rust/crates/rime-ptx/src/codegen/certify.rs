//! The ONE path from an emitted kernel body to a launchable artifact (`#![forbid(unsafe_code)]`).
//!
//! Every Stage 4 emitter ends in [`certify_kernel`], so no kernel reaches `ptxas` or a launch
//! without the same static ([`audit_kernel_ir`]) and executed ([`audit_protocol`]) audits. A kernel
//! an audit rejects is always reported as the codegen defect it is ([`EmitError::Internal`]), never as
//! a shape the target does not support.

#[cfg(not(miri))]
use std::collections::BTreeMap;
#[cfg(not(miri))]
use std::sync::{Mutex, PoisonError};

#[cfg(not(miri))]
use crate::codegen::abi::encode_formal_abi;
use crate::codegen::abi::{BufferStarts, FormalKernelAbi, compute_ptx_blake3, verify_ptx_header_matches_abi};
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxModule, audit_kernel_ir};
use crate::codegen::legalize::{LegalizedIsaPlan, NvidiaTargetFacts};
use crate::codegen::pipeline::Defect;
#[cfg(not(miri))]
use crate::codegen::protocol::audit_protocol;
use crate::codegen::protocol::Audited;
use crate::codegen::ratchet::Emitter;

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

/// A kernel as [`audit_protocol`] executed it: the digest of its printed text, the shared memory it was planned for
/// and the turns and additional fold blocks its emitter states.
#[cfg(not(miri))]
type KernelOnDevice = ([u8; 32], u32, u64, Vec<u32>);

/// What [`audit_protocol`] found in each kernel it accepted in this process ([`KernelOnDevice`]). Emission is
/// deterministic and a compiler emits one kernel for every plan, compile and repeated layer, so each is executed once.
#[cfg(not(miri))]
static AUDITED: Mutex<BTreeMap<KernelOnDevice, Audited>> = Mutex::new(BTreeMap::new());

/// Runs [`audit_protocol`] unless this exact kernel already passed it: `formal_abi` holds the digest of the
/// printed text, which names the target.
#[cfg(not(miri))]
fn audit_once(
    kernel: &PtxKernel,
    formal_abi: &FormalKernelAbi,
    facts: NvidiaTargetFacts,
    turns: u64,
) -> Result<Audited, String> {
    let digest = *blake3::hash(&encode_formal_abi(formal_abi)?).as_bytes();
    // A kernel's turns are its emitter's to state: the same text audited for more of them proves nothing for fewer.
    let kernel_on_device = (digest, facts.max_smem_bytes, turns, kernel.body.fold_blocks.clone());
    let audited = || AUDITED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(found) = audited().get(&kernel_on_device) {
        return Ok(found.clone());
    }
    let found = audit_protocol(kernel, formal_abi, facts, turns)?;
    audited().insert(kernel_on_device, found.clone());
    Ok(found)
}

#[cfg(miri)]
fn audit_once(
    _kernel: &PtxKernel,
    formal_abi: &FormalKernelAbi,
    _facts: NvidiaTargetFacts,
    _turns: u64,
) -> Result<Audited, String> {
    // `rime-ptx` is `#![forbid(unsafe_code)]`; Miri checks unsafe FFI/C-ABI framing while
    // `audit_protocol` executes on every non-Miri build and test.
    Ok(Audited { defects: Vec::new(), starts: formal_abi.starts.clone(), clusters: 0, alike_turns: 0 })
}

/// Audits `kernel`, planned for the device `facts` describe, prints it, and binds the printed text to
/// `formal_abi`. Any kernel that breaks an overlap rule is refused.
///
/// `formal_abi.ptx_blake3` is computed here from the exact bytes returned, and `formal_abi.starts` is what the audit
/// finds, whatever the emitter left in them; shared memory, block and TMA use are the ABI's, so the artifact cannot disagree
/// with the launch rules it ships with.
pub fn certify_kernel<P>(
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    plan: LegalizedIsaPlan,
    tmem_columns: u32,
    kernel: PtxKernel,
    formal_abi: FormalKernelAbi,
) -> Result<GeneratedKernel, EmitError<P>> {
    certify_kernel_turning(emitter, facts, plan, tmem_columns, kernel, formal_abi, 0)
}

/// [`certify_kernel`] of a kernel whose threads also go around loops that walk none of its launch's memory, `turns`
/// times at most each (a loops kernel's folds): the audit takes a warp for one that never exits only past those turns
/// and the memory its launch holds (`GeneratedKernel::turns`).
pub fn certify_kernel_turning<P>(
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    plan: LegalizedIsaPlan,
    tmem_columns: u32,
    kernel: PtxKernel,
    mut formal_abi: FormalKernelAbi,
    turns: u64,
) -> Result<GeneratedKernel, EmitError<P>> {
    // The registers its element programs write (`hooks::emit`), declared beside its own.
    let kernel = crate::codegen::hooks::emit::declared(kernel).map_err(EmitError::<P>::Internal)?;
    // As much as any instruction moves, until the audit says what is enough.
    let anywhere = |buffers: usize| vec![16; buffers];
    formal_abi.starts = BufferStarts {
        args: anywhere(formal_abi.arg_specs.len()),
        rets: anywhere(formal_abi.ret_specs.len()),
        scratches: anywhere(formal_abi.scratch_specs.len()),
    };
    audit_kernel_ir(&kernel).map_err(EmitError::<P>::Internal)?;
    let symbol = kernel.name.clone();
    let module = PtxModule {
        ptx_version: plan.ptx_version,
        target_sm: facts.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module.emit_text().map_err(EmitError::<P>::Internal)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    // Each transaction producer expects the bytes its loads move, as the ABI (now bound to its text) boxes its maps.
    crate::codegen::sync_check::check_transactions(&module.kernels[0], &formal_abi).map_err(EmitError::<P>::Internal)?;
    let dump = crate::codegen::audit_dump::begin(&symbol, &formal_abi.ptx_blake3, &ptx_text, facts.max_smem_bytes)
        .map_err(EmitError::<P>::Internal)?;
    verify_ptx_header_matches_abi(&ptx_text, &symbol, &formal_abi).map_err(EmitError::<P>::Internal)?;
    let began = dump.as_ref().map(|_| std::time::Instant::now());
    let audited = audit_once(&module.kernels[0], &formal_abi, facts, turns);
    if let (Some(dump), Some(began)) = (&dump, began) {
        let elapsed = began.elapsed();
        dump.result(audited.as_ref().map(|a| (&a.defects[..], a.alike_turns)).map_err(String::as_str), elapsed)
            .map_err(EmitError::<P>::Internal)?;
    }
    let Audited { defects: known_defects, starts, .. } = audited.map_err(EmitError::<P>::Internal)?;
    formal_abi.starts = starts;
    if let Some(Defect { rule, what }) = known_defects.first() {
        return Err(EmitError::Internal(format!("kernel {symbol} breaks {rule}: {what}")));
    }
    Ok(GeneratedKernel {
        symbol,
        emitter,
        plan,
        smem_bytes: formal_abi.smem_bytes,
        tmem_columns,
        threads_per_block: formal_abi.required_block.iter().product(),
        uses_tma: !formal_abi.tma_expectations.is_empty(),
        formal_abi,
        module,
        ptx_text,
        known_defects,
        turns,
    })
}
