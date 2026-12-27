//! The ONE path from an emitted kernel body to a launchable artifact (`#![forbid(unsafe_code)]`).
//!
//! Every Stage 4 emitter ends in [`certify_kernel`], so no kernel reaches `ptxas` or a launch
//! without the same static ([`audit_kernel_ir`]) and executed ([`audit_protocol`]) audits. A kernel
//! an audit rejects is always reported as the codegen defect it is ([`EmitError::Internal`]), never as
//! a shape the target does not support.

#[cfg(not(miri))]
use std::sync::{LazyLock, OnceLock};
#[cfg(not(miri))]
use crate::codegen::cache::Cache;

#[cfg(not(miri))]
use crate::codegen::abi::encode_formal_abi;
use crate::codegen::abi::{
    BufferStarts, FormalKernelAbi, FormalParamRole, compute_ptx_blake3,
    verify_ptx_header_matches_abi,
};
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxModule, audit_kernel_ir};
use crate::codegen::legalize::{LegalizedIsaPlan, NvidiaTargetFacts};
#[cfg(not(miri))]
use crate::codegen::pipeline::Defect;
#[cfg(not(miri))]
use crate::codegen::protocol::{Audited, audit_protocol};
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
type KernelOnDevice = ([u8; 32], u32, u64, crate::codegen::inst::AuditSamples);

/// What [`audit_protocol`] found in each kernel it accepted in this process ([`KernelOnDevice`]). Emission is
/// deterministic and a compiler emits one kernel for every plan, compile and repeated layer, so each is executed once.
#[cfg(not(miri))]
static AUDITED: LazyLock<Cache<KernelOnDevice, Audited, String>> = LazyLock::new(Cache::default);

/// Derives conservative, power-of-two buffer start alignments directly from `abi` in `O(|abi|)`
/// without running [`audit_protocol`].
///
/// Every non-TMA argument and result defaults to 16 bytes (the widest PTX global vector transfer,
/// `.v4.b32` / `cp.async.16` / `red.global.v4.f32`), raised to any TMA descriptor's
/// `interleave.required_addr_alignment()` and propagated across required argument/result aliases.
/// Scratch buffers carry their declared `min_align` clamped to `[16, 128]`.
pub(crate) fn static_buffer_starts(abi: &FormalKernelAbi) -> BufferStarts {
    let mut args = vec![16u8; abi.arg_specs.len()];
    let mut rets = vec![16u8; abi.ret_specs.len()];
    let scratches = abi
        .scratch_specs
        .iter()
        .map(|s| s.min_align.next_power_of_two().clamp(16, 128) as u8)
        .collect();
    for map in &abi.tma_expectations {
        let req = (map.interleave.required_addr_alignment() as u32)
            .next_power_of_two()
            .clamp(16, 128) as u8;
        match abi.param_roles.get(usize::from(map.param_index)) {
            Some(FormalParamRole::TmaInput(arg)) => {
                if let Some(slot) = args.get_mut(usize::from(*arg)) {
                    *slot = (*slot).max(req);
                }
            }
            Some(FormalParamRole::TmaOutput(ret)) => {
                if let Some(slot) = rets.get_mut(usize::from(*ret)) {
                    *slot = (*slot).max(req);
                }
            }
            _ => {}
        }
    }
    for rule in &abi.allowed_aliases {
        if rule.required {
            let a = usize::from(rule.arg_index);
            let r = usize::from(rule.ret_index);
            if a < args.len() && r < rets.len() {
                let both = args[a].max(rets[r]);
                args[a] = both;
                rets[r] = both;
            }
        }
    }
    BufferStarts { args, rets, scratches }
}

/// Whether full abstract-interpreter protocol simulation (`audit_protocol`) runs during
/// certification: always on in `rime-ptx` unit tests (`cfg(test)`), or when `RIME_AUDIT=1` /
/// `RIME_AUDIT_DUMP` is set (such as workspace CI). Live AOT/JIT compiles keep static
/// `audit_kernel_ir`, `check_transactions`, header cross-check, and [`static_buffer_starts`].
#[cfg(not(miri))]
fn audit_protocol_enabled() -> bool {
    if cfg!(test) {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("RIME_AUDIT_DUMP").is_some()
            || std::env::var("RIME_AUDIT").ok().is_some_and(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
            })
    })
}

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
    let kernel_on_device = (digest, facts.max_smem_bytes, turns, kernel.body.samples.clone());
    AUDITED.get_or_build(kernel_on_device, || audit_protocol(kernel, formal_abi, facts, turns))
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
    // Deterministic `O(|abi|)` start alignments from vector width, TMA interleave, and scratch
    // `min_align`; refined by `audit_protocol` when protocol auditing is enabled.
    formal_abi.starts = static_buffer_starts(&formal_abi);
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
    verify_ptx_header_matches_abi(&ptx_text, &symbol, &formal_abi).map_err(EmitError::<P>::Internal)?;
    #[cfg(not(miri))]
    let known_defects = if audit_protocol_enabled() {
        let dump = crate::codegen::audit_dump::begin(&symbol, &formal_abi.ptx_blake3, &ptx_text, facts.max_smem_bytes)
            .map_err(EmitError::<P>::Internal)?;
        let began = dump.as_ref().map(|_| std::time::Instant::now());
        let audited = audit_once(&module.kernels[0], &formal_abi, facts, turns);
        if let (Some(dump), Some(began)) = (&dump, began) {
            let elapsed = began.elapsed();
            dump.result(audited.as_ref().map(|a| (&a.defects[..], a.alike_turns)).map_err(String::as_str), elapsed)
                .map_err(EmitError::<P>::Internal)?;
        }
        let Audited { defects, starts, .. } = audited.map_err(EmitError::<P>::Internal)?;
        formal_abi.starts = starts;
        if let Some(Defect { rule, what }) = defects.first() {
            return Err(EmitError::Internal(format!("kernel {symbol} breaks {rule}: {what}")));
        }
        defects
    } else {
        Vec::new()
    };
    #[cfg(miri)]
    let known_defects = Vec::new();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::abi::{AliasRule, FormalScratchSpec, FormalTmaExpectation};
    use crate::codegen::gemm::{GemmCodegenSpec, emit_gemm_ptx};
    use crate::codegen::ir::{MmaDType, SwizzleMode};
    use crate::codegen::reduction::{
        ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
    };
    use crate::codegen::tma::{TmaDataType, TmaInterleave, TmaOobFill, TmaSwizzle};
    use rime_facts::TargetSm;

    #[test]
    fn static_buffer_starts_bounds_audited_starts_and_propagates_tma_and_scratch_align() {
        let gemm = emit_gemm_ptx(&GemmCodegenSpec {
            symbol: "certify_static_starts_bf16".into(),
            target_sm: TargetSm::Sm103a,
            dtype: MmaDType::Bf16,
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 1,
            swizzle: SwizzleMode::B128,
            uses_cta_group_2: false,
            uses_pdl: false,
            allow_nonportable_cluster: false,
        })
        .expect("dense bf16 gemm");
        let red = emit_reduction_kernel(ReductionSpec {
            target_sm: TargetSm::Sm103a,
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
        .expect("rmsnorm reduction");

        for kernel in [&gemm, &red] {
            let static_s = static_buffer_starts(&kernel.formal_abi);
            assert_eq!(static_s.args.len(), kernel.formal_abi.starts.args.len());
            assert_eq!(static_s.rets.len(), kernel.formal_abi.starts.rets.len());
            assert_eq!(static_s.scratches.len(), kernel.formal_abi.starts.scratches.len());
            for (&st, &au) in static_s.args.iter().zip(&kernel.formal_abi.starts.args) {
                assert!(st.is_power_of_two() && st >= au, "arg static {st} < audited {au}");
            }
            for (&st, &au) in static_s.rets.iter().zip(&kernel.formal_abi.starts.rets) {
                assert!(st.is_power_of_two() && st >= au, "ret static {st} < audited {au}");
            }
            for (&st, &au) in static_s.scratches.iter().zip(&kernel.formal_abi.starts.scratches) {
                assert!(st.is_power_of_two() && st >= au, "scratch static {st} < audited {au}");
            }
            let mut abi_with_static = kernel.formal_abi.clone();
            abi_with_static.starts = static_s;
            abi_with_static.validate_self().expect("static starts valid in ABI");
        }

        // Verify 32-byte TMA interleave propagates across a required alias and scratch min_align is preserved.
        let mut synthetic = gemm.formal_abi.clone();
        synthetic.tma_expectations.push(FormalTmaExpectation {
            param_index: 0,
            rank: 2,
            data_type: TmaDataType::BFloat16,
            box_dim: [64, 64, 1, 1, 1],
            element_stride: [1, 1, 1, 1, 1],
            swizzle: TmaSwizzle::B32,
            interleave: TmaInterleave::B32,
            oob_fill: TmaOobFill::Zero,
        });
        synthetic.param_roles[0] = FormalParamRole::TmaInput(0);
        synthetic.allowed_aliases.push(AliasRule { arg_index: 0, ret_index: 0, required: true });
        synthetic.scratch_specs.push(FormalScratchSpec::fixed(64, 512, false, true));
        let s = static_buffer_starts(&synthetic);
        assert_eq!(s.args[0], 32);
        assert_eq!(s.rets[0], 32);
        assert_eq!(*s.scratches.last().unwrap(), 64);
    }
}
