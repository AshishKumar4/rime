//! The ONE path from an emitted kernel body to a launchable artifact (`#![forbid(unsafe_code)]`).
//!
//! Every Stage 4 emitter ends in [`certify_kernel`], so no kernel reaches `ptxas` or a launch
//! without the same static ([`audit_kernel_ir`]) and executed ([`audit_protocol`]) audits. A kernel
//! an audit rejects is always reported as the codegen defect it is ([`EmitError::Internal`]), never as
//! a shape the target does not support.

#[cfg(not(miri))]
use std::ffi::OsStr;
#[cfg(not(miri))]
use std::sync::{LazyLock, OnceLock};
#[cfg(not(miri))]
use crate::codegen::{audited, cache::Cache};

#[cfg(not(miri))]
use crate::codegen::abi::encode_formal_abi;
use crate::codegen::abi::{
    BufferStarts, FormalKernelAbi, FormalParamRole, compute_ptx_blake3,
    verify_ptx_header_matches_abi,
};
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxModule, audit_kernel_ir};
use crate::codegen::legalize::{LegalizedIsaPlan, NvidiaTargetFacts};
use crate::codegen::machine::Program;
#[cfg(not(miri))]
use crate::codegen::pipeline::Defect;
use crate::codegen::protocol::{dtype_of, storage_slot};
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

/// Derives per-buffer start alignments statically from `kernel` and `abi` in `O(|IR|)` without
/// simulating launches.
///
/// Each buffer begins at its element size (or `min_align.min(128)` for scratch), raised by any
/// TMA map's dtype and interleave alignment. For buffers whose address the kernel does not
/// inspect (`!looked_at`), the requirement is raised to the widest global transfer (`ld`/`st`/
/// `cp.async`/`red`/`atom`) reachable from that buffer's parameter. Required in-place aliases
/// share one storage slot (`storage_slot`).
///
/// Both live compiles and audited CI runs ship this exact `BufferStarts`; when [`audit_protocol`]
/// runs, it verifies that every audited requirement is covered (`static_start >= audited_start`)
/// rather than altering the shipped ABI.
pub(crate) fn static_buffer_starts(
    kernel: &PtxKernel,
    abi: &FormalKernelAbi,
) -> Result<BufferStarts, String> {
    let program = Program::lower(kernel.body.stmts()?)?;
    let specs = abi.arg_specs.iter().chain(&abi.ret_specs);
    let element = |spec| dtype_of(abi, spec).map_or(1, |dtype| dtype.element_bytes() as u32);
    let mut starts: Vec<u32> = specs.map(element).collect();
    let scratch_base = starts.len();
    starts.extend(abi.scratch_specs.iter().map(|s| s.min_align.min(128)));
    for map in &abi.tma_expectations {
        let buffer = match abi.param_roles.get(usize::from(map.param_index)) {
            Some(FormalParamRole::TmaInput(arg)) => usize::from(*arg),
            Some(FormalParamRole::TmaOutput(ret)) => storage_slot(abi, usize::from(*ret)),
            _ => continue,
        };
        if let Some(slot) = starts.get_mut(buffer) {
            *slot = (*slot).max(map.data_type.address_alignment(map.interleave) as u32);
        }
    }
    let buffers: Vec<(&str, usize)> = kernel
        .params
        .iter()
        .zip(&abi.param_roles)
        .filter_map(|(param, role)| {
            let buffer = match *role {
                FormalParamRole::DeviceArg(arg) => usize::from(arg),
                FormalParamRole::DeviceRet(ret) => storage_slot(abi, usize::from(ret)),
                FormalParamRole::Scratch(s) => scratch_base + usize::from(s),
                _ => return None,
            };
            Some((param.name.as_str(), buffer))
        })
        .collect();
    let names: Vec<&str> = buffers.iter().map(|(name, _)| *name).collect();
    let mut looks = vec![false; starts.len()];
    let mut max_bytes = vec![0u32; starts.len()];
    for ((_, buffer), (looked, bytes)) in buffers.iter().zip(program.buffer_access_profile(&names)) {
        if *buffer < starts.len() {
            looks[*buffer] |= looked;
            max_bytes[*buffer] = max_bytes[*buffer].max(bytes);
        }
    }
    for (buffer, slot) in starts.iter_mut().enumerate() {
        if !looks[buffer] {
            *slot = (*slot).max(max_bytes[buffer]);
        }
    }
    let start = |buffer: usize| starts[buffer] as u8;
    Ok(BufferStarts {
        args: (0..abi.arg_specs.len()).map(start).collect(),
        rets: (0..abi.ret_specs.len()).map(|ret| start(storage_slot(abi, ret))).collect(),
        scratches: (0..abi.scratch_specs.len()).map(|s| start(scratch_base + s)).collect(),
    })
}

/// Whether full abstract-interpreter protocol simulation (`audit_protocol`) runs during
/// certification: always on in `rime-ptx` unit tests (`cfg(test)`), or when `RIME_AUDIT=1` /
/// `RIME_AUDIT_DUMP` is set (workspace and runtime CI). Live AOT/JIT compiles always run static
/// `audit_kernel_ir`, `check_transactions`, header cross-check, and [`static_buffer_starts`].
#[cfg(not(miri))]
fn audit_protocol_enabled() -> bool {
    if cfg!(test) {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("RIME_AUDIT_DUMP").is_some()
            || std::env::var_os("RIME_AUDIT").as_deref() == Some(OsStr::new("1"))
    })
}

/// Runs [`audit_protocol`] unless this exact kernel already passed it, in this process or in a run before it
/// ([`audited`]): `formal_abi` holds the digest of the printed text, which names the target.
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
    let key = {
        let (digest, smem, turns, samples) = &kernel_on_device;
        blake3::hash(format!("{digest:?} {smem} {turns} {samples:?}").as_bytes())
    };
    AUDITED.get_or_build(kernel_on_device, || {
        let audit = || audit_protocol(kernel, formal_abi, facts, turns);
        match audited::directory() {
            Some(dir) => audited::kept(dir, &key, audit),
            None => audit(),
        }
    })
}

/// The shared static certification path. A schedule may be inspected
/// before its enclosing family binds the final launch and runs the
/// dynamic protocol audit.
pub(crate) fn certify_static_kernel(
    kernel: PtxKernel, target_sm: rime_facts::TargetSm, limits: crate::codegen::opt::Limits,
    ptx_version: (u32, u32), formal_abi: &mut FormalKernelAbi,
) -> Result<(PtxModule, String), String> {
    // The registers its element programs write (`hooks::emit`), declared beside its own.
    let kernel = crate::codegen::hooks::emit::declared(kernel)?;
    let kernel = crate::codegen::opt::optimize_kernel(kernel, limits, &formal_abi.scratch_specs)?;
    audit_kernel_ir(&kernel)?;
    let mut starts = static_buffer_starts(&kernel, formal_abi)?;
    for (slot, &required) in starts.args.iter_mut().zip(&formal_abi.starts.args) {
        *slot = (*slot).max(required);
    }
    formal_abi.starts = starts;
    let symbol = kernel.name.clone();
    let module = PtxModule {
        ptx_version,
        target_sm,
        kernels: vec![kernel],
        mma_throughput: false,
    };
    let ptx_text = module.emit_text()?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    formal_abi.validate_self()?;
    // Each transaction producer expects the bytes its loads move, as the ABI (now bound to its text) boxes its maps.
    crate::codegen::sync_check::check_transactions(&module.kernels[0], formal_abi)?;
    verify_ptx_header_matches_abi(&ptx_text, &symbol, formal_abi)?;
    Ok((module, ptx_text))
}

/// Audits `kernel`, planned for the device `facts` describe, prints it, and binds the printed text to
/// `formal_abi`. Any kernel that fails static checks (or, under test/`RIME_AUDIT=1`, protocol overlap
/// auditing) is refused.
///
/// `formal_abi.ptx_blake3` is computed here from the exact bytes returned, and `formal_abi.starts` is
/// derived statically via [`static_buffer_starts`] so CI and production ship identical ABIs; under
/// protocol auditing, the audit verifies `formal_abi.starts` covers every audited alignment need.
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
    let (module, ptx_text) = certify_static_kernel(kernel, facts.target_sm, facts.into(), plan.ptx_version, &mut formal_abi)
        .map_err(EmitError::<P>::Internal)?;
    let symbol = module.kernels[0].name.clone();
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
        for (side, static_s, audited_s) in [
            ("arg", &formal_abi.starts.args, &starts.args),
            ("ret", &formal_abi.starts.rets, &starts.rets),
            ("scratch", &formal_abi.starts.scratches, &starts.scratches),
        ] {
            for (i, (&st, &au)) in static_s.iter().zip(audited_s).enumerate() {
                if st < au {
                    return Err(EmitError::Internal(format!(
                        "kernel {symbol}: static {side}[{i}] start alignment {st} < audited {au}"
                    )));
                }
            }
        }
        if let Some(Defect { rule, what }) = defects.first() {
            return Err(EmitError::Internal(format!("kernel {symbol} breaks {rule}: {what}")));
        }
        defects
    } else {
        Vec::new()
    };
    #[cfg(miri)]
    let known_defects = Vec::new();
    let emission = crate::codegen::ir::Emission::bind(&symbol, module.target_sm, &formal_abi)
        .map_err(EmitError::<P>::Internal)?;
    Ok(GeneratedKernel {
        emission,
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
        prefers_mma_throughput: false,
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
    use crate::codegen::rows::plan::TopKMaskSpec;
    use crate::codegen::rows::scan::emit_top_k_mask_ptx;
    use crate::codegen::tma::{TmaDataType, TmaInterleave, TmaOobFill, TmaSwizzle};
    use rime_facts::TargetSm;

    #[test]
    fn static_buffer_starts_matches_audited_and_propagates_tma_and_scratch_align() {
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
            target_sm: TargetSm::Sm103a, kind: ReductionKind::RmsNorm, io_dtype: ReductionIoDType::Bf16,
            epilogue: ReductionEpilogue::Plain, has_weight: true, has_bias: false, has_residual: false,
            accurate: false, uses_pdl: false, threads_per_block: 128, row_width_hint: 256,
        })
        .expect("rmsnorm reduction");

        let topk = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a, io_dtype: ReductionIoDType::F32, top_k: 2,
            emit_indices: true, emit_values: true, has_keep: true, mask_output: true,
            uses_pdl: false, threads_per_block: 128,
        })
        .expect("frontier top_k_mask with u8 keep and mask_output");

        let b300_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm_103a facts");
        for kernel in [&gemm, &red, &topk] {
            let static_s = static_buffer_starts(&kernel.module.kernels[0], &kernel.formal_abi).expect("static starts");
            let audited_s = audit_protocol(&kernel.module.kernels[0], &kernel.formal_abi, b300_facts, kernel.turns)
                .expect("audit_protocol")
                .starts;
            assert_eq!(static_s, audited_s);
            assert_eq!(static_s, kernel.formal_abi.starts);
            kernel.formal_abi.validate_self().expect("static starts valid in ABI");
        }
        // Reused `%rd_ptr` across U8 (`p_keep`, `p_masked`) and F32 (`p_logits`) must keep 1-byte
        // start alignment on both U8 buffers without smearing F32's 4-byte requirement onto them.
        assert_eq!(topk.formal_abi.starts.args[1], 1);
        assert_eq!(topk.formal_abi.starts.rets[0], 1);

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
        let s = static_buffer_starts(&gemm.module.kernels[0], &synthetic).expect("synthetic starts");
        assert_eq!(s.args[0], 32);
        assert_eq!(s.rets[0], 32);
        assert_eq!(*s.scratches.last().unwrap(), 64);

        // Verify unknown-origin provenance:
        // - `add.u64` of a param base with a loaded 64-bit offset keeps exact buffer provenance;
        // - `selp.b64` merging a param pointer with a loaded 64-bit pointer stays absorbing;
        // - `sub.u64 %rd_d, %rd_a, %rd_b` is a pointer difference (integer), so adding it to a
        //   loaded pointer `%rd_u` keeps `%rd_u` unknown (absorbing) rather than claiming `{a, b}`.
        let profile_of = |middle: &[&str]| {
            let mut lines: Vec<String> = [
                "mov.u32 %r0, %tid.x;",
                "setp.eq.u32 %p0, %r0, 0;",
                "ld.param.u64 %rd_a, [p_a];",
                "ld.param.u64 %rd_b, [p_b];",
                "ld.shared.u64 %rd_u, [%r0];",
                "ld.global.u8 %r1, [%rd_b];",
            ]
            .into_iter()
            .chain(middle.iter().copied())
            .chain(["ld.global.f32 %f0, [%rd_p];", "ret;"])
            .map(str::to_owned)
            .collect();
            let body = crate::codegen::inst::PtxBody::from(std::mem::take(&mut lines));
            Program::lower(body.stmts().expect("parse body"))
                .expect("lower body")
                .buffer_access_profile(&["p_a", "p_b"])
        };
        assert_eq!(profile_of(&["add.u64 %rd_p, %rd_a, %rd_u;"]), vec![(false, 4), (false, 1)]);
        assert_eq!(profile_of(&["selp.b64 %rd_p, %rd_a, %rd_u, %p0;"]), vec![(false, 4), (false, 4)]);
        assert_eq!(
            profile_of(&["sub.u64 %rd_d, %rd_a, %rd_b;", "add.u64 %rd_p, %rd_u, %rd_d;"]),
            vec![(false, 4), (false, 4)]
        );
        // Cyclic loop with a guarded pointer update and a block-local offset temporary must carry
        // both `p_a` and `p_b` across the back-edge into the 16-byte load without losing either.
        assert_eq!(
            profile_of(&[
                "mov.u64 %rd_p, %rd_a;",
                "L_loop:",
                "add.u64 %rd_tmp, %rd_p, 16;",
                "ld.global.v4.b32 {%r2, %r3, %r4, %r5}, [%rd_tmp];",
                "@%p0 mov.u64 %rd_p, %rd_b;",
                "@%p0 bra L_loop;",
            ]),
            vec![(false, 16), (false, 16)]
        );
        // Monotonicity witness: when a loop merges unknown-origin `%rd_u` with known `%rd_a` in
        // `%rd_p`, `add.u64 %rd_tmp, %rd_p, 16` must retain `UNKNOWN_PTR_BIT` on final replay so
        // `p_b` still receives the 16-byte alignment requirement.
        assert_eq!(
            profile_of(&[
                "mov.u64 %rd_p, %rd_u;",
                "L_unk:",
                "add.u64 %rd_tmp, %rd_p, 16;",
                "ld.global.v4.b32 {%r2, %r3, %r4, %r5}, [%rd_tmp];",
                "@%p0 mov.u64 %rd_p, %rd_a;",
                "@%p0 bra L_unk;",
            ]),
            vec![(false, 16), (false, 16)]
        );
        // SubU64 monotonicity witness: when `rhs` may be either an offset or a pointer (`%rd_rhs`
        // joins `16` and `%rd_b`), `sub.u64 %rd_p, %rd_a, %rd_rhs` must preserve `p_a` (the
        // `ptr - offset` path).
        assert_eq!(
            profile_of(&[
                "mov.u64 %rd_rhs, 16;",
                "@%p0 mov.u64 %rd_rhs, %rd_b;",
                "sub.u64 %rd_p, %rd_a, %rd_rhs;",
            ]),
            vec![(false, 4), (false, 1)]
        );
    }
}
