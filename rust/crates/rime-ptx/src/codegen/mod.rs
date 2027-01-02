//! Structured All-NVIDIA PTX codegen modules (Stage 4: `sm_100a`/`sm_103a`, `sm_90a`,
//! `sm_120a`, `sm_80`/`sm_86`/`sm_89`).
//!
//! Under `cfg(rime_auditor)` the crate is what audits a kernel and nothing that emits one. CI builds it so, which holds the
//! auditor's digest (`tools/rust_inputs.py auditor-digest`) to all an audit depends on.

pub mod abi;
mod audit_dump;
#[cfg(not(any(miri, rime_auditor)))]
mod audited;
#[cfg(not(rime_auditor))]
pub mod attention;
#[cfg(not(rime_auditor))]
pub mod block_scales;
#[cfg(not(rime_auditor))]
pub mod cache;
#[cfg(not(rime_auditor))]
pub mod certify;
#[cfg(not(rime_auditor))]
pub mod cost;
#[cfg(not(rime_auditor))]
pub mod cute;
#[cfg(not(rime_auditor))]
pub mod floor;
#[cfg(not(rime_auditor))]
pub mod gemm;
#[cfg(not(rime_auditor))]
pub mod hooks;
pub mod inst;
pub mod ir;
pub mod legalize;
#[cfg(not(rime_auditor))]
pub mod loops;
mod machine;
#[cfg(not(rime_auditor))]
pub mod opt;
pub mod pipeline;
#[cfg(not(rime_auditor))]
mod prefetch;
pub mod protocol;
pub mod ratchet;
#[cfg(not(rime_auditor))]
pub mod recurrence;
#[cfg(not(rime_auditor))]
pub mod reduction;
#[cfg(not(rime_auditor))]
pub mod rows;
pub mod semantics;
mod sync_check;
pub mod tma;
pub mod typing;

/// Emits murmur3's 32-bit finaliser of `word` in place (Dew's `dew._hashing.fmix32`), through `scratch`: every bit of the
/// word reaches every bit of the result.
pub(crate) fn emit_fmix32(body: &mut Vec<String>, word: &str, scratch: &str) {
    for (shift, multiplier) in [(16, Some("0x85EBCA6B")), (13, Some("0xC2B2AE35")), (16, None)] {
        body.extend([format!("shr.u32 {scratch}, {word}, {shift};"), format!("xor.b32 {word}, {word}, {scratch};")]);
        if let Some(multiplier) = multiplier {
            body.push(format!("mul.lo.u32 {word}, {word}, {multiplier};"));
        }
    }
}
pub use machine::numbers;
