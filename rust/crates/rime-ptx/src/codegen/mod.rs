//! Structured All-NVIDIA PTX codegen modules (Stage 4: `sm_100a`/`sm_103a`, `sm_90a`,
//! `sm_120a`, `sm_80`/`sm_86`/`sm_89`).

pub mod abi;
mod audit_dump;
pub mod attention;
pub mod block_scales;
pub mod cache;
pub mod certify;
pub mod cost;
pub mod floor;
pub mod gemm;
pub mod hooks;
pub mod inst;
pub mod ir;
pub mod legalize;
pub mod loops;
mod machine;
pub mod pipeline;
mod prefetch;
pub mod protocol;
pub mod ratchet;
pub mod recurrence;
pub mod reduction;
pub mod rows;
pub mod semantics;
mod sync_check;
pub mod tma;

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
