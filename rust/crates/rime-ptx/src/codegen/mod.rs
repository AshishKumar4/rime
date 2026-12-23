//! Structured All-NVIDIA PTX codegen modules (Stage 4: `sm_100a`/`sm_103a`, `sm_90a`,
//! `sm_120a`, `sm_80`/`sm_86`/`sm_89`).

pub mod abi;
pub mod attention;
pub mod certify;
pub mod cost;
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
pub mod tma;

pub use machine::numbers;
