//! Structured All-NVIDIA PTX codegen modules (Stage 4: `sm_100a`/`sm_103a`, `sm_90a`,
//! `sm_120a`, `sm_80`/`sm_86`/`sm_89`).

pub mod abi;
pub mod attention;
pub mod certify;
pub mod cost;
pub mod gemm;
pub mod inst;
pub mod ir;
pub mod legalize;
mod machine;
pub mod protocol;
pub mod recurrence;
pub mod reduction;
pub mod rows;
pub mod tma;
