//! Structured All-NVIDIA PTX codegen modules (Stage 4: `sm_100a`/`sm_103a`, `sm_90a`,
//! `sm_120a`, `sm_80`/`sm_86`/`sm_89`).

pub mod abi;
pub mod attention;
pub mod attention_bwd;
pub mod gemm;
pub mod ir;
pub mod legalize;
pub mod recurrence;
pub mod reduction;
pub mod rows;
pub mod tma;
