//! In-process XLA:GPU shared library (`librime_xla.so`) for lowering `stablehlo.composite`
//! regions to native `xla::gpu::CustomKernelThunk` payloads.
//!
//! Architecture:
//! - [`wire`], [`plan`], and [`compile`] are `#![forbid(unsafe_code)]`.
//! - [`c_api`] is the sole narrow `extern "C"` ABI boundary checked under Miri and wrapped in
//!   `std::panic::catch_unwind`.
//! - Zero Python or CUDA driver linkage: builds identically on Linux x86-64 and aarch64.

#[cfg(feature = "c-api")]
pub mod c_api;
#[cfg(feature = "c-api")]
mod c_api_abi;
pub mod compile;
#[cfg(feature = "c-api")]
pub mod cubin_cache;
pub mod fusion_wire;
pub mod loops;
pub mod plan;
pub mod schema;
pub(crate) mod stage4_bridge;
pub use stage4_bridge::{device_facts, try_map_lpt};
pub mod stage4_families;
pub mod stage4_gemm;
pub mod stage4_gemm_ext;
pub mod stage4_proj;
pub mod stage4_rows;
pub mod wire;

use thiserror::Error;

/// Canonical ABI and wire protocol version matching `RIME_XLA_ABI_VERSION` in `include/rime_xla.h`.
pub const RIME_XLA_ABI_VERSION: u32 = 6;

pub mod stage4_attention;
pub mod stage4_recurrence;
pub mod stage4_bits;
pub mod stage4_indexer;
pub mod stage4_tiled_fused;
pub mod stage4_walk;

/// XLA `HloCustomCallInstruction` target lowered by Rime and folded into `CustomKernelThunk`.
pub const RIME_XLA_CUSTOM_CALL_TARGET: &str = "__rime$kernel";

/// Typed errors across wire decoding, HLO region planning, and kernel emission.
#[derive(Debug, Error)]
pub enum XlaError {
    #[error("wire codec error: {0}")]
    Wire(String),
    #[error("invalid composite contract for {composite}: {detail}")]
    InvalidContract { composite: String, detail: String },
    #[error("unsupported finalized layout: {0}")]
    UnsupportedLayout(String),
    #[error("PTX/CUBIN emission failed: {0}")]
    Ptx(#[from] rime_ptx::PtxError),
    #[error("CUBIN verification failed: {0}")]
    Verification(String),
    #[error("no one kernel computes these loops: {0:?}")]
    UnsupportedLoops(rime_ptx::codegen::loops::LoopsError),
}
