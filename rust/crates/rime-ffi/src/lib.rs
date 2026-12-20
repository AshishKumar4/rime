//! Pure-Rust XLA FFI v0.5 runtime, XLA `4816cb78` `KernelRegistry` (0.6) / `Record` (0.7)
//! extension bindings, content-addressed `KernelBundle` wire codec, and verified `ImageRegistry`.
//!
//! Zero compile-time link dependency on CUDA, `libcuda`, `nvptxcompiler`, or `jaxlib`.

pub mod bundle;
pub mod ffi_abi;
pub mod handler;
pub mod registry;
pub mod tma_encode;
pub mod xla_c_api;

use std::borrow::Cow;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FfiError {
    #[error(transparent)]
    Facts(#[from] rime_facts::FactsError),
    #[error(transparent)]
    Ptx(#[from] rime_ptx::PtxError),
    #[error("invalid kernel bundle wire format: {0}")]
    InvalidBundle(Cow<'static, str>),
    #[error("unsupported bundle schema_version {got} (expected {expected})")]
    UnsupportedBundleSchema { got: u32, expected: u32 },
    #[error("unknown target_sm code {0}")]
    UnknownTargetSm(u16),
    #[error("invalid launch descriptor: {0}")]
    InvalidLaunchDescriptor(Cow<'static, str>),
    #[error("unsupported launch abi_version {got} (expected {expected})")]
    UnsupportedLaunchAbi { got: u32, expected: u32 },
    #[error("image digest {digest} failed integrity verification (computed {computed})")]
    DigestMismatch { digest: String, computed: String },
    #[error("required kernel image {0} is not installed in verified registry")]
    MissingImage(String),
    #[error("target mismatch for image {digest}: descriptor expects {expected}, image is {actual}")]
    TargetMismatch {
        digest: String,
        expected: String,
        actual: String,
    },
    #[error("failed to persist verified kernel image cache entry: {0}")]
    CachePersist(String),
}
