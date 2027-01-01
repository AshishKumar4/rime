//! Pure-Rust PTX emission, product `ptxas` assembly, and native ELF64 CUBIN / SASS inspection.
//!
//! Zero compile-time CUDA linkage: compiles identically on Linux x86-64 and aarch64.

#![forbid(unsafe_code)]
#![cfg_attr(charon, feature(register_tool), register_tool(charon))]

pub mod codegen;
pub mod cubin;
pub mod ptxas;

pub use rime_schedule::dynamic_work;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PtxError {
    #[error(transparent)]
    Facts(#[from] rime_facts::FactsError),
    #[error("failed to execute {tool} at {path}: {source}")]
    ToolSpawn {
        tool: &'static str,
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("unable to parse ptxas --version output: {0}")]
    UnparseableVersion(String),
    #[error("ptxas failed (exit {code}) for {target}: {stderr}")]
    AssembleFailed {
        target: String,
        code: i32,
        stderr: String,
    },
    #[error("nvdisasm failed (exit {code}): {stderr}")]
    DisasmFailed { code: i32, stderr: String },
    #[error("nvdisasm listing has no decoded instructions for {0}")]
    MissingDisassembly(String),
    #[error("invalid CUBIN ELF64 binary: {0}")]
    InvalidCubin(String),
}
