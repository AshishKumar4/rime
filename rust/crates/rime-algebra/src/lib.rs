#![forbid(unsafe_code)]

//! Rime Stage 2b: Native Rust algebraic proof analyzer, e-graph rule engine, `rayon` parallel
//! saturation, `rime-facts`-backed DAG cost pricing & extraction, binary derivation store, and
//! single-source-of-truth SMT-LIB2 rule certificate generator.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) with zero CUDA or `jaxlib` linkage.

pub mod ast;
pub mod derive_rules;
pub mod egraph;
pub mod engine;
pub mod extract;
pub mod lag;
pub mod milp;
pub mod pricing;
pub mod proofs;
pub mod remat;
pub mod rules;
pub mod scan_rules;
pub mod schema;
pub mod sharding;
pub mod smt_cert;
pub mod store;
pub mod validate;
