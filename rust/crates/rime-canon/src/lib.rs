//! Stage 1 canonicalization core:
//! - Unconditional `O(V + E + B)` graph canonicalization and Merkle hashing (`graph`)
//! - Versioned arena-indexed post-transform typed Region DAG IR (`region`)
//! - Strictly disjoint `SemanticKey`, `TargetArtifactKey`, and `LocalExecKey` (`keys`)

#![forbid(unsafe_code)]

pub mod cert;
pub mod framing;
pub mod graph;
pub mod keys;
mod recipe;
pub mod region;
