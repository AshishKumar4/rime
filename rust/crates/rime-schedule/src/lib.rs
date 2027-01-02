#![forbid(unsafe_code)]
#![cfg_attr(charon, feature(register_tool), register_tool(charon))]
//! Strictly backend-agnostic typed kernel schedule IR, Aeneas-extractable static certifying
//! verifier, register/SMEM/TMEM resource planner, and exhaustive async-protocol model checker.
//!
//! Zero Hopper/Blackwell ISA assumptions live here: `rime-ptx` legalizes and emits NVIDIA kernels and
//! refines their executed protocol against this IR. `#![forbid(unsafe_code)]` holds crate-wide.

pub mod batched_graph;
pub mod dynamic_work;
pub mod fused_dag;
pub mod gemm_programs;
pub mod hook_ir;
pub mod ir;
pub mod physical_layout;
pub mod plan;
pub mod protocol;
pub mod tile_graph;
pub mod verify;
pub mod work_domain;
