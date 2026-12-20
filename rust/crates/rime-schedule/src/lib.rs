#![forbid(unsafe_code)]
#![cfg_attr(charon, feature(register_tool), register_tool(charon))]
//! Strictly backend-agnostic typed kernel schedule IR, Aeneas-extractable static certifying
//! verifier, register/SMEM/TMEM resource planner, and exhaustive async-protocol model checker.
//!
//! Zero Hopper/Blackwell ISA assumptions live here: family legalizers (`IsaLegalizer`) and
//! emitters (`BackendEmitter`, e.g. all-NVIDIA `rime-ptx` or non-PTX TPU VMEM emitters) plug
//! into this single schedule/derivation IR. `#![forbid(unsafe_code)]` holds crate-wide.

pub mod ir;
pub mod plan;
pub mod protocol;
pub mod verify;
