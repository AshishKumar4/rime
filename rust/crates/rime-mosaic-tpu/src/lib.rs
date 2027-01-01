//! Mosaic TPU MLIR backend (`rime-mosaic-tpu`, `#![forbid(unsafe_code)]`) lowering the shared
//! device-agnostic [`rime_schedule::ir::KernelSchedule`] Tile-Graph IR to verified XLA:TPU Mosaic
//! MLIR (`v5e`, `v5p`, `v6e`, `tpu7x`) using pinned `rime-facts` TPU hardware specs and
//! `rime-cute` VMEM tile layouts.

#![forbid(unsafe_code)]

mod attention_emit;
mod hook_emit;
pub mod layout;
pub mod mlir;
mod moe_emit;
mod recurrence_emit;
pub mod tpu_verify;

pub use layout::{
    BlockSpecDesc, TpuTileLayout, derive_tpu_block_spec, derive_tpu_block_spec_for_program,
    derive_tpu_tile_layout, plan_tpu_bhsd_flash_attention_tiles,
    plan_tpu_chunk_recurrence_tiles, plan_tpu_ragged_grouped_gemm_tiles,
};
pub use mlir::{
    HbmBuffer, MosaicTpuLowerer, TpuLowerError, TpuLoweredArtifact, audit_mosaic_mlir, compute_mlir_blake3,
    lower_tiled_tpu_schedule, lower_verified_tpu_schedule,
};
pub use tpu_verify::{TpuVerifyError, VerifiedTpuSchedule, verify_tiled_tpu_program, verify_tpu_schedule};
