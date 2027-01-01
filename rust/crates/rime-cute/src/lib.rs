//! Pure `#![forbid(unsafe_code)]`, zero-dependency CuTe-inspired Layout Algebra, Swizzle,
//! Sub-byte / Block-scale layouts, `CopyAtom`/`TiledCopy`, and `MmaAtom`/`TiledMMA` foundation
//! shared across `rime-schedule`, `rime-ptx`, `rime-algebra`, and `rime-pjrt`.
//!
//! All core arithmetic functions use total, overflow-checked integer operations designed for direct
//! Charon/Aeneas extraction into Lean 4 and proof against `nvgpu-lean` `NV` hardware semantics.

#![forbid(unsafe_code)]

pub mod copy;
pub mod layout;
pub mod mma;
pub mod storage;
pub mod subbyte;
pub mod swizzle;

pub use copy::{
    BoxLayout, CopyAtom, CopyScope, CopySpace, Partition, TiledCopy, TmaDataType, TmaInterleave,
    TmaL2Promotion, TmaOobFill, TmaSpecError, TmaTiledSpec, TmaWireError, TMA_MAX_RANK,
    TMA_SPEC_WIRE_BYTES,
};
pub use layout::{AxisProjection, FlatLayout, IntTuple, Layout, LayoutError, Mode, ProjectionAxis};
pub use mma::{DerivedTile, MmaAtom, MmaAtomKind, MmaOperandType, TiledMma};
pub use storage::SmemStorage;
pub use subbyte::{
    BlockScaleKind, ElementBits, PackedLayout, block_scale_tiled_offset_128x4,
    packed_row_bytes_checked,
};
pub use swizzle::{
    ComposedLayout, SmemMatrixDesc, Swizzle, SwizzleMode, TmaSwizzle, box_address,
    decode_smem_matrix_desc, encode_smem_matrix_desc, encode_tcgen05_smem_desc,
    encode_tcgen05_smem_desc_abs, encode_tcgen05_smem_desc_b128_atom32b, swizzle_lbo_sbo,
    swizzle_mn_major_b128_atom32b_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
