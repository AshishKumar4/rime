//! Formally verified (Verus unbounded SMT) core ABI logic for `rime-ffi`'s `unsafe` XLA FFI v0.5
//! boundary.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_ffi_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow models
//! and zero local `external_body` functions (sealed raw-slice borrow and unwind-containment
//! primitives are shared with `rime-xla` via `rust/crates/rime-ffi/src/abi_primitives.rs`).
//!
//! Owns:
//! 1. CUDA launch grid/block/cluster validation & `i32` packing (`validate_and_pack_launch_dims`),
//!    enforcing grid/block limits, 2D `grid.z == 1`, target cluster support & CTA limits, exact
//!    grid divisibility by cluster dimensions, and `0`/`1` cluster collapse.
//! 2. Exact flag-derived BF16 GEMM arity & runtime flag-mask validation
//!    (`validate_gemm_descriptor_arity_and_flags`) plus 64-bit geometry/donation validation
//!    (`validate_gemm_geometry`).
//! 3. Shared CUDA/CPU buffer slice validation (`ranges_disjoint`, `validate_gemm_buffer_slices`)
//!    proving byte-length bounds (`<= isize::MAX`), 2-byte alignment, non-null nonempty pointers,
//!    address-space non-wraparound, and strict byte-range disjointness between writable `C` and
//!    inputs `A`/`B`, plus overflow-free in-bounds GEMM indexing (`gemm_{a,b,c}_index`).
//! 4. Single-command XLA FFI `RECORD` lifecycle (`validate_record_action`,
//!    `validate_record_create_slot`, `validate_record_update_slot`) with pointer-array byte-extent
//!    bounds, exact extension version pins (`check_extension_version`), and wire-derived
//!    `LaunchDescriptor` attribute byte ceilings (`launch_desc_max_raw_bytes`,
//!    `launch_desc_max_hex_bytes`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[path = "abi_primitives.rs"]
pub mod abi_primitives;

pub use abi_primitives::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub spec const SPEC_CUDA_MAX_GRID_X: u32 = i32::MAX as u32;
    pub spec const SPEC_CUDA_MAX_GRID_Y: u32 = 65_535;
    pub spec const SPEC_CUDA_MAX_GRID_Z: u32 = 65_535;
    pub spec const SPEC_CUDA_MAX_BLOCK_XY: u32 = 1024;
    pub spec const SPEC_CUDA_MAX_BLOCK_Z: u32 = 64;
    pub spec const SPEC_CUDA_MAX_BLOCK_THREADS: u32 = 1024;
    pub spec const SPEC_FLAG_ACCUMULATE_INPLACE: u32 = 1;
    pub spec const SPEC_FLAG_TRANSPOSE_A: u32 = 2;
    pub spec const SPEC_FLAG_TRANSPOSE_B: u32 = 4;
    pub spec const SPEC_RUNTIME_ALLOWED_FLAGS: u32 = 7;
    pub spec const SPEC_XLA_FFI_DTYPE_BF16: i32 = 16;
    pub spec const SPEC_XLA_FFI_RECORD_ACTION_CREATE: i32 = 0;
    pub spec const SPEC_XLA_FFI_RECORD_ACTION_UPDATE: i32 = 1;
    pub spec const SPEC_LAUNCH_HEADER_BYTES: usize = 124;
    pub spec const SPEC_LAUNCH_CHECKSUM_BYTES: usize = 4;
}

/// Architectural CUDA grid/block limits, XLA FFI ABI tags, and `LaunchDescriptor` wire frame
/// constants exposed as verified `const fn`s so Cargo `const assert!` pins them to
/// `rime_ptx::leaf`, `xla_c_api`, and `bundle` while Verus knows their exact values.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_CUDA_MAX_GRID_X))]
pub const fn cuda_max_grid_x() -> u32 {
    i32::MAX as u32
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_CUDA_MAX_GRID_Y))]
pub const fn cuda_max_grid_y() -> u32 {
    65_535
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_CUDA_MAX_GRID_Z))]
pub const fn cuda_max_grid_z() -> u32 {
    65_535
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_CUDA_MAX_BLOCK_XY))]
pub const fn cuda_max_block_xy() -> u32 {
    1024
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_CUDA_MAX_BLOCK_Z))]
pub const fn cuda_max_block_z() -> u32 {
    64
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_CUDA_MAX_BLOCK_THREADS))]
pub const fn cuda_max_block_threads() -> u32 {
    1024
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_FLAG_ACCUMULATE_INPLACE))]
pub const fn flag_accumulate_inplace() -> u32 {
    1
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_FLAG_TRANSPOSE_A))]
pub const fn flag_transpose_a() -> u32 {
    2
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_FLAG_TRANSPOSE_B))]
pub const fn flag_transpose_b() -> u32 {
    4
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_RUNTIME_ALLOWED_FLAGS))]
pub const fn runtime_allowed_flags() -> u32 {
    7
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_XLA_FFI_DTYPE_BF16))]
pub const fn xla_ffi_dtype_bf16() -> i32 {
    16
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_XLA_FFI_RECORD_ACTION_CREATE))]
pub const fn xla_ffi_record_action_create() -> i32 {
    0
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_XLA_FFI_RECORD_ACTION_UPDATE))]
pub const fn xla_ffi_record_action_update() -> i32 {
    1
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_LAUNCH_HEADER_BYTES))]
pub const fn launch_header_bytes() -> usize {
    124
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_LAUNCH_CHECKSUM_BYTES))]
pub const fn launch_checksum_bytes() -> usize {
    4
}

/// Maximum byte length of a raw binary `LaunchDescriptor` wire frame (`header + u32::MAX symbol +
/// checksum`), clamped to `isize::MAX` for Rust slice validity.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <= isize::MAX as usize,
        ret as int == {
            let wire = SPEC_LAUNCH_HEADER_BYTES as int + u32::MAX as int + SPEC_LAUNCH_CHECKSUM_BYTES as int;
            if wire <= isize::MAX as int { wire } else { isize::MAX as int }
        },
))]
pub const fn launch_desc_max_raw_bytes() -> usize {
    let wire_max: u64 = (launch_header_bytes() as u64)
        + (u32::MAX as u64)
        + (launch_checksum_bytes() as u64);
    let isize_cap: u64 = isize::MAX as u64;
    if wire_max <= isize_cap {
        wire_max as usize
    } else {
        isize::MAX as usize
    }
}

/// Maximum byte length of a hex-encoded `LaunchDescriptor` attribute string (`2 * raw_wire_max`),
/// clamped to `isize::MAX` for Rust slice validity.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <= isize::MAX as usize,
        ret as int == {
            let hex_wire = (SPEC_LAUNCH_HEADER_BYTES as int + u32::MAX as int + SPEC_LAUNCH_CHECKSUM_BYTES as int) * 2;
            if hex_wire <= isize::MAX as int { hex_wire } else { isize::MAX as int }
        },
))]
pub const fn launch_desc_max_hex_bytes() -> usize {
    let hex_max: u64 = ((launch_header_bytes() as u64)
        + (u32::MAX as u64)
        + (launch_checksum_bytes() as u64))
        * 2;
    let isize_cap: u64 = isize::MAX as u64;
    if hex_max <= isize_cap {
        hex_max as usize
    } else {
        isize::MAX as usize
    }
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedLaunchDims {
    pub grid: [i32; 3],
    pub block: [i32; 3],
    pub cluster: [i32; 3],
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchDimError {
    UnsupportedTarget,
    GridX,
    GridY,
    GridZ,
    GridZNotOne,
    BlockDim,
    BlockThreads,
    ClusterPartialZero,
    ClusterUnsupportedOnTarget,
    ClusterLimitExceeded,
    GridNotDivisibleByCluster,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmBufferCheckInput {
    pub n_args: usize,
    pub n_rets: usize,
    pub expected_args: usize,
    pub expected_rets: usize,
    pub flags: u32,
    pub a_dtype: i32,
    pub b_dtype: i32,
    pub c_dtype: i32,
    pub a_rank: i64,
    pub b_rank: i64,
    pub c_rank: i64,
    pub a_dims: [i64; 2],
    pub b_dims: [i64; 2],
    pub c_dims: [i64; 2],
    pub c_in_present: bool,
    pub c_in_dtype: i32,
    pub c_in_rank: i64,
    pub c_in_dims: [i64; 2],
    pub c_in_data_matches_c_out: bool,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedGemmGeometry {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lda: u64,
    pub ldb: u64,
    pub ldc: u64,
    pub flags: u32,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmAbiError {
    UnsupportedFlags,
    ArityMismatch,
    InvalidDtype,
    InvalidRank,
    NegativeDim,
    ShapeMismatch,
    MissingDonatedOperand,
    DonatedMetadataMismatch,
    DonatedNotAliased,
    DimExceedsUsize,
    ElementCountOverflow,
    ByteLengthOverflow,
    NullNonEmptyBuffer,
    UnalignedBuffer,
    AddressWraparound,
    AliasedInputOutput,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmBufferSlicePlan {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub a_len: usize,
    pub b_len: usize,
    pub c_len: usize,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordActionKind {
    Create,
    Update,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordAbiError;

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtensionVersionMismatch;

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub open spec fn valid_launch_geometry_spec(
        grid: [u32; 3],
        block: [u32; 3],
        cluster: [u32; 3],
        require_grid_z_one: bool,
        max_cluster_ctas: u32,
    ) -> bool {
        let cluster_trivial = (cluster[0] == 0 && cluster[1] == 0 && cluster[2] == 0)
            || (cluster[0] == 1 && cluster[1] == 1 && cluster[2] == 1);
        1 <= max_cluster_ctas && max_cluster_ctas <= SPEC_CUDA_MAX_GRID_X
            && 1 <= grid[0] && grid[0] <= SPEC_CUDA_MAX_GRID_X
            && 1 <= grid[1] && grid[1] <= SPEC_CUDA_MAX_GRID_Y
            && 1 <= grid[2] && grid[2] <= SPEC_CUDA_MAX_GRID_Z
            && (!require_grid_z_one || grid[2] == 1)
            && 1 <= block[0] && block[0] <= SPEC_CUDA_MAX_BLOCK_XY
            && 1 <= block[1] && block[1] <= SPEC_CUDA_MAX_BLOCK_XY
            && 1 <= block[2] && block[2] <= SPEC_CUDA_MAX_BLOCK_Z
            && (block[0] as int) * (block[1] as int) * (block[2] as int)
                <= SPEC_CUDA_MAX_BLOCK_THREADS as int
            && (cluster_trivial
                || (cluster[0] >= 1 && cluster[1] >= 1 && cluster[2] >= 1
                    && max_cluster_ctas > 1
                    && (cluster[0] as int) * (cluster[1] as int) * (cluster[2] as int)
                        <= max_cluster_ctas as int
                    && grid[0] % cluster[0] == 0
                    && grid[1] % cluster[1] == 0
                    && grid[2] % cluster[2] == 0))
    }

    pub open spec fn required_gemm_args_spec(flags: u32) -> usize {
        if (flags & SPEC_FLAG_ACCUMULATE_INPLACE) != 0 { 3usize } else { 2usize }
    }

    pub open spec fn valid_gemm_descriptor_arity_and_flags_spec(
        flags: u32,
        expected_args: usize,
        expected_rets: usize,
    ) -> bool {
        (flags & !SPEC_RUNTIME_ALLOWED_FLAGS) == 0
            && expected_args == required_gemm_args_spec(flags)
            && expected_rets == 1usize
    }

    pub open spec fn byte_ranges_disjoint_spec(
        a_addr: int,
        a_bytes: int,
        b_addr: int,
        b_bytes: int,
    ) -> bool {
        a_bytes == 0
            || b_bytes == 0
            || a_addr + a_bytes <= b_addr
            || b_addr + b_bytes <= a_addr
    }

    pub proof fn lemma_byte_ranges_disjoint_no_overlap(
        a_addr: int,
        a_bytes: int,
        b_addr: int,
        b_bytes: int,
        x: int,
    )
        requires
            byte_ranges_disjoint_spec(a_addr, a_bytes, b_addr, b_bytes),
            a_addr <= x && x < a_addr + a_bytes,
        ensures
            !(b_addr <= x && x < b_addr + b_bytes),
    {}

    pub open spec fn valid_gemm_geometry_spec(input: GemmBufferCheckInput) -> bool {
        let donate = (input.flags & SPEC_FLAG_ACCUMULATE_INPLACE) != 0;
        let req_args = required_gemm_args_spec(input.flags);
        valid_gemm_descriptor_arity_and_flags_spec(
            input.flags,
            input.expected_args,
            input.expected_rets,
        )
            && input.n_args == req_args
            && input.n_rets == 1usize
            && input.a_dtype == SPEC_XLA_FFI_DTYPE_BF16
            && input.b_dtype == SPEC_XLA_FFI_DTYPE_BF16
            && input.c_dtype == SPEC_XLA_FFI_DTYPE_BF16
            && input.a_rank == 2
            && input.b_rank == 2
            && input.c_rank == 2
            && input.a_dims[0] >= 0 && input.a_dims[1] >= 0
            && input.b_dims[0] >= 0 && input.b_dims[1] >= 0
            && input.c_dims[0] >= 0 && input.c_dims[1] >= 0
            && input.a_dims[0] == input.c_dims[0]
            && input.b_dims[0] == input.a_dims[1]
            && input.b_dims[1] == input.c_dims[1]
            && (!donate || (input.c_in_present
                && input.c_in_dtype == SPEC_XLA_FFI_DTYPE_BF16
                && input.c_in_rank == 2
                && input.c_in_dims[0] == input.c_dims[0]
                && input.c_in_dims[1] == input.c_dims[1]
                && input.c_in_data_matches_c_out))
    }

    pub open spec fn valid_gemm_buffer_slices_spec(
        geom: VerifiedGemmGeometry,
        a_addr: usize,
        b_addr: usize,
        c_addr: usize,
    ) -> bool {
        let a_len = (geom.m as int) * (geom.k as int);
        let b_len = (geom.k as int) * (geom.n as int);
        let c_len = (geom.m as int) * (geom.n as int);
        let a_bytes = a_len * 2;
        let b_bytes = b_len * 2;
        let c_bytes = c_len * 2;
        geom.m <= usize::MAX as u64
            && geom.n <= usize::MAX as u64
            && geom.k <= usize::MAX as u64
            && geom.lda <= usize::MAX as u64
            && geom.ldb <= usize::MAX as u64
            && geom.ldc <= usize::MAX as u64
            && a_len <= usize::MAX as int
            && b_len <= usize::MAX as int
            && c_len <= usize::MAX as int
            && a_bytes <= isize::MAX as int
            && b_bytes <= isize::MAX as int
            && c_bytes <= isize::MAX as int
            && (a_len == 0 || (a_addr != 0 && a_addr % 2 == 0
                && a_addr as int + a_bytes <= usize::MAX as int))
            && (b_len == 0 || (b_addr != 0 && b_addr % 2 == 0
                && b_addr as int + b_bytes <= usize::MAX as int))
            && (c_len == 0 || (c_addr != 0 && c_addr % 2 == 0
                && c_addr as int + c_bytes <= usize::MAX as int))
            && byte_ranges_disjoint_spec(a_addr as int, a_bytes, c_addr as int, c_bytes)
            && byte_ranges_disjoint_spec(b_addr as int, b_bytes, c_addr as int, c_bytes)
    }
}

/// Single shared launch-geometry validator and `XLA_FFI_LaunchDims` packer for both
/// `LaunchDescriptor::validate_and_pack_geometry` and `handler::validate_launch_dims`.
///
/// Enforces architectural grid/block limits, 2D `grid.z == 1` leaf dimensionality, target cluster
/// support and CTA volume cap (`max_cluster_ctas` derived from `rime_facts::catalog`), exact grid
/// divisibility by cluster dimensions, and `(0, 0, 0)` / `(1, 1, 1)` cluster collapse.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> valid_launch_geometry_spec(
            grid,
            block,
            cluster,
            require_grid_z_one,
            max_cluster_ctas,
        ),
        match ret {
            Ok(p) =>
                p.grid[0] as int == grid[0] as int
                    && p.grid[1] as int == grid[1] as int
                    && p.grid[2] as int == grid[2] as int
                    && p.block[0] as int == block[0] as int
                    && p.block[1] as int == block[1] as int
                    && p.block[2] as int == block[2] as int
                    && ((cluster[0] == 0 && cluster[1] == 0 && cluster[2] == 0)
                        || (cluster[0] == 1 && cluster[1] == 1 && cluster[2] == 1)
                        ==> (p.cluster[0] == 0 && p.cluster[1] == 0 && p.cluster[2] == 0))
                    && (!((cluster[0] == 0 && cluster[1] == 0 && cluster[2] == 0)
                        || (cluster[0] == 1 && cluster[1] == 1 && cluster[2] == 1))
                        ==> (p.cluster[0] as int == cluster[0] as int
                            && p.cluster[1] as int == cluster[1] as int
                            && p.cluster[2] as int == cluster[2] as int
                            && (p.cluster[0] as int) * (p.cluster[1] as int) * (p.cluster[2] as int)
                                <= max_cluster_ctas as int
                            && grid[0] % cluster[0] == 0
                            && grid[1] % cluster[1] == 0
                            && grid[2] % cluster[2] == 0)),
            Err(_) => true,
        },
))]
pub fn validate_and_pack_launch_dims(
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    require_grid_z_one: bool,
    max_cluster_ctas: u32,
) -> Result<PackedLaunchDims, LaunchDimError> {
    if max_cluster_ctas == 0 || max_cluster_ctas > cuda_max_grid_x() {
        return Err(LaunchDimError::UnsupportedTarget);
    }

    let gx = grid[0];
    let gy = grid[1];
    let gz = grid[2];
    if gx == 0 || gx > cuda_max_grid_x() {
        return Err(LaunchDimError::GridX);
    }
    if gy == 0 || gy > cuda_max_grid_y() {
        return Err(LaunchDimError::GridY);
    }
    if gz == 0 || gz > cuda_max_grid_z() {
        return Err(LaunchDimError::GridZ);
    }
    if require_grid_z_one && gz != 1 {
        return Err(LaunchDimError::GridZNotOne);
    }

    let bx = block[0];
    let by = block[1];
    let bz = block[2];
    if bx == 0
        || by == 0
        || bz == 0
        || bx > cuda_max_block_xy()
        || by > cuda_max_block_xy()
        || bz > cuda_max_block_z()
    {
        return Err(LaunchDimError::BlockDim);
    }
    proof! {
        assert((bx as int) * (by as int) <= 1024int * 1024int) by (nonlinear_arith)
            requires 1 <= bx && bx <= 1024, 1 <= by && by <= 1024;
        assert(((bx as int) * (by as int)) * (bz as int) <= 1024int * 1024int * 64int) by (nonlinear_arith)
            requires 1 <= bx && bx <= 1024, 1 <= by && by <= 1024, 1 <= bz && bz <= 64;
    }
    let threads_xy = bx * by;
    let threads = threads_xy * bz;
    if threads > cuda_max_block_threads() {
        return Err(LaunchDimError::BlockThreads);
    }

    let cx = cluster[0];
    let cy = cluster[1];
    let cz = cluster[2];
    let cluster_trivial =
        (cx == 0 && cy == 0 && cz == 0) || (cx == 1 && cy == 1 && cz == 1);
    let packed_cluster = if cluster_trivial {
        [0i32, 0i32, 0i32]
    } else {
        if cx == 0 || cy == 0 || cz == 0 {
            return Err(LaunchDimError::ClusterPartialZero);
        }
        if max_cluster_ctas <= 1 {
            return Err(LaunchDimError::ClusterUnsupportedOnTarget);
        }
        if cx > max_cluster_ctas || cy > max_cluster_ctas || cz > max_cluster_ctas {
            proof! {
                assert((cx as int) * (cy as int) * (cz as int) > max_cluster_ctas as int) by (nonlinear_arith)
                    requires
                        cx >= 1 && cy >= 1 && cz >= 1,
                        cx > max_cluster_ctas || cy > max_cluster_ctas || cz > max_cluster_ctas;
            }
            return Err(LaunchDimError::ClusterLimitExceeded);
        }
        let max_u64 = max_cluster_ctas as u64;
        proof! {
            assert(1 <= (cx as int) * (cy as int)
                && (cx as int) * (cy as int) <= (SPEC_CUDA_MAX_GRID_X as int) * (SPEC_CUDA_MAX_GRID_X as int))
                by (nonlinear_arith)
                requires 1 <= cx && cx <= SPEC_CUDA_MAX_GRID_X, 1 <= cy && cy <= SPEC_CUDA_MAX_GRID_X;
        }
        let cxy: u64 = (cx as u64) * (cy as u64);
        if cxy > max_u64 {
            proof! {
                assert((cx as int) * (cy as int) * (cz as int) > max_cluster_ctas as int) by (nonlinear_arith)
                    requires
                        (cx as int) * (cy as int) > max_cluster_ctas as int,
                        cz >= 1;
            }
            return Err(LaunchDimError::ClusterLimitExceeded);
        }
        proof! {
            assert(1 <= (cxy as int) * (cz as int)
                && (cxy as int) * (cz as int) <= (SPEC_CUDA_MAX_GRID_X as int) * (SPEC_CUDA_MAX_GRID_X as int)
                && (cxy as int) * (cz as int) == (cx as int) * (cy as int) * (cz as int))
                by (nonlinear_arith)
                requires
                    1 <= cxy && cxy <= SPEC_CUDA_MAX_GRID_X as u64,
                    cxy as int == (cx as int) * (cy as int),
                    1 <= cz && cz <= SPEC_CUDA_MAX_GRID_X;
        }
        let cxyz: u64 = cxy * (cz as u64);
        if cxyz > max_u64 {
            return Err(LaunchDimError::ClusterLimitExceeded);
        }
        // Verus models `%` directly and its bundled rustc predates stabilized `u32::is_multiple_of`.
        #[allow(clippy::manual_is_multiple_of)]
        if gx % cx != 0 || gy % cy != 0 || gz % cz != 0 {
            return Err(LaunchDimError::GridNotDivisibleByCluster);
        }
        [cx as i32, cy as i32, cz as i32]
    };

    Ok(PackedLaunchDims {
        grid: [gx as i32, gy as i32, gz as i32],
        block: [bx as i32, by as i32, bz as i32],
        cluster: packed_cluster,
    })
}

/// Validates runtime leaf flag bits and derives exact required input arity (`2` without
/// `FLAG_ACCUMULATE_INPLACE`, `3` with it; output arity is always `1`), rejecting unknown or
/// specialized-only flag bits and ignored extra operands.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> valid_gemm_descriptor_arity_and_flags_spec(
            flags,
            expected_args,
            expected_rets,
        ),
        match ret {
            Ok(req_args) => req_args == required_gemm_args_spec(flags),
            Err(_) => true,
        },
))]
pub fn validate_gemm_descriptor_arity_and_flags(
    flags: u32,
    expected_args: usize,
    expected_rets: usize,
) -> Result<usize, GemmAbiError> {
    if (flags & !runtime_allowed_flags()) != 0 {
        return Err(GemmAbiError::UnsupportedFlags);
    }
    let required_args = if (flags & flag_accumulate_inplace()) != 0 {
        3usize
    } else {
        2usize
    };
    if expected_args != required_args || expected_rets != 1usize {
        return Err(GemmAbiError::ArityMismatch);
    }
    Ok(required_args)
}

/// Validates BF16 GEMM runtime flags, exact flag-derived arity, dtypes, ranks, 64-bit matrix
/// dimensions, donated operand shape/dtype/aliasing, and computes exact 64-bit leading dimensions
/// (`lda`, `ldb`, `ldc`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> valid_gemm_geometry_spec(*input),
        match ret {
            Ok(g) => {
                let trans_a = (input.flags & SPEC_FLAG_TRANSPOSE_A) != 0;
                let trans_b = (input.flags & SPEC_FLAG_TRANSPOSE_B) != 0;
                g.m as int == input.c_dims[0] as int
                    && g.n as int == input.c_dims[1] as int
                    && g.k as int == input.a_dims[1] as int
                    && g.lda == (if trans_a { g.m } else { g.k })
                    && g.ldb == (if trans_b { g.k } else { g.n })
                    && g.ldc == g.n
                    && g.flags == input.flags
            }
            Err(_) => true,
        },
))]
pub fn validate_gemm_geometry(input: &GemmBufferCheckInput) -> Result<VerifiedGemmGeometry, GemmAbiError> {
    let required_args = validate_gemm_descriptor_arity_and_flags(
        input.flags,
        input.expected_args,
        input.expected_rets,
    )?;
    if input.n_args != required_args || input.n_rets != 1usize {
        return Err(GemmAbiError::ArityMismatch);
    }
    if input.a_dtype != xla_ffi_dtype_bf16()
        || input.b_dtype != xla_ffi_dtype_bf16()
        || input.c_dtype != xla_ffi_dtype_bf16()
    {
        return Err(GemmAbiError::InvalidDtype);
    }
    if input.a_rank != 2 || input.b_rank != 2 || input.c_rank != 2 {
        return Err(GemmAbiError::InvalidRank);
    }
    if input.a_dims[0] < 0
        || input.a_dims[1] < 0
        || input.b_dims[0] < 0
        || input.b_dims[1] < 0
        || input.c_dims[0] < 0
        || input.c_dims[1] < 0
    {
        return Err(GemmAbiError::NegativeDim);
    }

    let a_m = input.a_dims[0] as u64;
    let a_k = input.a_dims[1] as u64;
    let b_k = input.b_dims[0] as u64;
    let b_n = input.b_dims[1] as u64;
    let m = input.c_dims[0] as u64;
    let n = input.c_dims[1] as u64;
    let k = a_k;

    if a_m != m || b_k != k || b_n != n {
        return Err(GemmAbiError::ShapeMismatch);
    }

    let donate = (input.flags & flag_accumulate_inplace()) != 0;
    if donate {
        if !input.c_in_present {
            return Err(GemmAbiError::MissingDonatedOperand);
        }
        if input.c_in_dtype != xla_ffi_dtype_bf16()
            || input.c_in_rank != 2
            || input.c_in_dims[0] != input.c_dims[0]
            || input.c_in_dims[1] != input.c_dims[1]
        {
            return Err(GemmAbiError::DonatedMetadataMismatch);
        }
        if !input.c_in_data_matches_c_out {
            return Err(GemmAbiError::DonatedNotAliased);
        }
    }

    let trans_a = (input.flags & flag_transpose_a()) != 0;
    let trans_b = (input.flags & flag_transpose_b()) != 0;
    let lda = if trans_a { m } else { k };
    let ldb = if trans_b { k } else { n };
    let ldc = n;

    Ok(VerifiedGemmGeometry {
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        flags: input.flags,
    })
}

/// Checks non-wrapping byte-range disjointness of `[a_addr, a_addr + a_bytes)` and
/// `[b_addr, b_addr + b_bytes)` (empty ranges are vacuously disjoint).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    requires
        a_addr as int + a_bytes as int <= usize::MAX as int,
        b_addr as int + b_bytes as int <= usize::MAX as int,
    ensures
        ret <==> byte_ranges_disjoint_spec(a_addr as int, a_bytes as int, b_addr as int, b_bytes as int),
))]
pub fn ranges_disjoint(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return true;
    }
    let a_end = a_addr + a_bytes;
    let b_end = b_addr + b_bytes;
    a_end <= b_addr || b_end <= a_addr
}

/// Shared CUDA & CPU BF16 GEMM buffer validator proving element/byte bounds (`<= isize::MAX`),
/// 2-byte alignment, non-nullness for non-empty buffers, address-space non-wraparound, and strict
/// byte-range disjointness between writable output `C` and inputs `A`/`B` (while permitting
/// zero-length null buffers and the separately verified `C_in == C_out` donation alias).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> valid_gemm_buffer_slices_spec(*geom, a_addr, b_addr, c_addr),
        match ret {
            Ok(plan) => {
                let a_bytes = plan.a_len as int * 2;
                let b_bytes = plan.b_len as int * 2;
                let c_bytes = plan.c_len as int * 2;
                plan.m as int == geom.m as int
                    && plan.n as int == geom.n as int
                    && plan.k as int == geom.k as int
                    && plan.lda as int == geom.lda as int
                    && plan.ldb as int == geom.ldb as int
                    && plan.ldc as int == geom.ldc as int
                    && plan.a_len as int == plan.m as int * plan.k as int
                    && plan.b_len as int == plan.k as int * plan.n as int
                    && plan.c_len as int == plan.m as int * plan.n as int
                    && a_bytes <= isize::MAX as int
                    && b_bytes <= isize::MAX as int
                    && c_bytes <= isize::MAX as int
                    && (plan.a_len == 0 || (a_addr != 0 && a_addr % 2 == 0
                        && a_addr as int + a_bytes <= usize::MAX as int))
                    && (plan.b_len == 0 || (b_addr != 0 && b_addr % 2 == 0
                        && b_addr as int + b_bytes <= usize::MAX as int))
                    && (plan.c_len == 0 || (c_addr != 0 && c_addr % 2 == 0
                        && c_addr as int + c_bytes <= usize::MAX as int))
                    && byte_ranges_disjoint_spec(a_addr as int, a_bytes, c_addr as int, c_bytes)
                    && byte_ranges_disjoint_spec(b_addr as int, b_bytes, c_addr as int, c_bytes)
            }
            Err(_) => true,
        },
))]
pub fn validate_gemm_buffer_slices(
    geom: &VerifiedGemmGeometry,
    a_addr: usize,
    b_addr: usize,
    c_addr: usize,
) -> Result<GemmBufferSlicePlan, GemmAbiError> {
    let max_usize_u64 = usize::MAX as u64;
    if geom.m > max_usize_u64
        || geom.n > max_usize_u64
        || geom.k > max_usize_u64
        || geom.lda > max_usize_u64
        || geom.ldb > max_usize_u64
        || geom.ldc > max_usize_u64
    {
        return Err(GemmAbiError::DimExceedsUsize);
    }
    let m = geom.m as usize;
    let n = geom.n as usize;
    let k = geom.k as usize;
    let lda = geom.lda as usize;
    let ldb = geom.ldb as usize;
    let ldc = geom.ldc as usize;

    let Some(a_len) = m.checked_mul(k) else {
        return Err(GemmAbiError::ElementCountOverflow);
    };
    let Some(b_len) = k.checked_mul(n) else {
        return Err(GemmAbiError::ElementCountOverflow);
    };
    let Some(c_len) = m.checked_mul(n) else {
        return Err(GemmAbiError::ElementCountOverflow);
    };

    let max_isize = isize::MAX as usize;
    let Some(a_bytes) = a_len.checked_mul(2) else {
        return Err(GemmAbiError::ByteLengthOverflow);
    };
    let Some(b_bytes) = b_len.checked_mul(2) else {
        return Err(GemmAbiError::ByteLengthOverflow);
    };
    let Some(c_bytes) = c_len.checked_mul(2) else {
        return Err(GemmAbiError::ByteLengthOverflow);
    };
    if a_bytes > max_isize || b_bytes > max_isize || c_bytes > max_isize {
        return Err(GemmAbiError::ByteLengthOverflow);
    }

    if (a_len > 0 && a_addr == 0) || (b_len > 0 && b_addr == 0) || (c_len > 0 && c_addr == 0) {
        return Err(GemmAbiError::NullNonEmptyBuffer);
    }
    // Verus models integer remainder `% 2` directly; `usize::is_multiple_of` is not in Verus's vstd.
    #[allow(clippy::manual_is_multiple_of)]
    if (a_len > 0 && a_addr % 2 != 0)
        || (b_len > 0 && b_addr % 2 != 0)
        || (c_len > 0 && c_addr % 2 != 0)
    {
        return Err(GemmAbiError::UnalignedBuffer);
    }
    if (a_len > 0 && a_addr.checked_add(a_bytes).is_none())
        || (b_len > 0 && b_addr.checked_add(b_bytes).is_none())
        || (c_len > 0 && c_addr.checked_add(c_bytes).is_none())
    {
        return Err(GemmAbiError::AddressWraparound);
    }

    if !ranges_disjoint(a_addr, a_bytes, c_addr, c_bytes)
        || !ranges_disjoint(b_addr, b_bytes, c_addr, c_bytes)
    {
        return Err(GemmAbiError::AliasedInputOutput);
    }

    Ok(GemmBufferSlicePlan {
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        a_len,
        b_len,
        c_len,
    })
}

/// Overflow-free, in-bounds element index into `A` (`m x k` row-major or `k x m` transposed).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    requires
        row < m,
        kk < k,
        (m as int) * (k as int) <= usize::MAX as int,
    ensures
        (ret as int) < (m as int) * (k as int),
        ret as int == (if trans_a { (kk as int) * (m as int) + (row as int) }
                       else { (row as int) * (k as int) + (kk as int) }),
))]
#[inline]
pub fn gemm_a_index(row: usize, kk: usize, m: usize, k: usize, trans_a: bool) -> usize {
    if trans_a {
        proof! {
            assert((kk as int) * (m as int) <= ((k - 1) as int) * (m as int)) by (nonlinear_arith)
                requires kk < k, m > 0;
            assert(((k - 1) as int) * (m as int) + (row as int) < (k as int) * (m as int)) by (nonlinear_arith)
                requires row < m, k > 0;
        }
        kk * m + row
    } else {
        proof! {
            assert((row as int) * (k as int) <= ((m - 1) as int) * (k as int)) by (nonlinear_arith)
                requires row < m, k > 0;
            assert(((m - 1) as int) * (k as int) + (kk as int) < (m as int) * (k as int)) by (nonlinear_arith)
                requires kk < k, m > 0;
        }
        row * k + kk
    }
}

/// Overflow-free, in-bounds element index into `B` (`k x n` row-major or `n x k` transposed).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    requires
        kk < k,
        col < n,
        (k as int) * (n as int) <= usize::MAX as int,
    ensures
        (ret as int) < (k as int) * (n as int),
        ret as int == (if trans_b { (col as int) * (k as int) + (kk as int) }
                       else { (kk as int) * (n as int) + (col as int) }),
))]
#[inline]
pub fn gemm_b_index(kk: usize, col: usize, k: usize, n: usize, trans_b: bool) -> usize {
    if trans_b {
        proof! {
            assert((col as int) * (k as int) <= ((n - 1) as int) * (k as int)) by (nonlinear_arith)
                requires col < n, k > 0;
            assert(((n - 1) as int) * (k as int) + (kk as int) < (n as int) * (k as int)) by (nonlinear_arith)
                requires kk < k, n > 0;
        }
        col * k + kk
    } else {
        proof! {
            assert((kk as int) * (n as int) <= ((k - 1) as int) * (n as int)) by (nonlinear_arith)
                requires kk < k, n > 0;
            assert(((k - 1) as int) * (n as int) + (col as int) < (k as int) * (n as int)) by (nonlinear_arith)
                requires col < n, k > 0;
        }
        kk * n + col
    }
}

/// Overflow-free, in-bounds element index into row-major `C` (`m x n`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    requires
        row < _m,
        col < n,
        (_m as int) * (n as int) <= usize::MAX as int,
    ensures
        (ret as int) < (_m as int) * (n as int),
        ret as int == (row as int) * (n as int) + (col as int),
))]
#[inline]
pub fn gemm_c_index(row: usize, col: usize, _m: usize, n: usize) -> usize {
    proof! {
        assert((row as int) * (n as int) <= ((_m - 1) as int) * (n as int)) by (nonlinear_arith)
            requires row < _m, n > 0;
        assert(((_m - 1) as int) * (n as int) + (col as int) < (_m as int) * (n as int)) by (nonlinear_arith)
            requires col < n, _m > 0;
    }
    row * n + col
}

/// Classifies an XLA FFI `RECORD` action tag, rejecting unknown values instead of falling into
/// `UPDATE`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok(RecordActionKind::Create) => action == SPEC_XLA_FFI_RECORD_ACTION_CREATE,
            Ok(RecordActionKind::Update) => action == SPEC_XLA_FFI_RECORD_ACTION_UPDATE,
            Err(_) => action != SPEC_XLA_FFI_RECORD_ACTION_CREATE
                && action != SPEC_XLA_FFI_RECORD_ACTION_UPDATE,
        },
))]
pub fn validate_record_action(action: i32) -> Result<RecordActionKind, RecordAbiError> {
    if action == xla_ffi_record_action_create() {
        Ok(RecordActionKind::Create)
    } else if action == xla_ffi_record_action_update() {
        Ok(RecordActionKind::Update)
    } else {
        Err(RecordAbiError)
    }
}

/// Enforces the single-command `RECORD` site lifecycle on `XLA_FFI_RECORD_ACTION_CREATE`:
/// requires an empty per-site `commands` table (`current_count == 0`, `max_commands >= 1`) and
/// a valid pointer byte extent `(slot_idx + 1) * cmd_ptr_size <= isize::MAX`, writing slot `0`
/// and advancing the recorded count to `1`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> (has_commands && has_num_commands
            && current_count == 0
            && max_commands >= 1
            && 0 < cmd_ptr_size
            && cmd_ptr_size <= isize::MAX as usize),
        match ret {
            Ok((slot_idx, next_count)) =>
                slot_idx == 0usize
                    && next_count == 1i64
                    && next_count <= max_commands
                    && (slot_idx as int + 1) * (cmd_ptr_size as int) <= isize::MAX as int,
            Err(_) => true,
        },
))]
pub fn validate_record_create_slot(
    has_commands: bool,
    has_num_commands: bool,
    current_count: i64,
    max_commands: i64,
    cmd_ptr_size: usize,
) -> Result<(usize, i64), RecordAbiError> {
    if !has_commands || !has_num_commands {
        return Err(RecordAbiError);
    }
    if current_count != 0 || max_commands < 1 {
        return Err(RecordAbiError);
    }
    if cmd_ptr_size == 0 || cmd_ptr_size > isize::MAX as usize {
        return Err(RecordAbiError);
    }
    proof! {
        assert((0usize as int + 1) * (cmd_ptr_size as int) == cmd_ptr_size as int) by (nonlinear_arith);
    }
    Ok((0usize, 1i64))
}

/// Enforces the paired single-command `RECORD` site lifecycle on `XLA_FFI_RECORD_ACTION_UPDATE`:
/// requires exactly one previously recorded command (`current_count == 1`, `max_commands >= 1`)
/// and a valid pointer byte extent `(slot_idx + 1) * cmd_ptr_size <= isize::MAX`, returning the
/// exact slot (`0`) populated by [`validate_record_create_slot`].
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> (has_commands && has_num_commands
            && current_count == 1
            && max_commands >= 1
            && 0 < cmd_ptr_size
            && cmd_ptr_size <= isize::MAX as usize),
        match ret {
            Ok(slot_idx) =>
                slot_idx == 0usize
                    && (slot_idx as int) < (current_count as int)
                    && (slot_idx as int + 1) * (cmd_ptr_size as int) <= isize::MAX as int,
            Err(_) => true,
        },
))]
pub fn validate_record_update_slot(
    has_commands: bool,
    has_num_commands: bool,
    current_count: i64,
    max_commands: i64,
    cmd_ptr_size: usize,
) -> Result<usize, RecordAbiError> {
    if !has_commands || !has_num_commands {
        return Err(RecordAbiError);
    }
    if current_count != 1 || max_commands < 1 {
        return Err(RecordAbiError);
    }
    if cmd_ptr_size == 0 || cmd_ptr_size > isize::MAX as usize {
        return Err(RecordAbiError);
    }
    proof! {
        assert((0usize as int + 1) * (cmd_ptr_size as int) == cmd_ptr_size as int) by (nonlinear_arith);
    }
    Ok(0usize)
}

/// Exact major.minor version pin check for experimental XLA FFI extensions (`KernelRegistry` 0.6,
/// `Record` 0.7).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> (actual_major == expected_major && actual_minor == expected_minor),
))]
pub fn check_extension_version(
    actual_major: i32,
    actual_minor: i32,
    expected_major: i32,
    expected_minor: i32,
) -> Result<(), ExtensionVersionMismatch> {
    if actual_major == expected_major && actual_minor == expected_minor {
        Ok(())
    } else {
        Err(ExtensionVersionMismatch)
    }
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub spec const SPEC_TMA_MAX_RANK: u32 = 5;
    pub spec const SPEC_TMA_MAX_BOX_DIM: u32 = 256;
    pub spec const SPEC_TMA_MAX_ELEMENT_STRIDE: u32 = 8;
    pub spec const SPEC_TMA_MAX_GLOBAL_DIM: u64 = 4_294_967_296;
    pub spec const SPEC_TMA_MAX_STRIDE_BYTES: u64 = 1_099_511_627_776;

    pub open spec fn valid_tma_raw_encode_spec(
        rank: u32,
        global_addr: u64,
        req_align: u64,
        global_dims: [u64; 5],
        global_strides: [u64; 4],
        box_dims: [u32; 5],
        elem_strides: [u32; 5],
    ) -> bool {
        1 <= rank && rank <= SPEC_TMA_MAX_RANK
            && req_align >= 16
            && global_addr != 0
            && global_addr % req_align == 0
            && (forall|d: int| 0 <= d < rank as int ==> (
                1 <= global_dims[d] && global_dims[d] <= SPEC_TMA_MAX_GLOBAL_DIM
                    && 1 <= box_dims[d] && box_dims[d] <= SPEC_TMA_MAX_BOX_DIM
                    && 1 <= elem_strides[d] && elem_strides[d] <= SPEC_TMA_MAX_ELEMENT_STRIDE
            ))
            && (forall|s: int| 0 <= s < (rank as int) - 1 ==> (
                1 <= global_strides[s] && global_strides[s] < SPEC_TMA_MAX_STRIDE_BYTES
                    && global_strides[s] % req_align == 0
            ))
    }

    pub open spec fn valid_ffi_buffer_dims_spec(
        actual_rank: i64,
        expected_rank: u8,
        actual_dims: Seq<i64>,
        expected_dims: Seq<u64>,
    ) -> bool {
        actual_rank == expected_rank as i64
            && actual_dims.len() == expected_rank as nat
            && expected_dims.len() >= expected_rank as nat
            && (forall|d: int| 0 <= d < expected_rank as int ==> (
                actual_dims[d] >= 0 && (actual_dims[d] as u64) == expected_dims[d]
            ))
    }
}

/// Final Verus-verified raw array/alignment guard immediately before `unsafe cuTensorMapEncodeTiled`:
/// guarantees rank `1..=5`, aligned non-null global pointer, valid active global/box/element dims,
/// and 16B/32B-aligned active 40-bit global strides.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret <==> valid_tma_raw_encode_spec(
            rank,
            global_addr,
            req_align,
            *global_dims,
            *global_strides,
            *box_dims,
            *elem_strides,
        ),
))]
pub fn validate_tma_raw_encode_bounds(
    rank: u32,
    global_addr: u64,
    req_align: u64,
    global_dims: &[u64; 5],
    global_strides: &[u64; 4],
    box_dims: &[u32; 5],
    elem_strides: &[u32; 5],
) -> bool {
    if rank == 0 || rank > 5 || req_align < 16 || global_addr == 0 || global_addr % req_align != 0 {
        return false;
    }
    let r = rank as usize;
    let mut d: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            d <= r,
            1 <= r && r <= 5,
            r == rank as usize,
            forall|k: int| 0 <= k < d as int ==> (
                1 <= global_dims[k] && global_dims[k] <= SPEC_TMA_MAX_GLOBAL_DIM
                    && 1 <= box_dims[k] && box_dims[k] <= SPEC_TMA_MAX_BOX_DIM
                    && 1 <= elem_strides[k] && elem_strides[k] <= SPEC_TMA_MAX_ELEMENT_STRIDE
            ),
        decreases r - d,
    ))]
    while d < r {
        let g = global_dims[d];
        let b = box_dims[d];
        let e = elem_strides[d];
        if g == 0 || g > 4_294_967_296u64 || b == 0 || b > 256 || e == 0 || e > 8 {
            return false;
        }
        d += 1;
    }
    let n_strides = r - 1;
    let mut s: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            s <= n_strides,
            n_strides == r - 1,
            1 <= r && r <= 5,
            r == rank as usize,
            req_align >= 16,
            forall|k: int| 0 <= k < s as int ==> (
                1 <= global_strides[k] && global_strides[k] < SPEC_TMA_MAX_STRIDE_BYTES
                    && global_strides[k] % req_align == 0
            ),
        decreases n_strides - s,
    ))]
    while s < n_strides {
        let st = global_strides[s];
        if st == 0 || st >= 1_099_511_627_776u64 || st % req_align != 0 {
            return false;
        }
        s += 1;
    }
    true
}

/// Validates XLA FFI `CallFrame` arg/ret counts (rejecting negative `i64` counts rather than
/// clamping), contract slice lengths, non-null pointer tables for non-empty arrays, and
/// `isize::MAX` pointer-table byte extents before dereferencing `args.args.add(i)` / `rets.rets.add(i)`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some((na, nr)) => {
                args_size >= 0 && rets_size >= 0
                    && na == expected_args && nr == expected_rets
                    && na as i64 == args_size && nr as i64 == rets_size
                    && na == arg_contracts_len && nr == ret_contracts_len
                    && (na == 0 || args_ptr_nonnull)
                    && (nr == 0 || rets_ptr_nonnull)
                    && ptr_size > 0
                    && (na as int) * (ptr_size as int) <= isize::MAX as int
                    && (nr as int) * (ptr_size as int) <= isize::MAX as int
            }
            None => true,
        },
))]
#[allow(clippy::too_many_arguments)]
pub fn validate_ffi_callframe_arity_and_tables(
    args_size: i64,
    rets_size: i64,
    expected_args: usize,
    expected_rets: usize,
    arg_contracts_len: usize,
    ret_contracts_len: usize,
    args_ptr_nonnull: bool,
    rets_ptr_nonnull: bool,
    ptr_size: usize,
) -> Option<(usize, usize)> {
    if args_size < 0 || rets_size < 0 || ptr_size == 0 {
        return None;
    }
    if expected_args > i64::MAX as usize || expected_rets > i64::MAX as usize {
        return None;
    }
    if args_size != expected_args as i64 || rets_size != expected_rets as i64 {
        return None;
    }
    if arg_contracts_len != expected_args || ret_contracts_len != expected_rets {
        return None;
    }
    if (expected_args > 0 && !args_ptr_nonnull) || (expected_rets > 0 && !rets_ptr_nonnull) {
        return None;
    }
    let max_entries = (isize::MAX as usize) / ptr_size;
    if expected_args > max_entries || expected_rets > max_entries {
        return None;
    }
    proof! {
        assert((expected_args as int) * (ptr_size as int) <= isize::MAX as int) by (nonlinear_arith)
            requires
                ptr_size > 0,
                max_entries == (isize::MAX as usize) / ptr_size,
                expected_args <= max_entries;
        assert((expected_rets as int) * (ptr_size as int) <= isize::MAX as int) by (nonlinear_arith)
            requires
                ptr_size > 0,
                max_entries == (isize::MAX as usize) / ptr_size,
                expected_rets <= max_entries;
    }
    Some((expected_args, expected_rets))
}

/// Validates runtime `XLA_FFI_Buffer` rank and non-negative dimensions against a `BufferContract`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret <==> valid_ffi_buffer_dims_spec(actual_rank, expected_rank, actual_dims@, expected_dims@),
))]
pub fn validate_ffi_buffer_contract_dims(
    actual_rank: i64,
    expected_rank: u8,
    actual_dims: &[i64],
    expected_dims: &[u64],
) -> bool {
    let rank = expected_rank as usize;
    if actual_rank != expected_rank as i64 || actual_dims.len() != rank || expected_dims.len() < rank {
        return false;
    }
    let mut d: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            d <= rank,
            rank == expected_rank as usize,
            actual_dims@.len() == rank,
            expected_dims@.len() >= rank,
            forall|k: int| 0 <= k < d as int ==> (
                actual_dims@[k] >= 0 && (actual_dims@[k] as u64) == expected_dims@[k]
            ),
        decreases rank - d,
    ))]
    while d < rank {
        let actual = actual_dims[d];
        if actual < 0 || (actual as u64) != expected_dims[d] {
            proof! {
                assert(0 <= d as int && (d as int) < expected_rank as int);
                assert(!(actual_dims@[d as int] >= 0 && (actual_dims@[d as int] as u64) == expected_dims@[d as int]));
            }
            return false;
        }
        proof! {
            assert forall|k: int| 0 <= k < (d as int) + 1
                implies actual_dims@[k] >= 0 && (actual_dims@[k] as u64) == expected_dims@[k]
            by {
                if k == d as int {
                    assert(actual_dims@[d as int] == actual);
                }
            };
        }
        d += 1;
    }
    proof! {
        assert(d == rank && rank == expected_rank as usize);
        assert forall|k: int| 0 <= k < expected_rank as int
            implies actual_dims@[k] >= 0 && (actual_dims@[k] as u64) == expected_dims@[k]
        by {
            assert(0 <= k && k < d as int);
        };
    }
    true
}
