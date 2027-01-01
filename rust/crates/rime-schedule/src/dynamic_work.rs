//! The 4 KiB (`#[repr(C, align(64))]`) header a step's graph reads its shape from: trip counts, early exit, branch and
//! active tiles, which the host patches before a replay instead of setting nodes or building a graph per shape. Its
//! layout is an ABI shared by `rime-ptx` kernels and `rime-runtime`.

#![forbid(unsafe_code)]`).
//!
//! Single source of truth for the fixed-address 4 KiB (`#[repr(C, align(64))]`) mapped/pinned
//! device state header shared by `rime-schedule`, `rime-ptx` (`TiledProgram` persistent kernels),
//! `rime-runtime` (`Graph` `<1 us` in-place replay patching and `WHILE`/`IF`/`SWITCH` conditionals),
//! and `rime-pjrt`.
//!
//! On replay with unchanged tensor addresses, the host updates ONLY this header (direct mapped
//! write when idle or stream-ordered copy when a prior replay is in-flight) with zero
//! `cuGraphExecNodeSetParams` calls and zero per-shape graph duplication.

#![forbid(unsafe_code)]

/// Wire/ABI version of [`DynamicWorkHeader`].
pub const DYNAMIC_WORK_HEADER_VERSION: u32 = 1;

/// Exact byte size of [`DynamicWorkHeader`] (one 4 KiB OS page, 64 cache lines).
pub const DYNAMIC_WORK_HEADER_BYTES: usize = 4096;

/// Maximum per-row KV descriptors carried inline in [`DynamicWorkHeader`] (covers C256 decode).
pub const DYNAMIC_WORK_MAX_ROWS: usize = 256;

/// Maximum per-stage dynamic tile-bound slots carried inline in [`DynamicWorkHeader`].
pub const DYNAMIC_WORK_MAX_STAGES: usize = 64;

/// Maximum general auxiliary `u32` metadata slots carried inline in [`DynamicWorkHeader`].
pub const DYNAMIC_WORK_MAX_AUX: usize = 160;

/// Bit flags in [`DynamicWorkHeader::flags`].
pub const DYN_FLAG_ACTIVE: u32 = 1 << 0;
pub const DYN_FLAG_EARLY_EXIT_ENABLED: u32 = 1 << 1;
pub const DYN_FLAG_DECODE_MODE: u32 = 1 << 2;

/// Canonical byte offsets into [`DynamicWorkHeader`] for PTX `ld.global.u32 [%rd_hdr + OFF_*]`
/// and CUDA Graph conditional/counter views.
pub const OFF_VERSION: u32 = 0;
pub const OFF_FLAGS: u32 = 4;
pub const OFF_STEP_SEQ: u32 = 8;
pub const OFF_ACTIVE_ROWS: u32 = 16;
pub const OFF_NUM_TILES_X: u32 = 20;
pub const OFF_NUM_TILES_Y: u32 = 24;
pub const OFF_NUM_TILES_Z: u32 = 28;
pub const OFF_DECODE_STEPS: u32 = 32;
pub const OFF_LOOP_PASSES: u32 = 36;
pub const OFF_EARLY_EXIT_MASK: u32 = 40;
pub const OFF_BRANCH_SELECTOR: u32 = 44;
pub const OFF_MOE_ACTIVE_TOKENS: u32 = 48;
pub const OFF_MOE_ACTIVE_EXPERTS: u32 = 52;
pub const OFF_KV_ACTIVE_SLOTS: u32 = 56;
pub const OFF_DECODE_ITER: u32 = 64;
pub const OFF_LOOP_ITER: u32 = 68;
pub const OFF_EARLY_EXIT_FLAG: u32 = 72;
pub const OFF_ROW_KV_READS: u32 = 128;
pub const OFF_ROW_KV_STARTS: u32 = 1152;
pub const OFF_ROW_KV_PAGE_OFFSETS: u32 = 2176;
pub const OFF_STAGE_NUM_TILES: u32 = 3200;
pub const OFF_AUX_U32: u32 = 3456;

/// Fixed-address 4 KiB mapped/pinned dynamic state header read by persistent `TiledProgram`
/// kernels and CUDA Graph `WHILE`/`IF`/`SWITCH` conditionals.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicWorkHeader {
    // --- Cache line 0 (0..64): global dynamic shape & control state ---
    pub version: u32,
    pub flags: u32,
    pub step_seq: u64,
    pub active_rows: u32,
    pub num_tiles_x: u32,
    pub num_tiles_y: u32,
    pub num_tiles_z: u32,
    pub decode_steps: u32,
    pub loop_passes: u32,
    pub early_exit_mask: u32,
    pub branch_selector: u32,
    pub moe_active_tokens: u32,
    pub moe_active_experts: u32,
    pub kv_active_slots: u32,
    pub reserved0: u32,

    // --- Cache line 1 (64..128): device-updated loop/early-exit scratch ---
    pub decode_iter: u32,
    pub loop_iter: u32,
    pub early_exit_flag: u32,
    pub reserved_cl1: [u32; 13],

    // --- Cache lines 2..50 (128..3200): per-row KV descriptors (C256) ---
    pub row_kv_reads: [u32; DYNAMIC_WORK_MAX_ROWS],
    pub row_kv_starts: [u32; DYNAMIC_WORK_MAX_ROWS],
    pub row_kv_page_offsets: [u32; DYNAMIC_WORK_MAX_ROWS],

    // --- Cache lines 50..54 (3200..3456): per-stage dynamic CTA grid limits ---
    pub stage_num_tiles: [u32; DYNAMIC_WORK_MAX_STAGES],

    // --- Cache lines 54..64 (3456..4096): auxiliary per-step u32 metadata ---
    pub aux_u32: [u32; DYNAMIC_WORK_MAX_AUX],
}

impl Default for DynamicWorkHeader {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicWorkHeader {
    /// Zero-initialized header with [`DYNAMIC_WORK_HEADER_VERSION`] set.
    pub const fn new() -> Self {
        Self {
            version: DYNAMIC_WORK_HEADER_VERSION,
            flags: DYN_FLAG_ACTIVE,
            step_seq: 0,
            active_rows: 0,
            num_tiles_x: 0,
            num_tiles_y: 0,
            num_tiles_z: 0,
            decode_steps: 1,
            loop_passes: 1,
            early_exit_mask: 0,
            branch_selector: 0,
            moe_active_tokens: 0,
            moe_active_experts: 0,
            kv_active_slots: 0,
            reserved0: 0,
            decode_iter: 0,
            loop_iter: 0,
            early_exit_flag: 0,
            reserved_cl1: [0; 13],
            row_kv_reads: [0; DYNAMIC_WORK_MAX_ROWS],
            row_kv_starts: [0; DYNAMIC_WORK_MAX_ROWS],
            row_kv_page_offsets: [0; DYNAMIC_WORK_MAX_ROWS],
            stage_num_tiles: [0; DYNAMIC_WORK_MAX_STAGES],
            aux_u32: [0; DYNAMIC_WORK_MAX_AUX],
        }
    }

    /// Byte offset of `stage_num_tiles[slot]` when `slot < DYNAMIC_WORK_MAX_STAGES`.
    pub const fn stage_tiles_offset(slot: u8) -> Option<u32> {
        if (slot as usize) < DYNAMIC_WORK_MAX_STAGES {
            Some(OFF_STAGE_NUM_TILES + (slot as u32) * 4)
        } else {
            None
        }
    }

    /// Validates header version and active row/slot bounds before GPU consumption.
    pub const fn validate(&self) -> bool {
        self.version == DYNAMIC_WORK_HEADER_VERSION
            && (self.kv_active_slots as usize) <= DYNAMIC_WORK_MAX_ROWS
    }

    /// Serializes the 4 KiB header in little-endian layout matching the compile-time ABI offsets.
    pub fn to_le_bytes(&self) -> [u8; DYNAMIC_WORK_HEADER_BYTES] {
        let mut out = [0u8; DYNAMIC_WORK_HEADER_BYTES];
        let mut cursor = 0usize;
        let mut put_u32 = |v: u32| {
            out[cursor..cursor + 4].copy_from_slice(&v.to_le_bytes());
            cursor += 4;
        };
        put_u32(self.version);
        put_u32(self.flags);
        put_u32(self.step_seq as u32);
        put_u32((self.step_seq >> 32) as u32);
        put_u32(self.active_rows);
        put_u32(self.num_tiles_x);
        put_u32(self.num_tiles_y);
        put_u32(self.num_tiles_z);
        put_u32(self.decode_steps);
        put_u32(self.loop_passes);
        put_u32(self.early_exit_mask);
        put_u32(self.branch_selector);
        put_u32(self.moe_active_tokens);
        put_u32(self.moe_active_experts);
        put_u32(self.kv_active_slots);
        put_u32(self.reserved0);
        put_u32(self.decode_iter);
        put_u32(self.loop_iter);
        put_u32(self.early_exit_flag);
        for v in self.reserved_cl1 {
            put_u32(v);
        }
        for v in self.row_kv_reads {
            put_u32(v);
        }
        for v in self.row_kv_starts {
            put_u32(v);
        }
        for v in self.row_kv_page_offsets {
            put_u32(v);
        }
        for v in self.stage_num_tiles {
            put_u32(v);
        }
        for v in self.aux_u32 {
            put_u32(v);
        }
        debug_assert_eq!(cursor, DYNAMIC_WORK_HEADER_BYTES);
        out
    }
}

/// The header word a tiled kernel's CTAs are gated against: `cute/schedule` appends the header as a trailing
/// argument, and CTAs (whole clusters) at or past the word's count return at entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DynamicWorkBinding {
    /// Byte offset of the `u32` active-CTA limit inside [`DynamicWorkHeader`]
    /// (typically [`OFF_NUM_TILES_X`] or [`DynamicWorkHeader::stage_tiles_offset`]).
    pub tile_limit_offset: u32,
}

impl DynamicWorkBinding {
    /// Gate CTA `ctaid.x` against the global `DynamicWorkHeader::num_tiles_x` field.
    pub const fn global_tiles() -> Self {
        Self { tile_limit_offset: OFF_NUM_TILES_X }
    }

    /// Gate CTA `ctaid.x` against `DynamicWorkHeader::stage_num_tiles[slot]`.
    pub const fn stage_tiles(slot: u8) -> Option<Self> {
        match DynamicWorkHeader::stage_tiles_offset(slot) {
            Some(off) => Some(Self { tile_limit_offset: off }),
            None => None,
        }
    }

    /// Validates 4-byte alignment and in-bounds range inside the 4 KiB header.
    pub const fn is_valid(&self) -> bool {
        self.tile_limit_offset.is_multiple_of(4)
            && (self.tile_limit_offset as usize) + 4 <= DYNAMIC_WORK_HEADER_BYTES
    }
}

// Compile-time ABI layout proof (matching PTX `ld.global.u32 [%rd_hdr + OFF_*]` exactly).
#[cfg(not(charon))]
const _: () = {
    assert!(core::mem::size_of::<DynamicWorkHeader>() == DYNAMIC_WORK_HEADER_BYTES);
    assert!(core::mem::align_of::<DynamicWorkHeader>() == 64);
    assert!(core::mem::offset_of!(DynamicWorkHeader, version) == OFF_VERSION as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, flags) == OFF_FLAGS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, step_seq) == OFF_STEP_SEQ as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, active_rows) == OFF_ACTIVE_ROWS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, num_tiles_x) == OFF_NUM_TILES_X as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, num_tiles_y) == OFF_NUM_TILES_Y as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, num_tiles_z) == OFF_NUM_TILES_Z as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, decode_steps) == OFF_DECODE_STEPS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, loop_passes) == OFF_LOOP_PASSES as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, early_exit_mask) == OFF_EARLY_EXIT_MASK as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, branch_selector) == OFF_BRANCH_SELECTOR as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, moe_active_tokens) == OFF_MOE_ACTIVE_TOKENS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, moe_active_experts) == OFF_MOE_ACTIVE_EXPERTS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, kv_active_slots) == OFF_KV_ACTIVE_SLOTS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, decode_iter) == OFF_DECODE_ITER as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, loop_iter) == OFF_LOOP_ITER as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, early_exit_flag) == OFF_EARLY_EXIT_FLAG as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, row_kv_reads) == OFF_ROW_KV_READS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, row_kv_starts) == OFF_ROW_KV_STARTS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, row_kv_page_offsets) == OFF_ROW_KV_PAGE_OFFSETS as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, stage_num_tiles) == OFF_STAGE_NUM_TILES as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, aux_u32) == OFF_AUX_U32 as usize);
};
