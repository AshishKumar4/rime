//! The 4 KiB (`#[repr(C, align(64))]`) header a step's graph reads its shape from: trip counts, early exit, branch and
//! active tiles, which the host patches before a replay instead of setting nodes or building a graph per shape. Its
//! layout is an ABI shared by `rime-ptx` kernels and `rime-runtime`.

#![forbid(unsafe_code)]

/// Wire/ABI version of [`DynamicWorkHeader`].
pub const DYNAMIC_WORK_HEADER_VERSION: u32 = 1;

/// Exact byte size of [`DynamicWorkHeader`] (one 4 KiB OS page, 64 cache lines).
pub const DYNAMIC_WORK_HEADER_BYTES: usize = 4096;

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
/// Where each table beside the header is (its device address) and how many entries it holds, as the step asked
/// ([`DynamicWorkTables`]): a kernel reads no entry at or past the count.
pub const OFF_ROW_KV_TABLE: u32 = 128;
pub const OFF_ROW_KV_CAPACITY: u32 = 136;
pub const OFF_STAGE_TILES_TABLE: u32 = 144;
pub const OFF_STAGE_TILES_CAPACITY: u32 = 152;
pub const OFF_AUX_TABLE: u32 = 160;
pub const OFF_AUX_CAPACITY: u32 = 168;

/// One decode row's KV descriptor in the row table ([`OFF_ROW_KV_TABLE`]): 12 bytes, its words in this order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowKv {
    pub reads: u32,
    pub start: u32,
    pub page_offset: u32,
}

/// How many entries each table beside the header holds: what the program asks, so no shape runs out of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DynamicWorkTables {
    pub rows: u32,
    pub stages: u32,
    pub aux: u32,
}

impl DynamicWorkTables {
    /// Bytes of the tables together, rows first, then stages, then aux words.
    pub const fn bytes(&self) -> u64 {
        self.rows as u64 * core::mem::size_of::<RowKv>() as u64 + (self.stages as u64 + self.aux as u64) * 4
    }

    /// Byte offsets of the stage and aux tables from the rows'.
    pub const fn offsets(&self) -> (u64, u64) {
        let stages = self.rows as u64 * core::mem::size_of::<RowKv>() as u64;
        (stages, stages + self.stages as u64 * 4)
    }
}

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

    // --- Cache line 2 (128..192): the tables beside the header ---
    pub row_kv_table: u64,
    pub row_kv_capacity: u32,
    pub reserved_rows: u32,
    pub stage_tiles_table: u64,
    pub stage_tiles_capacity: u32,
    pub reserved_stages: u32,
    pub aux_table: u64,
    pub aux_capacity: u32,
    pub reserved_aux: u32,
    pub reserved_cl2: [u32; 4],

    // --- The rest of the page (192..4096) ---
    pub reserved: [u32; 976],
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
            row_kv_table: 0,
            row_kv_capacity: 0,
            reserved_rows: 0,
            stage_tiles_table: 0,
            stage_tiles_capacity: 0,
            reserved_stages: 0,
            aux_table: 0,
            aux_capacity: 0,
            reserved_aux: 0,
            reserved_cl2: [0; 4],
            reserved: [0; 976],
        }
    }

    /// Whether a kernel may read it: its version, and no more active rows than the row table holds.
    pub const fn validate(&self) -> bool {
        self.version == DYNAMIC_WORK_HEADER_VERSION && self.kv_active_slots <= self.row_kv_capacity
    }

    /// The tables it describes, as the step placed them: each's address and capacity.
    pub const fn tables(&self) -> [(u64, u32); 3] {
        [
            (self.row_kv_table, self.row_kv_capacity),
            (self.stage_tiles_table, self.stage_tiles_capacity),
            (self.aux_table, self.aux_capacity),
        ]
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
        for (table, capacity, reserved) in [
            (self.row_kv_table, self.row_kv_capacity, self.reserved_rows),
            (self.stage_tiles_table, self.stage_tiles_capacity, self.reserved_stages),
            (self.aux_table, self.aux_capacity, self.reserved_aux),
        ] {
            put_u32(table as u32);
            put_u32((table >> 32) as u32);
            put_u32(capacity);
            put_u32(reserved);
        }
        for v in self.reserved_cl2.into_iter().chain(self.reserved) {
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
    /// Byte offset of the `u32` active-CTA limit inside [`DynamicWorkHeader`] (such as [`OFF_NUM_TILES_X`]).
    pub tile_limit_offset: u32,
}

impl DynamicWorkBinding {
    /// Gate CTA `ctaid.x` against the global `DynamicWorkHeader::num_tiles_x` field.
    pub const fn global_tiles() -> Self {
        Self { tile_limit_offset: OFF_NUM_TILES_X }
    }


    /// Validates 4-byte alignment and in-bounds range inside the 4 KiB header.
    pub const fn is_valid(&self) -> bool {
        self.tile_limit_offset.is_multiple_of(4)
            && (self.tile_limit_offset as usize) + 4 <= DYNAMIC_WORK_HEADER_BYTES
    }
}

/// An extent in the replay header or one of its external tables.
/// Stage words count logical tiles. Auxiliary words carry element
/// extents and are rounded up at the consuming tile's granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkSource {
    Header(DynamicWorkBinding),
    Stage(u32),
    Auxiliary(u32),
    RowReads(u32),
}

/// Which part of a replay's outputs is observable to its caller.
/// A full-capacity result must have zeros in inactive, fresh storage.
/// An active-prefix contract permits stores only to the current prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultExtent {
    Full,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkLaunch {
    pub source: WorkSource,
    pub units_per_tile: std::num::NonZeroU32,
    pub axis: crate::tile_graph::GridAxis,
    pub results: ResultExtent,
}

impl WorkLaunch {
    pub const fn tiles(source: WorkSource) -> Self {
        Self {
            source, units_per_tile: std::num::NonZeroU32::MIN,
            axis: crate::tile_graph::GridAxis::X, results: ResultExtent::Full,
        }
    }

    pub const fn rows(per_tile: std::num::NonZeroU32) -> Self {
        Self {
            units_per_tile: per_tile,
            ..Self::tiles(WorkSource::Header(DynamicWorkBinding { tile_limit_offset: OFF_ACTIVE_ROWS }))
        }
    }

    pub const fn active_only(self) -> Self {
        Self { results: ResultExtent::Active, ..self }
    }
}

impl WorkSource {
    /// (pointer offset, capacity offset, slot, byte pitch). The row
    /// descriptor's first word is the number of visible KV reads.
    pub const fn table(self) -> Option<(u32, u32, u32, u32)> {
        match self {
            Self::Header(_) => None,
            Self::Stage(slot) => Some((OFF_STAGE_TILES_TABLE, OFF_STAGE_TILES_CAPACITY, slot, 4)),
            Self::Auxiliary(slot) => Some((OFF_AUX_TABLE, OFF_AUX_CAPACITY, slot, 4)),
            Self::RowReads(slot) => Some((OFF_ROW_KV_TABLE, OFF_ROW_KV_CAPACITY, slot, core::mem::size_of::<RowKv>() as u32)),
        }
    }

    pub fn read(self, header: &DynamicWorkHeader, rows: &[RowKv], stages: &[u32], aux: &[u32]) -> Option<u32> {
        if header.flags & DYN_FLAG_ACTIVE == 0
            || (header.flags & DYN_FLAG_EARLY_EXIT_ENABLED != 0 && header.early_exit_flag != 0)
        {
            return Some(0);
        }
        match self {
            Self::Header(word) if word.is_valid() => {
                let start = word.tile_limit_offset as usize;
                let bytes = header.to_le_bytes();
                Some(u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()))
            }
            Self::Stage(i) if i < header.stage_tiles_capacity => stages.get(i as usize).copied(),
            Self::Auxiliary(i) if i < header.aux_capacity => aux.get(i as usize).copied(),
            Self::RowReads(i) if i < header.kv_active_slots && i < header.row_kv_capacity =>
                rows.get(i as usize).map(|row| row.reads),
            _ => None,
        }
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
    assert!(core::mem::offset_of!(DynamicWorkHeader, row_kv_table) == OFF_ROW_KV_TABLE as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, row_kv_capacity) == OFF_ROW_KV_CAPACITY as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, stage_tiles_table) == OFF_STAGE_TILES_TABLE as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, stage_tiles_capacity) == OFF_STAGE_TILES_CAPACITY as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, aux_table) == OFF_AUX_TABLE as usize);
    assert!(core::mem::offset_of!(DynamicWorkHeader, aux_capacity) == OFF_AUX_CAPACITY as usize);
    assert!(core::mem::size_of::<RowKv>() == 12);
};
