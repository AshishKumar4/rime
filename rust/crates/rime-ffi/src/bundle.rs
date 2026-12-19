//! Content-addressed `KernelBundle` wire codec and compact HLO `LaunchDescriptor`.
//!
//! Design invariants:
//! - Call sites inside HLO/StableHLO carry ONLY a tiny `LaunchDescriptor` (~130 bytes) with a
//!   full 32-byte `image_digest` and minimal launch facts. Zero CUBIN bytes, zero filesystem
//!   paths, and zero process handles appear in HLO.
//! - One `KernelBundle` travels atomically alongside the serialized executable (`ahead.Executable`),
//!   storing each unique CUBIN image at most ONCE (multiplicity == 1 per full digest).
//! - `KernelBundle::decode_and_verify` validates magic, version, framing, ELF64 header, and full
//!   32-byte BLAKE3 digest for EVERY blob before any image enters `ImageRegistry`.

use std::borrow::Cow;
use std::collections::BTreeMap;

use rime_canon::framing::{from_hex, to_hex};
use rime_facts::TargetSm;

use crate::FfiError;

/// Provisional bundle wire schema version (bumped to 2 for 64-byte `GemmLeafMeta` + grid-stride
/// leaf ABI; unfrozen until Stage 4 Hopper/Blackwell TMA+cluster ABI proof).
pub const BUNDLE_SCHEMA_VERSION: u32 = 2;
/// Provisional launch descriptor ABI version (bumped to 2 for 64-byte `GemmLeafMeta` + grid-stride
/// leaf ABI; unfrozen until Stage 4 Hopper/Blackwell TMA+cluster ABI proof).
pub const LAUNCH_ABI_VERSION: u32 = 2;

const BUNDLE_MAGIC: &[u8; 8] = b"RIMEKB01";
const LAUNCH_MAGIC: &[u8; 4] = b"DWLD";
/// Fixed byte header before `entry_symbol` in `LaunchDescriptor` (magic + abi + 2x32B digests + sm + args/rets + 3x12B dims + smem + flags + u32 sym_len).
const LAUNCH_HEADER_BYTES: usize = 4 + 4 + 32 + 32 + 2 + 1 + 1 + 12 + 12 + 12 + 4 + 4 + 4;
const LAUNCH_CHECKSUM_BYTES: usize = 4;

/// One deduplicated compiled kernel binary inside a `KernelBundle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageEntry {
    pub image_digest: [u8; 32],
    pub recipe_key: [u8; 32],
    pub target_sm: TargetSm,
    pub entry_symbol: String,
    pub smem_bytes: u32,
    pub uses_pdl: bool,
    pub required_features: u32,
    pub reg_count: u32,
    pub frame_bytes: u32,
    pub cubin: Vec<u8>,
}

/// Zero-drop, stack-only wire decode error used inside `Cursor` and borrowed frame parsers.
/// Converted once into `FfiError` at the owned public decoding boundary (`decode_frame`,
/// `decode_frames`, `decode_body`), eliminating large error-enum copies and heap drop glue
/// on every byte read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireDecodeError {
    CursorOverflow,
    UnexpectedEof,
    BadBundleMagic,
    UnsupportedBundleSchema { got: u32, expected: u32 },
    UnknownTargetSm(u16),
    InvalidBundlePtxSymbol,
    BadLaunchMagic,
    UnsupportedLaunchAbi { got: u32, expected: u32 },
    InvalidLaunchPtxSymbol,
    TrailingLaunchBytes,
}

impl From<WireDecodeError> for FfiError {
    fn from(err: WireDecodeError) -> Self {
        match err {
            WireDecodeError::CursorOverflow => {
                FfiError::InvalidBundle(Cow::Borrowed("cursor overflow"))
            }
            WireDecodeError::UnexpectedEof => {
                FfiError::InvalidBundle(Cow::Borrowed("unexpected EOF"))
            }
            WireDecodeError::BadBundleMagic => {
                FfiError::InvalidBundle(Cow::Borrowed("bad magic header"))
            }
            WireDecodeError::UnsupportedBundleSchema { got, expected } => {
                FfiError::UnsupportedBundleSchema { got, expected }
            }
            WireDecodeError::UnknownTargetSm(code) => FfiError::UnknownTargetSm(code),
            WireDecodeError::InvalidBundlePtxSymbol => {
                FfiError::InvalidBundle(Cow::Borrowed("invalid PTX entry symbol"))
            }
            WireDecodeError::BadLaunchMagic => {
                FfiError::InvalidLaunchDescriptor(Cow::Borrowed("bad launch magic"))
            }
            WireDecodeError::UnsupportedLaunchAbi { got, expected } => {
                FfiError::UnsupportedLaunchAbi { got, expected }
            }
            WireDecodeError::InvalidLaunchPtxSymbol => {
                FfiError::InvalidLaunchDescriptor(Cow::Borrowed("invalid PTX entry symbol"))
            }
            WireDecodeError::TrailingLaunchBytes => {
                FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
                    "trailing bytes in launch descriptor",
                ))
            }
        }
    }
}

/// Validates a PTX entry identifier per NVIDIA PTX ISA §4.4 ("Identifiers"):
/// `followsym = [a-zA-Z0-9_$]`, `identifier = [a-zA-Z]{followsym}* | [_$%]{followsym}+`.
/// PTX defines no maximum identifier length; bounds come directly from checked wire framing.
fn is_valid_ptx_symbol(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let first = bytes[0];
    let starts_alpha = first.is_ascii_alphabetic();
    let starts_prefix = first == b'_' || first == b'$' || first == b'%';
    if !starts_alpha && !(starts_prefix && bytes.len() >= 2) {
        return false;
    }
    let mut i = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        let ok = b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

/// Zero-allocation borrowed view of one `ImageEntry` wire frame.
/// Production `ImageEntry::decode_frame` calls `ImageEntryFrame::decode_from` directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImageEntryFrame<'a> {
    image_digest: &'a [u8],
    recipe_key: &'a [u8],
    target_sm: TargetSm,
    entry_symbol: &'a [u8],
    smem_bytes: u32,
    uses_pdl: bool,
    required_features: u32,
    reg_count: u32,
    frame_bytes: u32,
    cubin: &'a [u8],
}

impl<'a> ImageEntryFrame<'a> {
    fn decode_from(cur: &mut Cursor<'a>) -> Result<Self, WireDecodeError> {
        let image_digest = cur.read_exact(32)?;
        let recipe_key = cur.read_exact(32)?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code).ok_or(WireDecodeError::UnknownTargetSm(sm_code))?;
        let uses_pdl = cur.read_u8()? != 0;
        let _reserved = cur.read_u8()?;
        let smem_bytes = cur.read_u32()?;
        let required_features = cur.read_u32()?;
        let reg_count = cur.read_u32()?;
        let frame_bytes = cur.read_u32()?;
        let entry_symbol = cur.read_len_bytes()?;
        if !is_valid_ptx_symbol(entry_symbol) {
            return Err(WireDecodeError::InvalidBundlePtxSymbol);
        }
        let cubin = cur.read_len_bytes()?;

        Ok(Self {
            image_digest,
            recipe_key,
            target_sm,
            entry_symbol,
            smem_bytes,
            uses_pdl,
            required_features,
            reg_count,
            frame_bytes,
            cubin,
        })
    }

    fn into_owned(self) -> ImageEntry {
        let mut image_digest = [0u8; 32];
        image_digest.copy_from_slice(self.image_digest);
        let mut recipe_key = [0u8; 32];
        recipe_key.copy_from_slice(self.recipe_key);
        let entry_symbol =
            String::from_utf8(self.entry_symbol.to_vec()).expect("validated ASCII PTX symbol");
        ImageEntry {
            image_digest,
            recipe_key,
            target_sm: self.target_sm,
            entry_symbol,
            smem_bytes: self.smem_bytes,
            uses_pdl: self.uses_pdl,
            required_features: self.required_features,
            reg_count: self.reg_count,
            frame_bytes: self.frame_bytes,
            cubin: self.cubin.to_vec(),
        }
    }
}

impl ImageEntry {
    /// Decodes a single `ImageEntry` frame from `cur` without running BLAKE3/ELF verification.
    fn decode_frame(cur: &mut Cursor<'_>) -> Result<Self, FfiError> {
        Ok(ImageEntryFrame::decode_from(cur)?.into_owned())
    }

    /// Verifies that `self.cubin` hashes to `self.image_digest` and is a valid ELF64 CUBIN
    /// exporting `self.entry_symbol` as a launchable CUDA kernel entry (`STT_FUNC` +
    /// `STO_CUDA_ENTRY` defined in a non-empty executable `SHT_PROGBITS | SHF_EXECINSTR` section).
    pub fn verify(&self) -> Result<(), FfiError> {
        let computed = *blake3::hash(&self.cubin).as_bytes();
        if computed != self.image_digest {
            return Err(FfiError::DigestMismatch {
                digest: to_hex(&self.image_digest),
                computed: to_hex(&computed),
            });
        }
        // Require a linked executable CUBIN (`ET_EXEC`, rejecting unlinked `ET_REL` objects) AND
        // positive evidence of a defined, exported launchable CUDA kernel entry symbol
        // (`STO_CUDA_ENTRY` + `STT_FUNC` bound to executable text) so sectionless ELFs,
        // metadata-only `.nv.info` stubs, symtab-free binaries, unlinked objects, and device-only
        // callees are rejected before install or launch.
        let info = rime_ptx::cubin::inspect_cubin(&self.cubin)?;
        if !info.is_executable() {
            return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                "CUBIN is not a linked executable (expected ET_EXEC={}, got e_type={})",
                rime_ptx::cubin::ET_EXEC,
                info.elf_type
            ))));
        }
        if !info
            .kernels
            .iter()
            .any(|k| k.name == self.entry_symbol && k.has_text && k.is_kernel_entry)
        {
            return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                "CUBIN does not export launchable CUDA kernel entry symbol {:?}",
                self.entry_symbol
            ))));
        }
        Ok(())
    }
}

/// Atomic deduplicated image bundle carried beside a serialized XLA executable.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KernelBundle {
    pub schema_version: u32,
    pub entries: BTreeMap<[u8; 32], ImageEntry>,
}

impl KernelBundle {
    pub fn new() -> Self {
        Self {
            schema_version: BUNDLE_SCHEMA_VERSION,
            entries: BTreeMap::new(),
        }
    }

    pub fn insert_verified(&mut self, entry: ImageEntry) -> Result<(), FfiError> {
        entry.verify()?;
        self.entries.insert(entry.image_digest, entry);
        Ok(())
    }

    /// Encodes the bundle with unambiguous length-delimited binary framing.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        for entry in self.entries.values() {
            out.extend_from_slice(&entry.image_digest);
            out.extend_from_slice(&entry.recipe_key);
            out.extend_from_slice(&entry.target_sm.as_u16().to_le_bytes());
            out.push(u8::from(entry.uses_pdl));
            out.push(0); // reserved alignment byte
            out.extend_from_slice(&entry.smem_bytes.to_le_bytes());
            out.extend_from_slice(&entry.required_features.to_le_bytes());
            out.extend_from_slice(&entry.reg_count.to_le_bytes());
            out.extend_from_slice(&entry.frame_bytes.to_le_bytes());
            write_len_bytes(&mut out, entry.entry_symbol.as_bytes());
            write_len_bytes(&mut out, &entry.cubin);
        }
        out
    }

    /// Decodes and validates the 16-byte `KernelBundle` header (`magic`, `schema_version`, `count`).
    fn decode_header(cur: &mut Cursor<'_>) -> Result<(u32, usize), WireDecodeError> {
        let magic = cur.read_exact(8)?;
        if magic[0] != BUNDLE_MAGIC[0]
            || magic[1] != BUNDLE_MAGIC[1]
            || magic[2] != BUNDLE_MAGIC[2]
            || magic[3] != BUNDLE_MAGIC[3]
            || magic[4] != BUNDLE_MAGIC[4]
            || magic[5] != BUNDLE_MAGIC[5]
            || magic[6] != BUNDLE_MAGIC[6]
            || magic[7] != BUNDLE_MAGIC[7]
        {
            return Err(WireDecodeError::BadBundleMagic);
        }
        let schema_version = cur.read_u32()?;
        if schema_version != BUNDLE_SCHEMA_VERSION {
            return Err(WireDecodeError::UnsupportedBundleSchema {
                got: schema_version,
                expected: BUNDLE_SCHEMA_VERSION,
            });
        }
        let count = cur.read_u32()? as usize;
        Ok((schema_version, count))
    }

    /// Decodes the binary wire framing of a bundle without running cryptographic BLAKE3/ELF checks.
    /// Production callers MUST use `decode_and_verify`, which calls `decode_frames` and verifies
    /// every entry before returning.
    pub(crate) fn decode_frames(bytes: &[u8]) -> Result<Self, FfiError> {
        let mut cur = Cursor::new(bytes);
        let (schema_version, count) = Self::decode_header(&mut cur)?;
        let mut entries = BTreeMap::new();

        for _ in 0..count {
            let entry = ImageEntry::decode_frame(&mut cur)?;
            if entries.insert(entry.image_digest, entry).is_some() {
                return Err(FfiError::InvalidBundle(Cow::Borrowed(
                    "duplicate image_digest in bundle (multiplicity must be 1)",
                )));
            }
        }
        if !cur.is_empty() {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "trailing bytes after bundle entries",
            )));
        }

        Ok(Self {
            schema_version,
            entries,
        })
    }

    /// Decodes a bundle and verifies EVERY entry's BLAKE3 digest and ELF64 validity before returning.
    pub fn decode_and_verify(bytes: &[u8]) -> Result<Self, FfiError> {
        let bundle = Self::decode_frames(bytes)?;
        for entry in bundle.entries.values() {
            entry.verify()?;
        }
        Ok(bundle)
    }
}

/// Compact per-call-site launch descriptor carried as an HLO FFI attribute (`rime_launch_desc`).
/// Contains ZERO CUBIN bytes, ZERO filesystem paths, and ZERO process handles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchDescriptor {
    pub abi_version: u32,
    pub image_digest: [u8; 32],
    pub recipe_key: [u8; 32],
    pub target_sm: TargetSm,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub cluster: [u32; 3],
    pub smem_bytes: u32,
    pub flags: u32,
    pub expected_args: u8,
    pub expected_rets: u8,
    pub entry_symbol: String,
}

/// Zero-allocation borrowed launch descriptor header + entry symbol (`decode_from` / `encode_header_into`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaunchDescriptorRef<'a> {
    abi_version: u32,
    image_digest: &'a [u8],
    recipe_key: &'a [u8],
    target_sm: TargetSm,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    smem_bytes: u32,
    flags: u32,
    expected_args: u8,
    expected_rets: u8,
    entry_symbol: &'a [u8],
}

fn write_u16_le(dst: &mut [u8], off: usize, v: u16) {
    let b = v.to_le_bytes();
    dst[off] = b[0];
    dst[off + 1] = b[1];
}

fn write_u32_le(dst: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    dst[off] = b[0];
    dst[off + 1] = b[1];
    dst[off + 2] = b[2];
    dst[off + 3] = b[3];
}

fn copy_32_bytes(dst: &mut [u8], off: usize, src: &[u8]) {
    let mut i = 0usize;
    while i < 32 {
        dst[off + i] = src[i];
        i += 1;
    }
}

impl<'a> LaunchDescriptorRef<'a> {
    /// Writes the fixed 124-byte header directly into `dst[..LAUNCH_HEADER_BYTES]` (zero heap
    /// allocations, zero `memcpy` intrinsics).
    fn encode_header_into(&self, dst: &mut [u8]) {
        dst[0] = LAUNCH_MAGIC[0];
        dst[1] = LAUNCH_MAGIC[1];
        dst[2] = LAUNCH_MAGIC[2];
        dst[3] = LAUNCH_MAGIC[3];
        write_u32_le(dst, 4, self.abi_version);
        copy_32_bytes(dst, 8, self.image_digest);
        copy_32_bytes(dst, 40, self.recipe_key);
        write_u16_le(dst, 72, self.target_sm.as_u16());
        dst[74] = self.expected_args;
        dst[75] = self.expected_rets;
        write_u32_le(dst, 76, self.grid[0]);
        write_u32_le(dst, 80, self.grid[1]);
        write_u32_le(dst, 84, self.grid[2]);
        write_u32_le(dst, 88, self.block[0]);
        write_u32_le(dst, 92, self.block[1]);
        write_u32_le(dst, 96, self.block[2]);
        write_u32_le(dst, 100, self.cluster[0]);
        write_u32_le(dst, 104, self.cluster[1]);
        write_u32_le(dst, 108, self.cluster[2]);
        write_u32_le(dst, 112, self.smem_bytes);
        write_u32_le(dst, 116, self.flags);
        write_u32_le(dst, 120, self.entry_symbol.len() as u32);
    }

    /// Decodes a launch descriptor body directly from `body` without heap allocations or `memcmp`.
    fn decode_from(body: &'a [u8]) -> Result<Self, WireDecodeError> {
        let mut cur = Cursor::new(body);
        let magic = cur.read_exact(4)?;
        if magic[0] != LAUNCH_MAGIC[0]
            || magic[1] != LAUNCH_MAGIC[1]
            || magic[2] != LAUNCH_MAGIC[2]
            || magic[3] != LAUNCH_MAGIC[3]
        {
            return Err(WireDecodeError::BadLaunchMagic);
        }
        let abi_version = cur.read_u32()?;
        if abi_version != LAUNCH_ABI_VERSION {
            return Err(WireDecodeError::UnsupportedLaunchAbi {
                got: abi_version,
                expected: LAUNCH_ABI_VERSION,
            });
        }
        let image_digest = cur.read_exact(32)?;
        let recipe_key = cur.read_exact(32)?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code).ok_or(WireDecodeError::UnknownTargetSm(sm_code))?;
        let expected_args = cur.read_u8()?;
        let expected_rets = cur.read_u8()?;
        let grid = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let block = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let cluster = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let smem_bytes = cur.read_u32()?;
        let flags = cur.read_u32()?;
        let sym_len = cur.read_u32()? as usize;
        let entry_symbol = cur.read_exact(sym_len)?;
        if !is_valid_ptx_symbol(entry_symbol) {
            return Err(WireDecodeError::InvalidLaunchPtxSymbol);
        }
        if !cur.is_empty() {
            return Err(WireDecodeError::TrailingLaunchBytes);
        }
        Ok(Self {
            abi_version,
            image_digest,
            recipe_key,
            target_sm,
            grid,
            block,
            cluster,
            smem_bytes,
            flags,
            expected_args,
            expected_rets,
            entry_symbol,
        })
    }

    fn into_owned(self) -> LaunchDescriptor {
        let mut image_digest = [0u8; 32];
        image_digest.copy_from_slice(self.image_digest);
        let mut recipe_key = [0u8; 32];
        recipe_key.copy_from_slice(self.recipe_key);
        let entry_symbol =
            String::from_utf8(self.entry_symbol.to_vec()).expect("validated ASCII PTX symbol");
        LaunchDescriptor {
            abi_version: self.abi_version,
            image_digest,
            recipe_key,
            target_sm: self.target_sm,
            grid: self.grid,
            block: self.block,
            cluster: self.cluster,
            smem_bytes: self.smem_bytes,
            flags: self.flags,
            expected_args: self.expected_args,
            expected_rets: self.expected_rets,
            entry_symbol,
        }
    }
}

impl LaunchDescriptor {
    fn as_ref(&self) -> LaunchDescriptorRef<'_> {
        LaunchDescriptorRef {
            abi_version: self.abi_version,
            image_digest: &self.image_digest,
            recipe_key: &self.recipe_key,
            target_sm: self.target_sm,
            grid: self.grid,
            block: self.block,
            cluster: self.cluster,
            smem_bytes: self.smem_bytes,
            flags: self.flags,
            expected_args: self.expected_args,
            expected_rets: self.expected_rets,
            entry_symbol: self.entry_symbol.as_bytes(),
        }
    }

    pub(crate) fn encode_body(&self) -> Vec<u8> {
        let sym = self.entry_symbol.as_bytes();
        let mut out = vec![0u8; LAUNCH_HEADER_BYTES + sym.len()];
        self.as_ref().encode_header_into(&mut out);
        out[LAUNCH_HEADER_BYTES..].copy_from_slice(sym);
        out
    }

    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = self.encode_body();
        let checksum = blake3::hash(&out);
        out.extend_from_slice(&checksum.as_bytes()[..LAUNCH_CHECKSUM_BYTES]);
        out
    }

    pub fn encode_hex(&self) -> String {
        let raw = self.encode_bytes();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(raw.len() * 2);
        for b in raw {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    pub fn decode_hex(hex: &str) -> Result<Self, FfiError> {
        Self::decode_hex_bytes(hex.as_bytes())
    }

    pub fn decode_hex_bytes(b: &[u8]) -> Result<Self, FfiError> {
        if !b.len().is_multiple_of(2) {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
                "odd hex length",
            )));
        }
        let mut bytes = Vec::with_capacity(b.len() / 2);
        for i in (0..b.len()).step_by(2) {
            let hi = nibble(b[i])?;
            let lo = nibble(b[i + 1])?;
            bytes.push((hi << 4) | lo);
        }
        Self::decode_bytes(&bytes)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, FfiError> {
        if bytes.len() < LAUNCH_HEADER_BYTES + LAUNCH_CHECKSUM_BYTES {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
                "truncated launch descriptor",
            )));
        }
        let body_len = bytes.len() - LAUNCH_CHECKSUM_BYTES;
        let expected_sum = blake3::hash(&bytes[..body_len]);
        if bytes[body_len..] != expected_sum.as_bytes()[..LAUNCH_CHECKSUM_BYTES] {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
                "launch descriptor checksum mismatch",
            )));
        }
        Self::decode_body(&bytes[..body_len])
    }

    /// Validates grid/block/cluster launch geometry against CUDA architectural limits, signed
    /// `i32` XLA FFI bounds, and leaf-specific dimensionality (the 2D grid-stride BF16 GEMM leaf
    /// indexes only `ctaid.x`/`ctaid.y` so `grid.z` must be 1 to prevent duplicate-tile races).
    pub fn validate_geometry(&self) -> Result<(), FfiError> {
        use rime_ptx::leaf::{
            CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z, GEMM_BF16_LEAF_SYMBOL,
        };
        let [gx, gy, gz] = self.grid;
        if gx == 0 || gx > CUDA_MAX_GRID_X {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch grid.x={gx} outside legal CUDA range 1..={CUDA_MAX_GRID_X}"
            ))));
        }
        if gy == 0 || gy > CUDA_MAX_GRID_Y {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch grid.y={gy} outside legal CUDA range 1..={CUDA_MAX_GRID_Y}"
            ))));
        }
        if gz == 0 || gz > CUDA_MAX_GRID_Z {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch grid.z={gz} outside legal CUDA range 1..={CUDA_MAX_GRID_Z}"
            ))));
        }
        if self.entry_symbol == GEMM_BF16_LEAF_SYMBOL && gz != 1 {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "2D leaf {GEMM_BF16_LEAF_SYMBOL} requires grid.z == 1, got {gz}"
            ))));
        }
        let [bx, by, bz] = self.block;
        if bx == 0 || by == 0 || bz == 0 || bx > 1024 || by > 1024 || bz > 64 {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch block {:?} outside legal CUDA block limits",
                self.block
            ))));
        }
        if bx.saturating_mul(by).saturating_mul(bz) > 1024 {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch block {:?} exceeds 1024 threads per block",
                self.block
            ))));
        }
        let [cx, cy, cz] = self.cluster;
        let cluster_zero = cx == 0 && cy == 0 && cz == 0;
        if !cluster_zero {
            if cx == 0 || cy == 0 || cz == 0 {
                return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "invalid partial-zero cluster dims {:?}",
                    self.cluster
                ))));
            }
            if i32::try_from(cx).is_err()
                || i32::try_from(cy).is_err()
                || i32::try_from(cz).is_err()
            {
                return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "launch cluster {:?} exceeds i32::MAX",
                    self.cluster
                ))));
            }
        }
        Ok(())
    }

    pub(crate) fn decode_body(body: &[u8]) -> Result<Self, FfiError> {
        let desc = LaunchDescriptorRef::decode_from(body)?.into_owned();
        desc.validate_geometry()?;
        Ok(desc)
    }
}

/// Helper for parsing a 64-char hex digest into `[u8; 32]`.
pub fn parse_digest_hex(hex: &str) -> Result<[u8; 32], FfiError> {
    from_hex(hex).ok_or_else(|| {
        FfiError::InvalidLaunchDescriptor(Cow::Owned(format!("invalid hex digest {hex:?}")))
    })
}

fn write_len_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
}

fn nibble(b: u8) -> Result<u8, FfiError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
            "invalid hex char",
        ))),
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], WireDecodeError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(WireDecodeError::CursorOverflow)?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(WireDecodeError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, WireDecodeError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, WireDecodeError> {
        let s = self.read_exact(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, WireDecodeError> {
        let s = self.read_exact(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, WireDecodeError> {
        let s = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_len_bytes(&mut self) -> Result<&'a [u8], WireDecodeError> {
        let len = self.read_u64()? as usize;
        self.read_exact(len)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Sectionless `SHT_NULL`-only ELF64 `EM_CUDA` binary (valid ELF wire parse, no executable kernel).
    pub(crate) fn minimal_elf_cubin() -> Vec<u8> {
        let mut elf = vec![0u8; 128];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // little-endian
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
        elf[40..48].copy_from_slice(&64u64.to_le_bytes()); // e_shoff
        elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum (SHT_NULL)
        elf[62..64].copy_from_slice(&0u16.to_le_bytes()); // e_shstrndx
        elf
    }

    /// Minimal ELF64 `EM_CUDA` CUBIN containing executable `.text.<sym>` sections and a `.symtab`
    /// exporting each `(name, is_kernel_entry)` function symbol (`STO_CUDA_ENTRY` iff
    /// `is_kernel_entry` is true).
    fn minimal_elf_cubin_with_funcs(funcs: &[(&str, bool)]) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let shstr_name_off = shstr.len() as u32;
        shstr.extend_from_slice(b".shstrtab\0");
        let strtab_name_off = shstr.len() as u32;
        shstr.extend_from_slice(b".strtab\0");
        let symtab_name_off = shstr.len() as u32;
        shstr.extend_from_slice(b".symtab\0");

        let mut text_name_offs = Vec::with_capacity(funcs.len());
        let mut strtab = vec![0u8];
        let mut symtab = Vec::new();
        // STN_UNDEF
        symtab.extend_from_slice(&[0u8; 24]);

        for (i, &(sym, is_entry)) in funcs.iter().enumerate() {
            let sec_name = format!(".text.{sym}");
            text_name_offs.push(shstr.len() as u32);
            shstr.extend_from_slice(sec_name.as_bytes());
            shstr.push(0);

            let sym_name_off = strtab.len() as u32;
            strtab.extend_from_slice(sym.as_bytes());
            strtab.push(0);

            let shndx = (4 + i) as u16;
            let st_info: u8 = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
            let st_other: u8 = if is_entry { 0x10 } else { 0x00 }; // STO_CUDA_ENTRY vs device func
            symtab.extend_from_slice(&sym_name_off.to_le_bytes());
            symtab.push(st_info);
            symtab.push(st_other);
            symtab.extend_from_slice(&shndx.to_le_bytes());
            symtab.extend_from_slice(&0u64.to_le_bytes()); // st_value
            symtab.extend_from_slice(&16u64.to_le_bytes()); // st_size
        }

        let mut payload = Vec::new();
        let shstr_off = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&shstr);
        let strtab_off = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&strtab);
        while payload.len() % 8 != 0 {
            payload.push(0);
        }
        let symtab_off = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&symtab);
        let mut text_offs = Vec::with_capacity(funcs.len());
        for _ in funcs {
            text_offs.push(64u64 + payload.len() as u64);
            payload.extend_from_slice(&[0u8; 16]);
        }
        let shoff = 64u64 + payload.len() as u64;
        let shnum = (4 + funcs.len()) as u16;

        let mut elf = Vec::with_capacity(shoff as usize + usize::from(shnum) * 64);
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01");
        elf.extend_from_slice(&[0u8; 9]);
        elf.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf.extend_from_slice(&190u16.to_le_bytes()); // EM_CUDA
        elf.extend_from_slice(&1u32.to_le_bytes()); // e_version
        elf.extend_from_slice(&0u64.to_le_bytes()); // e_entry
        elf.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
        elf.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
        elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
        elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
        elf.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
        elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf.extend_from_slice(&shnum.to_le_bytes()); // e_shnum
        elf.extend_from_slice(&1u16.to_le_bytes()); // e_shstrndx
        elf.extend_from_slice(&payload);

        let push_shdr = |buf: &mut Vec<u8>,
                         name: u32,
                         ty: u32,
                         flags: u64,
                         off: u64,
                         sz: u64,
                         link: u32,
                         entsize: u64| {
            buf.extend_from_slice(&name.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&flags.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&sz.to_le_bytes());
            buf.extend_from_slice(&link.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // sh_info
            buf.extend_from_slice(&8u64.to_le_bytes()); // sh_addralign
            buf.extend_from_slice(&entsize.to_le_bytes());
        };
        push_shdr(&mut elf, 0, 0, 0, 0, 0, 0, 0); // 0: SHT_NULL
        push_shdr(&mut elf, shstr_name_off, 3, 0, shstr_off, shstr.len() as u64, 0, 0); // 1: .shstrtab
        push_shdr(&mut elf, strtab_name_off, 3, 0, strtab_off, strtab.len() as u64, 0, 0); // 2: .strtab
        push_shdr(&mut elf, symtab_name_off, 2, 0, symtab_off, symtab.len() as u64, 2, 24); // 3: .symtab
        for (&name_off, &off) in text_name_offs.iter().zip(text_offs.iter()) {
            push_shdr(&mut elf, name_off, 1, 0x6, off, 16, 0, 0); // SHT_PROGBITS | SHF_ALLOC | SHF_EXECINSTR
        }
        elf
    }

    /// Minimal ELF64 `EM_CUDA` CUBIN exporting `sym` as a launchable CUDA kernel entry
    /// (`STT_FUNC | STB_GLOBAL`, `STO_CUDA_ENTRY`) bound to executable `.text.<sym>`.
    pub(crate) fn minimal_elf_cubin_for_symbol(sym: &str) -> Vec<u8> {
        minimal_elf_cubin_with_funcs(&[(sym, true)])
    }

    /// Symtab-free ELF64 `EM_CUDA` binary containing `.text.<sym>` without any `.symtab`.
    fn minimal_symtab_free_text_cubin(sym: &str) -> Vec<u8> {
        let text_sec_name = format!(".text.{sym}");
        let mut shstr = vec![0u8];
        let shstr_name_off = shstr.len() as u32;
        shstr.extend_from_slice(b".shstrtab\0");
        let text_name_off = shstr.len() as u32;
        shstr.extend_from_slice(text_sec_name.as_bytes());
        shstr.push(0);

        let text_bytes = [0u8; 16];
        let shstr_off = 64u64;
        let text_off = shstr_off + shstr.len() as u64;
        let shoff = text_off + text_bytes.len() as u64;

        let mut elf = Vec::with_capacity(shoff as usize + 3 * 64);
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01");
        elf.extend_from_slice(&[0u8; 9]);
        elf.extend_from_slice(&2u16.to_le_bytes());
        elf.extend_from_slice(&190u16.to_le_bytes());
        elf.extend_from_slice(&1u32.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&shoff.to_le_bytes());
        elf.extend_from_slice(&0u32.to_le_bytes());
        elf.extend_from_slice(&64u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&64u16.to_le_bytes());
        elf.extend_from_slice(&3u16.to_le_bytes());
        elf.extend_from_slice(&1u16.to_le_bytes());
        elf.extend_from_slice(&shstr);
        elf.extend_from_slice(&text_bytes);

        let push_shdr = |buf: &mut Vec<u8>, name: u32, ty: u32, flags: u64, off: u64, sz: u64| {
            buf.extend_from_slice(&name.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&flags.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&sz.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_shdr(&mut elf, 0, 0, 0, 0, 0);
        push_shdr(&mut elf, shstr_name_off, 3, 0, shstr_off, shstr.len() as u64);
        push_shdr(&mut elf, text_name_off, 1, 0x6, text_off, text_bytes.len() as u64);
        elf
    }

    /// Minimal ELF64 `EM_CUDA` binary containing ONLY `.nv.info.<sym>` resource metadata (no
    /// executable `.text.<sym>` section), used to prove `ImageEntry::verify` rejects metadata-only
    /// stubs.
    fn minimal_metadata_only_cubin(sym: &str) -> Vec<u8> {
        let info_sec_name = format!(".nv.info.{sym}");
        let mut shstr = Vec::new();
        shstr.push(0);
        let shstr_name_off = shstr.len() as u32;
        shstr.extend_from_slice(b".shstrtab\0");
        let info_name_off = shstr.len() as u32;
        shstr.extend_from_slice(info_sec_name.as_bytes());
        shstr.push(0);

        let mut info = Vec::new();
        info.extend_from_slice(&[0x04, 0x2f]); // EIFMT_SVAL, EIATTR_REGCOUNT
        info.extend_from_slice(&8u16.to_le_bytes());
        info.extend_from_slice(&0u32.to_le_bytes());
        info.extend_from_slice(&32u32.to_le_bytes());

        let shstr_off = 64u64;
        let info_off = shstr_off + shstr.len() as u64;
        let shoff = info_off + info.len() as u64;

        let mut elf = Vec::with_capacity(shoff as usize + 3 * 64);
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01");
        elf.extend_from_slice(&[0u8; 9]);
        elf.extend_from_slice(&2u16.to_le_bytes());
        elf.extend_from_slice(&190u16.to_le_bytes());
        elf.extend_from_slice(&1u32.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&shoff.to_le_bytes());
        elf.extend_from_slice(&0u32.to_le_bytes());
        elf.extend_from_slice(&64u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&64u16.to_le_bytes());
        elf.extend_from_slice(&3u16.to_le_bytes());
        elf.extend_from_slice(&1u16.to_le_bytes());
        elf.extend_from_slice(&shstr);
        elf.extend_from_slice(&info);

        let push_shdr = |buf: &mut Vec<u8>, name: u32, ty: u32, off: u64, sz: u64| {
            buf.extend_from_slice(&name.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&sz.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&4u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_shdr(&mut elf, 0, 0, 0, 0);
        push_shdr(&mut elf, shstr_name_off, 3, shstr_off, shstr.len() as u64);
        push_shdr(&mut elf, info_name_off, 0x7000_0000, info_off, info.len() as u64);
        elf
    }

    #[test]
    fn launch_descriptor_roundtrip_is_compact_and_checksummed() {
        let desc = LaunchDescriptor {
            abi_version: LAUNCH_ABI_VERSION,
            image_digest: [0xab; 32],
            recipe_key: [0xcd; 32],
            target_sm: TargetSm::Sm90a,
            grid: [4, 4, 1],
            block: [16, 16, 1],
            cluster: [0, 0, 0],
            smem_bytes: 1024,
            flags: 0,
            expected_args: 2,
            expected_rets: 1,
            entry_symbol: rime_ptx::leaf::GEMM_BF16_LEAF_SYMBOL.into(),
        };
        let raw = desc.encode_bytes();
        assert!(raw.len() < 164, "launch descriptor bloated: {} B", raw.len());
        let hex = desc.encode_hex();
        let decoded = LaunchDescriptor::decode_hex(&hex).unwrap();
        assert_eq!(decoded, desc);

        // 1-bit flip fails checksum verification.
        let mut bad_raw = raw.clone();
        bad_raw[20] ^= 0x01;
        assert!(LaunchDescriptor::decode_bytes(&bad_raw).is_err());
        assert!(LaunchDescriptor::decode_bytes(&raw[..raw.len() - 1]).is_err());

        // Legacy v1 LaunchDescriptor (abi_version == 1) must be rejected before launch.
        let legacy_desc = LaunchDescriptor {
            abi_version: 1,
            ..desc.clone()
        };
        assert!(matches!(
            LaunchDescriptor::decode_bytes(&legacy_desc.encode_bytes()),
            Err(FfiError::UnsupportedLaunchAbi { got: 1, expected: LAUNCH_ABI_VERSION })
        ));

        // 2D BF16 GEMM leaf must reject grid.z > 1 at the shared descriptor validation boundary.
        let bad_z = LaunchDescriptor {
            grid: [1, 1, 2],
            ..desc.clone()
        };
        assert!(matches!(
            bad_z.validate_geometry(),
            Err(FfiError::InvalidLaunchDescriptor(_))
        ));
        assert!(matches!(
            LaunchDescriptor::decode_bytes(&bad_z.encode_bytes()),
            Err(FfiError::InvalidLaunchDescriptor(_))
        ));

        // Legacy v1 KernelBundle (schema_version == 1) must be rejected on restore.
        let mut legacy_bundle = KernelBundle::new();
        legacy_bundle.schema_version = 1;
        assert!(matches!(
            KernelBundle::decode_and_verify(&legacy_bundle.encode()),
            Err(FfiError::UnsupportedBundleSchema { got: 1, expected: BUNDLE_SCHEMA_VERSION })
        ));
    }

    #[test]
    fn ptx_isa_44_percent_and_long_entry_symbols_roundtrip_in_bundle_and_launch() {
        let long_sym = format!("rime_{}", "a".repeat(1500));

        for sym in ["%entry", "_z0$1", "$kern", long_sym.as_str()] {
            let fake_cubin = minimal_elf_cubin_for_symbol(sym);
            let digest = *blake3::hash(&fake_cubin).as_bytes();
            let desc = LaunchDescriptor {
                abi_version: LAUNCH_ABI_VERSION,
                image_digest: digest,
                recipe_key: [0x22; 32],
                target_sm: TargetSm::Sm90a,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                cluster: [0, 0, 0],
                smem_bytes: 0,
                flags: 0,
                expected_args: 1,
                expected_rets: 1,
                entry_symbol: sym.to_string(),
            };
            let decoded = LaunchDescriptor::decode_bytes(&desc.encode_bytes()).expect(sym);
            assert_eq!(decoded.entry_symbol, sym);

            let mut bundle = KernelBundle::new();
            bundle
                .insert_verified(ImageEntry {
                    image_digest: digest,
                    recipe_key: [0x22; 32],
                    target_sm: TargetSm::Sm90a,
                    entry_symbol: sym.to_string(),
                    smem_bytes: 0,
                    uses_pdl: false,
                    required_features: 0,
                    reg_count: 32,
                    frame_bytes: 0,
                    cubin: fake_cubin,
                })
                .expect(sym);
            let dec_bundle = KernelBundle::decode_and_verify(&bundle.encode()).expect(sym);
            assert_eq!(
                dec_bundle.entries.get(&digest).expect("entry").entry_symbol,
                sym
            );
        }

        // Sectionless SHT_NULL ELF, metadata-only `.nv.info.<sym>`, symtab-free `.text.<sym>`,
        // device-only callee (no STO_CUDA_ENTRY), and wrong-symbol CUBINs must all be rejected.
        let multi_func =
            minimal_elf_cubin_with_funcs(&[("rime_entry_only", true), ("rime_expected", false)]);
        let multi_digest = *blake3::hash(&multi_func).as_bytes();
        let ok_entry = ImageEntry {
            image_digest: multi_digest,
            recipe_key: [0x33; 32],
            target_sm: TargetSm::Sm90a,
            entry_symbol: "rime_entry_only".into(),
            smem_bytes: 0,
            uses_pdl: false,
            required_features: 0,
            reg_count: 32,
            frame_bytes: 0,
            cubin: multi_func.clone(),
        };
        let mut ok_bundle = KernelBundle::new();
        ok_bundle.insert_verified(ok_entry).expect("exported kernel entry");
        assert!(KernelBundle::decode_and_verify(&ok_bundle.encode()).is_ok());

        let mut unlinked_reloc = minimal_elf_cubin_for_symbol("rime_expected");
        unlinked_reloc[16..18].copy_from_slice(&rime_ptx::cubin::ET_REL.to_le_bytes());

        for (label, bad_cubin) in [
            ("sectionless_sht_null", minimal_elf_cubin()),
            ("metadata_only_nv_info", minimal_metadata_only_cubin("rime_expected")),
            ("symtab_free_text", minimal_symtab_free_text_cubin("rime_expected")),
            ("unlinked_et_rel", unlinked_reloc),
            ("device_only_callee_no_sto_cuda_entry", multi_func),
            ("wrong_symbol_exec", minimal_elf_cubin_for_symbol("rime_other")),
        ] {
            let entry = ImageEntry {
                image_digest: *blake3::hash(&bad_cubin).as_bytes(),
                recipe_key: [0x33; 32],
                target_sm: TargetSm::Sm90a,
                entry_symbol: "rime_expected".into(),
                smem_bytes: 0,
                uses_pdl: false,
                required_features: 0,
                reg_count: 32,
                frame_bytes: 0,
                cubin: bad_cubin,
            };
            assert!(
                matches!(entry.verify(), Err(FfiError::InvalidBundle(_))),
                "ImageEntry::verify must reject {label}"
            );
            let mut bad_bundle = KernelBundle::new();
            bad_bundle.entries.insert(entry.image_digest, entry);
            assert!(
                matches!(
                    KernelBundle::decode_and_verify(&bad_bundle.encode()),
                    Err(FfiError::InvalidBundle(_))
                ),
                "KernelBundle::decode_and_verify must reject {label}"
            );
        }

        for invalid in ["", "%", "_", "$", "0bad", "a b", "a.b"] {
            assert!(
                !is_valid_ptx_symbol(invalid.as_bytes()),
                "must reject {invalid:?}"
            );
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(36)]
    fn verify_launch_descriptor_body_roundtrip_no_panic() {
        // Exercises exact production zero-alloc `encode_header_into` -> `decode_from` roundtrip
        // symbolically across all target SMs, grid/smem/flags/arities, and PTX symbol suffixes.
        let sm_choice: u8 = kani::any();
        let target_sm = match sm_choice % 5 {
            0 => TargetSm::Sm80,
            1 => TargetSm::Sm89,
            2 => TargetSm::Sm90a,
            3 => TargetSm::Sm100a,
            _ => TargetSm::Sm103a,
        };
        let sym_buf: [u8; 4] = [
            b'r',
            b'_',
            b'a' + (kani::any::<u8>() % 26),
            b'0' + (kani::any::<u8>() % 10),
        ];
        let digest_buf = [0x11u8; 32];
        let recipe_buf = [0x22u8; 32];
        let desc = LaunchDescriptorRef {
            abi_version: LAUNCH_ABI_VERSION,
            image_digest: &digest_buf,
            recipe_key: &recipe_buf,
            target_sm,
            grid: [kani::any(), 1, 1],
            block: [16, 16, 1],
            cluster: [0, 0, 0],
            smem_bytes: kani::any(),
            flags: kani::any(),
            expected_args: kani::any(),
            expected_rets: kani::any(),
            entry_symbol: &sym_buf,
        };
        let mut body = [0u8; LAUNCH_HEADER_BYTES + 4];
        desc.encode_header_into(&mut body);
        body[LAUNCH_HEADER_BYTES] = sym_buf[0];
        body[LAUNCH_HEADER_BYTES + 1] = sym_buf[1];
        body[LAUNCH_HEADER_BYTES + 2] = sym_buf[2];
        body[LAUNCH_HEADER_BYTES + 3] = sym_buf[3];
        let decoded = LaunchDescriptorRef::decode_from(&body).expect("valid body must decode");
        assert_eq!(decoded.abi_version, desc.abi_version);
        assert_eq!(decoded.target_sm, desc.target_sm);
        assert_eq!(decoded.grid, desc.grid);
        assert_eq!(decoded.block, desc.block);
        assert_eq!(decoded.cluster, desc.cluster);
        assert_eq!(decoded.smem_bytes, desc.smem_bytes);
        assert_eq!(decoded.flags, desc.flags);
        assert_eq!(decoded.expected_args, desc.expected_args);
        assert_eq!(decoded.expected_rets, desc.expected_rets);
        assert_eq!(decoded.image_digest[0], 0x11);
        assert_eq!(decoded.recipe_key[0], 0x22);
        assert_eq!(decoded.entry_symbol.len(), 4);
        assert_eq!(decoded.entry_symbol[2], sym_buf[2]);
        assert_eq!(decoded.entry_symbol[3], sym_buf[3]);
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_launch_descriptor_body_arbitrary_fields_no_panic() {
        // Exercises every parse, overflow, target_sm, sym_len, PTX symbol, and trailing-byte check
        // in production `LaunchDescriptorRef::decode_from` with zero heap allocations.
        let mut body = [0u8; LAUNCH_HEADER_BYTES + 4];
        body[0] = LAUNCH_MAGIC[0];
        body[1] = LAUNCH_MAGIC[1];
        body[2] = LAUNCH_MAGIC[2];
        body[3] = LAUNCH_MAGIC[3];
        let abi: u32 = kani::any();
        write_u32_le(&mut body, 4, abi);
        let sm_code: u16 = kani::any();
        write_u16_le(&mut body, 72, sm_code);
        body[74] = kani::any();
        body[75] = kani::any();
        let sym_len: u32 = kani::any();
        write_u32_le(&mut body, 120, sym_len);
        body[124] = kani::any();
        body[125] = kani::any();
        body[126] = kani::any();
        body[127] = kani::any();
        let body_len: usize = kani::any();
        kani::assume(body_len <= body.len());
        let _ = LaunchDescriptorRef::decode_from(&body[..body_len]);
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn verify_kernel_bundle_frames_arbitrary_header_no_panic() {
        // Exercises exact production `KernelBundle::decode_header` + `ImageEntryFrame::decode_from`
        // (magic, schema_version, count, target_sm, `checked_add` cursor bounds, PTX ISA §4.4 symbol,
        // and cubin length checks) across all `sym_len: u64` with zero heap allocations.
        let mut buf = [0u8; 124];
        buf[0] = BUNDLE_MAGIC[0];
        buf[1] = BUNDLE_MAGIC[1];
        buf[2] = BUNDLE_MAGIC[2];
        buf[3] = BUNDLE_MAGIC[3];
        buf[4] = BUNDLE_MAGIC[4];
        buf[5] = BUNDLE_MAGIC[5];
        buf[6] = BUNDLE_MAGIC[6];
        buf[7] = BUNDLE_MAGIC[7];
        let ver: u32 = kani::any();
        write_u32_le(&mut buf, 8, ver);
        let entry_count: u32 = kani::any();
        write_u32_le(&mut buf, 12, entry_count);
        let sm_code: u16 = kani::any();
        write_u16_le(&mut buf, 80, sm_code);
        let sym_len: u64 = kani::any();
        let sb = sym_len.to_le_bytes();
        buf[100] = sb[0];
        buf[101] = sb[1];
        buf[102] = sb[2];
        buf[103] = sb[3];
        buf[104] = sb[4];
        buf[105] = sb[5];
        buf[106] = sb[6];
        buf[107] = sb[7];
        buf[108] = kani::any();
        buf[109] = kani::any();
        let cubin_len: u64 = kani::any();
        let cb = cubin_len.to_le_bytes();
        buf[110] = cb[0];
        buf[111] = cb[1];
        buf[112] = cb[2];
        buf[113] = cb[3];
        buf[114] = cb[4];
        buf[115] = cb[5];
        buf[116] = cb[6];
        buf[117] = cb[7];
        let len: usize = kani::any();
        kani::assume(len <= buf.len());
        let mut cur = Cursor::new(&buf[..len]);
        if let Ok((_schema, count)) = KernelBundle::decode_header(&mut cur)
            && count > 0
        {
            let _ = ImageEntryFrame::decode_from(&mut cur);
        }
    }
}
