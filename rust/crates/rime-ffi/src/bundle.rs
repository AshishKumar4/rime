//! Content-addressed `KernelBundle` wire codec and compact HLO `LaunchDescriptor`.
//!
//! Design invariants:
//! - Call sites inside HLO/StableHLO carry ONLY a tiny `LaunchDescriptor` (~130 bytes) with a
//!   full 32-byte `image_digest` and minimal launch facts. Zero CUBIN bytes, zero filesystem
//!   paths, and zero process handles appear in HLO.
//! - One `KernelBundle` travels atomically alongside the serialized executable (`ahead.Executable`),
//!   storing each unique CUBIN binary at most ONCE (`cubin_digest` multiplicity == 1) and each
//!   unique launch record at most ONCE (`image_digest` multiplicity == 1), so multiple kernels or
//!   recipes sharing one CUBIN never overwrite each other and never duplicate CUBIN bytes.
//! - `KernelBundle::decode_and_verify` validates magic, version, framing, ELF64 `ET_EXEC` +
//!   `STO_CUDA_ENTRY` symbols, full 32-byte CUBIN BLAKE3 digests, and canonical launch-record
//!   digests before any image enters `ImageRegistry`.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::path::Path;

use rime_canon::framing::{blake3_domain, from_hex, to_hex};
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{PdlRoles, target_supports_pdl};

use crate::FfiError;

/// Provisional bundle wire schema version (bumped to 5 to authenticate separate verified
/// producer/consumer `PdlRoles` bits alongside Stage 4 `FormalKernelAbi` metadata inside
/// `LaunchRecord`, `RIMEREC1`, and `KernelBundle`).
pub const BUNDLE_SCHEMA_VERSION: u32 = 5;
/// Provisional launch descriptor ABI version (bumped to 2 for 64-byte `GemmLeafMeta` + grid-stride
/// leaf ABI; unfrozen until Stage 4 Hopper/Blackwell TMA+cluster ABI proof).
pub const LAUNCH_ABI_VERSION: u32 = 2;
/// Domain tag authenticating every launch-record identity (`image_digest`).
pub const LAUNCH_RECORD_DOMAIN: &[u8] = b"dew.rime.launch_record.v1";

const BUNDLE_MAGIC: &[u8; 8] = b"RIMEKB01";
const RECORD_FILE_MAGIC: &[u8; 8] = b"RIMEREC1";
const LAUNCH_MAGIC: &[u8; 4] = b"DWLD";
/// Fixed byte header before `entry_symbol` in `LaunchDescriptor` (magic + abi + 2x32B digests + sm + args/rets + 3x12B dims + smem + flags + u32 sym_len).
pub(crate) const LAUNCH_HEADER_BYTES: usize = 4 + 4 + 32 + 32 + 2 + 1 + 1 + 12 + 12 + 12 + 4 + 4 + 4;
pub(crate) const LAUNCH_CHECKSUM_BYTES: usize = 4;

/// Portable CUDA cluster CTA limit for `target_sm`, read directly from `rime-facts`'s
/// canonical architecture catalog (`0` for non-CUDA targets).
pub(crate) fn target_sm_max_cluster_ctas(target_sm: TargetSm) -> u32 {
    target_sm
        .ptx_arch_name()
        .and_then(rime_facts::catalog::architecture_for)
        .and_then(|arch| u32::try_from(arch.legality.portable_max_cluster_ctas).ok())
        .unwrap_or(0)
}

/// Metadata-only launch record committing to a deduplicated CUBIN via `cubin_digest`.
///
/// Stored on disk as `<image_digest_hex>.rimekb` (`RIMEREC1`) beside `<cubin_digest_hex>.rimecubin`
/// and inside `KernelBundle` v3 without duplicating CUBIN bytes across kernels or recipes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchRecord {
    pub image_digest: [u8; 32],
    pub cubin_digest: [u8; 32],
    pub recipe_key: [u8; 32],
    pub target_sm: TargetSm,
    pub entry_symbol: String,
    pub smem_bytes: u32,
    pub uses_pdl: bool,
    /// Verified separate PDL producer (`griddepcontrol.launch_dependents`) and consumer
    /// (`griddepcontrol.wait`) roles authenticated into `image_digest` (synced with `uses_pdl`).
    pub pdl_roles: PdlRoles,
    pub required_features: u32,
    pub reg_count: u32,
    pub frame_bytes: u32,
    /// Optional canonical `FormalKernelAbi` wire bytes (`RABI`) bound to Stage 4 kernels
    /// (empty for legacy Stage 1 BF16 leaf records). Authenticated into `image_digest`.
    pub abi_spec: Vec<u8>,
    /// Fingerprint of the assembler binary, version and exact flags. Absent
    /// for explicitly imported images whose semantic contract is external.
    assembler: Option<[u8; 32]>,
}

/// One verified launch record paired with its shared deduplicated CUBIN binary (`Arc<[u8]>`).
///
/// Owns a single [`LaunchRecord`] as the sole source of truth for launch-record fields, digest
/// computation, and `RIMEREC1` framing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageEntry {
    pub record: LaunchRecord,
    pub cubin: Arc<[u8]>,
}

/// Appends the canonical metadata bytes authenticated by `LAUNCH_RECORD_DOMAIN`.
#[allow(clippy::too_many_arguments)]
fn encode_record_metadata_into(
    out: &mut Vec<u8>,
    cubin_digest: &[u8; 32],
    recipe_key: &[u8; 32],
    target_sm: TargetSm,
    pdl_roles: PdlRoles,
    smem_bytes: u32,
    required_features: u32,
    reg_count: u32,
    frame_bytes: u32,
    entry_symbol: &str,
    abi_spec: &[u8],
) {
    out.extend_from_slice(cubin_digest);
    out.extend_from_slice(recipe_key);
    out.extend_from_slice(&target_sm.as_u16().to_le_bytes());
    out.push(u8::from(pdl_roles.any()));
    out.push(pdl_roles.to_bits());
    out.extend_from_slice(&smem_bytes.to_le_bytes());
    out.extend_from_slice(&required_features.to_le_bytes());
    out.extend_from_slice(&reg_count.to_le_bytes());
    out.extend_from_slice(&frame_bytes.to_le_bytes());
    write_len_bytes(out, entry_symbol.as_bytes());
    write_len_bytes(out, abi_spec);
}

/// Computes the canonical launch-record identity committing to `cubin_digest` and every launch
/// metadata field (including `pdl_roles` and `abi_spec`) so distinct symbols, PDL roles, ABIs,
/// or recipes sharing one CUBIN never collide.
#[allow(clippy::too_many_arguments)]
pub fn compute_record_digest(
    cubin_digest: &[u8; 32], recipe_key: &[u8; 32], target_sm: TargetSm,
    pdl_roles: PdlRoles, smem_bytes: u32, required_features: u32,
    reg_count: u32, frame_bytes: u32, entry_symbol: &str, abi_spec: &[u8],
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(100 + entry_symbol.len() + abi_spec.len());
    encode_record_metadata_into(
        &mut buf, cubin_digest, recipe_key, target_sm, pdl_roles,
        smem_bytes, required_features, reg_count, frame_bytes, entry_symbol, abi_spec,
    );
    blake3_domain(LAUNCH_RECORD_DOMAIN, &buf)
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
    InvalidBundlePdlFlags,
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
            WireDecodeError::InvalidBundlePdlFlags => {
                FfiError::InvalidBundle(Cow::Borrowed("invalid or inconsistent PDL flags"))
            }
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

/// Zero-allocation borrowed view of one deduplicated CUBIN frame in `KernelBundle` v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CubinFrame<'a> {
    cubin_digest: &'a [u8],
    cubin: &'a [u8],
}

impl<'a> CubinFrame<'a> {
    fn decode_from(cur: &mut Cursor<'a>) -> Result<Self, WireDecodeError> {
        let cubin_digest = cur.read_exact(32)?;
        let cubin = cur.read_len_bytes()?;
        Ok(Self {
            cubin_digest,
            cubin,
        })
    }

    fn digest_array(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out.copy_from_slice(self.cubin_digest);
        out
    }
}

/// Zero-allocation borrowed view of one metadata-only `LaunchRecord` wire frame (shared by
/// `KernelBundle` v3 and persistent `<image_digest>.rimekb` files).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaunchRecordFrame<'a> {
    image_digest: &'a [u8],
    cubin_digest: &'a [u8],
    recipe_key: &'a [u8],
    target_sm: TargetSm,
    entry_symbol: &'a [u8],
    smem_bytes: u32,
    uses_pdl: bool,
    pdl_roles: PdlRoles,
    required_features: u32,
    reg_count: u32,
    frame_bytes: u32,
    abi_spec: &'a [u8],
    assembler: Option<[u8; 32]>,
}

impl<'a> LaunchRecordFrame<'a> {
    fn decode_from(cur: &mut Cursor<'a>) -> Result<Self, WireDecodeError> {
        let image_digest = cur.read_exact(32)?;
        let cubin_digest = cur.read_exact(32)?;
        let recipe_key = cur.read_exact(32)?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code).ok_or(WireDecodeError::UnknownTargetSm(sm_code))?;
        let uses_pdl_byte = cur.read_u8()?;
        if uses_pdl_byte > 1 {
            return Err(WireDecodeError::InvalidBundlePdlFlags);
        }
        let uses_pdl = uses_pdl_byte != 0;
        let pdl_roles = PdlRoles::from_bits(cur.read_u8()?)
            .ok_or(WireDecodeError::InvalidBundlePdlFlags)?;
        if uses_pdl != pdl_roles.any() || (uses_pdl && !target_supports_pdl(target_sm)) {
            return Err(WireDecodeError::InvalidBundlePdlFlags);
        }
        let smem_bytes = cur.read_u32()?;
        let required_features = cur.read_u32()?;
        let reg_count = cur.read_u32()?;
        let frame_bytes = cur.read_u32()?;
        let entry_symbol = cur.read_len_bytes()?;
        if !is_valid_ptx_symbol(entry_symbol) {
            return Err(WireDecodeError::InvalidBundlePtxSymbol);
        }
        let payload = cur.read_len_bytes()?;
        let (assembler, abi_spec) = match payload.strip_prefix(GENERATED) {
            None => (None, payload),
            Some(rest) => {
                let (fp, abi) = rest.split_first_chunk::<32>().ok_or(WireDecodeError::UnexpectedEof)?;
                if abi.is_empty() { return Err(WireDecodeError::UnexpectedEof); }
                (Some(*fp), abi)
            }
        };

        Ok(Self {
            image_digest,
            cubin_digest,
            recipe_key,
            target_sm,
            entry_symbol,
            smem_bytes,
            uses_pdl,
            pdl_roles,
            required_features,
            reg_count,
            frame_bytes,
            abi_spec,
            assembler,
        })
    }

    fn into_owned(self) -> LaunchRecord {
        let mut image_digest = [0u8; 32];
        image_digest.copy_from_slice(self.image_digest);
        let mut cubin_digest = [0u8; 32];
        cubin_digest.copy_from_slice(self.cubin_digest);
        let mut recipe_key = [0u8; 32];
        recipe_key.copy_from_slice(self.recipe_key);
        let entry_symbol =
            String::from_utf8(self.entry_symbol.to_vec()).expect("validated ASCII PTX symbol");
        LaunchRecord {
            image_digest,
            cubin_digest,
            recipe_key,
            target_sm: self.target_sm,
            entry_symbol,
            smem_bytes: self.smem_bytes,
            uses_pdl: self.uses_pdl,
            pdl_roles: self.pdl_roles,
            required_features: self.required_features,
            reg_count: self.reg_count,
            frame_bytes: self.frame_bytes,
            abi_spec: self.abi_spec.to_vec(),
            assembler: self.assembler,
        }
    }
}

/// Minimum serialized bytes of one `CubinFrame` (32-byte digest + 8-byte length prefix).
const MIN_CUBIN_FRAME_BYTES: usize = 32 + 8;
/// Minimum serialized bytes of one `LaunchRecordFrame` (3×32-byte digests + 2B SM + 2B flags +
/// 4×4B u32 metadata + 8-byte symbol length prefix + >=1-byte non-empty PTX symbol + 8-byte abi_spec len).
const MIN_LAUNCH_RECORD_FRAME_BYTES: usize = 32 + 32 + 32 + 2 + 2 + 16 + 8 + 1 + 8;

impl LaunchRecord {
    /// Constructs a `LaunchRecord` with empty `abi_spec` (legacy Stage 1 leaf path).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cubin_digest: [u8; 32], recipe_key: [u8; 32], target_sm: TargetSm, entry_symbol: String,
        smem_bytes: u32, pdl_roles: PdlRoles, required_features: u32,
        reg_count: u32, frame_bytes: u32,
    ) -> Self {
        Self::new_with_abi(
            cubin_digest, recipe_key, target_sm, entry_symbol, smem_bytes,
            pdl_roles, required_features, reg_count, frame_bytes, Vec::new(),
        )
    }

    /// Constructs a `LaunchRecord` with verified producer/consumer [`PdlRoles`] authenticated
    /// into `image_digest` alongside `abi_spec`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_abi(
        cubin_digest: [u8; 32], recipe_key: [u8; 32], target_sm: TargetSm, entry_symbol: String,
        smem_bytes: u32, pdl_roles: PdlRoles, required_features: u32,
        reg_count: u32, frame_bytes: u32, abi_spec: Vec<u8>,
    ) -> Self {
        let uses_pdl = pdl_roles.any();
        let image_digest = compute_record_digest(
            &cubin_digest, &recipe_key, target_sm, pdl_roles, smem_bytes,
            required_features, reg_count, frame_bytes, &entry_symbol, &abi_spec,
        );
        Self {
            image_digest, cubin_digest, recipe_key, target_sm, entry_symbol,
            smem_bytes, uses_pdl, pdl_roles, required_features, reg_count, frame_bytes, abi_spec, assembler: None,
        }
    }

    pub fn assembler(&self) -> Option<&[u8; 32]> {
        self.assembler.as_ref()
    }

    // External v5 records contain bare RABI bytes. Generated records use
    // a tagged envelope in the same length-delimited field.
    fn wire_abi(&self) -> Cow<'_, [u8]> {
        match &self.assembler {
            Some(fp) => Cow::Owned([GENERATED, fp, &self.abi_spec].concat()),
            None => Cow::Borrowed(&self.abi_spec),
        }
    }

    fn digest(&self) -> [u8; 32] {
        compute_record_digest(
            &self.cubin_digest, &self.recipe_key, self.target_sm, self.pdl_roles,
            self.smem_bytes, self.required_features, self.reg_count, self.frame_bytes,
            &self.entry_symbol, &self.wire_abi(),
        )
    }

    /// Appends this launch record's wire frame (`image_digest` + canonical metadata) to `out`.
    pub fn encode_frame_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.image_digest);
        encode_record_metadata_into(
            out, &self.cubin_digest, &self.recipe_key, self.target_sm, self.pdl_roles,
            self.smem_bytes, self.required_features, self.reg_count, self.frame_bytes,
            &self.entry_symbol, &self.wire_abi(),
        );
    }

    /// Verifies that `self.entry_symbol` is a valid PTX symbol, PDL flags/roles are mutually
    /// consistent and legal on `self.target_sm`, `self.abi_spec` (when non-empty) decodes to a
    /// valid `FormalKernelAbi` matching `self.smem_bytes`, and `self.image_digest` matches the
    /// canonical domain-separated BLAKE3 digest over `self.cubin_digest` and metadata.
    pub fn verify_record_digest(&self) -> Result<(), FfiError> {
        if !is_valid_ptx_symbol(self.entry_symbol.as_bytes()) {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "invalid PTX entry symbol",
            )));
        }
        if self.uses_pdl != self.pdl_roles.any()
            || (self.uses_pdl && !target_supports_pdl(self.target_sm))
        {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "invalid or inconsistent PDL flags",
            )));
        }
        if !self.abi_spec.is_empty() {
            let abi = rime_ptx::codegen::abi::decode_formal_abi(&self.abi_spec).map_err(|msg| {
                FfiError::InvalidBundle(Cow::Owned(format!("invalid FormalKernelAbi: {msg}")))
            })?;
            if abi.smem_bytes != self.smem_bytes {
                return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                    "LaunchRecord smem_bytes ({}) != FormalKernelAbi smem_bytes ({})",
                    self.smem_bytes, abi.smem_bytes
                ))));
            }
        }
        let computed = self.digest();
        if computed != self.image_digest {
            return Err(FfiError::DigestMismatch {
                digest: to_hex(&self.image_digest),
                computed: to_hex(&computed),
            });
        }
        Ok(())
    }

    /// Encodes this launch record into the canonical self-verifying `RIMEREC1` on-disk frame.
    pub fn encode_file(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(136 + self.entry_symbol.len());
        out.extend_from_slice(RECORD_FILE_MAGIC);
        out.extend_from_slice(&BUNDLE_SCHEMA_VERSION.to_le_bytes());
        self.encode_frame_into(&mut out);
        out
    }

    /// Decodes and cryptographically verifies a `RIMEREC1` on-disk launch-record file.
    pub fn decode_and_verify_file(bytes: &[u8]) -> Result<Self, FfiError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_exact(8)?;
        if magic != RECORD_FILE_MAGIC {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "bad launch record magic header",
            )));
        }
        let schema_version = cur.read_u32()?;
        if schema_version != BUNDLE_SCHEMA_VERSION {
            return Err(FfiError::UnsupportedBundleSchema {
                got: schema_version,
                expected: BUNDLE_SCHEMA_VERSION,
            });
        }
        let record = LaunchRecordFrame::decode_from(&mut cur)?.into_owned();
        if !cur.is_empty() {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "trailing bytes after launch record",
            )));
        }
        record.verify_record_digest()?;
        Ok(record)
    }

    pub fn into_entry(self, cubin: Arc<[u8]>) -> ImageEntry {
        ImageEntry {
            record: self,
            cubin,
        }
    }
}

const GENERATED: &[u8] = b"RGEN1";

/// A compiler entry with its emitted text and exact ABI. Installation
/// assembles this text, so a caller never supplies a second binary or roles.
#[derive(Debug, PartialEq, Eq)]
pub struct CertifiedSource {
    target: TargetSm,
    entry: String,
    ptx: String,
    abi: Vec<u8>,
    smem: u32,
}

impl CertifiedSource {
    pub fn from_kernel(kernel: &rime_ptx::codegen::ir::GeneratedKernel, abi: Vec<u8>) -> Result<Self, FfiError> {
        use rime_ptx::codegen::abi::decode_formal_abi;

        if decode_formal_abi(&abi).map_err(|msg| FfiError::InvalidBundle(msg.into()))? != kernel.formal_abi {
            return Err(FfiError::InvalidBundle("compiler ABI mismatch".into()));
        }
        kernel.verify_emission()
            .map_err(|msg| FfiError::InvalidBundle(msg.into()))?;
        Ok(Self {
            target: kernel.module.target_sm,
            entry: kernel.symbol.clone(),
            ptx: kernel.ptx_text.clone(),
            abi,
            smem: kernel.formal_abi.smem_bytes,
        })
    }

    pub fn assemble(
        &self, recipe: [u8; 32], assembler: &Path, scratch: &Path, flags: &[String],
    ) -> Result<ImageEntry, FfiError> {
        use rime_ptx::ptxas::{assemble_ptx, fingerprint_ptxas, ptxas_flags};
        let fp = fingerprint_ptxas(assembler, &ptxas_flags(self.target, flags)?)?;
        let assembled = assemble_ptx(&self.ptx, self.target, assembler, scratch, flags)?;
        let roles = rime_ptx::codegen::abi::ptx_entry_pdl_roles(&self.ptx, &self.entry);
        let kernel = exported(&assembled.info, &self.entry)?;
        let mut record = LaunchRecord::new_with_abi(
            assembled.cubin_blake3, recipe, self.target, self.entry.clone(), self.smem, roles, 0,
            kernel.registers, kernel.frame_bytes, self.abi.clone(),
        );
        record.assembler = Some(fp.digest());
        record.image_digest = record.digest();
        record.verify_resources(&assembled.info)?;
        Ok(record.into_entry(assembled.cubin.into()))
    }
}

fn exported<'a>(info: &'a rime_ptx::cubin::CubinInfo, symbol: &str) -> Result<&'a rime_ptx::cubin::KernelCubinInfo, FfiError> {
    info.kernels.iter().find(|k| k.name == symbol && k.has_text && k.is_kernel_entry)
        .ok_or_else(|| FfiError::InvalidBundle(format!("missing CUDA kernel entry {symbol:?}").into()))
}

impl LaunchRecord {
    fn verify_resources(&self, info: &rime_ptx::cubin::CubinInfo) -> Result<(), FfiError> {
        let kernel = exported(info, &self.entry_symbol)?;
        let sm = info.elf_sm;
        if Some(sm) != self.target_sm.elf_sm_number() {
            return Err(FfiError::InvalidBundle("kernel target disagrees with ELF".into()));
        }
        if (kernel.has_regcount && kernel.registers != self.reg_count) || kernel.frame_bytes != self.frame_bytes {
            return Err(FfiError::InvalidBundle("kernel resources disagree with ELF".into()));
        }
        Ok(())
    }
}

impl ImageEntry {
    /// Constructs an `ImageEntry` computing both `cubin_digest` (raw CUBIN BLAKE3) and
    /// `image_digest` (canonical launch-record BLAKE3 committing to `cubin_digest` + metadata).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cubin: impl Into<Arc<[u8]>>, recipe_key: [u8; 32], target_sm: TargetSm,
        entry_symbol: String, smem_bytes: u32, pdl_roles: PdlRoles,
        required_features: u32, reg_count: u32, frame_bytes: u32,
    ) -> Self {
        Self::new_with_abi(
            cubin, recipe_key, target_sm, entry_symbol, smem_bytes,
            pdl_roles, required_features, reg_count, frame_bytes, Vec::new(),
        )
    }

    /// Imports an external executable. The provider vouches for ABI and PDL semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_abi(
        cubin: impl Into<Arc<[u8]>>, recipe_key: [u8; 32], target_sm: TargetSm,
        entry_symbol: String, smem_bytes: u32, pdl_roles: PdlRoles,
        required_features: u32, reg_count: u32, frame_bytes: u32, abi_spec: Vec<u8>,
    ) -> Self {
        let cubin: Arc<[u8]> = cubin.into();
        let cubin_digest = *blake3::hash(&cubin).as_bytes();
        let record = LaunchRecord::new_with_abi(
            cubin_digest, recipe_key, target_sm, entry_symbol, smem_bytes,
            pdl_roles, required_features, reg_count, frame_bytes, abi_spec,
        );
        Self { record, cubin }
    }

    /// Encodes ONLY the compact metadata-only `RIMEREC1` launch record (zero CUBIN copying).
    pub fn encode_record_file(&self) -> Vec<u8> {
        self.record.encode_file()
    }

    /// Verifies `self.record.entry_symbol` syntax and `self.record.image_digest`.
    pub fn verify_record_digest(&self) -> Result<(), FfiError> {
        self.record.verify_record_digest()
    }

    /// Verifies raw CUBIN bytes against `expected_digest` and requires a linked ELF64 `ET_EXEC`
    /// binary, returning parsed `CubinInfo` once for all launch records sharing that CUBIN.
    pub fn verify_cubin_bytes(
        cubin: &[u8],
        expected_digest: &[u8; 32],
    ) -> Result<rime_ptx::cubin::CubinInfo, FfiError> {
        let computed = *blake3::hash(cubin).as_bytes();
        if computed != *expected_digest {
            return Err(FfiError::DigestMismatch {
                digest: to_hex(expected_digest),
                computed: to_hex(&computed),
            });
        }
        let info = rime_ptx::cubin::inspect_cubin(cubin)?;
        if !info.is_executable() {
            return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                "CUBIN is not a linked executable (expected ET_EXEC={}, got e_type={})",
                rime_ptx::cubin::ET_EXEC,
                info.elf_type
            ))));
        }
        Ok(info)
    }

    /// Verifies launch-record digest, CUBIN BLAKE3 digest, linked ELF64 `ET_EXEC` format, and
    /// exported launchable CUDA kernel entry (`STT_FUNC` + `STO_CUDA_ENTRY`).
    pub fn verify(&self) -> Result<(), FfiError> {
        self.record.verify_record_digest()?;
        let info = Self::verify_cubin_bytes(&self.cubin, &self.record.cubin_digest)?;
        self.record.verify_resources(&info)
    }
}

/// Deduplicated CUBIN binary table inside a [`KernelBundle`].
pub type BundleCubins = BTreeMap<[u8; 32], Arc<[u8]>>;

/// Verified launch-record table inside a [`KernelBundle`].
pub type BundleEntries = BTreeMap<[u8; 32], ImageEntry>;

/// Atomic deduplicated bundle carried beside a serialized XLA executable: stores each unique
/// CUBIN binary ONCE in `cubins` and each unique launch record ONCE in `entries`.
///
/// Fields stay private so constructible bundles always satisfy schema v3, exact `image_digest`
/// map keys, shared `Arc<[u8]>` CUBIN references, and zero unreferenced CUBINs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelBundle {
    schema_version: u32,
    cubins: BundleCubins,
    entries: BundleEntries,
}

impl Default for KernelBundle {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelBundle {
    pub fn new() -> Self {
        Self {
            schema_version: BUNDLE_SCHEMA_VERSION,
            cubins: BTreeMap::new(),
            entries: BTreeMap::new(),
        }
    }

    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    pub fn cubins(&self) -> &BundleCubins {
        &self.cubins
    }

    pub fn entries(&self) -> &BundleEntries {
        &self.entries
    }

    pub(crate) fn insert_already_verified(&mut self, mut entry: ImageEntry) {
        let shared = self
            .cubins
            .entry(entry.record.cubin_digest)
            .or_insert_with(|| Arc::clone(&entry.cubin));
        entry.cubin = Arc::clone(shared);
        self.entries.insert(entry.record.image_digest, entry);
    }

    pub(crate) fn into_parts(self) -> (BundleCubins, BundleEntries) {
        (self.cubins, self.entries)
    }

    pub fn insert_verified(&mut self, entry: ImageEntry) -> Result<(), FfiError> {
        entry.verify()?;
        self.insert_already_verified(entry);
        Ok(())
    }

    /// Verifies schema v3, every unique CUBIN ONCE, every launch record ONCE, and exact key-set
    /// parity between `self.cubins` and referenced entries (matching `decode_and_verify` exactly).
    pub fn verify(&self) -> Result<(), FfiError> {
        if self.schema_version != BUNDLE_SCHEMA_VERSION {
            return Err(FfiError::UnsupportedBundleSchema {
                got: self.schema_version,
                expected: BUNDLE_SCHEMA_VERSION,
            });
        }
        let mut verified_cubins: HashMap<[u8; 32], rime_ptx::cubin::CubinInfo> =
            HashMap::with_capacity(self.cubins.len());
        let mut referenced_cubins: HashSet<[u8; 32]> = HashSet::with_capacity(self.cubins.len());
        for (digest, cubin) in &self.cubins {
            let info = ImageEntry::verify_cubin_bytes(cubin, digest)?;
            verified_cubins.insert(*digest, info);
        }
        for (key, entry) in &self.entries {
            if *key != entry.record.image_digest {
                return Err(FfiError::InvalidBundle(Cow::Borrowed(
                    "bundle entry key does not match entry image_digest",
                )));
            }
            entry.record.verify_record_digest()?;
            let Some(bundled) = self.cubins.get(&entry.record.cubin_digest) else {
                return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                    "launch record references unknown cubin_digest {}",
                    to_hex(&entry.record.cubin_digest)
                ))));
            };
            if !Arc::ptr_eq(bundled, &entry.cubin) && bundled.as_ref() != entry.cubin.as_ref() {
                return Err(FfiError::InvalidBundle(Cow::Borrowed(
                    "bundle entry CUBIN bytes disagree with deduplicated cubins table",
                )));
            }
            let info = &verified_cubins[&entry.record.cubin_digest];
            entry.record.verify_resources(info)?;
            referenced_cubins.insert(entry.record.cubin_digest);
        }
        if referenced_cubins.len() != self.cubins.len() {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "bundle contains unreferenced CUBIN binary",
            )));
        }
        Ok(())
    }

    /// Encodes the bundle with unambiguous length-delimited binary framing directly from
    /// `self.cubins` and `self.entries` without implicit table synthesis.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&(self.cubins.len() as u32).to_le_bytes());
        for (cubin_digest, cubin) in &self.cubins {
            out.extend_from_slice(cubin_digest);
            write_len_bytes(&mut out, cubin);
        }
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for entry in self.entries.values() {
            entry.record.encode_frame_into(&mut out);
        }
        out
    }

    /// Decodes and validates the 16-byte `KernelBundle` header (`magic`, `schema_version`, `cubin_count`).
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
        let cubin_count = cur.read_u32()? as usize;
        Ok((schema_version, cubin_count))
    }

    /// Decodes a `KernelBundle` v3 and verifies EVERY unique CUBIN (BLAKE3 + ELF64 `ET_EXEC`)
    /// ONCE and EVERY launch record (`image_digest` + `STO_CUDA_ENTRY`) ONCE before returning.
    pub fn decode_and_verify(bytes: &[u8]) -> Result<Self, FfiError> {
        let mut cur = Cursor::new(bytes);
        let (schema_version, cubin_count) = Self::decode_header(&mut cur)?;
        if cubin_count > cur.remaining() / MIN_CUBIN_FRAME_BYTES {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "declared cubin count exceeds remaining bundle bytes",
            )));
        }
        let mut cubins: BTreeMap<[u8; 32], Arc<[u8]>> = BTreeMap::new();
        let mut cubin_infos: HashMap<[u8; 32], rime_ptx::cubin::CubinInfo> = HashMap::new();

        for _ in 0..cubin_count {
            let frame = CubinFrame::decode_from(&mut cur)?;
            let digest = frame.digest_array();
            if cubins.contains_key(&digest) {
                return Err(FfiError::InvalidBundle(Cow::Borrowed(
                    "duplicate cubin_digest in bundle (multiplicity must be 1)",
                )));
            }
            let info = ImageEntry::verify_cubin_bytes(frame.cubin, &digest)?;
            cubins.insert(digest, Arc::from(frame.cubin));
            cubin_infos.insert(digest, info);
        }

        let entry_count = cur.read_u32()? as usize;
        if entry_count > cur.remaining() / MIN_LAUNCH_RECORD_FRAME_BYTES {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "declared launch record count exceeds remaining bundle bytes",
            )));
        }
        let mut entries: BTreeMap<[u8; 32], ImageEntry> = BTreeMap::new();
        let mut referenced: HashSet<[u8; 32]> = HashSet::new();

        for _ in 0..entry_count {
            let record = LaunchRecordFrame::decode_from(&mut cur)?.into_owned();
            if entries.contains_key(&record.image_digest) {
                return Err(FfiError::InvalidBundle(Cow::Borrowed(
                    "duplicate image_digest in bundle (multiplicity must be 1)",
                )));
            }
            record.verify_record_digest()?;
            let Some(cubin) = cubins.get(&record.cubin_digest) else {
                return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                    "launch record references unknown cubin_digest {}",
                    to_hex(&record.cubin_digest)
                ))));
            };
            let info = &cubin_infos[&record.cubin_digest];
            record.verify_resources(info)?;
            referenced.insert(record.cubin_digest);
            let entry = record.into_entry(Arc::clone(cubin));
            entries.insert(entry.record.image_digest, entry);
        }

        if referenced.len() != cubins.len() {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "bundle contains unreferenced CUBIN binary",
            )));
        }
        if !cur.is_empty() {
            return Err(FfiError::InvalidBundle(Cow::Borrowed(
                "trailing bytes after bundle entries",
            )));
        }

        Ok(Self {
            schema_version,
            cubins,
            entries,
        })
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
        let bytes = decode_hex_slice(b)?;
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
    /// Delegates directly to the Verus-verified `ffi_abi::validate_and_pack_launch_dims`.
    pub fn validate_geometry(&self) -> Result<(), FfiError> {
        self.validate_and_pack_geometry().map(|_| ())
    }

    pub(crate) fn validate_and_pack_geometry(
        &self,
    ) -> Result<crate::ffi_abi::PackedLaunchDims, FfiError> {
        use crate::ffi_abi::{LaunchDimError, validate_and_pack_launch_dims};
        use crate::handler::GEMM_BF16_LEAF_SYMBOL;
        use rime_ptx::codegen::abi::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z};
        let require_grid_z_one = self.entry_symbol == GEMM_BF16_LEAF_SYMBOL;
        let max_cluster_ctas = target_sm_max_cluster_ctas(self.target_sm);
        let [gx, gy, gz] = self.grid;
        validate_and_pack_launch_dims(
            self.grid,
            self.block,
            self.cluster,
            require_grid_z_one,
            max_cluster_ctas,
        )
        .map_err(|err| match err {
            LaunchDimError::UnsupportedTarget => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "target {} is not a supported CUDA launch target",
                    self.target_sm
                )))
            }
            LaunchDimError::GridX => FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch grid.x={gx} outside legal CUDA range 1..={CUDA_MAX_GRID_X}"
            ))),
            LaunchDimError::GridY => FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch grid.y={gy} outside legal CUDA range 1..={CUDA_MAX_GRID_Y}"
            ))),
            LaunchDimError::GridZ => FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "launch grid.z={gz} outside legal CUDA range 1..={CUDA_MAX_GRID_Z}"
            ))),
            LaunchDimError::GridZNotOne => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "2D leaf {GEMM_BF16_LEAF_SYMBOL} requires grid.z == 1, got {gz}"
                )))
            }
            LaunchDimError::BlockDim => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "launch block {:?} outside legal CUDA block limits",
                    self.block
                )))
            }
            LaunchDimError::BlockThreads => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "launch block {:?} exceeds 1024 threads per block",
                    self.block
                )))
            }
            LaunchDimError::ClusterPartialZero => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "invalid partial-zero cluster dims {:?}",
                    self.cluster
                )))
            }
            LaunchDimError::ClusterUnsupportedOnTarget => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "target {} does not support non-trivial cluster dims {:?}",
                    self.target_sm, self.cluster
                )))
            }
            LaunchDimError::ClusterLimitExceeded => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "launch cluster {:?} exceeds portable {} CTA limit on {}",
                    self.cluster, max_cluster_ctas, self.target_sm
                )))
            }
            LaunchDimError::GridNotDivisibleByCluster => {
                FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                    "launch grid {:?} is not divisible by cluster {:?}",
                    self.grid, self.cluster
                )))
            }
        })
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

pub(crate) fn decode_hex_slice(b: &[u8]) -> Result<Vec<u8>, FfiError> {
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
    Ok(bytes)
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

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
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
    pub(crate) fn minimal_elf_cubin_with_funcs(target: TargetSm, funcs: &[(&str, bool)]) -> Vec<u8> {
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
        elf[7..9].copy_from_slice(&[41, 8]); // CUDA V2
        elf.extend_from_slice(&(target.elf_sm_number().unwrap() << 8).to_le_bytes());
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
    pub(crate) fn minimal_elf_cubin_for_symbol(target: TargetSm, sym: &str) -> Vec<u8> {
        minimal_elf_cubin_with_funcs(target, &[(sym, true)])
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
    fn imported_architecture_agrees_with_each_cuda_elf_abi() {
        let mut unmarked = minimal_elf_cubin_for_symbol(TargetSm::Sm90a, "entry");
        unmarked[48..52].fill(0);
        let unmarked = ImageEntry::new(unmarked, [0; 32], TargetSm::Sm90a, "entry".into(), 0, PdlRoles::NONE, 0, 0, 0);
        assert!(matches!(unmarked.verify(), Err(FfiError::InvalidBundle(_))));
        for (version, flags, sm) in [(7, 0x005a_055au32, TargetSm::Sm90a), (8, 0x0600_6702, TargetSm::Sm103a)] {
            let mut bytes = minimal_elf_cubin_for_symbol(TargetSm::Sm90a, "entry");
            bytes[8] = version;
            bytes[48..52].copy_from_slice(&flags.to_le_bytes());
            let image = |target| ImageEntry::new(
                bytes.clone(), [0; 32], target, "entry".into(), 0, PdlRoles::NONE, 0, 0, 0,
            );
            image(sm).verify().unwrap();
            assert!(matches!(image(TargetSm::Sm86).verify(), Err(FfiError::InvalidBundle(_))));
        }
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
            entry_symbol: crate::handler::GEMM_BF16_LEAF_SYMBOL.into(),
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

        // Cluster divisibility, target support (sm_80 and non-CUDA targets reject clusters),
        // portable CTA limit from `rime-facts`, and valid cluster launch packing.
        let tpu_target = LaunchDescriptor {
            target_sm: TargetSm::TpuV6e,
            ..desc.clone()
        };
        assert!(tpu_target.validate_geometry().is_err());
        let non_divisible_cluster = LaunchDescriptor {
            target_sm: TargetSm::Sm90a,
            grid: [3, 1, 1],
            cluster: [2, 1, 1],
            ..desc.clone()
        };
        assert!(non_divisible_cluster.validate_geometry().is_err());
        let sm80_cluster = LaunchDescriptor {
            target_sm: TargetSm::Sm80,
            grid: [4, 1, 1],
            cluster: [2, 1, 1],
            ..desc.clone()
        };
        assert!(sm80_cluster.validate_geometry().is_err());
        let over_limit_cluster = LaunchDescriptor {
            target_sm: TargetSm::Sm90a,
            grid: [16, 1, 1],
            cluster: [16, 1, 1],
            ..desc.clone()
        };
        assert!(over_limit_cluster.validate_geometry().is_err());
        let valid_cluster = LaunchDescriptor {
            target_sm: TargetSm::Sm90a,
            grid: [4, 2, 1],
            cluster: [2, 2, 1],
            ..desc.clone()
        };
        let packed = valid_cluster.validate_and_pack_geometry().unwrap();
        assert_eq!(packed.cluster, [2, 2, 1]);
        let sm80_trivial_cluster = LaunchDescriptor {
            target_sm: TargetSm::Sm80,
            grid: [3, 1, 1],
            cluster: [1, 1, 1],
            ..desc.clone()
        };
        assert_eq!(
            sm80_trivial_cluster.validate_and_pack_geometry().unwrap().cluster,
            [0, 0, 0]
        );

        // Legacy v1..v4 KernelBundles must be rejected on restore.
        for legacy_ver in [1u32, 2, 3, 4] {
            let mut legacy_bundle = KernelBundle::new();
            legacy_bundle.schema_version = legacy_ver;
            assert!(matches!(
                KernelBundle::decode_and_verify(&legacy_bundle.encode()),
                Err(FfiError::UnsupportedBundleSchema {
                    got,
                    expected: BUNDLE_SCHEMA_VERSION
                }) if got == legacy_ver
            ));
        }
    }

    #[test]
    fn ptx_isa_44_percent_and_long_entry_symbols_roundtrip_in_bundle_and_launch() {
        let long_sym = format!("rime_{}", "a".repeat(1500));

        for sym in ["%entry", "_z0$1", "$kern", long_sym.as_str()] {
            let fake_cubin = minimal_elf_cubin_for_symbol(TargetSm::Sm90a, sym);
            let entry = ImageEntry::new(
                fake_cubin,
                [0x22; 32],
                TargetSm::Sm90a,
                sym.to_string(),
                0,
                PdlRoles::NONE,
                0,
                32,
                0,
            );
            let digest = entry.record.image_digest;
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
            bundle.insert_verified(entry).expect(sym);
            let dec_bundle = KernelBundle::decode_and_verify(&bundle.encode()).expect(sym);
            assert_eq!(dec_bundle.cubins.len(), 1);
            assert_eq!(
                dec_bundle.entries.get(&digest).expect("entry").record.entry_symbol,
                sym
            );
        }

        // Sectionless SHT_NULL ELF, metadata-only `.nv.info.<sym>`, symtab-free `.text.<sym>`,
        // device-only callee (no STO_CUDA_ENTRY), and wrong-symbol CUBINs must all be rejected.
        let multi_func =
            minimal_elf_cubin_with_funcs(TargetSm::Sm90a, &[("rime_entry_only", true), ("rime_expected", false)]);
        let ok_entry = ImageEntry::new(
            multi_func.clone(),
            [0x33; 32],
            TargetSm::Sm90a,
            "rime_entry_only".into(),
            0,
            PdlRoles::NONE,
            0,
            32,
            0,
        );
        let mut ok_bundle = KernelBundle::new();
        ok_bundle.insert_verified(ok_entry).expect("exported kernel entry");
        assert!(KernelBundle::decode_and_verify(&ok_bundle.encode()).is_ok());

        // Two distinct exported kernels sharing ONE CUBIN deduplicate the CUBIN on the wire.
        let two_kern = minimal_elf_cubin_with_funcs(TargetSm::Sm90a, &[("rime_k_a", true), ("rime_k_b", true)]);
        let e_a = ImageEntry::new(
            two_kern.clone(),
            [0x41; 32],
            TargetSm::Sm90a,
            "rime_k_a".into(),
            0,
            PdlRoles::NONE,
            0,
            32,
            0,
        );
        let e_b = ImageEntry::new(
            two_kern,
            [0x42; 32],
            TargetSm::Sm90a,
            "rime_k_b".into(),
            0,
            PdlRoles::NONE,
            0,
            32,
            0,
        );
        assert_eq!(e_a.record.cubin_digest, e_b.record.cubin_digest);
        assert_ne!(e_a.record.image_digest, e_b.record.image_digest);
        let mut shared_bundle = KernelBundle::new();
        shared_bundle.insert_verified(e_a.clone()).unwrap();
        shared_bundle.insert_verified(e_b.clone()).unwrap();
        assert_eq!(shared_bundle.cubins.len(), 1);
        assert_eq!(shared_bundle.entries.len(), 2);
        let dec_shared = KernelBundle::decode_and_verify(&shared_bundle.encode()).unwrap();
        assert_eq!(dec_shared.cubins.len(), 1);
        assert_eq!(dec_shared.entries.len(), 2);
        assert!(Arc::ptr_eq(
            &dec_shared.entries[&e_a.record.image_digest].cubin,
            &dec_shared.entries[&e_b.record.image_digest].cubin,
        ));

        // Unchecked wire counts MUST be rejected before allocating memory.
        let mut huge_cubins = Vec::new();
        huge_cubins.extend_from_slice(BUNDLE_MAGIC);
        huge_cubins.extend_from_slice(&BUNDLE_SCHEMA_VERSION.to_le_bytes());
        huge_cubins.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            KernelBundle::decode_and_verify(&huge_cubins),
            Err(FfiError::InvalidBundle(_))
        ));
        let mut huge_entries = Vec::new();
        huge_entries.extend_from_slice(BUNDLE_MAGIC);
        huge_entries.extend_from_slice(&BUNDLE_SCHEMA_VERSION.to_le_bytes());
        huge_entries.extend_from_slice(&0u32.to_le_bytes());
        huge_entries.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            KernelBundle::decode_and_verify(&huge_entries),
            Err(FfiError::InvalidBundle(_))
        ));

        // In-memory `verify()` and wire `decode_and_verify(&encode())` must agree on schema v3
        // and exact key-set membership (rejecting orphan CUBIN A paired with unindexed entry B).
        let mut wrong_schema = shared_bundle.clone();
        wrong_schema.schema_version = BUNDLE_SCHEMA_VERSION - 1;
        assert!(matches!(
            wrong_schema.verify(),
            Err(FfiError::UnsupportedBundleSchema {
                got,
                expected: BUNDLE_SCHEMA_VERSION
            }) if got == BUNDLE_SCHEMA_VERSION - 1
        ));
        assert!(matches!(
            KernelBundle::decode_and_verify(&wrong_schema.encode()),
            Err(FfiError::UnsupportedBundleSchema {
                got,
                expected: BUNDLE_SCHEMA_VERSION
            }) if got == BUNDLE_SCHEMA_VERSION - 1
        ));

        let other_cubin = minimal_elf_cubin_for_symbol(TargetSm::Sm90a, "rime_k_other");
        let e_other = ImageEntry::new(
            other_cubin,
            [0x43; 32],
            TargetSm::Sm90a,
            "rime_k_other".into(),
            0,
            PdlRoles::NONE,
            0,
            32,
            0,
        );
        let mut mismatched_bundle = KernelBundle::new();
        mismatched_bundle
            .cubins
            .insert(e_a.record.cubin_digest, Arc::clone(&e_a.cubin));
        mismatched_bundle
            .entries
            .insert(e_other.record.image_digest, e_other);
        assert!(matches!(
            mismatched_bundle.verify(),
            Err(FfiError::InvalidBundle(_))
        ));
        assert!(matches!(
            KernelBundle::decode_and_verify(&mismatched_bundle.encode()),
            Err(FfiError::InvalidBundle(_))
        ));

        let mut unlinked_reloc = minimal_elf_cubin_for_symbol(TargetSm::Sm90a, "rime_expected");
        unlinked_reloc[16..18].copy_from_slice(&rime_ptx::cubin::ET_REL.to_le_bytes());

        for (label, bad_cubin) in [
            ("sectionless_sht_null", minimal_elf_cubin()),
            ("metadata_only_nv_info", minimal_metadata_only_cubin("rime_expected")),
            ("symtab_free_text", minimal_symtab_free_text_cubin("rime_expected")),
            ("unlinked_et_rel", unlinked_reloc),
            ("device_only_callee_no_sto_cuda_entry", multi_func),
            ("wrong_symbol_exec", minimal_elf_cubin_for_symbol(TargetSm::Sm90a, "rime_other")),
        ] {
            let entry = ImageEntry::new(
                bad_cubin,
                [0x33; 32],
                TargetSm::Sm90a,
                "rime_expected".into(),
                0,
                PdlRoles::NONE,
                0,
                32,
                0,
            );
            assert!(
                matches!(entry.verify(), Err(FfiError::InvalidBundle(_))),
                "ImageEntry::verify must reject {label}"
            );
            let mut bad_bundle = KernelBundle::new();
            bad_bundle
                .cubins
                .insert(entry.record.cubin_digest, Arc::clone(&entry.cubin));
            bad_bundle.entries.insert(entry.record.image_digest, entry);
            assert!(
                matches!(bad_bundle.verify(), Err(FfiError::InvalidBundle(_))),
                "KernelBundle::verify must reject {label}"
            );
            assert!(
                matches!(
                    KernelBundle::decode_and_verify(&bad_bundle.encode()),
                    Err(FfiError::InvalidBundle(_))
                ),
                "KernelBundle::decode_and_verify must reject {label}"
            );
        }

        // `KernelBundle::default()` equals `KernelBundle::new()` (schema v3), installs directly,
        // and round-trips through wire encode/decode cleanly both empty and populated.
        let empty_default = KernelBundle::default();
        assert_eq!(empty_default.schema_version(), BUNDLE_SCHEMA_VERSION);
        empty_default.verify().expect("empty default bundle verifies");
        assert_eq!(
            KernelBundle::decode_and_verify(&empty_default.encode()).unwrap(),
            empty_default
        );
        let mut populated_default = KernelBundle::default();
        populated_default.insert_verified(e_a.clone()).unwrap();
        populated_default.verify().expect("populated default bundle verifies");
        assert_eq!(
            KernelBundle::decode_and_verify(&populated_default.encode()).unwrap(),
            populated_default
        );

        // Separate verified PDL producer/consumer roles round-trip through KernelBundle and
        // RIMEREC1 with distinct digests, while contradictory flags or pre-sm_90 PDL are rejected.
        let mk_pdl = |key: u8, sm: TargetSm, roles: PdlRoles| {
            ImageEntry::new(
                minimal_elf_cubin_for_symbol(sm, "rime_pdl_kern"),
                [key; 32],
                sm,
                "rime_pdl_kern".into(),
                0,
                roles,
                0,
                32,
                0,
            )
        };
        let prod_only = mk_pdl(0x61, TargetSm::Sm103a, PdlRoles { producer: true, consumer: false });
        let cons_only = mk_pdl(0x61, TargetSm::Sm103a, PdlRoles { producer: false, consumer: true });
        let both_roles = mk_pdl(0x61, TargetSm::Sm103a, PdlRoles::BOTH);
        assert_ne!(prod_only.record.image_digest, cons_only.record.image_digest);
        assert_ne!(prod_only.record.image_digest, both_roles.record.image_digest);
        let mut pdl_bundle = KernelBundle::new();
        pdl_bundle.insert_verified(prod_only.clone()).unwrap();
        pdl_bundle.insert_verified(cons_only.clone()).unwrap();
        pdl_bundle.insert_verified(both_roles.clone()).unwrap();
        let dec_pdl = KernelBundle::decode_and_verify(&pdl_bundle.encode()).unwrap();
        assert_eq!(
            dec_pdl.entries[&prod_only.record.image_digest].record.pdl_roles,
            PdlRoles { producer: true, consumer: false }
        );
        assert_eq!(
            dec_pdl.entries[&cons_only.record.image_digest].record.pdl_roles,
            PdlRoles { producer: false, consumer: true }
        );
        assert_eq!(
            dec_pdl.entries[&both_roles.record.image_digest].record.pdl_roles,
            PdlRoles::BOTH
        );
        let rec_rt = LaunchRecord::decode_and_verify_file(&prod_only.encode_record_file()).unwrap();
        assert_eq!(rec_rt.pdl_roles, PdlRoles { producer: true, consumer: false });
        assert!(rec_rt.uses_pdl);

        // Pre-sm_90 PDL and contradictory flag/role bytes must be rejected by both verify and wire decode.
        let sm80_pdl = mk_pdl(0x62, TargetSm::Sm80, PdlRoles::BOTH);
        assert!(matches!(sm80_pdl.verify(), Err(FfiError::InvalidBundle(_))));
        assert!(matches!(
            LaunchRecord::decode_and_verify_file(&sm80_pdl.encode_record_file()),
            Err(FfiError::InvalidBundle(_))
        ));
        let mut tampered_rec = prod_only.record.clone();
        tampered_rec.uses_pdl = false;
        assert!(matches!(
            tampered_rec.verify_record_digest(),
            Err(FfiError::InvalidBundle(_))
        ));
        // Header: 8B magic + 4B schema + 3*32B digests + 2B target_sm = 110; [110]=uses_pdl, [111]=pdl_roles
        let base_rec_bytes = prod_only.encode_record_file();
        for (idx, val) in [(110usize, 2u8), (111, 0u8), (111, 4u8)] {
            let mut bad = base_rec_bytes.clone();
            bad[idx] = val;
            assert!(
                matches!(LaunchRecord::decode_and_verify_file(&bad), Err(FfiError::InvalidBundle(_))),
                "mutating RIMEREC1 byte {idx} to {val} must be rejected"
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
        // 1. Exercise `KernelBundle::decode_header` + `CubinFrame::decode_from` across symbolic
        //    schema version, cubin count, and cubin payload length.
        let mut hdr = [0u8; 64];
        hdr[..8].copy_from_slice(BUNDLE_MAGIC);
        let ver: u32 = kani::any();
        write_u32_le(&mut hdr, 8, ver);
        let cubin_count: u32 = kani::any();
        write_u32_le(&mut hdr, 12, cubin_count);
        let cubin_len: u64 = kani::any();
        hdr[48..56].copy_from_slice(&cubin_len.to_le_bytes());
        let hlen: usize = kani::any();
        kani::assume(hlen <= hdr.len());
        let mut hcur = Cursor::new(&hdr[..hlen]);
        if let Ok((_schema, count)) = KernelBundle::decode_header(&mut hcur)
            && count > 0
        {
            let _ = CubinFrame::decode_from(&mut hcur);
        }

        // 2. Exercise `LaunchRecordFrame::decode_from` on its own complete 144-byte slice
        //    (3×32B digests + 2B target_sm + 2B PDL flags + 16B u32s + 8B sym_len + 4B sym +
        //    8B abi_len + 8B abi) across symbolic SM, PDL flag/role bytes, symbol, and lengths.
        let mut rec = [0u8; 144];
        let sm_code: u16 = kani::any();
        write_u16_le(&mut rec, 96, sm_code);
        rec[98] = kani::any();
        rec[99] = kani::any();
        let sym_len: u64 = kani::any();
        rec[116..124].copy_from_slice(&sym_len.to_le_bytes());
        rec[124] = kani::any();
        rec[125] = kani::any();
        let abi_len: u64 = kani::any();
        rec[128..136].copy_from_slice(&abi_len.to_le_bytes());
        let rlen: usize = kani::any();
        kani::assume(rlen <= rec.len());
        let mut rcur = Cursor::new(&rec[..rlen]);
        let decoded = LaunchRecordFrame::decode_from(&mut rcur);
        if let Ok(frame) = decoded {
            assert_eq!(frame.uses_pdl, frame.pdl_roles.any());
        }

        // 3. Cover a concrete valid Sm103a producer-only decode through the exact same parser.
        let mut ok_rec = [0u8; 134];
        write_u16_le(&mut ok_rec, 96, TargetSm::Sm103a.as_u16());
        ok_rec[98] = 1;
        ok_rec[99] = PdlRoles { producer: true, consumer: false }.to_bits();
        ok_rec[116..124].copy_from_slice(&2u64.to_le_bytes());
        ok_rec[124] = b'k';
        ok_rec[125] = b'0';
        ok_rec[126..134].copy_from_slice(&0u64.to_le_bytes());
        let mut ok_cur = Cursor::new(&ok_rec);
        let ok_frame = LaunchRecordFrame::decode_from(&mut ok_cur).expect("valid v5 frame");
        assert!(ok_frame.uses_pdl && ok_frame.pdl_roles.producer && !ok_frame.pdl_roles.consumer);
    }
}
