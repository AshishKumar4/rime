//! Binary content-addressed derivation store (`RIMEDER1`) for Rime's algebra engine.
//!
//! Single unified persistence path for `dew.algebra.stored` and `milp::DiskVerdictCache`:
//! self-verifying `RIMEDER1` BLAKE3 frames layered over `rime-fs`'s handle-relative no-follow
//! reader and atomic temp-file publisher, distinguishing `Torn` writes (safe to re-derive and
//! overwrite) from valid entries and supporting writable cache + read-only shipped fallback
//! directories while keeping `rime-algebra` `#![forbid(unsafe_code)]`.

use std::path::{Path, PathBuf};

use rime_canon::framing::{DigestWriter, to_hex};
use rime_fs::FsError;
use thiserror::Error;

pub const STORE_MAGIC: &[u8; 8] = b"RIMEDER1";
pub const STORE_FORMAT_VERSION: u32 = 1;
pub const STORE_KEY_DOMAIN: &str = "dew.algebra.stored.v1";
pub const VERDICT_FORMAT_VERSION: i64 = 2;
pub const MAX_VERDICT_BYTES: usize = 16 * 1024 * 1024;
const HEADER_BYTES: usize = 8 + 4 + 32 + 8;
const CHECKSUM_BYTES: usize = 32;

/// Derives the 32-byte domain-separated BLAKE3 key binding a `RIMEDER1` frame to `name`.
pub fn derive_entry_key(name: &str) -> [u8; 32] {
    let mut w = DigestWriter::new(STORE_KEY_DOMAIN.as_bytes());
    w.write_bytes(name.as_bytes());
    w.finalize().0
}

/// Hex-encoded 32-byte domain-separated BLAKE3 key binding a `RIMEDER1` frame to `name`.
pub fn derive_entry_key_hex(name: &str) -> String {
    to_hex(&derive_entry_key(name))
}

impl From<FsError> for StoreError {
    fn from(err: FsError) -> Self {
        match err {
            FsError::NotFound(path) => Self::NotFound(path),
            FsError::Refused(msg) => Self::Torn(msg),
            FsError::Io(msg) => Self::Io(msg),
        }
    }
}

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("derivation entry {0} not found")]
    NotFound(String),
    #[error("torn derivation entry: {0}")]
    Torn(String),
    #[error("unsupported RIMEDER1 version {got} (expected {expected})")]
    UnsupportedVersion { got: u32, expected: u32 },
    #[error("RIMEDER1 payload length {claimed} does not match frame body {actual}")]
    PayloadLengthMismatch { claimed: u64, actual: usize },
    #[error("store I/O error: {0}")]
    Io(String),
}

/// Writes the 52-byte `RIMEDER1` header + `payload` into `out` (without the 32-byte BLAKE3 trailer).
pub(crate) fn encode_frame_body_into(key_digest: &[u8; 32], payload: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(STORE_MAGIC);
    out.extend_from_slice(&STORE_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(key_digest);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
}

/// Encodes one derivation payload into a self-verifying `RIMEDER1` binary frame.
pub fn encode_entry(key_digest: &[u8; 32], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_BYTES + payload.len() + CHECKSUM_BYTES);
    encode_frame_body_into(key_digest, payload, &mut out);
    let sum = blake3::hash(&out);
    out.extend_from_slice(sum.as_bytes());
    out
}

/// Stack-only `Copy` frame decode error (zero heap allocation/drop glue in the certifying core;
/// converted once to `StoreError` at `decode_entry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameDecodeError {
    TruncatedHeader,
    BadMagic,
    UnsupportedVersion { got: u32, expected: u32 },
    KeyMismatch,
    PayloadLengthMismatch { claimed: u64, actual: usize },
}

impl From<FrameDecodeError> for StoreError {
    fn from(err: FrameDecodeError) -> Self {
        match err {
            FrameDecodeError::TruncatedHeader => Self::Torn("truncated entry header".into()),
            FrameDecodeError::BadMagic => Self::Torn("bad RIMEDER1 magic".into()),
            FrameDecodeError::UnsupportedVersion { got, expected } => {
                Self::UnsupportedVersion { got, expected }
            }
            FrameDecodeError::KeyMismatch => Self::Torn("embedded key digest mismatch".into()),
            FrameDecodeError::PayloadLengthMismatch { claimed, actual } => {
                Self::PayloadLengthMismatch { claimed, actual }
            }
        }
    }
}

/// Decodes and validates a `RIMEDER1` frame body (without the trailing 32-byte BLAKE3 checksum).
/// Production callers MUST use `decode_entry`, which verifies the BLAKE3 trailer first.
pub(crate) fn decode_frame_body<'a>(
    expected_key: &[u8; 32],
    body: &'a [u8],
) -> Result<&'a [u8], FrameDecodeError> {
    if body.len() < HEADER_BYTES {
        return Err(FrameDecodeError::TruncatedHeader);
    }
    if &body[0..8] != STORE_MAGIC {
        return Err(FrameDecodeError::BadMagic);
    }
    let ver = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
    if ver != STORE_FORMAT_VERSION {
        return Err(FrameDecodeError::UnsupportedVersion {
            got: ver,
            expected: STORE_FORMAT_VERSION,
        });
    }
    if &body[12..44] != expected_key {
        return Err(FrameDecodeError::KeyMismatch);
    }
    let payload_len = u64::from_le_bytes([
        body[44], body[45], body[46], body[47], body[48], body[49], body[50], body[51],
    ]);
    let actual_len = body.len() - HEADER_BYTES;
    if payload_len != actual_len as u64 {
        return Err(FrameDecodeError::PayloadLengthMismatch {
            claimed: payload_len,
            actual: actual_len,
        });
    }
    Ok(&body[HEADER_BYTES..])
}

/// Verifies the BLAKE3 checksum trailer against `body` and decodes the `RIMEDER1` frame.
pub(crate) fn decode_entry_parts<'a>(
    expected_key: &[u8; 32],
    body: &'a [u8],
    checksum: &[u8; CHECKSUM_BYTES],
) -> Result<&'a [u8], StoreError> {
    let computed = blake3::hash(body);
    if computed.as_bytes() != checksum {
        return Err(StoreError::Torn("BLAKE3 checksum mismatch".into()));
    }
    decode_frame_body(expected_key, body).map_err(StoreError::from)
}

/// Splits and validates the minimum frame length of a raw `RIMEDER1` buffer into `(body, checksum)`
/// without panicking on any slice length.
pub(crate) fn split_entry_frame(raw: &[u8]) -> Result<(&[u8], &[u8; CHECKSUM_BYTES]), FrameDecodeError> {
    if raw.len() < HEADER_BYTES + CHECKSUM_BYTES {
        return Err(FrameDecodeError::TruncatedHeader);
    }
    let body_len = raw.len() - CHECKSUM_BYTES;
    let checksum: &[u8; CHECKSUM_BYTES] = raw[body_len..]
        .try_into()
        .map_err(|_| FrameDecodeError::TruncatedHeader)?;
    Ok((&raw[..body_len], checksum))
}

/// Decodes and BLAKE3-verifies a `RIMEDER1` binary frame against the expected `key_digest`.
pub fn decode_entry<'a>(
    expected_key: &[u8; 32],
    raw: &'a [u8],
) -> Result<&'a [u8], StoreError> {
    let (body, checksum) = split_entry_frame(raw).map_err(StoreError::from)?;
    decode_entry_parts(expected_key, body, checksum)
}

/// Atomically encodes and writes one verified `RIMEDER1` frame to `final_path` via `rime-fs`'s
/// handle-relative no-follow exclusive temp-file publisher (preserving existing file modes).
pub fn write_framed_file(
    final_path: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
) -> Result<(), StoreError> {
    let encoded = encode_entry(key_digest, payload);
    rime_fs::write_atomic_nofollow(final_path, &encoded).map_err(StoreError::from)
}

/// Encodes one `RIMEDER1` frame if its framed size fits within `max_bytes`, returning `None`
/// without allocating a frame when it exceeds `max_bytes`.
pub fn encode_bounded_entry(
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Option<Vec<u8>> {
    if payload.len().saturating_add(HEADER_BYTES + CHECKSUM_BYTES) > max_bytes {
        return None;
    }
    Some(encode_entry(key_digest, payload))
}

/// Atomically writes one `RIMEDER1` frame to `final_path` when its framed size fits within
/// `max_bytes`, returning `Ok(false)` without creating a file when it exceeds `max_bytes`.
pub fn write_bounded_framed_file(
    final_path: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Result<bool, StoreError> {
    let Some(encoded) = encode_bounded_entry(key_digest, payload, max_bytes) else {
        return Ok(false);
    };
    rime_fs::write_atomic_nofollow(final_path, &encoded)?;
    Ok(true)
}

/// Atomically writes one size-bounded `RIMEDER1` frame to relative path `rel` beneath configured
/// store `root`, pinning `root` first and opening/creating every managed child directory
/// handle-relative without following symlinks or reparse points.
pub fn write_bounded_framed_under(
    root: &Path,
    rel: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Result<bool, StoreError> {
    let Some(encoded) = encode_bounded_entry(key_digest, payload, max_bytes) else {
        return Ok(false);
    };
    rime_fs::write_atomic_under(root, rel, &encoded)?;
    Ok(true)
}

/// Reads and BLAKE3-verifies one `RIMEDER1` frame at relative path `rel` beneath configured store
/// `root`, pinning `root` first and refusing symlinks/reparse points at `root`, any managed
/// subdirectory beneath `root`, and the entry itself (and rejecting absolute/`..` escapes).
pub fn read_framed_under(
    root: &Path,
    rel: &Path,
    key_digest: &[u8; 32],
) -> Result<Vec<u8>, StoreError> {
    let raw = rime_fs::read_regular_under(root, rel, None)?;
    Ok(decode_entry(key_digest, &raw)?.to_vec())
}

/// Reads and BLAKE3-verifies one `RIMEDER1` frame at `path` via `rime-fs` (returning
/// `StoreError::NotFound` if absent and `StoreError::Torn` if truncated/corrupted/wrong-key or
/// refused as a symlink/non-regular file).
pub fn read_framed_file(path: &Path, key_digest: &[u8; 32]) -> Result<Vec<u8>, StoreError> {
    let raw = rime_fs::read_regular_nofollow(path, None)?;
    Ok(decode_entry(key_digest, &raw)?.to_vec())
}

/// Verifies that `raw` stays within `max_bytes` before BLAKE3-verifying and decoding one
/// `RIMEDER1` frame bound to `key_digest`.
pub fn decode_bounded_entry<'a>(
    key_digest: &[u8; 32],
    raw: &'a [u8],
    max_bytes: usize,
) -> Result<&'a [u8], StoreError> {
    if raw.len() > max_bytes {
        return Err(StoreError::Torn(format!(
            "entry frame exceeds maximum size ({} > {max_bytes} bytes)",
            raw.len()
        )));
    }
    decode_entry(key_digest, raw)
}

/// Reads and BLAKE3-verifies one size-bounded `RIMEDER1` frame at `path` via `rime-fs`'s
/// handle-relative no-follow reader.
pub fn read_bounded_framed_file(
    path: &Path,
    key_digest: &[u8; 32],
    max_bytes: usize,
) -> Result<Vec<u8>, StoreError> {
    let raw = rime_fs::read_regular_nofollow(path, Some(max_bytes))?;
    Ok(decode_bounded_entry(key_digest, &raw, max_bytes)?.to_vec())
}

/// Reads and BLAKE3-verifies one size-bounded `RIMEDER1` frame at relative path `rel` beneath
/// configured store `root`, pinning `root` first and refusing symlinks/reparse points at `root`,
/// every managed subdirectory beneath `root`, and the entry itself.
pub fn read_bounded_framed_under(
    root: &Path,
    rel: &Path,
    key_digest: &[u8; 32],
    max_bytes: usize,
) -> Result<Vec<u8>, StoreError> {
    let raw = rime_fs::read_regular_under(root, rel, Some(max_bytes))?;
    Ok(decode_bounded_entry(key_digest, &raw, max_bytes)?.to_vec())
}

/// Reads and BLAKE3-verifies one `RIMEDER1` frame from an already-opened descriptor, checking
/// regular-file mode and bounding both allocation and read bytes to `max_bytes`.
pub fn read_bounded_regular_framed_file(
    file: std::fs::File,
    key_digest: &[u8; 32],
    max_bytes: usize,
) -> Result<Vec<u8>, StoreError> {
    let raw = rime_fs::read_regular_file(file, Some(max_bytes))?;
    Ok(decode_bounded_entry(key_digest, &raw, max_bytes)?.to_vec())
}

/// Searches `dirs` in priority order for relative `filename`, reading and BLAKE3-verifying the
/// first found file through `read_framed_under` so every supplied directory root is pinned and
/// absolute, traversal (`..`), and symlinked root/subdirectory/file escapes are refused.
pub fn read_framed_from_dirs(
    dirs: &[&Path],
    filename: &str,
    key_digest: &[u8; 32],
) -> Result<Option<(PathBuf, Vec<u8>)>, StoreError> {
    let rel = Path::new(filename);
    for dir in dirs {
        match read_framed_under(dir, rel, key_digest) {
            Ok(payload) => return Ok(Some((dir.join(rel), payload))),
            Err(StoreError::NotFound(_)) => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_torn_detection_via_unified_file_store() {
        let key = *blake3::hash(b"sample-derivation-key").as_bytes();
        let payload = b"derived-term-table-bytes";
        let encoded = encode_entry(&key, payload);
        assert_eq!(decode_entry(&key, &encoded).unwrap(), payload);

        let wrong_key = *blake3::hash(b"other-key").as_bytes();
        assert!(matches!(decode_entry(&wrong_key, &encoded), Err(StoreError::Torn(_))));

        // Deterministic exhaustive single-bit flip check across every byte & bit of the frame
        // (header, payload, AND 32-byte BLAKE3 checksum trailer).
        for byte_idx in 0..encoded.len() {
            for bit in 0..8u8 {
                let mut flipped = encoded.clone();
                flipped[byte_idx] ^= 1u8 << bit;
                assert!(
                    decode_entry(&key, &flipped).is_err(),
                    "tampered bit ({byte_idx}, {bit}) must be rejected"
                );
            }
        }

        assert!(matches!(decode_entry(&key, &encoded[..10]), Err(StoreError::Torn(_))));

        // Exercise unified atomic file persistence + multi-dir lookup.
        let base = std::env::temp_dir().join(format!("rime_store_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir_a = base.join("cache");
        let dir_b = base.join("shipped");
        let shipped_file = dir_b.join("entry.json");
        write_framed_file(&shipped_file, &key, payload).unwrap();
        assert_eq!(read_framed_file(&shipped_file, &key).unwrap(), payload);
        let found = read_framed_from_dirs(&[&dir_a, &dir_b], "entry.json", &key)
            .unwrap()
            .expect("shipped fallback hit");
        assert_eq!(found.0, shipped_file);
        assert_eq!(found.1, payload);

        // `read_framed_from_dirs` must refuse absolute paths, `..` traversal, and symlinked roots/subdirs.
        assert!(matches!(
            read_framed_from_dirs(&[&dir_a], shipped_file.to_str().unwrap(), &key),
            Err(StoreError::Torn(_))
        ));
        assert!(matches!(
            read_framed_from_dirs(&[&dir_a], "../shipped/entry.json", &key),
            Err(StoreError::Torn(_))
        ));
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let linked_dir = base.join("linked_shipped");
            symlink(&dir_b, &linked_dir).unwrap();
            let linked_dir_dot = PathBuf::from(format!("{}/.", linked_dir.display()));
            for bad_root in [&linked_dir, &linked_dir_dot] {
                assert!(matches!(
                    read_framed_from_dirs(&[bad_root.as_path()], "entry.json", &key),
                    Err(StoreError::Torn(_))
                ));
            }
            let nested_parent = base.join("nested_root");
            std::fs::create_dir_all(&nested_parent).unwrap();
            symlink(&dir_b, nested_parent.join("sub")).unwrap();
            assert!(matches!(
                read_framed_from_dirs(&[nested_parent.as_path()], "sub/entry.json", &key),
                Err(StoreError::Torn(_))
            ));
        }

        let derived = derive_entry_key("0123456789abcdef0123456789abcdef01234567");
        let reg_file = dir_a.join("derived_key.json");
        write_framed_file(&reg_file, &derived, payload).unwrap();
        let f_ok = std::fs::File::open(&reg_file).unwrap();
        assert_eq!(
            read_bounded_regular_framed_file(f_ok, &derived, MAX_VERDICT_BYTES).unwrap(),
            payload
        );
        let f_small = std::fs::File::open(&reg_file).unwrap();
        assert!(matches!(
            read_bounded_regular_framed_file(f_small, &derived, 16),
            Err(StoreError::Torn(_))
        ));
        #[cfg(unix)]
        {
            let f_dir = std::fs::File::open(&dir_a).unwrap();
            assert!(matches!(
                read_bounded_regular_framed_file(f_dir, &derived, MAX_VERDICT_BYTES),
                Err(StoreError::Torn(_))
            ));
        }
        assert!(encode_bounded_entry(&derived, payload, 16).is_none());
        let oversized_path = dir_a.join("oversized.bin");
        assert!(!write_bounded_framed_file(&oversized_path, &derived, payload, 16).unwrap());
        assert!(!oversized_path.exists());
        assert_eq!(
            encode_bounded_entry(&derived, payload, MAX_VERDICT_BYTES),
            Some(encode_entry(&derived, payload))
        );
        assert!(matches!(
            decode_bounded_entry(&key, &encoded, encoded.len() - 1),
            Err(StoreError::Torn(_))
        ));

        // Concurrent writers racing on the exact same key and path must never collide on a shared
        // temp inode or leave torn bytes / stray `.tmp` files behind.
        let shared_path = dir_a.join("concurrent.json");
        let mut handles = Vec::new();
        for tid in 0..8usize {
            let p = shared_path.clone();
            handles.push(std::thread::spawn(move || {
                let data = format!("concurrent-writer-payload-{tid:02}-{}", "x".repeat(64));
                for _ in 0..12 {
                    write_framed_file(&p, &key, data.as_bytes()).unwrap();
                    let read_back = read_framed_file(&p, &key).unwrap();
                    assert!(read_back.starts_with(b"concurrent-writer-payload-"));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir_a)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty(), "leftover tmp files: {leftover_tmps:?}");

        // Repairing an existing torn mode-0600 file must preserve its mode rather than publishing
        // under default umask permissions, and symlinked entries/parents are refused without
        // modifying external targets.
        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt, symlink};
            let secret_path = dir_a.join("restricted.json");
            std::fs::write(&secret_path, b"corrupted-torn-frame").unwrap();
            std::fs::set_permissions(&secret_path, std::fs::Permissions::from_mode(0o600)).unwrap();
            assert!(matches!(read_framed_file(&secret_path, &key), Err(StoreError::Torn(_))));
            write_framed_file(&secret_path, &key, payload).unwrap();
            assert_eq!(read_framed_file(&secret_path, &key).unwrap(), payload);
            let mode = std::fs::metadata(&secret_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "repaired torn entry must preserve mode 0600");

            let external_dir = base.join("external");
            std::fs::create_dir_all(&external_dir).unwrap();
            let external_file = external_dir.join("entry.json");
            write_framed_file(&external_file, &key, payload).unwrap();
            let linked_dir = base.join("linked_cache");
            symlink(&external_dir, &linked_dir).unwrap();
            let through_linked = linked_dir.join("entry.json");
            assert!(matches!(
                read_framed_file(&through_linked, &key),
                Err(StoreError::Torn(_))
            ));
            assert!(matches!(
                write_framed_file(&through_linked, &key, b"overwrite"),
                Err(StoreError::Torn(_))
            ));
            assert_eq!(read_framed_file(&external_file, &key).unwrap(), payload);
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(34)]
    fn verify_decode_frame_body_arbitrary_header_no_panic() {
        let mut body = [0u8; HEADER_BYTES + 8];
        body[0..8].copy_from_slice(STORE_MAGIC);
        let ver: u32 = kani::any();
        body[8..12].copy_from_slice(&ver.to_le_bytes());
        let key = [0x11u8; 32];
        body[12..44].copy_from_slice(&key);
        if kani::any::<bool>() {
            body[12] ^= 1;
        }
        let claimed_len: u64 = kani::any();
        body[44..52].copy_from_slice(&claimed_len.to_le_bytes());
        let body_len: usize = kani::any();
        kani::assume(body_len <= body.len());
        let _ = decode_frame_body(&key, &body[..body_len]);
    }

    #[kani::proof]
    #[kani::unwind(34)]
    fn verify_encode_decode_frame_body_exact_roundtrip_and_header_tamper() {
        let key: [u8; 32] = kani::any();
        let payload_len: usize = kani::any();
        kani::assume(payload_len <= 8);
        let payload: [u8; 8] = kani::any();

        // Exercise the REAL production `encode_frame_body_into` encoder + `decode_frame_body`!
        let mut body = Vec::with_capacity(HEADER_BYTES + 8);
        encode_frame_body_into(&key, &payload[..payload_len], &mut body);
        let decoded = decode_frame_body(&key, &body).expect("valid frame body must decode");
        assert_eq!(decoded, &payload[..payload_len]);

        // Any single-bit flip anywhere in the 52-byte header must be rejected.
        let flip_byte: usize = kani::any();
        let flip_bit: u8 = kani::any();
        kani::assume(flip_byte < HEADER_BYTES && flip_bit < 8);
        body[flip_byte] ^= 1u8 << flip_bit;
        assert!(decode_frame_body(&key, &body).is_err());
    }

    /// Verifies the FULL production `encode_entry` -> `decode_entry` pipeline INCLUDING the real
    /// BLAKE3 checksum trailer for exact payload recovery.
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(96)]
    fn verify_encode_decode_entry_full_blake3_roundtrip() {
        let key = [0xA5u8; 32];
        let payload = [0x12u8, 0x34, 0x56, 0x78];

        let encoded = encode_entry(&key, &payload);
        assert_eq!(encoded.len(), HEADER_BYTES + payload.len() + CHECKSUM_BYTES);
        let decoded = decode_entry(&key, &encoded).expect("valid BLAKE3 frame must decode");
        assert_eq!(decoded, &payload);
    }

    /// Verifies that `split_entry_frame` (called directly by `decode_entry`) rejects EVERY
    /// symbolic truncation `< 84` bytes without panicking and splits EVERY length `>= 84` bytes
    /// into exact non-overlapping `(body, 32-byte checksum)` slices.
    #[kani::proof]
    #[kani::unwind(4)]
    fn verify_decode_entry_truncated_never_panics() {
        let raw = [0u8; HEADER_BYTES + CHECKSUM_BYTES + 12];
        let len: usize = kani::any();
        kani::assume(len <= raw.len());
        match split_entry_frame(&raw[..len]) {
            Err(FrameDecodeError::TruncatedHeader) => {
                assert!(len < HEADER_BYTES + CHECKSUM_BYTES);
            }
            Ok((body, checksum)) => {
                assert!(len >= HEADER_BYTES + CHECKSUM_BYTES);
                assert_eq!(body.len() + checksum.len(), len);
            }
            Err(_) => unreachable!("split_entry_frame only emits TruncatedHeader"),
        }
    }

    /// Verifies that ANY symbolic single-bit mismatch in the expected 32-byte key is rejected by
    /// the FULL production `encode_entry` -> `decode_entry` BLAKE3 pipeline.
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(96)]
    fn verify_encode_decode_entry_full_blake3_wrong_key() {
        let key = [0xA5u8; 32];
        let payload = [0x12u8, 0x34, 0x56, 0x78];
        let encoded = encode_entry(&key, &payload);

        let mut wrong_key = key;
        let key_byte: usize = kani::any();
        let key_bit: u8 = kani::any();
        kani::assume(key_byte < 32 && key_bit < 8);
        wrong_key[key_byte] ^= 1u8 << key_bit;
        assert!(decode_entry(&wrong_key, &encoded).is_err());
    }

    /// Verifies that ANY symbolic single-bit flip anywhere in the 32-byte BLAKE3 checksum trailer
    /// is rejected by production `decode_entry_parts` (header tamper is proven symbolically above,
    /// and exhaustive header/payload bit flips are checked deterministically in unit tests without
    /// asking CBMC to prove cryptographic BLAKE3 second-preimage resistance via SAT).
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(96)]
    fn verify_encode_decode_entry_full_blake3_trailer_tamper() {
        let key = [0xA5u8; 32];
        let payload = [0x12u8, 0x34, 0x56, 0x78];
        let encoded = encode_entry(&key, &payload);

        let trailer_start = HEADER_BYTES + payload.len();
        let mut trailer = [0u8; CHECKSUM_BYTES];
        trailer.copy_from_slice(&encoded[trailer_start..]);
        let flip_offset: usize = kani::any();
        let flip_bit: u8 = kani::any();
        kani::assume(flip_offset < CHECKSUM_BYTES && flip_bit < 8);
        trailer[flip_offset] ^= 1u8 << flip_bit;
        assert!(decode_entry_parts(&key, &encoded[..trailer_start], &trailer).is_err());
    }
}
