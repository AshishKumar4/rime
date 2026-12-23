//! Persistent on-disk CUBIN cache (`#![forbid(unsafe_code)]`) for `librime_xla.so`.
//!
//! Survives `jaxlib` post bumps and XLA persistent-cache invalidations by storing compiled CUBIN
//! binaries under `<cache_root>/<hh>/<key_blake3_hex>.rimecubin`, keyed by the caller's opaque
//! versioned key (compute capability, `CompilationProvider::GetPersistentCacheIdentity()`, PTX
//! ceiling, compile options, entry symbol, and exact PTX source).
//!
//! All filesystem I/O routes through `rime_fs` (root-anchored, handle-relative no-follow,
//! size-bounded reads, atomic temp-file publication + `fsync`), and every stored entry is
//! integrity-checked with domain-separated BLAKE3 digests of both the key and CUBIN payload.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use rime_canon::framing::{blake3_domain, to_hex};
use rime_fs::{FsError, ensure_regular_durable_under, read_regular_under};

use crate::wire::MAX_WIRE_BYTES;

const CACHE_MAGIC: &[u8; 8] = b"RMCUBIN1";
const KEY_DOMAIN: &[u8] = b"rime.xla.cubin.cache.key.v1";
const PAYLOAD_DOMAIN: &[u8] = b"rime.xla.cubin.cache.payload.v1";
const HEADER_LEN: usize = 8 + 32 + 32;
const MAX_CACHE_ENTRY_BYTES: usize = HEADER_LEN + MAX_WIRE_BYTES;

/// Typed errors from [`get_in`], [`put_in`], [`parse_put_request`], and envelope decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubinCacheError {
    InvalidInput(String),
    Corrupt(String),
    Io(String),
}

impl std::fmt::Display for CubinCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid cubin cache input: {msg}"),
            Self::Corrupt(msg) => write!(f, "corrupt cubin cache entry: {msg}"),
            Self::Io(msg) => write!(f, "cubin cache I/O error: {msg}"),
        }
    }
}

impl std::error::Error for CubinCacheError {}

fn is_disabled_token(val: &OsString) -> bool {
    if val.is_empty() {
        return true;
    }
    let Some(s) = val.to_str() else {
        return false;
    };
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "off" | "false" | "none"
    )
}

/// Resolves the on-disk CUBIN cache root directory:
/// 1. `RIME_CUBIN_CACHE_DIR` (disabled if empty / `0` / `off` / `false` / `none`),
/// 2. `DEW_CACHE_DIR/rime-cubins`,
/// 3. `XDG_CACHE_HOME/dew/rime-cubins`,
/// 4. `$HOME/.cache/dew/rime-cubins` (or `%USERPROFILE%\.cache\dew\rime-cubins` on Windows).
pub fn resolve_cache_root() -> Option<PathBuf> {
    if let Some(override_dir) = std::env::var_os("RIME_CUBIN_CACHE_DIR") {
        return (!is_disabled_token(&override_dir)).then(|| PathBuf::from(override_dir));
    }
    if let Some(dew_cache) = std::env::var_os("DEW_CACHE_DIR")
        && !dew_cache.is_empty()
    {
        return Some(PathBuf::from(dew_cache).join("rime-cubins"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("dew").join("rime-cubins"));
    }
    #[cfg(windows)]
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    #[cfg(not(windows))]
    let home = std::env::var_os("HOME");
    home.filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("dew").join("rime-cubins"))
}

fn entry_rel_path(key_digest: &[u8; 32]) -> PathBuf {
    let hex = to_hex(key_digest);
    PathBuf::from(&hex[..2]).join(format!("{hex}.rimecubin"))
}

fn validate_key(key: &[u8]) -> Result<(), CubinCacheError> {
    if key.is_empty() {
        return Err(CubinCacheError::InvalidInput(
            "cubin cache key must be non-empty".into(),
        ));
    }
    Ok(())
}

/// Validates and splits a `rime_xla_cubin_cache_put` wire payload `[u32_le key_len][key][cubin]`.
pub fn parse_put_request(req: &[u8]) -> Result<(&[u8], &[u8]), CubinCacheError> {
    if req.len() < 4 {
        return Err(CubinCacheError::InvalidInput(
            "truncated cubin cache put request (missing 4-byte key length)".into(),
        ));
    }
    let key_len = u32::from_le_bytes([req[0], req[1], req[2], req[3]]) as usize;
    let cubin_start = 4usize.checked_add(key_len).ok_or_else(|| {
        CubinCacheError::InvalidInput("cubin cache key length overflow".into())
    })?;
    if cubin_start > req.len() {
        return Err(CubinCacheError::InvalidInput(
            "cubin cache put request key length exceeds request buffer".into(),
        ));
    }
    let key = &req[4..cubin_start];
    let cubin = &req[cubin_start..];
    validate_key(key)?;
    if cubin.is_empty() {
        return Err(CubinCacheError::InvalidInput(
            "cubin cache payload must be non-empty".into(),
        ));
    }
    Ok((key, cubin))
}

fn encode_envelope(key_digest: &[u8; 32], cubin: &[u8]) -> Vec<u8> {
    let payload_digest = blake3_domain(PAYLOAD_DOMAIN, cubin);
    let mut out = Vec::with_capacity(HEADER_LEN + cubin.len());
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(key_digest);
    out.extend_from_slice(&payload_digest);
    out.extend_from_slice(cubin);
    out
}

fn decode_envelope<'a>(
    raw: &'a [u8],
    expected_key_digest: &[u8; 32],
) -> Result<&'a [u8], CubinCacheError> {
    if raw.len() <= HEADER_LEN {
        return Err(CubinCacheError::Corrupt(
            "entry shorter than RMCUBIN1 header + payload".into(),
        ));
    }
    if &raw[..8] != CACHE_MAGIC {
        return Err(CubinCacheError::Corrupt("RMCUBIN1 magic mismatch".into()));
    }
    if &raw[8..40] != expected_key_digest {
        return Err(CubinCacheError::Corrupt(
            "stored key digest does not match lookup key".into(),
        ));
    }
    let cubin = &raw[HEADER_LEN..];
    let actual_payload = blake3_domain(PAYLOAD_DOMAIN, cubin);
    if &raw[40..72] != actual_payload.as_slice() {
        return Err(CubinCacheError::Corrupt(
            "stored cubin payload digest mismatch".into(),
        ));
    }
    Ok(cubin)
}

/// Looks up `key` in `root`, returning `Ok(Some(cubin))` on verified hit, `Ok(None)` on clean
/// miss, or `Err` on invalid key, corrupt entry, symlink/refusal, or I/O error.
pub fn get_in(root: &Path, key: &[u8]) -> Result<Option<Vec<u8>>, CubinCacheError> {
    validate_key(key)?;
    let key_digest = blake3_domain(KEY_DOMAIN, key);
    let rel = entry_rel_path(&key_digest);
    match read_regular_under(root, &rel, Some(MAX_CACHE_ENTRY_BYTES)) {
        Ok(raw) => Ok(Some(decode_envelope(&raw, &key_digest)?.to_vec())),
        Err(FsError::NotFound(_)) => Ok(None),
        Err(FsError::Refused(msg)) => Err(CubinCacheError::Io(format!("refused: {msg}"))),
        Err(FsError::Io(msg)) => Err(CubinCacheError::Io(msg)),
    }
}

/// Atomically stores `cubin` under `key` inside `root` (skipping rewrites if identical bytes are
/// already durable on disk), enforcing the same `MAX_WIRE_BYTES` payload ceiling as [`get_in`].
pub fn put_in(root: &Path, key: &[u8], cubin: &[u8]) -> Result<(), CubinCacheError> {
    validate_key(key)?;
    if cubin.is_empty() {
        return Err(CubinCacheError::InvalidInput(
            "cubin cache payload must be non-empty".into(),
        ));
    }
    if cubin.len() > MAX_WIRE_BYTES {
        return Err(CubinCacheError::InvalidInput(format!(
            "cubin cache payload size {} exceeds cap {MAX_WIRE_BYTES}",
            cubin.len()
        )));
    }
    let key_digest = blake3_domain(KEY_DOMAIN, key);
    let rel = entry_rel_path(&key_digest);
    let envelope = encode_envelope(&key_digest, cubin);
    ensure_regular_durable_under(root, &rel, &envelope).map_err(|err| match err {
        FsError::Refused(msg) => CubinCacheError::Io(format!("refused: {msg}")),
        FsError::Io(msg) | FsError::NotFound(msg) => CubinCacheError::Io(msg),
    })
}

/// Looks up `key` in the configured cache root (`Ok(None)` if disabled or clean miss).
pub fn get(key: &[u8]) -> Result<Option<Vec<u8>>, CubinCacheError> {
    validate_key(key)?;
    let Some(root) = resolve_cache_root() else {
        return Ok(None);
    };
    get_in(&root, key)
}

/// Parses `[u32_le key_len][key][cubin]` and stores it in the configured cache root.
/// Returns `Ok(true)` if stored, `Ok(false)` if the cache is disabled.
pub fn put_request(req: &[u8]) -> Result<bool, CubinCacheError> {
    let (key, cubin) = parse_put_request(req)?;
    let Some(root) = resolve_cache_root() else {
        return Ok(false);
    };
    put_in(&root, key, cubin)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_put(key: &[u8], cubin: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + key.len() + cubin.len());
        out.extend_from_slice(&(key.len() as u32).to_le_bytes());
        out.extend_from_slice(key);
        out.extend_from_slice(cubin);
        out
    }

    #[test]
    fn parse_put_and_envelope_round_trip() {
        let key = b"RIME_CUBIN_CACHE_V1\0sm103a\0ptxas-13.0\0.entry k(){ret;}";
        let cubin = b"\x7fELF\x02\x01\x01\x33fake-cubin-bytes";
        let packed = pack_put(key, cubin);
        let (k, c) = parse_put_request(&packed).expect("valid packed put request");
        assert_eq!(k, key);
        assert_eq!(c, cubin);

        let key_digest = blake3_domain(KEY_DOMAIN, key);
        let mut env = encode_envelope(&key_digest, cubin);
        assert_eq!(
            decode_envelope(&env, &key_digest).expect("valid envelope"),
            cubin
        );

        // Single bit flip in payload must fail digest check.
        *env.last_mut().unwrap() ^= 0x01;
        assert!(matches!(
            decode_envelope(&env, &key_digest),
            Err(CubinCacheError::Corrupt(_))
        ));

        // Wrong lookup key digest must fail key-digest check.
        let clean = encode_envelope(&key_digest, cubin);
        let other_digest = blake3_domain(KEY_DOMAIN, b"other-key");
        assert!(matches!(
            decode_envelope(&clean, &other_digest),
            Err(CubinCacheError::Corrupt(_))
        ));

        // Malformed put requests fail validation cleanly.
        assert!(matches!(
            parse_put_request(&[1, 2, 3]),
            Err(CubinCacheError::InvalidInput(_))
        ));
        assert!(matches!(
            parse_put_request(&pack_put(b"", cubin)),
            Err(CubinCacheError::InvalidInput(_))
        ));
        assert!(matches!(
            parse_put_request(&pack_put(key, b"")),
            Err(CubinCacheError::InvalidInput(_))
        ));
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&100u32.to_le_bytes());
        truncated.extend_from_slice(b"short");
        assert!(matches!(
            parse_put_request(&truncated),
            Err(CubinCacheError::InvalidInput(_))
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn disk_cache_round_trip_corruption_and_idempotent_overwrite() {
        let scratch_base = std::env::temp_dir().join("rime-xla-cubin-cache-tests");
        let tmp = rime_fs::PrivateTempDir::new_in(&scratch_base, "cubin")
            .expect("create private temp dir");
        let root = tmp.path().join("nested").join("rime-cubins");
        let key = b"RIME_CUBIN_CACHE_V1\0sm_103a\0nvptxcompiler:13.0.0\0.entry foo() { ret; }";
        let cubin = b"\x7fELF\x02\x01\x01\x33cubin-payload-v1";

        // Cold miss on non-existent root returns Ok(None) cleanly.
        assert_eq!(get_in(&root, key).expect("cold miss"), None);

        // Put creates nested root + shard subdir atomically, then get hits exact bytes.
        put_in(&root, key, cubin).expect("put cubin");
        assert_eq!(
            get_in(&root, key).expect("warm hit"),
            Some(cubin.to_vec())
        );

        // Idempotent second put preserves exact bytes.
        put_in(&root, key, cubin).expect("idempotent put");
        assert_eq!(
            get_in(&root, key).expect("warm hit after idempotent put"),
            Some(cubin.to_vec())
        );

        // Corrupting the on-disk file is caught by BLAKE3 verification (never returns bad bytes).
        let digest = blake3_domain(KEY_DOMAIN, key);
        let entry_path = root.join(entry_rel_path(&digest));
        let mut bytes = std::fs::read(&entry_path).expect("read cached entry");
        *bytes.last_mut().unwrap() ^= 0xff;
        std::fs::write(&entry_path, &bytes).expect("tamper entry");
        assert!(matches!(
            get_in(&root, key),
            Err(CubinCacheError::Corrupt(_))
        ));

        // Re-putting heals the corrupt entry atomically.
        put_in(&root, key, cubin).expect("heal entry");
        assert_eq!(
            get_in(&root, key).expect("hit after heal"),
            Some(cubin.to_vec())
        );

        // Oversized payload (> MAX_WIRE_BYTES) must be rejected before overwriting a valid entry.
        let oversized = vec![0u8; MAX_WIRE_BYTES + 1];
        assert!(matches!(
            put_in(&root, key, &oversized),
            Err(CubinCacheError::InvalidInput(_))
        ));
        assert_eq!(
            get_in(&root, key).expect("existing valid entry preserved after oversized put"),
            Some(cubin.to_vec())
        );

        // Opt-out tokens disable caching cleanly; real paths remain enabled.
        for tok in ["", "0", "off", "OFF", "false", "none", "  None "] {
            assert!(is_disabled_token(&OsString::from(tok)), "{tok:?}");
        }
        assert!(!is_disabled_token(&OsString::from("/var/cache/rime")));

        // Symlinked cache root is refused by rime-fs (never follows links).
        #[cfg(unix)]
        {
            let link_root = tmp.path().join("linked-root");
            std::os::unix::fs::symlink(&root, &link_root).expect("create symlink root");
            assert!(matches!(
                get_in(&link_root, key),
                Err(CubinCacheError::Io(_))
            ));
        }
    }
}
