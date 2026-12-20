//! Authenticated HiGHS source-archive cache resolver and CMake output invalidator shared by
//! `build.rs` and unit tests.
//!
//! Caches ONLY the compressed tarball `highs-<commit>.tar.gz`, opens it handle-relative with
//! no-follow via `rime_fs`, stream-verifies its FIPS 180-4 SHA-256 under a strict size bound into
//! an exclusively owned `rime_fs::PrivateTempDir` (never following symlinks, never copying a full
//! archive for SHA padding, and never using predictable shared download paths), publishes newly
//! fetched archives atomically via `rime_fs::write_atomic_under`, ignores any legacy unpacked
//! directory under the shared cache root, and extracts into a digest-namespaced directory inside
//! Cargo's isolated `$OUT_DIR`.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use rime_fs::{FsError, PrivateTempDir};

/// Strict upper bound on a HiGHS source archive (`64 MiB`; pinned upstream tarball is ~4 MiB).
pub(crate) const MAX_HIGHS_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;

/// Streaming pure-Rust FIPS 180-4 SHA-256 (zero external deps, zero full-file padding copy).
pub(crate) struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub(crate) const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *state;
        for (&k_i, &w_i) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in state.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            let take = need.min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let blk = self.block;
                Self::compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            Self::compress(&mut self.state, chunk);
        }
        if !rem.is_empty() {
            self.block[..rem.len()].copy_from_slice(rem);
            self.block_len = rem.len();
        }
    }

    pub(crate) fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..].fill(0);
            let blk = self.block;
            Self::compress(&mut self.state, &blk);
            self.block.fill(0);
        } else {
            self.block[self.block_len..56].fill(0);
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.state, &blk);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Digest-namespaced source directory name inside `$OUT_DIR` so distinct archive pins never share
/// a CMake source pathname.
pub(crate) fn digest_src_dir(out_dir: &Path, expected_sha256: &str) -> PathBuf {
    let tag: String = expected_sha256
        .chars()
        .take(16)
        .filter(|c| c.is_ascii_hexdigit())
        .collect();
    out_dir.join(format!("highs-src-{tag}"))
}

fn remove_dir_all_strict(path: &Path) -> Result<(), String> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "failed removing stale HiGHS directory {}: {err}",
            path.display()
        )),
    }
}

fn remove_file_strict(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "failed removing stale HiGHS file {}: {err}",
            path.display()
        )),
    }
}

/// Derives an isolated CMake build+install prefix (`out_dir/highs-cmake-<tag>`) keyed on the
/// pinned commit, archive SHA-256, target triple, and toolchain environment, and removes stale
/// build/source trees from prior pins. Every removal/enumeration error except `NotFound` fails
/// closed BEFORE the build stamp advances, so an incomplete cleanup can never certify a stamp.
pub(crate) fn prepare_cmake_prefix_with_remover(
    out_dir: &Path,
    target: &str,
    commit: &str,
    expected_sha256: &str,
    env_pairs: &[(&str, &str)],
    mut remove_dir: impl FnMut(&Path) -> Result<(), String>,
) -> Result<(PathBuf, bool), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create HiGHS out_dir {}: {e}", out_dir.display()))?;
    let mut stamp = String::new();
    stamp.push_str("HIGHS_COMMIT=");
    stamp.push_str(commit);
    stamp.push('\n');
    stamp.push_str("HIGHS_ARCHIVE_SHA256=");
    stamp.push_str(expected_sha256);
    stamp.push('\n');
    stamp.push_str("TARGET=");
    stamp.push_str(target);
    stamp.push('\n');
    for &(key, val) in env_pairs {
        stamp.push_str(key);
        stamp.push('=');
        stamp.push_str(val);
        stamp.push('\n');
    }
    let key_hash = sha256_hex(stamp.as_bytes());
    let prefix_name = format!("highs-cmake-{}", &key_hash[..16]);
    let prefix_dir = out_dir.join(&prefix_name);
    let active_src_name = digest_src_dir(out_dir, expected_sha256)
        .file_name()
        .map(|n| n.to_os_string());
    let stamp_path = out_dir.join("rime_highs_toolchain.stamp");
    let prev = match fs::read_to_string(&stamp_path) {
        Ok(s) => Some(s),
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(format!(
                "read HiGHS build stamp {}: {err}",
                stamp_path.display()
            ));
        }
    };
    if prev.as_deref() == Some(stamp.as_str()) {
        fs::create_dir_all(&prefix_dir).map_err(|e| {
            format!("create HiGHS cmake prefix {}: {e}", prefix_dir.display())
        })?;
        return Ok((prefix_dir, false));
    }

    for rel in ["build", "lib", "lib64", "include", "highs-src"] {
        remove_dir(&out_dir.join(rel))?;
    }
    remove_file_strict(&out_dir.join("highs_abi_check.c"))?;
    remove_file_strict(&out_dir.join("highs_abi_check.cpp"))?;
    let entries = fs::read_dir(out_dir)
        .map_err(|e| format!("enumerate HiGHS out_dir {}: {e}", out_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            format!("read entry in HiGHS out_dir {}: {e}", out_dir.display())
        })?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        let is_stale_src =
            name.starts_with("highs-src-") && active_src_name.as_deref() != Some(fname.as_os_str());
        let is_stale_cmake = name.starts_with("highs-cmake-") && name != prefix_name;
        if is_stale_src || is_stale_cmake {
            remove_dir(&entry.path())?;
        }
    }
    fs::create_dir_all(&prefix_dir)
        .map_err(|e| format!("create HiGHS cmake prefix {}: {e}", prefix_dir.display()))?;
    fs::write(&stamp_path, stamp)
        .map_err(|e| format!("write HiGHS build stamp {}: {e}", stamp_path.display()))?;
    Ok((prefix_dir, true))
}

/// Default `prepare_cmake_prefix` using strict `fs::remove_dir_all` error propagation.
pub(crate) fn prepare_cmake_prefix(
    out_dir: &Path,
    target: &str,
    commit: &str,
    expected_sha256: &str,
    env_pairs: &[(&str, &str)],
) -> Result<(PathBuf, bool), String> {
    prepare_cmake_prefix_with_remover(
        out_dir,
        target,
        commit,
        expected_sha256,
        env_pairs,
        remove_dir_all_strict,
    )
}

/// Streams a live `Read` source (e.g. cold download pipe without `Content-Length`) directly to
/// `dst_path`, aborting BEFORE writing byte `max_bytes + 1` so an oversized response can never
/// fill the build volume.
pub(crate) fn stream_bounded_to_file<R: Read>(
    reader: &mut R,
    source_label: &str,
    dst_path: &Path,
    max_bytes: usize,
) -> Result<usize, String> {
    let mut dst = File::create(dst_path).map_err(|e| {
        format!(
            "create bounded HiGHS download file {}: {e}",
            dst_path.display()
        )
    })?;
    let mut buf = [0u8; 64 * 1024];
    let mut total: usize = 0;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read from {source_label}: {e}"))?;
        if n == 0 {
            break;
        }
        let next = total.saturating_add(n);
        if next > max_bytes {
            let _ = dst.flush();
            drop(dst);
            let _ = fs::remove_file(dst_path);
            return Err(format!(
                "HiGHS archive stream from {source_label} exceeds maximum size ({next} > {max_bytes} bytes)"
            ));
        }
        dst.write_all(&buf[..n]).map_err(|e| {
            format!(
                "write bounded HiGHS download file {}: {e}",
                dst_path.display()
            )
        })?;
        total = next;
    }
    dst.flush().map_err(|e| {
        format!(
            "flush bounded HiGHS download file {}: {e}",
            dst_path.display()
        )
    })?;
    Ok(total)
}

/// Streams an already-opened no-follow regular file handle into `dst_path` while computing its
/// SHA-256 and enforcing `max_bytes` before and during reading (zero full-file RAM copy).
fn stream_verify_handle_to_file(
    mut src: File,
    display_src: &Path,
    expected_sha256: &str,
    max_bytes: usize,
    dst_path: &Path,
) -> Result<(), String> {
    let meta = src
        .metadata()
        .map_err(|e| format!("failed inspecting archive handle {}: {e}", display_src.display()))?;
    if !meta.is_file() {
        return Err(format!(
            "cached HiGHS archive {} must be a regular file (refusing non-regular entry)",
            display_src.display()
        ));
    }
    if meta.len() > max_bytes as u64 {
        return Err(format!(
            "HiGHS archive {} exceeds maximum size ({} > {max_bytes} bytes)",
            display_src.display(),
            meta.len()
        ));
    }
    let mut dst = File::create(dst_path).map_err(|e| {
        format!(
            "create staged HiGHS archive {}: {e}",
            dst_path.display()
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: usize = 0;
    loop {
        let n = src
            .read(&mut buf)
            .map_err(|e| format!("failed reading archive {}: {e}", display_src.display()))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n);
        if total > max_bytes {
            drop(dst);
            let _ = fs::remove_file(dst_path);
            return Err(format!(
                "HiGHS archive {} exceeds maximum size ({total} > {max_bytes} bytes)",
                display_src.display()
            ));
        }
        hasher.update(&buf[..n]);
        dst.write_all(&buf[..n]).map_err(|e| {
            format!(
                "write staged HiGHS archive {}: {e}",
                dst_path.display()
            )
        })?;
    }
    dst.flush()
        .map_err(|e| format!("flush staged HiGHS archive {}: {e}", dst_path.display()))?;
    let got_sha = hasher.finalize_hex();
    if got_sha != expected_sha256 {
        drop(dst);
        let _ = fs::remove_file(dst_path);
        return Err(format!(
            "HiGHS archive {} SHA-256 mismatch: expected {expected_sha256}, got {got_sha}",
            display_src.display()
        ));
    }
    Ok(())
}

/// Resolves the SHA-256-verified HiGHS source archive under `cache_root` using handle-relative
/// no-follow I/O (`rime_fs`), downloads into an exclusively owned private stage when absent,
/// publishes verified bytes atomically into `cache_root`, and extracts into a digest-namespaced
/// source tree under `out_dir`.
///
/// Returns `(cached_archive_path, extracted_src_dir)`.
pub(crate) fn resolve_verified_archive_bounded<F>(
    cache_root: &Path,
    out_dir: &Path,
    commit: &str,
    top_dir: &str,
    expected_sha256: &str,
    max_bytes: usize,
    fetch: F,
) -> Result<(PathBuf, PathBuf), String>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    if sha256_hex(b"abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
        return Err("internal SHA-256 self-check failed".to_owned());
    }

    fs::create_dir_all(cache_root).map_err(|e| {
        format!(
            "create HiGHS cache directory {}: {e}",
            cache_root.display()
        )
    })?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create HiGHS out_dir {}: {e}", out_dir.display()))?;

    let stage = PrivateTempDir::new_in(out_dir, "highs-stage")
        .map_err(|e| format!("create private HiGHS staging dir in {}: {e}", out_dir.display()))?;
    let verified_tar = stage.path().join("verified.tar.gz");
    let archive_name = format!("highs-{commit}.tar.gz");
    let archive_rel = Path::new(&archive_name);
    let cached_archive = cache_root.join(archive_rel);

    match rime_fs::open_regular_under(cache_root, archive_rel) {
        Ok(file) => {
            stream_verify_handle_to_file(
                file,
                &cached_archive,
                expected_sha256,
                max_bytes,
                &verified_tar,
            )?;
        }
        Err(FsError::NotFound(_)) => {
            // Download into an exclusively owned private directory inside `out_dir` (never a
            // predictable PID-only path in shared `cache_root`), stream-verify on a no-follow
            // handle, then publish atomically into `cache_root`.
            let fetch_dir = PrivateTempDir::new_in(out_dir, "highs-fetch").map_err(|e| {
                format!("create private HiGHS download dir in {}: {e}", out_dir.display())
            })?;
            let download_rel = Path::new("download.tar.gz");
            let download_path = fetch_dir.path().join(download_rel);
            fetch(&download_path)?;
            let dl_file = rime_fs::open_regular_under(fetch_dir.path(), download_rel).map_err(
                |e| {
                    format!(
                        "downloaded HiGHS archive {} refused: {e}",
                        download_path.display()
                    )
                },
            )?;
            stream_verify_handle_to_file(
                dl_file,
                &download_path,
                expected_sha256,
                max_bytes,
                &verified_tar,
            )?;
            // Publish verified bytes atomically into the shared cache via `rime_fs`.
            let verified_bytes = rime_fs::read_regular_under(
                stage.path(),
                Path::new("verified.tar.gz"),
                Some(max_bytes),
            )
            .map_err(|e| format!("read staged verified HiGHS archive: {e}"))?;
            if let Err(pub_err) =
                rime_fs::write_atomic_under(cache_root, archive_rel, &verified_bytes)
            {
                // If another concurrent builder raced to publish, accept only if the cached file
                // itself passes handle-bound no-follow verification.
                let raced = rime_fs::open_regular_under(cache_root, archive_rel).map_err(|e| {
                    format!(
                        "publish cached HiGHS archive {} failed ({pub_err}) and re-open failed: {e}",
                        cached_archive.display()
                    )
                })?;
                stream_verify_handle_to_file(
                    raced,
                    &cached_archive,
                    expected_sha256,
                    max_bytes,
                    &verified_tar,
                )?;
            }
        }
        Err(err) => {
            return Err(format!(
                "cached HiGHS archive {} refused (must be a regular file under non-symlink root): {err}",
                cached_archive.display()
            ));
        }
    }

    let src_dir = digest_src_dir(out_dir, expected_sha256);
    if src_dir.exists() {
        let _ = fs::remove_dir_all(&src_dir);
    }

    let tar_status = Command::new("tar")
        .arg("-xzf")
        .arg(&verified_tar)
        .arg("-C")
        .arg(stage.path())
        .status()
        .map_err(|e| format!("invoke tar to unpack HiGHS archive: {e}"))?;
    let _ = fs::remove_file(&verified_tar);
    if !tar_status.success() {
        return Err(format!(
            "tar failed unpacking verified HiGHS archive {} (status={tar_status})",
            cached_archive.display()
        ));
    }

    let unpacked = stage.path().join(top_dir);
    if !unpacked.join("CMakeLists.txt").is_file() {
        return Err(format!(
            "unpacked HiGHS archive missing CMakeLists.txt at {}",
            unpacked.display()
        ));
    }
    fs::rename(&unpacked, &src_dir)
        .map_err(|e| format!("publish isolated HiGHS source {}: {e}", src_dir.display()))?;
    Ok((cached_archive, src_dir))
}

pub(crate) fn resolve_verified_archive<F>(
    cache_root: &Path,
    out_dir: &Path,
    commit: &str,
    top_dir: &str,
    expected_sha256: &str,
    fetch: F,
) -> Result<(PathBuf, PathBuf), String>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    resolve_verified_archive_bounded(
        cache_root,
        out_dir,
        commit,
        top_dir,
        expected_sha256,
        MAX_HIGHS_ARCHIVE_BYTES,
        fetch,
    )
}
