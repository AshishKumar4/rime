//! Thin Cargo-side bridge to the single canonical `highs_archive.py` resolver plus digest-keyed
//! source extraction and CMake output invalidation shared by `build.rs` and unit tests.
//!
//! All pin parsing, SHA-256 verification, local cache repair, mirror staging/publication, and
//! HTTP retry policy live once in `rust/crates/rime-highs/highs_archive.py` (invoked outside
//! `.build.lock` by `tools/build_rust.sh`, and invoked directly by `build.rs` in `verify-local`
//! mode when `DEW_HIGHS_LOCAL_ONLY=1` or full `stage --publish-mirror` mode on unlocked direct
//! Cargo builds).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use rime_fs::PrivateTempDir;

/// Metadata returned by the single canonical `highs_archive.py` resolver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedPinArchive {
    pub(crate) commit: String,
    pub(crate) sha256: String,
    pub(crate) top_dir: String,
    #[allow(dead_code)]
    pub(crate) max_bytes: usize,
    pub(crate) archive_path: PathBuf,
    pub(crate) staged_path: Option<PathBuf>,
    pub(crate) warnings: Vec<String>,
}

/// Extracted HiGHS source tree inside Cargo's isolated `$OUT_DIR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExtractedArchive {
    pub(crate) pin: ResolvedPinArchive,
    pub(crate) src_dir: PathBuf,
}

/// Streaming pure-Rust FIPS 180-4 SHA-256 used for CMake build-prefix keying.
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

/// Invokes the single canonical `highs_archive.py` resolver (`verify-local` under
/// `DEW_HIGHS_LOCAL_ONLY=1`, or `stage --publish-mirror` on direct Cargo builds), optionally
/// staging the verified bytes directly into private file `stage_to`, and returns its pin metadata.
pub(crate) fn invoke_highs_resolver(
    resolver_script: &Path,
    pin_file: &Path,
    home_dir: &Path,
    kept_dir: Option<&Path>,
    local_only: bool,
    stage_to: Option<&Path>,
    path_override: Option<&std::ffi::OsStr>,
) -> Result<ResolvedPinArchive, String> {
    let run_with = |exe: &str| {
        let mut cmd = Command::new(exe);
        cmd.arg(resolver_script);
        if local_only {
            cmd.arg("verify-local").arg(pin_file).arg(home_dir);
        } else {
            cmd.arg("stage").arg(pin_file).arg(home_dir);
            if let Some(kept) = kept_dir {
                cmd.arg(kept).arg("--publish-mirror");
            }
        }
        if let Some(stage_path) = stage_to {
            cmd.arg("--stage-to").arg(stage_path);
        }
        if let Some(path_env) = path_override {
            cmd.env("PATH", path_env);
        }
        cmd.env("PYTHONUTF8", "1").env("PYTHONIOENCODING", "utf-8");
        cmd.output()
    };
    let mut candidates: Vec<String> = Vec::with_capacity(3);
    if let Ok(py) = std::env::var("PYO3_PYTHON")
        && !py.is_empty()
    {
        candidates.push(py);
    }
    #[cfg(windows)]
    {
        candidates.push("python".to_owned());
        candidates.push("python3".to_owned());
    }
    #[cfg(not(windows))]
    {
        candidates.push("python3".to_owned());
        candidates.push("python".to_owned());
    }
    let mut output = None;
    let mut last_err = None;
    for exe in &candidates {
        match run_with(exe) {
            Ok(out) => {
                output = Some(out);
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                last_err = Some(err);
                continue;
            }
            Err(err) => {
                return Err(format!(
                    "invoke {exe} {}: {err}",
                    resolver_script.display()
                ));
            }
        }
    }
    let output = output.ok_or_else(|| {
        format!(
            "invoke python3/python {}: {}",
            resolver_script.display(),
            last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "interpreter not found".to_owned())
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(if stderr.is_empty() {
            format!(
                "highs_archive.py failed (status={})",
                output.status
            )
        } else {
            stderr
        });
    }
    let warnings: Vec<String> = String::from_utf8_lossy(&output.stderr)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("highs_archive.py emitted non-UTF-8 output: {e}"))?;
    let lines: Vec<&str> = stdout.lines().collect();
    let expected_lines = if stage_to.is_some() { 6 } else { 5 };
    if lines.len() != expected_lines {
        return Err(format!(
            "highs_archive.py returned {} lines (expected {expected_lines}): {stdout:?}",
            lines.len()
        ));
    }
    let max_bytes = lines[3]
        .parse::<usize>()
        .map_err(|e| format!("highs_archive.py invalid max_bytes {:?}: {e}", lines[3]))?;
    let staged_path = if let Some(expected_stage) = stage_to {
        let got = PathBuf::from(lines[5]);
        if got != expected_stage {
            return Err(format!(
                "highs_archive.py staged_path mismatch: expected {}, got {}",
                expected_stage.display(),
                got.display()
            ));
        }
        Some(got)
    } else {
        None
    };
    Ok(ResolvedPinArchive {
        commit: lines[0].to_owned(),
        sha256: lines[1].to_owned(),
        top_dir: lines[2].to_owned(),
        max_bytes,
        archive_path: PathBuf::from(lines[4]),
        staged_path,
        warnings,
    })
}

/// Resolves and verifies the HiGHS archive once through the single canonical `highs_archive.py`
/// resolver straight into Cargo's isolated private staging directory (so Cargo never reopens the
/// mutable cache name or duplicates SHA-256 verification), then extracts into digest-namespaced
/// `$OUT_DIR/highs-src-<sha16>`.
pub(crate) fn resolve_and_extract(
    resolver_script: &Path,
    pin_file: &Path,
    home_dir: &Path,
    kept_dir: Option<&Path>,
    out_dir: &Path,
    local_only: bool,
    path_override: Option<&std::ffi::OsStr>,
) -> Result<ExtractedArchive, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create HiGHS out_dir {}: {e}", out_dir.display()))?;
    let stage = PrivateTempDir::new_in(out_dir, "highs-stage")
        .map_err(|e| format!("create private HiGHS staging dir in {}: {e}", out_dir.display()))?;
    let verified_tar = stage.path().join("verified.tar.gz");
    let pin = invoke_highs_resolver(
        resolver_script,
        pin_file,
        home_dir,
        kept_dir,
        local_only,
        Some(&verified_tar),
        path_override,
    )?;
    let staged_tar = pin
        .staged_path
        .as_deref()
        .ok_or_else(|| "highs_archive.py did not return staged archive path".to_owned())?;

    let src_dir = digest_src_dir(out_dir, &pin.sha256);
    if src_dir.exists() {
        remove_dir_all_strict(&src_dir)?;
    }
    let tar_status = Command::new("tar")
        .arg("-xzf")
        .arg(staged_tar)
        .arg("-C")
        .arg(stage.path())
        .status()
        .map_err(|e| format!("invoke tar to unpack HiGHS archive: {e}"))?;
    let _ = fs::remove_file(staged_tar);
    if !tar_status.success() {
        return Err(format!(
            "tar failed unpacking verified HiGHS archive {} (status={tar_status})",
            pin.archive_path.display()
        ));
    }

    let unpacked = stage.path().join(&pin.top_dir);
    if !unpacked.join("CMakeLists.txt").is_file() {
        return Err(format!(
            "unpacked HiGHS archive missing CMakeLists.txt at {}",
            unpacked.display()
        ));
    }
    fs::rename(&unpacked, &src_dir)
        .map_err(|e| format!("publish isolated HiGHS source {}: {e}", src_dir.display()))?;
    Ok(ExtractedArchive { pin, src_dir })
}
