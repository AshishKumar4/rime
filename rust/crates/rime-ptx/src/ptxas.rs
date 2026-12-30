//! Product `ptxas` runner and cryptographic binary fingerprinter.
//!
//! Never hardcodes a fleet path and never switches assemblers by parsing error text.
//! Resolves an explicit `ptxas` path supplied by the caller (from the installed CUDA
//! distribution), validates target capability up front, and assembles PTX into verified CUBIN
//! bytes. A caller that names the assembler in a key fingerprints its bytes, `--version` and
//! flags once: an assembly reads neither.

use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use rime_facts::{AssemblerFingerprint, FactsError, TargetSm};
use rime_fs::PrivateTempDir;

use crate::PtxError;
use crate::cubin::{CubinInfo, inspect_cubin};

/// `ptxas` advisory note codes that indicate dropped `setmaxnreg` directives or broken /
/// serialized warpgroup MMA pipelines:
/// - `C7507` / `C7508`: `setmaxnreg` dropped for register demand or undetermined entry count
/// - `C7511`: insufficient register resources for a warpgroup MMA pipeline
/// - `C7513`: non-WGMMA write to input registers during an active warpgroup MMA stage
/// - `C7514` / `C7515`: non-WGMMA read or write of accumulator registers during an active stage
/// - `C7516`: ill-formed warpgroup MMA pipeline stage
/// - `C7517`: compiler-inserted wait to satisfy a warpgroup MMA register hazard
/// - `C7519`: serialized warpgroup MMA pipeline
pub const DISALLOWED_ADVISORY_NOTES: &[&str] = &[
    "C7507", "C7508", "C7511", "C7513", "C7514", "C7515", "C7516", "C7517", "C7519",
];

/// Structured performance note reported by `ptxas` (for example `C7512`, `C7507`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssemblerNote {
    pub code: String,
    pub message: String,
}

impl AssemblerNote {
    /// Returns true when this note signals a dropped `setmaxnreg` directive or a broken /
    /// serialized warpgroup MMA pipeline.
    pub fn is_disallowed(&self) -> bool {
        DISALLOWED_ADVISORY_NOTES.contains(&self.code.as_str())
    }
}

/// Complete output of assembling one PTX module into a verified CUBIN binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledKernel {
    pub target_sm: TargetSm,
    pub cubin: Vec<u8>,
    pub cubin_blake3: [u8; 32],
    pub info: CubinInfo,
    pub notes: Vec<AssemblerNote>,
}

/// Probes `ptxas_path --version` once without hashing the binary, returning `(version, build_id)`.
pub fn probe_ptxas_version(ptxas_path: &Path) -> Result<((u32, u32, u32), String), PtxError> {
    let out = Command::new(ptxas_path)
        .arg("--version")
        .output()
        .map_err(|source| PtxError::ToolSpawn {
            tool: "ptxas",
            path: ptxas_path.display().to_string(),
            source,
        })?;
    if !out.status.success() {
        return Err(PtxError::UnparseableVersion(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_ptxas_version(&stdout)
}

/// Computes the cryptographic fingerprint of `ptxas_path` (`--version` + binary BLAKE3 + flags).
pub fn fingerprint_ptxas(
    ptxas_path: &Path,
    flags: &[String],
) -> Result<AssemblerFingerprint, PtxError> {
    let binary_blake3 = hash_file_blake3(ptxas_path)?;
    let (version, build_id) = probe_ptxas_version(ptxas_path)?;
    Ok(AssemblerFingerprint {
        version,
        build_id,
        binary_blake3,
        flags: flags.to_vec(),
    })
}

/// Resolves a `ptxas` binary strictly from `DEW_PTXAS` or `PATH` (zero hardcoded host paths).
/// Returns an error if `DEW_PTXAS` points to a missing file or if `DEW_REQUIRE_PTXAS=1` is set
/// and no `ptxas` binary is available.
pub fn resolve_ptxas_from_env() -> Result<Option<PathBuf>, String> {
    if let Ok(p) = std::env::var("DEW_PTXAS")
        && !p.is_empty()
    {
        let path = PathBuf::from(p);
        if !path.is_file() {
            return Err(format!(
                "DEW_PTXAS points to non-existent binary: {}",
                path.display()
            ));
        }
        return Ok(Some(path));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        let exe = if cfg!(windows) { "ptxas.exe" } else { "ptxas" };
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(exe);
            if cand.is_file() {
                return Ok(Some(cand));
            }
        }
    }
    if std::env::var("DEW_REQUIRE_PTXAS").as_deref() == Ok("1") {
        return Err(
            "DEW_REQUIRE_PTXAS=1 set, but no ptxas binary found in DEW_PTXAS or PATH".into(),
        );
    }
    Ok(None)
}

/// Resolves an `nvdisasm` binary from `DEW_NVDISASM`, alongside `ptxas_path`, alongside
/// `KEPT_PTXAS` (when `DEW_PTXAS` points to a caching wrapper), or from `PATH`.
/// Returns an error if `DEW_NVDISASM` points to a missing file or if `DEW_REQUIRE_NVDISASM=1`
/// is set and no `nvdisasm` binary is available.
pub fn resolve_nvdisasm_beside(ptxas_path: &Path) -> Result<Option<PathBuf>, String> {
    let dew_nvdisasm = std::env::var("DEW_NVDISASM").ok();
    let kept_ptxas = std::env::var("KEPT_PTXAS").ok();
    let path_env = std::env::var_os("PATH");
    let require = std::env::var("DEW_REQUIRE_NVDISASM").as_deref() == Ok("1");
    resolve_nvdisasm_with_env(
        ptxas_path,
        dew_nvdisasm.as_deref(),
        kept_ptxas.as_deref(),
        path_env.as_deref(),
        require,
    )
}

fn resolve_nvdisasm_with_env(
    ptxas_path: &Path,
    dew_nvdisasm: Option<&str>,
    kept_ptxas: Option<&str>,
    path_env: Option<&OsStr>,
    require: bool,
) -> Result<Option<PathBuf>, String> {
    if let Some(p) = dew_nvdisasm.filter(|s| !s.is_empty()) {
        let path = PathBuf::from(p);
        if !path.is_file() {
            return Err(format!(
                "DEW_NVDISASM points to non-existent binary: {}",
                path.display()
            ));
        }
        return Ok(Some(path));
    }
    let exe = if cfg!(windows) {
        "nvdisasm.exe"
    } else {
        "nvdisasm"
    };
    if let Some(cand) = ptxas_path
        .parent()
        .map(|d| d.join(exe))
        .filter(|c| c.is_file())
    {
        return Ok(Some(cand));
    }
    if let Some(cand) = kept_ptxas
        .filter(|s| !s.is_empty())
        .and_then(|k| Path::new(k).parent())
        .map(|d| d.join(exe))
        .filter(|c| c.is_file())
    {
        return Ok(Some(cand));
    }
    if let Some(path_env) = path_env {
        for dir in std::env::split_paths(path_env) {
            let cand = dir.join(exe);
            if cand.is_file() {
                return Ok(Some(cand));
            }
        }
    }
    if require {
        return Err(
            "DEW_REQUIRE_NVDISASM=1 set, but no nvdisasm binary found in DEW_NVDISASM, beside ptxas, or in PATH"
                .into(),
        );
    }
    Ok(None)
}

/// Returns whether a `ptxas` release tuple `(major, minor, patch)` supports assembling `sm`.
pub fn ptxas_supports_target(version: (u32, u32, u32), sm: TargetSm) -> bool {
    match sm {
        TargetSm::Sm103a | TargetSm::Sm121a => version >= (12, 9, 0),
        TargetSm::Sm100a | TargetSm::Sm120a => version >= (12, 8, 0),
        TargetSm::Sm90a => version >= (12, 0, 0),
        _ => true,
    }
}

/// Returns whether a `ptxas` release supports PTX ISA 9.3+ bare `.pragma "mma_throughput";`
/// (CUDA 13.3+ maps `(13, m) -> PTX (9, m)` consistently with `rime-pjrt-cuda`).
pub const fn ptxas_supports_mma_throughput(version: (u32, u32, u32)) -> bool {
    version.0 > 13 || (version.0 == 13 && version.1 >= 3)
}

/// When `DEW_REQUIRE_PTXAS=1`, verifies `version` can assemble both `sm_100a` and `sm_103a`.
pub fn require_blackwell_ptxas_if_enforced(version: (u32, u32, u32)) -> Result<(), String> {
    if std::env::var("DEW_REQUIRE_PTXAS").as_deref() == Ok("1")
        && (!ptxas_supports_target(version, TargetSm::Sm100a)
            || !ptxas_supports_target(version, TargetSm::Sm103a))
    {
        return Err(format!(
            "DEW_REQUIRE_PTXAS=1 requires ptxas >= 12.9 supporting sm_100a and sm_103a; got {version:?}"
        ));
    }
    Ok(())
}

/// Resolves and creates the `ptxas` scratch directory (`DEW_PTXAS_SCRATCH` or `fallback`).
pub fn ptxas_scratch_dir(fallback: &Path) -> Result<PathBuf, std::io::Error> {
    let dir = match std::env::var("DEW_PTXAS_SCRATCH") {
        Ok(val) if !val.is_empty() => PathBuf::from(val),
        _ => fallback.to_path_buf(),
    };
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// The flags [`assemble_ptx`] gives `ptxas` for `target`.
pub fn ptxas_flags(target: TargetSm, extra_flags: &[String]) -> Result<Vec<String>, PtxError> {
    let arch = target
        .ptx_arch_name()
        .ok_or(FactsError::NotCudaTarget { target })?;
    let mut flags = vec!["--gpu-name".to_string(), arch.to_string(), "-O3".to_string()];
    flags.extend(extra_flags.iter().cloned());
    Ok(flags)
}

/// Assembles `ptx` into a verified CUBIN using the explicit `ptxas_path` and `scratch_dir`.
pub fn assemble_ptx(
    ptx: &str,
    target: TargetSm,
    ptxas_path: &Path,
    scratch_dir: &Path,
    extra_flags: &[String],
) -> Result<AssembledKernel, PtxError> {
    let flags = ptxas_flags(target, extra_flags)?;
    let work_dir = PrivateTempDir::new_in(scratch_dir, "dew-ptxas").map_err(|err| PtxError::Io {
        path: scratch_dir.display().to_string(),
        source: std::io::Error::other(err.to_string()),
    })?;

    let ptx_path = work_dir.path().join("kernel.ptx");
    let cubin_path = work_dir.path().join("kernel.cubin");
    std::fs::write(&ptx_path, ptx.as_bytes()).map_err(|source| PtxError::Io {
        path: ptx_path.display().to_string(),
        source,
    })?;

    let mut cmd = Command::new(ptxas_path);
    cmd.args(&flags)
        .arg("-v")
        .arg(&ptx_path)
        .arg("-o")
        .arg(&cubin_path);

    let output = cmd.output().map_err(|source| PtxError::ToolSpawn {
        tool: "ptxas",
        path: ptxas_path.display().to_string(),
        source,
    })?;

    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        return Err(PtxError::AssembleFailed {
            target: target.to_string(),
            code: output.status.code().unwrap_or(-1),
            stderr,
        });
    }

    let cubin = std::fs::read(&cubin_path).map_err(|source| PtxError::Io {
        path: cubin_path.display().to_string(),
        source,
    })?;
    let cubin_blake3 = *blake3::hash(&cubin).as_bytes();
    let info = inspect_cubin(&cubin)?;
    let notes = parse_assembler_notes(&stderr);

    Ok(AssembledKernel {
        target_sm: target,
        cubin,
        cubin_blake3,
        info,
        notes,
    })
}

fn hash_file_blake3(path: &Path) -> Result<[u8; 32], PtxError> {
    let mut file = std::fs::File::open(path).map_err(|source| PtxError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf).map_err(|source| PtxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Parses standard `ptxas --version` output strictly without regexes.
pub fn parse_ptxas_version(stdout: &str) -> Result<((u32, u32, u32), String), PtxError> {
    let mut version: Option<(u32, u32, u32)> = None;
    let mut build_id: Option<String> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Build ") {
            build_id = Some(rest.trim().to_string());
        }
        for tok in trimmed.split_whitespace() {
            if let Some(v) = tok.strip_prefix('V') {
                let parts: Vec<&str> = v.split('.').collect();
                if parts.len() == 3
                    && let (Ok(maj), Ok(min), Ok(pat)) = (
                        parts[0].parse::<u32>(),
                        parts[1].parse::<u32>(),
                        parts[2].parse::<u32>(),
                    )
                {
                    version = Some((maj, min, pat));
                }
            }
        }
    }

    match (version, build_id) {
        (Some(v), Some(b)) if !b.is_empty() => Ok((v, b)),
        _ => Err(PtxError::UnparseableVersion(stdout.trim().to_string())),
    }
}

fn parse_assembler_notes(stderr: &str) -> Vec<AssemblerNote> {
    let mut notes = Vec::new();
    for line in stderr.lines() {
        let trimmed = line.trim();
        // ptxas advisory notes format: `ptxas info    : ...` or `ptxas warning : ... (C75xx)`
        if let Some(idx) = trimmed.find("C75") {
            let tail = &trimmed[idx..];
            let code_end = tail
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric())
                .count();
            if code_end >= 5 {
                notes.push(AssemblerNote {
                    code: tail[..code_end].to_string(),
                    message: trimmed.to_string(),
                });
            }
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_cu13_ptxas_version_output() {
        let out = "ptxas: NVIDIA (R) Ptx optimizing assembler\n\
Copyright (c) 2005-2026 NVIDIA Corporation\n\
Built on Tue_Sep_01_08:45:21_PDT_2026\n\
Cuda compilation tools, release 13.4, V13.4.92\n\
Build cuda_13.4.r13.4/compiler.35585100_0\n";
        let (ver, build) = parse_ptxas_version(out).unwrap();
        assert_eq!(ver, (13, 4, 92));
        assert_eq!(build, "cuda_13.4.r13.4/compiler.35585100_0");
    }

    #[test]
    fn parses_and_classifies_advisory_notes() {
        let stderr = "\
ptxas info    : (C7507) Potential Performance Loss: 'setmaxnreg' ignored\n\
ptxas info    : (C7508) Potential Performance Loss: 'setmaxnreg' ignored\n\
ptxas info    : (C7511) Potential Performance Loss: wgmma.mma_async instructions are serialized\n\
ptxas info    : (C7512) Potential Performance Loss: insufficient register resources\n\
ptxas info    : (C7513) Potential Performance Loss: non-WGMMA write to input registers\n\
ptxas info    : (C7514) Potential Performance Loss: non-WGMMA read of accumulator registers\n\
ptxas info    : (C7517) wgmma.wait_group is injected by compiler\n\
ptxas info    : (C7519) Potential Performance Loss: wgmma.mma_async instructions are serialized\n";
        let notes = parse_assembler_notes(stderr);
        let disallowed: Vec<&str> = notes
            .iter()
            .filter(|n| n.is_disallowed())
            .map(|n| n.code.as_str())
            .collect();
        assert_eq!(
            disallowed,
            vec!["C7507", "C7508", "C7511", "C7513", "C7514", "C7517", "C7519"]
        );
        assert!(notes.iter().any(|n| n.code == "C7512" && !n.is_disallowed()));
    }

    #[test]
    fn resolves_nvdisasm_from_explicit_beside_kept_and_path() {
        let base = ptxas_scratch_dir(&std::env::temp_dir()).expect("scratch dir");
        let root = PrivateTempDir::new_in(&base, "nvdisasm-res").expect("temp dir");
        let exe = if cfg!(windows) {
            "nvdisasm.exe"
        } else {
            "nvdisasm"
        };
        let ptxas_dir = root.path().join("ptxas_bin");
        let kept_dir = root.path().join("kept_bin");
        let path_dir = root.path().join("path_bin");
        let wrapper_dir = root.path().join("wrapper");
        for d in [&ptxas_dir, &kept_dir, &path_dir, &wrapper_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        let fake_ptxas = ptxas_dir.join("ptxas");
        let fake_wrapper = wrapper_dir.join("kept_ptxas.sh");
        let fake_kept = kept_dir.join("ptxas");
        let ptxas_sibling = ptxas_dir.join(exe);
        let kept_sibling = kept_dir.join(exe);
        let path_sibling = path_dir.join(exe);
        for f in [
            &fake_ptxas,
            &fake_wrapper,
            &fake_kept,
            &ptxas_sibling,
            &kept_sibling,
            &path_sibling,
        ] {
            std::fs::write(f, b"").unwrap();
        }

        // 1. Explicit DEW_NVDISASM wins; missing explicit path errors.
        assert_eq!(
            resolve_nvdisasm_with_env(
                &fake_ptxas,
                Some(path_sibling.to_str().unwrap()),
                None,
                None,
                true,
            )
            .unwrap(),
            Some(path_sibling.clone())
        );
        assert!(
            resolve_nvdisasm_with_env(
                &fake_ptxas,
                Some(root.path().join("missing").to_str().unwrap()),
                None,
                None,
                false,
            )
            .is_err()
        );

        // 2. Sibling next to ptxas_path.
        assert_eq!(
            resolve_nvdisasm_with_env(&fake_ptxas, None, None, None, true).unwrap(),
            Some(ptxas_sibling)
        );

        // 3. Sibling next to KEPT_PTXAS when ptxas_path is a caching wrapper.
        assert_eq!(
            resolve_nvdisasm_with_env(
                &fake_wrapper,
                None,
                Some(fake_kept.to_str().unwrap()),
                None,
                true,
            )
            .unwrap(),
            Some(kept_sibling)
        );

        // 4. PATH fallback and required-missing error.
        assert_eq!(
            resolve_nvdisasm_with_env(&fake_wrapper, None, None, Some(path_dir.as_os_str()), true)
                .unwrap(),
            Some(path_sibling)
        );
        assert_eq!(
            resolve_nvdisasm_with_env(&fake_wrapper, None, None, None, false).unwrap(),
            None
        );
        assert!(resolve_nvdisasm_with_env(&fake_wrapper, None, None, None, true).is_err());
    }
}
