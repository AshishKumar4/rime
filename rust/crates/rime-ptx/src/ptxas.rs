//! Product `ptxas` runner and cryptographic binary fingerprinter.
//!
//! Never hardcodes a fleet path and never switches assemblers by parsing error text.
//! Resolves an explicit `ptxas` path supplied by the caller (from the installed CUDA
//! distribution), fingerprints the binary bytes + `--version` + explicit flags, validates
//! target capability up front, and assembles PTX into verified CUBIN bytes.

use std::io::Read;
use std::path::Path;
use std::process::Command;

use rime_facts::{AssemblerFingerprint, FactsError, TargetSm};
use rime_fs::PrivateTempDir;

use crate::PtxError;
use crate::cubin::{CubinInfo, inspect_cubin};

/// Structured performance note reported by `ptxas` (for example `C7512`, `C7507`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssemblerNote {
    pub code: String,
    pub message: String,
}

/// Complete output of assembling one PTX module into a verified CUBIN binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledKernel {
    pub target_sm: TargetSm,
    pub cubin: Vec<u8>,
    pub cubin_blake3: [u8; 32],
    pub assembler: AssemblerFingerprint,
    pub info: CubinInfo,
    pub notes: Vec<AssemblerNote>,
}

/// Computes the cryptographic fingerprint of `ptxas_path` (`--version` + binary BLAKE3 + flags).
pub fn fingerprint_ptxas(
    ptxas_path: &Path,
    flags: &[String],
) -> Result<AssemblerFingerprint, PtxError> {
    let binary_blake3 = hash_file_blake3(ptxas_path)?;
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
    let (version, build_id) = parse_ptxas_version(&stdout)?;
    Ok(AssemblerFingerprint {
        version,
        build_id,
        binary_blake3,
        flags: flags.to_vec(),
    })
}

/// Assembles `ptx` into a verified CUBIN using the explicit `ptxas_path` and `scratch_dir`.
pub fn assemble_ptx(
    ptx: &str,
    target: TargetSm,
    ptxas_path: &Path,
    scratch_dir: &Path,
    extra_flags: &[String],
) -> Result<AssembledKernel, PtxError> {
    let arch = target
        .ptx_arch_name()
        .ok_or(FactsError::NotCudaTarget { target })?;

    let mut flags = vec!["--gpu-name".to_string(), arch.to_string(), "-O3".to_string()];
    flags.extend(extra_flags.iter().cloned());

    let assembler = fingerprint_ptxas(ptxas_path, &flags)?;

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
            target: arch.to_string(),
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
        assembler,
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
}
