//! Canonical hardware target identity, unified target catalog with target-qualified provenance,
//! `nvgpu-lean` facts reconciliation, single `Work`/`Rates`/`Chain` pricing engine, and assembler
//! fingerprints.
//!
//! This crate is the single Rust owner of hardware facts, ISA legality, pricing models, and
//! operation work rules shared by `rime-algebra`, `rime-schedule`, `rime-ptx`, and Python via
//! `dew._rime.facts`. Target architectures are strictly explicit: `sm90` never silently promotes
//! to `sm90a`. Live devices bind an independent, compatible code target through `DeviceTarget`.

#![forbid(unsafe_code)]
#![cfg_attr(charon, feature(register_tool), register_tool(charon))]

pub mod bounds;
pub mod catalog;
pub mod exact;
pub mod json;
pub mod nvgpu_lean;
pub mod op_work;
pub mod work;

use thiserror::Error;

pub use catalog::DeviceTarget;

/// Strict target architecture identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum TargetSm {
    Sm75 = 75,
    Sm80 = 80,
    Sm86 = 86,
    Sm87 = 87,
    Sm89 = 89,
    Sm90 = 90,
    Sm90a = 901,
    Sm100 = 100,
    Sm100a = 1001,
    Sm103 = 103,
    Sm103a = 1031,
    Sm110 = 110,
    Sm110a = 1101,
    Sm120 = 120,
    Sm120a = 1201,
    Sm121 = 121,
    Sm121a = 1211,
    TpuV2 = 2002,
    TpuV3 = 2003,
    TpuV4 = 2004,
    TpuV5e = 2005,
    TpuV5p = 2006,
    TpuV6e = 2007,
    Tpu7x = 2008,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum FactsError {
    #[error("unknown or unsupported target architecture: {0:?}")]
    UnknownTarget(String),
    #[error("target {target} is not a CUDA PTX architecture")]
    NotCudaTarget { target: TargetSm },
    #[error("invalid ring stage count {stages}: a ring's copies through < 2 stages hide nothing")]
    InvalidRingStages { stages: i64 },
    #[error("a chain list longer than one allocation holds (isize::MAX bytes)")]
    UnrepresentableChains,
    #[error("the {rate} rate is not positive")]
    InvalidRate { rate: &'static str },
    #[error("the {rate} rate rounds to zero or overflows from finite facts")]
    UnrepresentableRate { rate: &'static str },
    #[error("invalid facts JSON: {0}")]
    InvalidJson(String),
    #[error("unknown Work field {0:?}")]
    UnknownWorkField(String),
    #[error("facts SKU/ISA mismatch: expected ({expected_sku}, {expected_isa}), got ({actual_sku}, {actual_isa})")]
    SkuMismatch {
        expected_sku: String,
        expected_isa: String,
        actual_sku: String,
        actual_isa: String,
    },
}

impl TargetSm {
    /// Parses an explicit target name without silent promotion (`sm_90` != `sm_90a`).
    pub fn parse_exact(name: &str) -> Result<Self, FactsError> {
        match name {
            "sm_75" | "sm75" => Ok(Self::Sm75),
            "sm_80" | "sm80" => Ok(Self::Sm80),
            "sm_86" | "sm86" => Ok(Self::Sm86),
            "sm_87" | "sm87" => Ok(Self::Sm87),
            "sm_89" | "sm89" => Ok(Self::Sm89),
            "sm_90" | "sm90" => Ok(Self::Sm90),
            "sm_90a" | "sm90a" => Ok(Self::Sm90a),
            "sm_100" | "sm100" => Ok(Self::Sm100),
            "sm_100a" | "sm100a" => Ok(Self::Sm100a),
            "sm_103" | "sm103" => Ok(Self::Sm103),
            "sm_103a" | "sm103a" => Ok(Self::Sm103a),
            "sm_110" | "sm110" => Ok(Self::Sm110),
            "sm_110a" | "sm110a" => Ok(Self::Sm110a),
            "sm_120" | "sm120" => Ok(Self::Sm120),
            "sm_120a" | "sm120a" => Ok(Self::Sm120a),
            "sm_121" | "sm121" => Ok(Self::Sm121),
            "sm_121a" | "sm121a" => Ok(Self::Sm121a),
            "v2" => Ok(Self::TpuV2),
            "v3" => Ok(Self::TpuV3),
            "v4" => Ok(Self::TpuV4),
            "v5e" => Ok(Self::TpuV5e),
            "v5p" => Ok(Self::TpuV5p),
            "v6e" => Ok(Self::TpuV6e),
            "tpu7x" => Ok(Self::Tpu7x),
            other => Err(FactsError::UnknownTarget(other.to_string())),
        }
    }

    pub const fn from_u16(code: u16) -> Option<Self> {
        match code {
            75 => Some(Self::Sm75),
            80 => Some(Self::Sm80),
            86 => Some(Self::Sm86),
            87 => Some(Self::Sm87),
            89 => Some(Self::Sm89),
            90 => Some(Self::Sm90),
            901 => Some(Self::Sm90a),
            100 => Some(Self::Sm100),
            1001 => Some(Self::Sm100a),
            103 => Some(Self::Sm103),
            1031 => Some(Self::Sm103a),
            110 => Some(Self::Sm110),
            1101 => Some(Self::Sm110a),
            120 => Some(Self::Sm120),
            1201 => Some(Self::Sm120a),
            121 => Some(Self::Sm121),
            1211 => Some(Self::Sm121a),
            2002 => Some(Self::TpuV2),
            2003 => Some(Self::TpuV3),
            2004 => Some(Self::TpuV4),
            2005 => Some(Self::TpuV5e),
            2006 => Some(Self::TpuV5p),
            2007 => Some(Self::TpuV6e),
            2008 => Some(Self::Tpu7x),
            _ => None,
        }
    }

    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Canonical PTX `.target` and `ptxas --gpu-name` string.
    pub const fn ptx_arch_name(self) -> Option<&'static str> {
        match self {
            Self::Sm75 => Some("sm_75"),
            Self::Sm80 => Some("sm_80"),
            Self::Sm86 => Some("sm_86"),
            Self::Sm87 => Some("sm_87"),
            Self::Sm89 => Some("sm_89"),
            Self::Sm90 => Some("sm_90"),
            Self::Sm90a => Some("sm_90a"),
            Self::Sm100 => Some("sm_100"),
            Self::Sm100a => Some("sm_100a"),
            Self::Sm103 => Some("sm_103"),
            Self::Sm103a => Some("sm_103a"),
            Self::Sm110 => Some("sm_110"),
            Self::Sm110a => Some("sm_110a"),
            Self::Sm120 => Some("sm_120"),
            Self::Sm120a => Some("sm_120a"),
            Self::Sm121 => Some("sm_121"),
            Self::Sm121a => Some("sm_121a"),
            Self::TpuV2
            | Self::TpuV3
            | Self::TpuV4
            | Self::TpuV5e
            | Self::TpuV5p
            | Self::TpuV6e
            | Self::Tpu7x => None,
        }
    }

    /// Minimum PTX ISA `(major, minor)` version required to target this architecture.
    pub const fn min_ptx_isa(self) -> Option<(u32, u32)> {
        match self {
            Self::Sm75 => Some((6, 3)),
            Self::Sm80 => Some((7, 0)),
            Self::Sm86 => Some((7, 1)),
            Self::Sm87 => Some((7, 4)),
            Self::Sm89 => Some((7, 8)),
            Self::Sm90 | Self::Sm90a => Some((8, 0)),
            Self::Sm100 | Self::Sm100a => Some((8, 6)),
            Self::Sm120 | Self::Sm120a => Some((8, 7)),
            Self::Sm103 | Self::Sm103a | Self::Sm121 | Self::Sm121a => Some((8, 8)),
            Self::Sm110 | Self::Sm110a => Some((9, 0)),
            _ => None,
        }
    }

    /// Numeric compute capability `(major, minor)` for CUDA targets.
    pub const fn compute_capability(self) -> Option<(u32, u32)> {
        match self {
            Self::Sm75 => Some((7, 5)),
            Self::Sm80 => Some((8, 0)),
            Self::Sm86 => Some((8, 6)),
            Self::Sm87 => Some((8, 7)),
            Self::Sm89 => Some((8, 9)),
            Self::Sm90 | Self::Sm90a => Some((9, 0)),
            Self::Sm100 | Self::Sm100a => Some((10, 0)),
            Self::Sm103 | Self::Sm103a => Some((10, 3)),
            Self::Sm110 | Self::Sm110a => Some((11, 0)),
            Self::Sm120 | Self::Sm120a => Some((12, 0)),
            Self::Sm121 | Self::Sm121a => Some((12, 1)),
            _ => None,
        }
    }

    /// Numeric SM architecture value stored in ELF64 `e_flags & 0xff` (`EF_CUDA_SM`).
    pub const fn elf_sm_number(self) -> Option<u32> {
        match self.compute_capability() {
            Some((major, minor)) => Some(major * 10 + minor),
            None => None,
        }
    }

    /// Whether architecture-accelerated (`a`-suffix) ISA features are explicitly enabled.
    pub const fn is_arch_accelerated(self) -> bool {
        matches!(
            self,
            Self::Sm90a | Self::Sm100a | Self::Sm103a | Self::Sm110a | Self::Sm120a | Self::Sm121a
        )
    }

    pub const fn supports_mma_sync(self) -> bool {
        matches!(self.compute_capability(), Some((8.., _)))
    }

    pub const fn supports_fp8(self) -> bool {
        matches!(self.compute_capability(), Some((8, 9) | (9.., _)))
    }

    pub const fn supports_block_scale(self) -> bool {
        self.is_arch_accelerated() && matches!(self.compute_capability(), Some((10.., _)))
    }

    pub const fn supports_k96(self) -> bool {
        self.supports_tcgen05() && matches!(self.compute_capability(), Some((10, 3)))
    }

    /// Lower bound for the instructions the emitter uses on this PTX target.
    pub const fn emission_floor(self) -> (u32, u32) {
        if self.supports_block_scale() { (8, 7) }
        else if self.supports_tma() { (8, 6) }
        else if self.supports_fp8() { (8, 1) }
        else { (7, 8) }
    }

    /// Architecture-specific PTX is not forward compatible. The generic
    /// targets are ordered by device capability, not PTX dialect version.
    pub fn compatible_ptx(capability: (u32, u32), driver_isa: (u32, u32)) -> Option<Self> {
        Self::CUDA_TARGETS.iter().copied().filter(|&sm| {
            sm.compute_capability().is_some_and(|cc| cc <= capability
                && (!sm.is_arch_accelerated() || capability == cc))
                && sm.min_ptx_isa().is_some_and(|v| v.max(sm.emission_floor()) <= driver_isa)
                && sm.supports_mma_sync()
        }).max_by_key(|sm| (sm.compute_capability(), sm.is_arch_accelerated()))
    }

    const CUDA_TARGETS: &'static [Self] = &[
        Self::Sm80, Self::Sm86, Self::Sm87, Self::Sm89, Self::Sm90, Self::Sm90a, Self::Sm100, Self::Sm100a,
        Self::Sm103, Self::Sm103a, Self::Sm110, Self::Sm110a, Self::Sm120, Self::Sm120a, Self::Sm121, Self::Sm121a,
    ];

    pub const fn supports_wgmma(self) -> bool {
        matches!(self, Self::Sm90a)
    }

    pub const fn supports_tcgen05(self) -> bool {
        matches!(self, Self::Sm100a | Self::Sm103a | Self::Sm110a)
    }

    pub const fn supports_tma(self) -> bool {
        matches!(
            self,
            Self::Sm90
                | Self::Sm90a
                | Self::Sm100
                | Self::Sm100a
                | Self::Sm103
                | Self::Sm103a
                | Self::Sm110
                | Self::Sm110a
                | Self::Sm120
                | Self::Sm120a
                | Self::Sm121
                | Self::Sm121a
        )
    }

    /// Generation key of the `catalog` entry whose hardware facts describe this target: the ONE
    /// mapping from a compute capability to its SKU facts. `sm_87` (Orin) and `sm_121` share the
    /// multiprocessor of `sm_86` and `sm_120`; `None` means the catalog holds no facts for the target.
    pub const fn catalog_generation(self) -> Option<&'static str> {
        match self {
            Self::Sm75 => Some("sm75"),
            Self::Sm80 => Some("sm80"),
            Self::Sm86 | Self::Sm87 => Some("sm86"),
            Self::Sm89 => Some("sm89"),
            Self::Sm90 | Self::Sm90a => Some("sm90"),
            Self::Sm100 | Self::Sm100a => Some("sm100"),
            Self::Sm103 | Self::Sm103a => Some("sm103"),
            Self::Sm110 | Self::Sm110a => None,
            Self::Sm120 | Self::Sm120a | Self::Sm121 | Self::Sm121a => Some("sm120"),
            Self::TpuV2 => Some("v2"),
            Self::TpuV3 => Some("v3"),
            Self::TpuV4 => Some("v4"),
            Self::TpuV5e => Some("v5e"),
            Self::TpuV5p => Some("v5p"),
            Self::TpuV6e => Some("v6e"),
            Self::Tpu7x => Some("tpu7x"),
        }
    }
}

impl std::fmt::Display for TargetSm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.ptx_arch_name() {
            Some(name) => f.write_str(name),
            None => match self {
                Self::TpuV2 => f.write_str("v2"),
                Self::TpuV3 => f.write_str("v3"),
                Self::TpuV4 => f.write_str("v4"),
                Self::TpuV5e => f.write_str("v5e"),
                Self::TpuV5p => f.write_str("v5p"),
                Self::TpuV6e => f.write_str("v6e"),
                Self::Tpu7x => f.write_str("tpu7x"),
                _ => unreachable!(),
            },
        }
    }
}

/// How a hardware fact was obtained. Carries all six provenance kinds emitted by real `nvgpu-lean`
/// artifacts (`documented`, `encoded`, `inferred`, `measured`, `published`, `simulator`); part
/// inheritance and simulator calibration are never silently treated as native hardware evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProvenanceKind {
    Documented,
    Encoded,
    Inferred,
    Measured,
    Published,
    Simulator,
}

impl ProvenanceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Documented => "documented",
            Self::Encoded => "encoded",
            Self::Inferred => "inferred",
            Self::Measured => "measured",
            Self::Published => "published",
            Self::Simulator => "simulator",
        }
    }

    /// Parses one of the six exact provenance kinds from `nvgpu-lean` artifacts; rejects unknown
    /// values loudly instead of silently collapsing them.
    pub fn parse_exact(raw: &str) -> Result<Self, FactsError> {
        match raw {
            "documented" => Ok(Self::Documented),
            "encoded" => Ok(Self::Encoded),
            "inferred" => Ok(Self::Inferred),
            "measured" => Ok(Self::Measured),
            "published" => Ok(Self::Published),
            "simulator" => Ok(Self::Simulator),
            other => Err(FactsError::InvalidJson(format!(
                "unknown provenance kind {other:?}"
            ))),
        }
    }
}

/// Physical unit of a hardware fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitKind {
    Count,
    Bytes,
    BytesPerCycle,
    Hertz,
    Megahertz,
    Seconds,
    Picoseconds,
    BytesPerSecond,
    OpsPerSecond,
    FmaPerCyclePerSm,
    Cycles,
    Ratio,
}

impl UnitKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Bytes => "bytes",
            Self::BytesPerCycle => "bytes_per_cycle",
            Self::Hertz => "hz",
            Self::Megahertz => "mhz",
            Self::Seconds => "seconds",
            Self::Picoseconds => "picoseconds",
            Self::BytesPerSecond => "bytes_per_second",
            Self::OpsPerSecond => "ops_per_second",
            Self::FmaPerCyclePerSm => "fma_per_cycle_per_sm",
            Self::Cycles => "cycles",
            Self::Ratio => "ratio",
        }
    }

    /// Parses one of the exact physical unit tags; rejects unknown values loudly.
    pub fn parse_exact(raw: &str) -> Result<Self, FactsError> {
        match raw {
            "count" => Ok(Self::Count),
            "bytes" => Ok(Self::Bytes),
            "bytes_per_cycle" => Ok(Self::BytesPerCycle),
            "hz" => Ok(Self::Hertz),
            "mhz" => Ok(Self::Megahertz),
            "seconds" => Ok(Self::Seconds),
            "picoseconds" => Ok(Self::Picoseconds),
            "bytes_per_second" => Ok(Self::BytesPerSecond),
            "ops_per_second" => Ok(Self::OpsPerSecond),
            "fma_per_cycle_per_sm" => Ok(Self::FmaPerCyclePerSm),
            "cycles" => Ok(Self::Cycles),
            "ratio" => Ok(Self::Ratio),
            other => Err(FactsError::InvalidJson(format!(
                "unknown unit kind {other:?}"
            ))),
        }
    }
}

/// Target-qualified provenance attached to every hardware fact.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Provenance {
    pub kind: ProvenanceKind,
    /// Exact SKU the fact was captured or documented for (e.g. `"NVIDIA B300 SXM6 AC"`, `"NVIDIA B200"`).
    pub subject_sku: String,
    pub units: UnitKind,
    pub source: String,
}

/// A hardware value paired with its explicit provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct Sourced<T> {
    pub value: T,
    pub provenance: Provenance,
}

/// Content-addressed fingerprint of the exact `ptxas` binary, build string, and assembly flags.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AssemblerFingerprint {
    pub version: (u32, u32, u32),
    pub build_id: String,
    pub binary_blake3: [u8; 32],
    pub flags: Vec<String>,
}

impl AssemblerFingerprint {
    /// Length-delimited BLAKE3 digest over the assembler binary, version, build id, and flags.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"dew.facts.assembler.v1\0");
        hasher.update(&self.version.0.to_le_bytes());
        hasher.update(&self.version.1.to_le_bytes());
        hasher.update(&self.version.2.to_le_bytes());
        hasher.update(&(self.build_id.len() as u64).to_le_bytes());
        hasher.update(self.build_id.as_bytes());
        hasher.update(&self.binary_blake3);
        hasher.update(&(self.flags.len() as u64).to_le_bytes());
        for flag in &self.flags {
            hasher.update(&(flag.len() as u64).to_le_bytes());
            hasher.update(flag.as_bytes());
        }
        *hasher.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blackwell_ptx_floor_tracks_target_introduction() {
        for (targets, version) in [
            ([TargetSm::Sm100, TargetSm::Sm100a], (8, 6)),
            ([TargetSm::Sm120, TargetSm::Sm120a], (8, 7)),
            ([TargetSm::Sm121, TargetSm::Sm121a], (8, 8)),
        ] {
            for target in targets {
                assert_eq!(target.min_ptx_isa(), Some(version));
            }
        }
    }

    #[test]
    fn explicit_target_parsing_never_promotes_sm90_to_sm90a() {
        assert_eq!(TargetSm::parse_exact("sm_90").unwrap(), TargetSm::Sm90);
        assert_eq!(TargetSm::parse_exact("sm_90a").unwrap(), TargetSm::Sm90a);
        assert!(!TargetSm::Sm90.supports_wgmma());
        assert!(TargetSm::Sm90a.supports_wgmma());
        assert!(!TargetSm::Sm100.supports_tcgen05());
        assert!(TargetSm::Sm100a.supports_tcgen05());
        assert!(TargetSm::Sm103a.supports_tcgen05());
        assert!(TargetSm::Sm110a.supports_tcgen05());
        assert_eq!(TargetSm::parse_exact("sm_87").unwrap(), TargetSm::Sm87);
        assert!(TargetSm::parse_exact("sm_150").is_err());
    }
}

mod calibrator_bytes;
pub mod gbdt;
pub mod held_out;
pub mod neural_ranker;
pub mod online_cal;
pub mod quote;
