//! Unified hardware target catalog (`TargetCatalog`) with strictly disjoint concerns:
//! 1. `IsaLegality` + `Multiprocessor` (hardware capabilities, portable vs nonportable limits),
//! 2. `ArchitectureRates` + `Control` (per-clock unit throughputs and SASS control costs),
//! 3. `Measured` + `Clocked` + `DeploymentTelemetry` (part-specific telemetry, peaks, host links),
//! 4. Target-qualified `FactProvenance` (native driver captures vs documented vs borrowed rows).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::OnceLock;

use crate::nvgpu_lean::NvgpuLeanFacts;
use crate::{FactsError, Provenance, ProvenanceKind, TargetSm, UnitKind};

pub const CUDA_EXPONENTIALS: f64 = 16.0;
pub const INTEGER_PER_CLOCK: f64 = 64.0;
pub const SHARED_BUDGET: u64 = 99 * 1024;

/// Register counts that `setmaxnreg` moves a warpgroup's per-thread allocation to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegisterRaises {
    pub lowest: i64,
    pub highest: i64,
    pub step: i64,
}

impl RegisterRaises {
    pub const fn below(self, registers: i64) -> i64 {
        let clamped = if registers < self.highest {
            registers
        } else {
            self.highest
        };
        (clamped / self.step) * self.step
    }
}

pub const SETMAXNREG: RegisterRaises = RegisterRaises {
    lowest: 24,
    highest: 256,
    step: 8,
};

/// Per-warp control instructions issued for Mosaic GPU primitives beside arithmetic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Control {
    pub wait: f64,
    pub turn: f64,
    pub arrival: f64,
    pub retire: f64,
    pub product: f64,
    pub descriptor: f64,
    pub advance: f64,
    pub wide: f64,
    pub load_coordinates: f64,
    pub commit: f64,
    pub trip: f64,
}

/// CUDA multiprocessor resource limits and issue model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Multiprocessor {
    pub resident_threads: i64,
    pub resident_blocks: i64,
    pub registers: i64,
    pub thread_registers: i64,
    pub block_registers: i64,
    pub block_threads: i64,
    pub block_shared: i64,
    pub warp_threads: i64,
    pub register_step: i64,
    pub reserved_shared: i64,
    pub shared_bytes_per_clock: i64,
    pub issue_per_clock: i64,
    pub issue_interval: Option<f64>,
    pub resident_issue_share: f64,
    pub register_raises: Option<RegisterRaises>,
}

impl Default for Multiprocessor {
    fn default() -> Self {
        Self {
            resident_threads: 1536,
            resident_blocks: 16,
            registers: 64 * 1024,
            thread_registers: 255,
            block_registers: 64 * 1024,
            block_threads: 1024,
            block_shared: 48 * 1024,
            warp_threads: 32,
            register_step: 8,
            reserved_shared: 1024,
            shared_bytes_per_clock: 128,
            issue_per_clock: 4 * 32,
            issue_interval: None,
            resident_issue_share: 1.0,
            register_raises: Some(SETMAXNREG),
        }
    }
}

impl Multiprocessor {
    pub fn raises(&self) -> Result<RegisterRaises, &'static str> {
        self.register_raises.ok_or(
            "this multiprocessor takes no setmaxnreg: a family raising its consumers' registers runs on Hopper's and Blackwell's",
        )
    }
}

/// Disjoint ISA & hardware legality facts (strictly separate from simulator calibration / telemetry).
#[derive(Debug, Clone, PartialEq)]
pub struct IsaLegality {
    pub issuers: Vec<String>,
    pub tma: bool,
    pub dependent_launch: bool,
    pub tmem_columns: Option<i64>,
    pub scoped_vmem: Option<i64>,
    pub vmem_bytes: Option<i64>,
    pub deep_left_copy: f64,
    /// Default cluster CTA count used by templates for TMA multicast / 2-CTA products.
    pub cluster: i64,
    /// Portable cluster CTA limit guaranteed without opting into nonportable cluster sizes.
    pub portable_max_cluster_ctas: i64,
    /// Nonportable hardware cluster CTA limit (requires explicit opt-in; never conflated with portable).
    pub nonportable_max_cluster_ctas: i64,
    pub block_scales: bool,
    pub float16: bool,
    pub fp32_by_bf16_precise: bool,
    pub accurate_exp: bool,
}

impl Default for IsaLegality {
    fn default() -> Self {
        Self {
            issuers: Vec::new(),
            tma: false,
            dependent_launch: false,
            tmem_columns: None,
            scoped_vmem: None,
            vmem_bytes: None,
            deep_left_copy: 1.0,
            cluster: 1,
            portable_max_cluster_ctas: 1,
            nonportable_max_cluster_ctas: 1,
            block_scales: false,
            float16: true,
            fp32_by_bf16_precise: true,
            accurate_exp: true,
        }
    }
}

/// Per-clock throughput rates for an instruction family (disjoint from launch legality).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ArchitectureRates {
    pub tensor_rates: BTreeMap<String, i64>,
    pub vector_per_clock: Option<f64>,
    pub exponentials_per_clock: Option<f64>,
    pub integer_per_clock: Option<f64>,
    pub integer_multiply_adds_per_clock: Option<f64>,
    pub global_reduction_requests_per_clock: Option<f64>,
    pub whole_reduction_requests_per_clock: Option<f64>,
    pub pair_reduction_requests_per_clock: Option<f64>,
    pub l2_reduction_bytes_per_clock: Option<f64>,
    pub l2_shares_reductions: bool,
}

/// Unified architecture descriptor composing disjoint legality, rates, multiprocessor, and control.
#[derive(Debug, Clone, PartialEq)]
pub struct Architecture {
    pub legality: IsaLegality,
    pub rates: ArchitectureRates,
    pub multiprocessor: Option<Multiprocessor>,
    pub control: Option<Control>,
}

impl Architecture {
    pub fn empty() -> Self {
        Self {
            legality: IsaLegality::default(),
            rates: ArchitectureRates::default(),
            multiprocessor: Some(Multiprocessor::default()),
            control: None,
        }
    }

    pub fn family(&self) -> Option<&str> {
        self.legality.issuers.first().map(String::as_str)
    }

    pub fn wgmma(&self) -> bool {
        self.legality.issuers.iter().any(|s| s == "wgmma")
    }

    pub fn tcgen05(&self) -> bool {
        self.legality.tmem_columns.is_some_and(|n| n > 0)
            && self.legality.issuers.iter().any(|s| s == "tcgen05")
    }

    pub fn fp8(&self) -> bool {
        self.rates.tensor_rates.contains_key("8bit")
    }
}

/// Part-specific measured memory-system and launch telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Measured {
    pub fixed: Option<f64>,
    pub bytes_per_second: Option<f64>,
    pub launch: Option<f64>,
    pub handoff: Option<f64>,
    pub loaded_clock: Option<f64>,
    pub l2_bytes_per_second: Option<f64>,
    pub copy: Option<(f64, f64)>,
    pub summed_walks: bool,
}

/// Die-specific step and in-kernel dependent-path latencies at its measured clock.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Clocked {
    pub step: Option<f64>,
    pub kernel_step: Option<f64>,
    pub product: Option<(f64, f64)>,
    pub barrier: Option<f64>,
    pub copy: Option<(f64, f64)>,
    pub mma: Option<(f64, f64)>,
    pub fence: Option<(f64, f64)>,
    pub store: Option<(f64, f64)>,
    pub store_reduce: Option<(f64, f64)>,
    /// A TMA `gather4`'s fixed seconds and seconds an instruction on one multiprocessor; None where
    /// unmeasured.
    pub gather: Option<(f64, f64)>,
    /// A waited `tcgen05.ld`'s fixed seconds and seconds per byte moved from tensor memory into
    /// one warpgroup's registers (32x32b loads of a chunk's columns) on one multiprocessor at the
    /// die's clock; None where unmeasured.
    pub tmem_load: Option<(f64, f64)>,
}

/// Declares [`ProvenanceDep`] once: each dependency without a key and its name, which `as_str` gives and
/// `parse_exact` reads, beside the three keyed by a device (and dtype).
macro_rules! provenance_deps {
    ($($(#[$meta:meta])* $variant:ident = $name:literal),* $(,)?) => {
        /// Exact leaf `TargetSpec` dependency (or source-only catalog observation) that a
        /// [`FactProvenance`] row attests to.
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        pub enum ProvenanceDep {
            $($(#[$meta])* $variant,)*
            DensePeaksDevice(String),
            DensePeaksEntry(String, String),
            HostLinkEntry(String),
        }

        impl ProvenanceDep {
            pub fn as_str(&self) -> Cow<'static, str> {
                match self {
                    $(Self::$variant => Cow::Borrowed($name),)*
                    Self::DensePeaksDevice(dev) => Cow::Owned(format!("dense_peaks_device:{dev}")),
                    Self::DensePeaksEntry(dev, dtype) => {
                        Cow::Owned(format!("dense_peaks_entry:{}:{dev}:{dtype}", dev.len()))
                    }
                    Self::HostLinkEntry(dev) => Cow::Owned(format!("host_links_entry:{dev}")),
                }
            }

            /// The dependency without a key that `name` names.
            fn keyless(name: &str) -> Option<Self> {
                match name {
                    $($name => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    };
}

provenance_deps! {
    /// Source-only catalog observation not projected into a mutable `TargetSpec` leaf;
    /// invalidated only when `generation` or `device_kind` changes.
    CatalogSource = "catalog_source",
    ClockHz = "clock_hz",
    MemoryBandwidth = "memory_bandwidth",
    Memory = "memory",
    Multiprocessors = "multiprocessors",
    SharedLimit = "shared_limit",
    L2Bytes = "l2_bytes",
    L2Partitions = "l2_partitions",
    DensePeaks = "dense_peaks",
    VmemRate = "vmem_rate",
    HostLinks = "host_links",
    CompileTopology = "compile_topology",
    Aliases = "aliases",
    Int8TritonGemm = "int8_triton_gemm",
    TritonGemmFusions = "triton_gemm_fusions",
    DotMerger = "dot_merger",
    MeasuredAll = "measured",
    MeasuredFixed = "measured.fixed",
    MeasuredBytesPerSecond = "measured.bytes_per_second",
    MeasuredLaunch = "measured.launch",
    MeasuredHandoff = "measured.handoff",
    MeasuredLoadedClock = "measured.loaded_clock",
    MeasuredL2BytesPerSecond = "measured.l2_bytes_per_second",
    MeasuredCopy = "measured.copy",
    MeasuredSummedWalks = "measured.summed_walks",
    ClockedAll = "clocked",
    ClockedStep = "clocked.step",
    ClockedKernelStep = "clocked.kernel_step",
    ClockedProduct = "clocked.product",
    ClockedBarrier = "clocked.barrier",
    ClockedCopy = "clocked.copy",
    ClockedMma = "clocked.mma",
    ClockedFence = "clocked.fence",
    ClockedStore = "clocked.store",
    ClockedStoreReduce = "clocked.store_reduce",
    ClockedGather = "clocked.gather",
    /// Clock-scaled gather latency (depends on both `clocks().gather` and `spec.clock_hz`).
    ClockedGatherScaledByClock = "clocked.gather_scaled_by_clock",
    ClockedTmemLoad = "clocked.tmem_load",
}

/// The `TargetSpec` leaf each of nvgpu-lean's pinned rows projects into, by the row's name.
const PINNED_LEAVES: [(&str, ProvenanceDep); 6] = [
    ("clockMHz", ProvenanceDep::ClockHz),
    ("mem.dramBytesPerSec", ProvenanceDep::MemoryBandwidth),
    ("sms", ProvenanceDep::Multiprocessors),
    ("smemPerCtaMax", ProvenanceDep::SharedLimit),
    ("mem.l2Bytes", ProvenanceDep::L2Bytes),
    ("mem.l2Partitions", ProvenanceDep::L2Partitions),
];

fn pinned_leaf(row: &str) -> Option<ProvenanceDep> {
    PINNED_LEAVES.iter().find(|(name, _)| *name == row).map(|(_, dep)| dep.clone())
}

impl ProvenanceDep {
    fn parse_encoded_map_dep(raw: &str) -> Result<Option<Self>, FactsError> {
        if let Some(key) = raw.strip_prefix("host_links_entry:") {
            if key.is_empty() {
                return Err(FactsError::InvalidJson(format!(
                    "empty host_links_entry key in provenance dependency {raw:?}"
                )));
            }
            return Ok(Some(Self::HostLinkEntry(key.to_string())));
        }
        if let Some(dev) = raw.strip_prefix("dense_peaks_device:") {
            if dev.is_empty() {
                return Err(FactsError::InvalidJson(format!(
                    "empty dense_peaks_device key in provenance dependency {raw:?}"
                )));
            }
            return Ok(Some(Self::DensePeaksDevice(dev.to_string())));
        }
        if let Some(rest) = raw.strip_prefix("dense_peaks_entry:") {
            let Some((len_str, payload)) = rest.split_once(':') else {
                return Err(FactsError::InvalidJson(format!(
                    "malformed dense_peaks_entry provenance dependency {raw:?}"
                )));
            };
            let dev_len: usize = len_str.parse().map_err(|_| {
                FactsError::InvalidJson(format!(
                    "invalid device length in provenance dependency {raw:?}"
                ))
            })?;
            if dev_len == 0
                || dev_len >= payload.len()
                || !payload.is_char_boundary(dev_len)
                || payload.as_bytes()[dev_len] != b':'
            {
                return Err(FactsError::InvalidJson(format!(
                    "invalid device slice in provenance dependency {raw:?}"
                )));
            }
            let dev = &payload[..dev_len];
            let dtype = &payload[dev_len + 1..];
            if dtype.is_empty() {
                return Err(FactsError::InvalidJson(format!(
                    "empty dtype in provenance dependency {raw:?}"
                )));
            }
            return Ok(Some(Self::DensePeaksEntry(
                dev.to_string(),
                dtype.to_string(),
            )));
        }
        Ok(None)
    }

    pub fn parse_exact(raw: &str) -> Result<Self, FactsError> {
        if let Some(mapped) = Self::parse_encoded_map_dep(raw)? {
            return Ok(mapped);
        }
        Self::keyless(raw)
            .ok_or_else(|| FactsError::InvalidJson(format!("unknown provenance dependency {raw:?}")))
    }

    /// Infers the exact leaf dependency for a custom `TargetHandle` provenance field against
    /// `spec` when `provenance_deps` is omitted. Resolves qualified `host_links.<dev>` and
    /// `dense_peaks.<dev>[.<dtype>]` keys unambiguously against `spec`'s maps (supporting dotted
    /// device names such as MIG profiles) and rejects unresolved, ambiguous, or unrecognized
    /// fields rather than silently misbinding them.
    pub fn infer_for_custom_field(spec: &TargetSpec, field: &str) -> Result<Self, FactsError> {
        if let Some(dev) = field.strip_prefix("host_links.") {
            if dev.is_empty() || !spec.host_links.contains_key(dev) {
                return Err(FactsError::InvalidJson(format!(
                    "unresolved host_links provenance field {field:?}; pass explicit provenance_deps"
                )));
            }
            return Ok(Self::HostLinkEntry(dev.to_string()));
        }
        if let Some(rest) = field.strip_prefix("dense_peaks.") {
            if rest.is_empty() {
                return Err(FactsError::InvalidJson(format!(
                    "empty dense_peaks provenance field {field:?}"
                )));
            }
            let mut matches = Vec::new();
            if spec.dense_peaks.contains_key(rest) {
                matches.push(Self::DensePeaksDevice(rest.to_string()));
            }
            for (dev, dtypes) in &spec.dense_peaks {
                if let Some(suffix) = rest.strip_prefix(dev.as_str())
                    && let Some(dtype) = suffix.strip_prefix('.')
                    && dtypes.contains_key(dtype)
                {
                    matches.push(Self::DensePeaksEntry(dev.clone(), dtype.to_string()));
                }
            }
            return match matches.as_slice() {
                [dep] => Ok(dep.clone()),
                [] => Err(FactsError::InvalidJson(format!(
                    "unresolved dense_peaks provenance field {field:?}; pass explicit provenance_deps"
                ))),
                _ => Err(FactsError::InvalidJson(format!(
                    "ambiguous dense_peaks provenance field {field:?}; pass explicit provenance_deps"
                ))),
            };
        }
        // A pinned row's name, or `clocks` for `clocked`, names the leaf as `parse_exact` does; the source-only row and
        // the clock-scaled gather are no field a custom target states.
        let clocked = field
            .strip_prefix("clocks")
            .filter(|rest| rest.is_empty() || rest.starts_with('.'))
            .map(|rest| format!("clocked{rest}"));
        match pinned_leaf(field).or_else(|| Self::keyless(clocked.as_deref().unwrap_or(field))) {
            Some(dep) if !matches!(dep, Self::CatalogSource | Self::ClockedGatherScaledByClock) => Ok(dep),
            _ if pinned_row_unit(field).is_some() => Ok(Self::CatalogSource),
            _ => Err(FactsError::InvalidJson(format!(
                "unrecognized provenance field {field:?}; pass explicit provenance_deps"
            ))),
        }
    }
}

/// Physical resource and telemetry identity is independent of code compatibility.
/// Backends supply the code target. The planner sees the live architecture
/// and per-device measurements even when two devices accept identical code.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceTarget<Code> {
    pub code: Code,
    /// Physical local-memory capacity shared by resident thread blocks.
    pub shared_per_processor: u32,
    pub spec: TargetSpec,
    pub architecture: Architecture,
}

impl DeviceTarget<TargetSm> {
    /// The caller supplies the actual driver limits and any online measurements.
    /// Do not inherit throughput, memory capacity or topology from the ISA floor.
    pub fn from_driver(
        spec: TargetSpec, mut architecture: Architecture, shared_per_processor: u32, driver_isa: (u32, u32),
    ) -> Result<Self, FactsError> {
        if spec.shared_limit.is_none_or(|bytes| bytes <= 0 || bytes > i64::from(shared_per_processor))
            || spec.multiprocessors.is_none() || architecture.multiprocessor.is_none_or(|mp|
                mp.warp_threads != 32 || mp.thread_registers <= 0 || mp.block_registers <= 0
                || mp.block_threads <= 0 || mp.resident_threads <= 0 || mp.resident_blocks <= 0)
        {
            return Err(FactsError::InvalidRate { rate: "device resources" });
        }
        let code = capability(&spec.generation)
            .and_then(|cc| TargetSm::compatible_ptx(cc, driver_isa))
            .ok_or_else(|| FactsError::UnknownTarget(spec.generation.clone()))?;
        let tensor_memory = architecture.tcgen05() && code.supports_tcgen05();
        let isa = &mut architecture.legality;
        isa.tma &= code.supports_tma();
        isa.dependent_launch &= code.supports_tma();
        isa.block_scales &= code.supports_block_scale();
        if !tensor_memory { isa.tmem_columns = None; }
        isa.issuers.retain(|issuer| match issuer.as_str() {
            "tcgen05" => tensor_memory,
            "wgmma" => code.supports_wgmma(),
            "mma.sync" => code.supports_mma_sync(),
            _ => false,
        });
        Ok(Self { code, shared_per_processor, spec, architecture })
    }

    /// Bind absolute telemetry, including for devices with no catalog
    /// baseline against which a relative calibration could be computed.
    pub fn calibrated(mut self, probe: &crate::online_cal::SiliconProbeReading) -> Result<Self, FactsError> {
        if probe.sku != self.spec.device_kind
            && crate::quote::canonical_device_kind(&probe.sku) != Some(self.spec.device_kind.as_str())
        {
            return Err(FactsError::SkuMismatch {
                expected_sku: self.spec.device_kind.clone(), actual_sku: probe.sku.clone(),
                expected_isa: self.spec.generation.clone(), actual_isa: self.spec.generation.clone(),
            });
        }
        let clock = probe.sm_clock_mhz * 1e6;
        for (rate, value) in [
            ("clock", Some(clock)), ("DRAM bandwidth", probe.dram_bytes_per_s),
            ("L2 bandwidth", probe.l2_bytes_per_s), ("tensor throughput", probe.tensor16_flops_per_s),
            ("launch gap", probe.launch_gap_seconds),
        ] {
            if value.is_some_and(|v| !v.is_finite() || v <= 0.0) { return Err(FactsError::InvalidRate { rate }); }
        }
        let key = self.spec.device_kind.clone();
        let mut measured = self.spec.part().unwrap_or_default();
        measured.loaded_clock = Some(clock);
        measured.bytes_per_second = probe.dram_bytes_per_s.or(measured.bytes_per_second);
        measured.l2_bytes_per_second = probe.l2_bytes_per_s.or(measured.l2_bytes_per_second);
        measured.launch = probe.launch_gap_seconds.or(measured.launch);
        self.spec.measured.insert(key.clone(), measured);
        if let Some(flops) = probe.tensor16_flops_per_s {
            let mut peaks = self.spec.peaks().cloned().unwrap_or_default();
            peaks.insert("bf16".into(), flops);
            self.spec.dense_peaks.insert(key, peaks);
        }
        Ok(self)
    }
}

/// Catalog target paired with projection-bound leaf dependencies for each provenance row.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogTarget {
    pub spec: TargetSpec,
    pub provenance_deps: Vec<ProvenanceDep>,
}

/// Named provenance entry recording origin and subject SKU for a target fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactProvenance {
    pub field: String,
    pub provenance: Provenance,
}

/// Complete target specification combining generation identity, device facts, and deployment telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetSpec {
    pub generation: String,
    pub device_kind: String,
    pub shared_limit: Option<i64>,
    pub dense_peaks: BTreeMap<String, BTreeMap<String, f64>>,
    pub aliases: Vec<String>,
    pub multiprocessors: Option<NonZeroU32>,
    pub clock_hz: Option<f64>,
    pub memory_bandwidth: Option<f64>,
    pub memory: Option<i64>,
    pub l2_bytes: Option<i64>,
    pub l2_partitions: Option<i64>,
    pub measured: BTreeMap<String, Measured>,
    pub clocked: BTreeMap<String, Clocked>,
    pub int8_triton_gemm: bool,
    pub triton_gemm_fusions: bool,
    pub dot_merger: bool,
    pub vmem_rate: Option<f64>,
    pub compile_topology: Option<String>,
    pub host_links: BTreeMap<String, f64>,
    pub provenance: Vec<FactProvenance>,
}

/// Whether `identifier` matches `prefix` on a token boundary (exact match, or the character
/// immediately following `prefix` is non-alphanumeric so `"NVIDIA A10"` never matches
/// `"NVIDIA A100"` and `"NVIDIA L4"` never matches `"NVIDIA L40S"`).
pub(crate) fn device_prefix_matches(identifier: &str, prefix: &str) -> bool {
    if !identifier.starts_with(prefix) {
        return false;
    }
    match identifier.as_bytes().get(prefix.len()) {
        None => true,
        Some(next) => !next.is_ascii_alphanumeric(),
    }
}

fn longest_prefix_key<'a, T>(device_kind: &str, map: &'a BTreeMap<String, T>) -> Option<&'a str> {
    map.keys()
        .filter(|prefix| device_prefix_matches(device_kind, prefix.as_str()))
        .max_by_key(|prefix| prefix.len())
        .map(String::as_str)
}

impl TargetSpec {
    /// Semantic equality across all 19 target fields (excluding provenance metadata so
    /// catalog-sourced and deserialized handles with identical facts compare equal).
    pub fn semantic_eq(&self, other: &Self) -> bool {
        let Self {
            generation,
            device_kind,
            shared_limit,
            dense_peaks,
            aliases,
            multiprocessors,
            clock_hz,
            memory_bandwidth,
            memory,
            l2_bytes,
            l2_partitions,
            measured,
            clocked,
            int8_triton_gemm,
            triton_gemm_fusions,
            dot_merger,
            vmem_rate,
            compile_topology,
            host_links,
            provenance: _,
        } = self;
        *generation == other.generation
            && *device_kind == other.device_kind
            && *shared_limit == other.shared_limit
            && *dense_peaks == other.dense_peaks
            && *aliases == other.aliases
            && *multiprocessors == other.multiprocessors
            && *clock_hz == other.clock_hz
            && *memory_bandwidth == other.memory_bandwidth
            && *memory == other.memory
            && *l2_bytes == other.l2_bytes
            && *l2_partitions == other.l2_partitions
            && *measured == other.measured
            && *clocked == other.clocked
            && *int8_triton_gemm == other.int8_triton_gemm
            && *triton_gemm_fusions == other.triton_gemm_fusions
            && *dot_merger == other.dot_merger
            && *vmem_rate == other.vmem_rate
            && *compile_topology == other.compile_topology
            && *host_links == other.host_links
    }

    /// Deterministic BLAKE3 digest across all 19 semantic target fields (excluding provenance
    /// metadata so identical hardware specs share one canonical key across processes).
    /// Exhaustively destructures `TargetSpec`, `Measured`, and `Clocked` so adding any new fact
    /// field requires hashing it here at compile time.
    pub fn semantic_key_digest(&self) -> [u8; 32] {
        fn update_str(h: &mut blake3::Hasher, s: &str) {
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        fn update_opt_str(h: &mut blake3::Hasher, s: Option<&str>) {
            match s {
                None => {
                    h.update(&[0u8]);
                }
                Some(v) => {
                    h.update(&[1u8]);
                    update_str(h, v);
                }
            }
        }
        fn update_opt_i64(h: &mut blake3::Hasher, v: Option<i64>) {
            match v {
                None => {
                    h.update(&[0u8]);
                }
                Some(x) => {
                    h.update(&[1u8]);
                    h.update(&x.to_le_bytes());
                }
            }
        }
        fn update_f64(h: &mut blake3::Hasher, v: f64) {
            let bits = if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
            h.update(&bits.to_le_bytes());
        }
        fn update_opt_f64(h: &mut blake3::Hasher, v: Option<f64>) {
            match v {
                None => {
                    h.update(&[0u8]);
                }
                Some(x) => {
                    h.update(&[1u8]);
                    update_f64(h, x);
                }
            }
        }
        fn update_opt_pair(h: &mut blake3::Hasher, v: Option<(f64, f64)>) {
            match v {
                None => {
                    h.update(&[0u8]);
                }
                Some((a, b)) => {
                    h.update(&[1u8]);
                    update_f64(h, a);
                    update_f64(h, b);
                }
            }
        }

        let Self {
            generation,
            device_kind,
            shared_limit,
            dense_peaks,
            aliases,
            multiprocessors,
            clock_hz,
            memory_bandwidth,
            memory,
            l2_bytes,
            l2_partitions,
            measured,
            clocked,
            int8_triton_gemm,
            triton_gemm_fusions,
            dot_merger,
            vmem_rate,
            compile_topology,
            host_links,
            provenance: _,
        } = self;

        let mut h = blake3::Hasher::new();
        h.update(b"dew.facts.target_spec.v2\0");
        update_str(&mut h, generation);
        update_str(&mut h, device_kind);
        update_opt_i64(&mut h, *shared_limit);

        h.update(&(dense_peaks.len() as u64).to_le_bytes());
        for (part, modes) in dense_peaks {
            update_str(&mut h, part);
            h.update(&(modes.len() as u64).to_le_bytes());
            for (mode, &rate) in modes {
                update_str(&mut h, mode);
                update_f64(&mut h, rate);
            }
        }

        h.update(&(aliases.len() as u64).to_le_bytes());
        for alias in aliases {
            update_str(&mut h, alias);
        }

        update_opt_i64(&mut h, multiprocessors.map(|n| i64::from(n.get())));
        update_opt_f64(&mut h, *clock_hz);
        update_opt_f64(&mut h, *memory_bandwidth);
        update_opt_i64(&mut h, *memory);
        update_opt_i64(&mut h, *l2_bytes);
        update_opt_i64(&mut h, *l2_partitions);

        h.update(&(measured.len() as u64).to_le_bytes());
        for (part, m) in measured {
            let Measured {
                fixed,
                bytes_per_second,
                launch,
                handoff,
                loaded_clock,
                l2_bytes_per_second,
                copy,
                summed_walks,
            } = *m;
            update_str(&mut h, part);
            update_opt_f64(&mut h, fixed);
            update_opt_f64(&mut h, bytes_per_second);
            update_opt_f64(&mut h, launch);
            update_opt_f64(&mut h, handoff);
            update_opt_f64(&mut h, loaded_clock);
            update_opt_f64(&mut h, l2_bytes_per_second);
            update_opt_pair(&mut h, copy);
            h.update(&[u8::from(summed_walks)]);
        }

        h.update(&(clocked.len() as u64).to_le_bytes());
        for (part, c) in clocked {
            let Clocked {
                step,
                kernel_step,
                product,
                barrier,
                copy,
                mma,
                fence,
                store,
                store_reduce,
                gather,
                tmem_load,
            } = *c;
            update_str(&mut h, part);
            update_opt_f64(&mut h, step);
            update_opt_f64(&mut h, kernel_step);
            update_opt_pair(&mut h, product);
            update_opt_f64(&mut h, barrier);
            update_opt_pair(&mut h, copy);
            update_opt_pair(&mut h, mma);
            update_opt_pair(&mut h, fence);
            update_opt_pair(&mut h, store);
            update_opt_pair(&mut h, store_reduce);
            update_opt_pair(&mut h, gather);
            update_opt_pair(&mut h, tmem_load);
        }

        h.update(&[
            u8::from(*int8_triton_gemm),
            u8::from(*triton_gemm_fusions),
            u8::from(*dot_merger),
        ]);
        update_opt_f64(&mut h, *vmem_rate);
        update_opt_str(&mut h, compile_topology.as_deref());

        h.update(&(host_links.len() as u64).to_le_bytes());
        for (part, &rate) in host_links {
            update_str(&mut h, part);
            update_f64(&mut h, rate);
        }

        *h.finalize().as_bytes()
    }

    /// Formats a 32-byte semantic target digest as its canonical cross-process string key.
    pub fn format_semantic_key(digest: &[u8; 32]) -> String {
        let mut hex = String::with_capacity(7 + 64);
        hex.push_str("target:");
        for &b in digest {
            const LUT: &[u8; 16] = b"0123456789abcdef";
            hex.push(char::from(LUT[(b >> 4) as usize]));
            hex.push(char::from(LUT[(b & 0x0f) as usize]));
        }
        hex
    }

    /// Canonical cross-process string key covering all 19 semantic target fields.
    pub fn semantic_key(&self) -> String {
        Self::format_semantic_key(&self.semantic_key_digest())
    }

    /// Retains only provenance entries (and parallel `deps`) whose bound leaf values remain
    /// unchanged relative to `old`.
    pub fn retain_valid_provenance(&mut self, deps: &mut Vec<ProvenanceDep>, old: &Self) {
        debug_assert_eq!(self.provenance.len(), deps.len());
        if self.generation != old.generation || self.device_kind != old.device_kind {
            self.provenance.clear();
            deps.clear();
            return;
        }
        let old_part = old.part();
        let new_part = self.part();
        let old_clocks = old.clocks();
        let new_clocks = self.clocks();

        let mut kept_prov = Vec::with_capacity(self.provenance.len());
        let mut kept_deps = Vec::with_capacity(deps.len());
        for (entry, dep) in self.provenance.drain(..).zip(deps.drain(..)) {
            let keep = match dep {
                ProvenanceDep::CatalogSource => true,
                ProvenanceDep::ClockHz => self.clock_hz == old.clock_hz,
                ProvenanceDep::MemoryBandwidth => self.memory_bandwidth == old.memory_bandwidth,
                ProvenanceDep::Memory => self.memory == old.memory,
                ProvenanceDep::Multiprocessors => self.multiprocessors == old.multiprocessors,
                ProvenanceDep::SharedLimit => self.shared_limit == old.shared_limit,
                ProvenanceDep::L2Bytes => self.l2_bytes == old.l2_bytes,
                ProvenanceDep::L2Partitions => self.l2_partitions == old.l2_partitions,
                ProvenanceDep::DensePeaks => self.dense_peaks == old.dense_peaks,
                ProvenanceDep::DensePeaksDevice(ref dev) => {
                    self.dense_peaks.get(dev) == old.dense_peaks.get(dev)
                }
                ProvenanceDep::DensePeaksEntry(ref dev, ref dtype) => {
                    self.dense_peaks.get(dev).and_then(|m| m.get(dtype))
                        == old.dense_peaks.get(dev).and_then(|m| m.get(dtype))
                }
                ProvenanceDep::VmemRate => self.vmem_rate == old.vmem_rate,
                ProvenanceDep::HostLinks => self.host_links == old.host_links,
                ProvenanceDep::HostLinkEntry(ref dev) => {
                    self.host_links.get(dev) == old.host_links.get(dev)
                }
                ProvenanceDep::CompileTopology => self.compile_topology == old.compile_topology,
                ProvenanceDep::Aliases => self.aliases == old.aliases,
                ProvenanceDep::Int8TritonGemm => self.int8_triton_gemm == old.int8_triton_gemm,
                ProvenanceDep::TritonGemmFusions => {
                    self.triton_gemm_fusions == old.triton_gemm_fusions
                }
                ProvenanceDep::DotMerger => self.dot_merger == old.dot_merger,
                ProvenanceDep::MeasuredAll => new_part == old_part,
                ProvenanceDep::MeasuredFixed => {
                    new_part.and_then(|m| m.fixed) == old_part.and_then(|m| m.fixed)
                }
                ProvenanceDep::MeasuredBytesPerSecond => {
                    new_part.and_then(|m| m.bytes_per_second)
                        == old_part.and_then(|m| m.bytes_per_second)
                }
                ProvenanceDep::MeasuredLaunch => {
                    new_part.and_then(|m| m.launch) == old_part.and_then(|m| m.launch)
                }
                ProvenanceDep::MeasuredHandoff => {
                    new_part.and_then(|m| m.handoff) == old_part.and_then(|m| m.handoff)
                }
                ProvenanceDep::MeasuredLoadedClock => {
                    new_part.and_then(|m| m.loaded_clock) == old_part.and_then(|m| m.loaded_clock)
                }
                ProvenanceDep::MeasuredL2BytesPerSecond => {
                    new_part.and_then(|m| m.l2_bytes_per_second)
                        == old_part.and_then(|m| m.l2_bytes_per_second)
                }
                ProvenanceDep::MeasuredCopy => {
                    new_part.and_then(|m| m.copy) == old_part.and_then(|m| m.copy)
                }
                ProvenanceDep::MeasuredSummedWalks => {
                    new_part.map(|m| m.summed_walks) == old_part.map(|m| m.summed_walks)
                }
                ProvenanceDep::ClockedAll => new_clocks == old_clocks,
                ProvenanceDep::ClockedStep => new_clocks.step == old_clocks.step,
                ProvenanceDep::ClockedKernelStep => {
                    new_clocks.kernel_step == old_clocks.kernel_step
                }
                ProvenanceDep::ClockedProduct => new_clocks.product == old_clocks.product,
                ProvenanceDep::ClockedBarrier => new_clocks.barrier == old_clocks.barrier,
                ProvenanceDep::ClockedCopy => new_clocks.copy == old_clocks.copy,
                ProvenanceDep::ClockedMma => new_clocks.mma == old_clocks.mma,
                ProvenanceDep::ClockedFence => new_clocks.fence == old_clocks.fence,
                ProvenanceDep::ClockedStore => new_clocks.store == old_clocks.store,
                ProvenanceDep::ClockedStoreReduce => {
                    new_clocks.store_reduce == old_clocks.store_reduce
                }
                ProvenanceDep::ClockedGather => new_clocks.gather == old_clocks.gather,
                ProvenanceDep::ClockedGatherScaledByClock => {
                    new_clocks.gather == old_clocks.gather && self.clock_hz == old.clock_hz
                }
                ProvenanceDep::ClockedTmemLoad => new_clocks.tmem_load == old_clocks.tmem_load,
            };
            if keep {
                kept_prov.push(entry);
                kept_deps.push(dep);
            }
        }
        self.provenance = kept_prov;
        *deps = kept_deps;
    }

    pub fn is_tpu(&self) -> bool {
        is_tpu_kind(&self.device_kind)
    }

    pub fn architecture(&self) -> Architecture {
        architecture_for(&self.generation).unwrap_or_else(Architecture::empty)
    }

    pub fn part_key<'a, T>(&self, map: &'a BTreeMap<String, T>) -> Option<&'a str> {
        longest_prefix_key(&self.device_kind, map).or_else(|| {
            crate::quote::canonical_device_kind(&self.device_kind)
                .filter(|&canonical| canonical != self.device_kind)
                .and_then(|canonical| longest_prefix_key(canonical, map))
        })
    }

    pub fn part_lookup<'a, T>(&self, map: &'a BTreeMap<String, T>) -> Option<&'a T> {
        self.part_key(map).and_then(|key| map.get(key))
    }

    pub fn peaks(&self) -> Option<&BTreeMap<String, f64>> {
        self.part_lookup(&self.dense_peaks)
    }

    pub fn bf16_peak(&self) -> Option<f64> {
        self.peaks().and_then(|p| p.get("bf16").copied())
    }

    pub fn fp8_peak(&self) -> Option<f64> {
        self.peaks().and_then(|p| p.get("fp8").copied())
    }

    pub fn nvfp4_peak(&self) -> Option<f64> {
        self.peaks().and_then(|p| p.get("nvfp4").copied())
    }

    pub fn host_link_rate(&self) -> Option<f64> {
        self.part_lookup(&self.host_links).copied()
    }

    /// The bytes a second that each way of the link between two devices of its kind carries, as [`PEER_LINKS`] has
    /// the longest token-boundary prefix of its name (falling back to the canonical SKU device kind for aliases).
    pub fn peer_link_rate(&self) -> Option<f64> {
        peer_link_rate(&self.device_kind)
    }

    pub fn part(&self) -> Option<Measured> {
        self.part_lookup(&self.measured).copied()
    }

    pub fn clocks(&self) -> Clocked {
        self.part_lookup(&self.clocked).copied().unwrap_or_default()
    }

    pub fn memory_rate(&self) -> Option<f64> {
        self.part()
            .and_then(|m| m.bytes_per_second)
            .or(self.memory_bandwidth)
    }

    pub fn loaded_clock_hz(&self) -> Option<f64> {
        self.part().and_then(|m| m.loaded_clock).or(self.clock_hz)
    }

    pub fn step_seconds(&self) -> Option<f64> {
        self.clocks().step
    }

    pub fn kernel_step_seconds(&self) -> Option<f64> {
        self.clocks().kernel_step
    }

    pub fn product_latency(&self) -> Option<(f64, f64)> {
        self.clocks().product
    }

    pub fn mma_latency(&self) -> Option<(f64, f64)> {
        self.clocks().mma
    }

    pub fn store_latency(&self) -> Option<(f64, f64)> {
        self.clocks().store
    }

    pub fn store_reduce_latency(&self) -> Option<(f64, f64)> {
        self.clocks().store_reduce
    }

    pub fn gather_latency(&self) -> Option<(f64, f64)> {
        self.clocks().gather
    }

    pub fn tmem_load_latency(&self) -> Option<(f64, f64)> {
        self.clocks().tmem_load
    }

    pub fn fence_latency(&self) -> Option<(f64, f64)> {
        self.clocks().fence
    }

    pub fn barrier_seconds(&self) -> Option<f64> {
        self.clocks().barrier
    }

    pub fn l2_rate(&self) -> Option<f64> {
        self.part().and_then(|m| m.l2_bytes_per_second)
    }

    pub fn copy_latency(&self) -> Option<(f64, f64)> {
        self.part()
            .and_then(|m| m.copy)
            .or_else(|| self.clocks().copy)
    }

    pub fn fixed_seconds(&self) -> Option<f64> {
        self.part().and_then(|m| m.fixed)
    }

    /// Multiplicative calibration factor (`exp(bias)`) for XLA-fused work (`FusedSchedule`) from
    /// the shipped calibrator's `(sku, "fused")` pair cell, or `1.0` where that cell is absent.
    pub fn fused_scale(&self) -> f64 {
        crate::quote::fused_scale(self)
    }

    pub fn launch_seconds(&self) -> Option<f64> {
        self.part().and_then(|m| m.launch)
    }

    pub fn summed_walks(&self) -> bool {
        self.part().is_some_and(|m| m.summed_walks)
    }

    pub fn handoff_seconds(&self) -> Option<f64> {
        self.part().and_then(|m| m.handoff)
    }

    pub fn reference_workspace(&self) -> Option<i64> {
        let cap = capability(&self.generation)?;
        Some((if cap >= (9, 0) { 32 } else { 4 }) * (1 << 20))
    }

    pub fn kernel_vmem(&self) -> Option<i64> {
        self.architecture().legality.vmem_bytes.map(|b| b / 2)
    }

    pub fn accurate_exp(&self) -> bool {
        if architecture_for(&self.generation).is_none()
            && (self.is_tpu() || self.generation == "tpu")
        {
            return false;
        }
        self.architecture().legality.accurate_exp
    }

    pub fn shared_budget(&self) -> i64 {
        let arch = self.architecture();
        if self.is_tpu()
            && let Some(scoped) = arch.legality.scoped_vmem
        {
            return self
                .kernel_vmem()
                .filter(|&v| v != 0)
                .unwrap_or(scoped);
        }
        self.shared_limit
            .filter(|&v| v != 0)
            .unwrap_or(SHARED_BUDGET as i64)
    }

    pub fn tensor_rate(&self, mode: &str) -> Option<f64> {
        let arch = self.architecture();
        let rate = arch.rates.tensor_rates.get(mode).copied()? as f64;
        match (self.bf16_peak(), self.multiprocessors, self.clock_hz) {
            (Some(peak), Some(sms), Some(clock)) if peak != 0.0 && clock != 0.0 => {
                let rate_16 = arch.rates.tensor_rates.get("16bit").copied()? as f64;
                Some(rate * (peak / (rate_16 * f64::from(sms.get()) * clock)).min(1.0))
            }
            _ => Some(rate),
        }
    }
}

pub fn is_tpu_kind(device_kind: &str) -> bool {
    device_kind.starts_with("TPU")
}

/// Parses CUDA compute capability `(major, minor)` from a generation string (`"sm89"` -> `(8, 9)`): of any CUDA
/// generation, the catalog's or not (`"sm70"`), which is what tells a CUDA device from another.
pub fn capability(generation: &str) -> Option<(u32, u32)> {
    let digits = generation.strip_prefix("sm")?;
    let digits = digits.strip_prefix('_').unwrap_or(digits);
    let digits = digits.strip_suffix('a').unwrap_or(digits);
    if digits.len() < 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (maj_s, min_s) = digits.split_at(digits.len() - 1);
    Some((maj_s.parse().ok()?, min_s.parse().ok()?))
}

/// `entries` keyed by owned names.
fn named<T: Copy>(entries: &[(&str, T)]) -> BTreeMap<String, T> {
    entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

fn str_vec(entries: &[&str]) -> Vec<String> {
    entries.iter().map(|s| (*s).to_string()).collect()
}

fn arch_turing() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: Vec::new(),
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: named(&[("16bit", 1024)]),
            vector_per_clock: Some(128.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            ..ArchitectureRates::default()
        },
        multiprocessor: Some(Multiprocessor {
            resident_threads: 1024,
            register_raises: None,
            ..Multiprocessor::default()
        }),
        control: None,
    }
}

fn rates_from_facts(facts: &NvgpuLeanFacts) -> ArchitectureRates {
    ArchitectureRates {
        tensor_rates: facts.tensor_flop_rates(),
        vector_per_clock: facts.vector_per_clock(),
        exponentials_per_clock: facts.exponentials_per_clock(),
        integer_per_clock: facts.integer_per_clock(),
        integer_multiply_adds_per_clock: facts.integer_multiply_adds_per_clock(),
        ..ArchitectureRates::default()
    }
}

fn require_pinned_facts(sku: &str) -> &'static NvgpuLeanFacts {
    pinned_facts_for(sku).expect("embedded pinned_sku_facts.json must include canonical SKU")
}

fn b200_to_b300_clock_scale() -> f64 {
    let b200 = require_pinned_facts("b200")
        .clock_mhz
        .expect("pinned b200 facts must carry clockMHz");
    let b300 = require_pinned_facts("b300")
        .clock_mhz
        .expect("pinned b300 facts must carry clockMHz");
    b200 / b300
}

fn arch_ampere() -> Architecture {
    let facts = require_pinned_facts("a100-40");
    let (portable_cluster, nonportable_cluster) = facts.cluster_limits();
    let mut rates = rates_from_facts(facts);
    rates.global_reduction_requests_per_clock = Some(3.0 / 16.0);
    rates.whole_reduction_requests_per_clock = Some(0.34);
    let mut mp = facts.multiprocessor_limits();
    mp.register_raises = None;
    mp.issue_interval = Some(8.7);
    mp.resident_issue_share = 0.17;
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["mma.sync"]),
            portable_max_cluster_ctas: portable_cluster,
            nonportable_max_cluster_ctas: nonportable_cluster,
            ..IsaLegality::default()
        },
        rates,
        multiprocessor: Some(mp),
        control: None,
    }
}

fn arch_ampere_consumer() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["mma.sync"]),
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: named(&[("16bit", 1024), ("tf32", 512)]),
            vector_per_clock: Some(256.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            ..ArchitectureRates::default()
        },
        multiprocessor: Some(Multiprocessor {
            register_raises: None,
            ..Multiprocessor::default()
        }),
        control: None,
    }
}

fn arch_ada() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["mma.sync"]),
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: named(&[("16bit", 1024), ("tf32", 512), ("8bit", 2048)]),
            vector_per_clock: Some(256.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            ..ArchitectureRates::default()
        },
        multiprocessor: Some(Multiprocessor {
            resident_blocks: 24,
            register_raises: None,
            ..Multiprocessor::default()
        }),
        control: None,
    }
}

/// Sustained SXM5 pricing clock for Hopper (document-backed calibration over 1980 MHz boost).
const H100_SUSTAINED_CLOCK_HZ: f64 = 1830e6;

fn arch_hopper() -> Architecture {
    let facts = require_pinned_facts("h100");
    let (portable_cluster, nonportable_cluster) = facts.cluster_limits();
    let h100_sms = f64::from(facts.sms.expect("pinned h100 facts must carry sms").get());
    let mut rates = rates_from_facts(facts);
    rates.global_reduction_requests_per_clock =
        Some(2.23e9 / (33.2e-3 * h100_sms * H100_SUSTAINED_CLOCK_HZ));
    rates.whole_reduction_requests_per_clock = None;
    rates.pair_reduction_requests_per_clock = Some(1.1157e9 / (35.76e6 * h100_sms));
    rates.l2_reduction_bytes_per_clock = Some(11.8);
    rates.l2_shares_reductions = true;
    let mut mp = facts.multiprocessor_limits();
    mp.issue_interval = Some(4.6);
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["wgmma", "mma.sync"]),
            tma: true,
            dependent_launch: true,
            cluster: 2,
            portable_max_cluster_ctas: portable_cluster,
            nonportable_max_cluster_ctas: nonportable_cluster,
            ..IsaLegality::default()
        },
        rates,
        multiprocessor: Some(mp),
        control: Some(Control {
            wait: 2.0,
            turn: 6.0,
            arrival: 1.0,
            retire: 1.0,
            product: 1.0,
            descriptor: 5.5,
            advance: 1.0,
            wide: 3.0,
            load_coordinates: 5.0,
            commit: 2.0,
            trip: 1.0,
        }),
    }
}

fn arch_blackwell_from_facts(facts: &NvgpuLeanFacts) -> Architecture {
    let (portable_cluster, nonportable_cluster) = facts.cluster_limits();
    let mut mp = facts.multiprocessor_limits();
    mp.issue_interval = Some(4.6);
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["tcgen05", "mma.sync"]),
            tma: true,
            dependent_launch: true,
            tmem_columns: Some(512),
            cluster: 2,
            portable_max_cluster_ctas: portable_cluster,
            nonportable_max_cluster_ctas: nonportable_cluster,
            block_scales: true,
            ..IsaLegality::default()
        },
        rates: rates_from_facts(facts),
        multiprocessor: Some(mp),
        control: None,
    }
}

fn arch_blackwell_base() -> Architecture {
    arch_blackwell_from_facts(require_pinned_facts("b200"))
}

fn arch_blackwell_consumer() -> Architecture {
    let facts = require_pinned_facts("rtxpro6000");
    let (portable_cluster, nonportable_cluster) = facts.cluster_limits();
    let mut rates = rates_from_facts(facts);
    rates.global_reduction_requests_per_clock = Some(0.2695);
    rates.whole_reduction_requests_per_clock = Some(0.2192);
    rates.pair_reduction_requests_per_clock = Some(0.2190);
    rates.l2_reduction_bytes_per_clock = Some(7.04);
    rates.l2_shares_reductions = false;
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["mma.sync"]),
            tma: true,
            dependent_launch: true,
            block_scales: true,
            portable_max_cluster_ctas: portable_cluster,
            nonportable_max_cluster_ctas: nonportable_cluster,
            ..IsaLegality::default()
        },
        rates,
        multiprocessor: Some(facts.multiprocessor_limits()),
        control: None,
    }
}

fn arch_tpu(generation: &str) -> Option<Architecture> {
    match generation {
        "v5e" => Some(Architecture {
            legality: IsaLegality {
                issuers: str_vec(&["tpu"]),
                scoped_vmem: Some(16 * (1 << 20)),
                vmem_bytes: Some(128 * (1 << 20)),
                deep_left_copy: 1.25,
                float16: false,
                fp32_by_bf16_precise: false,
                accurate_exp: false,
                ..IsaLegality::default()
            },
            rates: ArchitectureRates {
                tensor_rates: named(&[("16bit", 131072)]),
                vector_per_clock: Some(1.67e12 / (197e12 / 131072.0)),
                exponentials_per_clock: Some(1.54e12 / (197e12 / 131072.0)),
                ..ArchitectureRates::default()
            },
            multiprocessor: None,
            control: None,
        }),
        "v6e" => Some(Architecture {
            legality: IsaLegality {
                issuers: str_vec(&["tpu"]),
                scoped_vmem: Some(32 * (1 << 20)),
                vmem_bytes: Some(128 * (1 << 20)),
                float16: true,
                fp32_by_bf16_precise: false,
                accurate_exp: false,
                ..IsaLegality::default()
            },
            rates: ArchitectureRates {
                tensor_rates: named(&[("16bit", 524288)]),
                vector_per_clock: Some(2.83e12 / (918e12 / 524288.0)),
                exponentials_per_clock: Some(1.79e12 / (918e12 / 524288.0)),
                ..ArchitectureRates::default()
            },
            multiprocessor: None,
            control: None,
        }),
        "v5p" => Some(Architecture {
            legality: IsaLegality {
                issuers: str_vec(&["tpu"]),
                scoped_vmem: Some(16 * (1 << 20)),
                vmem_bytes: Some(64 * (1 << 20)),
                float16: false,
                fp32_by_bf16_precise: false,
                accurate_exp: false,
                ..IsaLegality::default()
            },
            rates: ArchitectureRates {
                tensor_rates: named(&[("16bit", 2 * 4 * 128 * 128 * 2)]),
                ..ArchitectureRates::default()
            },
            multiprocessor: None,
            control: None,
        }),
        "tpu7x" => Some(Architecture {
            legality: IsaLegality {
                issuers: str_vec(&["tpu"]),
                scoped_vmem: Some(32 * (1 << 20)),
                vmem_bytes: Some(64 * (1 << 20)),
                float16: false,
                fp32_by_bf16_precise: false,
                accurate_exp: false,
                ..IsaLegality::default()
            },
            rates: ArchitectureRates::default(),
            multiprocessor: None,
            control: None,
        }),
        _ => None,
    }
}

/// The bytes a second that each way of the link between two devices of a kind carries, by the beginning of its name,
/// as its maker documents it: half of what NVLink carries both ways together where the kind has it, else PCI Express's
/// of its generation and 16 lanes. What two devices of a machine reach each other by, its caller says
/// (`rime.links`); this is where it says nothing.
pub const PEER_LINKS: &[(&str, f64, &str)] = &[
    ("Tesla T4", 16e9, "NVIDIA T4 datasheet: PCI Express 3.0 x16"),
    ("NVIDIA A10", 32e9, "NVIDIA A10 datasheet: PCI Express 4.0 x16"),
    ("NVIDIA L4", 32e9, "NVIDIA L4 datasheet: PCI Express 4.0 x16"),
    ("NVIDIA A100", 32e9, "NVIDIA A100 datasheet: PCI Express 4.0 x16 (PCIe form)"),
    ("NVIDIA A100-SXM4", 300e9, "NVIDIA A100 datasheet: NVLink 3, 600 GB/s (SXM4 form)"),
    ("NVIDIA H100", 450e9, "NVIDIA H100 datasheet: NVLink 4, 900 GB/s (SXM5 form)"),
    ("NVIDIA H100 PCIe", 64e9, "NVIDIA H100 datasheet: PCI Express 5.0 x16 (PCIe form)"),
    ("NVIDIA H100 NVL", 300e9, "NVIDIA H100 NVL datasheet: NVLink bridge, 600 GB/s"),
    ("NVIDIA H200", 450e9, "NVIDIA H200 datasheet: NVLink 4, 900 GB/s (SXM form)"),
    ("NVIDIA GH200", 450e9, "NVIDIA GH200 datasheet: NVLink 4, 900 GB/s"),
    ("NVIDIA B200", 900e9, "NVIDIA B200 datasheet: NVLink 5, 1.8 TB/s"),
    ("NVIDIA GB200", 900e9, "NVIDIA GB200 datasheet: NVLink 5, 1.8 TB/s"),
    ("NVIDIA B300", 900e9, "NVIDIA B300 datasheet: NVLink 5, 1.8 TB/s"),
    ("NVIDIA GB300", 900e9, "NVIDIA GB300 datasheet: NVLink 5, 1.8 TB/s"),
    ("NVIDIA RTX PRO 6000", 64e9, "NVIDIA RTX PRO 6000 Blackwell datasheet: PCI Express 5.0 x16"),
];

/// Variant device-kind prefixes that share a catalog SKU's compute die while carrying distinct
/// interconnect bandwidths (e.g. Grace-Blackwell superchips on B200/B300 dies).
pub(crate) const DEVICE_KIND_SKU_ALIASES: &[(&str, &str)] = &[
    ("NVIDIA GB200", "b200"),
    ("NVIDIA GB300", "b300"),
];

/// Token-boundary lookup of bidirectional-per-direction peer link bandwidth (`PEER_LINKS`) for a
/// reported GPU driver name or display kind, including form factors that share a compute SKU but
/// use different interconnects, falling back to the canonical SKU device kind for aliases (e.g.
/// `"NVIDIA GB200"` / `"NVIDIA GB300"`).
pub fn peer_link_rate(device_kind: &str) -> Option<f64> {
    let lookup = |kind: &str| {
        PEER_LINKS
            .iter()
            .filter(|(prefix, ..)| device_prefix_matches(kind, prefix))
            .max_by_key(|(prefix, ..)| prefix.len())
            .map(|(_, rate, _)| *rate)
    };
    lookup(device_kind).or_else(|| {
        crate::quote::canonical_device_kind(device_kind)
            .filter(|&canonical| canonical != device_kind)
            .and_then(lookup)
    })
}

/// Resolve physical parts with known measurements first. For an unprofiled
/// device only the portable code features are known until the driver supplies
/// resources and calibration, so no named SKU's rates or limits are borrowed.
pub fn architecture_for(generation: &str) -> Option<Architecture> {
    if let Some(tpu) = arch_tpu(generation) {
        return Some(tpu);
    }
    match capability(generation)? {
        (7, 5) => Some(arch_turing()),
        (8, 0) => Some(arch_ampere()),
        (8, 6) | (8, 7) => Some(arch_ampere_consumer()),
        (8, 9) => Some(arch_ada()),
        (9, 0) => Some(arch_hopper()),
        (10, 0) | (11, 0) => Some(arch_blackwell_base()),
        (10, 3) => Some(arch_blackwell_from_facts(require_pinned_facts("b300"))),
        (12, 0) | (12, 1) => Some(arch_blackwell_consumer()),
        cc => {
            let code = TargetSm::compatible_ptx(cc, (u32::MAX, u32::MAX))?;
            Some(Architecture {
                legality: IsaLegality {
                    issuers: str_vec(&["mma.sync"]),
                    tma: code.supports_tma(),
                    dependent_launch: code.supports_tma(),
                    ..IsaLegality::default()
                },
                multiprocessor: None,
                rates: ArchitectureRates::default(),
                control: None,
            })
        }
    }
}

pub fn family_for(generation: &str) -> Option<String> {
    architecture_for(generation).and_then(|a| a.family().map(str::to_string))
}

fn peaks_map(entries: &[(&str, &[(&str, f64)])]) -> BTreeMap<String, BTreeMap<String, f64>> {
    entries
        .iter()
        .map(|&(prefix, inner)| {
            (
                prefix.to_string(),
                inner.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
            )
        })
        .collect()
}

fn derived_peaks_for_clock(facts: &NvgpuLeanFacts, clock_hz: f64) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    let Some(sms) = facts.sms else {
        return out;
    };
    let rates = facts.tensor_flop_rates();
    let sm_clock = f64::from(sms.get()) * clock_hz;
    if let Some(&r16) = rates.get("16bit") {
        out.insert("bf16".into(), (r16 as f64) * sm_clock);
    }
    if let Some(&r8) = rates.get("8bit") {
        out.insert("fp8".into(), (r8 as f64) * sm_clock);
    }
    if let Some(&r4) = rates.get("nvfp4_k96").or_else(|| rates.get("nvfp4")) {
        out.insert("nvfp4".into(), (r4 as f64) * sm_clock);
    }
    out
}

/// Measured B200 kernel launch overhead `(fixed, launch, handoff)` in seconds, shared by B200
/// (measured) and B300 (inferred pending native B300 capture).
const B200_MEASURED_OVERHEAD: (f64, f64, f64) = (4.29e-6, 1.20e-6, 0.651e-6);

/// Measured B200 under-load SM clock (Hz), shared by B200 (measured) and B300 (scaled by
/// `B300_boost / B200_boost`, matching `scale_clocked_for_b300`, pending native B300 capture).
const B200_LOADED_CLOCK_HZ: f64 = 1.549e9;

fn b200_clocked() -> Clocked {
    Clocked {
        step: Some(5.41e-6),
        kernel_step: Some(144.0e-9),
        product: Some((131.3e-9, 1.042e-9)),
        barrier: Some(63e-9),
        copy: Some((204.1e-9, 4.118e-12)),
        mma: Some((0.0, 2.397e-9)),
        fence: Some((82.3e-9, 9.50e-12)),
        store: None,
        store_reduce: None,
        // gather4 into a ring (148 CTAs, 128-byte rows, stages 2 and 4): the L2 latency the
        // ring's stages overlap, then issue-bound seconds a gather4 from an L2-resident
        // table (an HBM-resident one takes 7.21 ns).
        gather: Some((130e-9, 4.82e-9)),
        tmem_load: None,
    }
}

fn scale_clocked_for_b300(base: &Clocked, clock_scale: f64) -> Clocked {
    let scale_pair = |pair: Option<(f64, f64)>| pair.map(|(a, b)| (a * clock_scale, b * clock_scale));
    Clocked {
        step: base.step,
        kernel_step: base.kernel_step.map(|v| v * clock_scale),
        product: scale_pair(base.product),
        barrier: base.barrier.map(|v| v * clock_scale),
        copy: scale_pair(base.copy),
        mma: scale_pair(base.mma),
        fence: scale_pair(base.fence),
        store: scale_pair(base.store),
        store_reduce: scale_pair(base.store_reduce),
        gather: scale_pair(base.gather),
        tmem_load: scale_pair(base.tmem_load),
    }
}

fn prov(field: &str, kind: ProvenanceKind, subject_sku: &str, units: UnitKind, source: &str) -> FactProvenance {
    FactProvenance {
        field: field.to_string(),
        provenance: Provenance {
            kind,
            subject_sku: subject_sku.to_string(),
            units,
            source: source.to_string(),
        },
    }
}

/// Pinned factual export for the 10 NVIDIA SKUs covered by `nvgpu-lean` (`facts-*.json` schema).
pub const PINNED_SKU_FACTS_JSON: &str = include_str!("../data/pinned_sku_facts.json");

static PINNED_SKU_FACTS: OnceLock<Vec<NvgpuLeanFacts>> = OnceLock::new();

/// Returns the parsed, cached `nvgpu-lean` SKU facts bundle (parsed once per process).
pub fn pinned_sku_facts() -> &'static [NvgpuLeanFacts] {
    PINNED_SKU_FACTS
        .get_or_init(|| {
            crate::nvgpu_lean::parse_pinned_sku_facts_bundle(PINNED_SKU_FACTS_JSON)
                .expect("embedded pinned_sku_facts.json must be valid")
        })
        .as_slice()
}

/// Looks up one parsed `nvgpu-lean` SKU facts document by case-insensitive SKU id (`"b300"`, `"h100"`, ...).
pub fn pinned_facts_for(sku: &str) -> Option<&'static NvgpuLeanFacts> {
    pinned_sku_facts()
        .iter()
        .find(|doc| doc.part.eq_ignore_ascii_case(sku))
}

fn pinned_row_unit(name: &str) -> Option<UnitKind> {
    match name {
        "clockMHz" => Some(UnitKind::Megahertz),
        "sms" | "smsps" | "maxClusterCtas" | "maxCtasPerSM" | "maxThreadsPerSM"
        | "maxWarpsPerSM" | "regsPerSM" | "mem.l2Partitions" => Some(UnitKind::Count),
        "smemPerSM" | "smemPerCtaMax" | "smemReservedPerCta" | "mem.l2Bytes" => {
            Some(UnitKind::Bytes)
        }
        "mem.l1BytesPerCycle" | "mem.l2SliceBytesPerCycle" | "mem.xbarBytesPerCycle"
        | "mem.gpcLinkBytesPerCycle" => Some(UnitKind::BytesPerCycle),
        "mem.dramBytesPerSec" | "mem.dramStreamBytesPerSec" | "tma.issueBytesPerSec" => {
            Some(UnitKind::BytesPerSecond)
        }
        "tensor.fmaPerCycle16"
        | "tensor.fmaPerCycleTF32"
        | "tensor.fmaPerCycle8"
        | "tensor.fmaPerCycle4"
        | "tensor.fmaPerCycle4K96"
        | "tensor.fmaPerCycleF64" => Some(UnitKind::FmaPerCyclePerSm),
        "mem.l2NearHitLatency" | "mem.l2FarHitLatency" | "mem.dramLatency"
        | "mem.smemLatency" | "tensor.tcgen05MinCycles"
        | "sync.mbarrierLatency" | "sync.clusterMbarrierLatency"
        | "sync.namedBarrierLatency" | "sync.fenceAcqRelSys" | "sync.atomAcqRelGpu"
        | "sync.atomRelaxedGpu" | "sync.ldAcquireGpu" | "sync.redReleaseGpu"
        | "FFMA" | "MUFU" | "MUFU.EX2" | "MUFU.EX2.F16x2" | "IMAD" | "IADD3" | "SHFL" => {
            Some(UnitKind::Cycles)
        }
        "sync.flagHopPs" | "launch.emptyGraphPs" | "launch.kernelGapPs"
        | "launch.kernelGapPdlPs" => Some(UnitKind::Picoseconds),
        _ => None,
    }
}

fn provenance_from_facts(
    facts: &NvgpuLeanFacts,
    spec: &TargetSpec,
) -> (Vec<FactProvenance>, Vec<ProvenanceDep>) {
    let pinned_clock_hz = facts.clock_mhz.map(|mhz| mhz * 1e6);
    let clock_mhz_dep = match pinned_clock_hz {
        Some(hz) if spec.clock_hz == Some(hz) => ProvenanceDep::ClockHz,
        Some(hz) if spec.part().and_then(|m| m.loaded_clock) == Some(hz) => {
            ProvenanceDep::MeasuredLoadedClock
        }
        _ => ProvenanceDep::CatalogSource,
    };
    // Whether the spec holds the pinned value of the leaf a row projects into.
    let projected = |dep: &ProvenanceDep| match dep {
        ProvenanceDep::Multiprocessors => facts.sms.is_some() && spec.multiprocessors == facts.sms,
        ProvenanceDep::SharedLimit => facts.smem_per_cta_max.is_some() && spec.shared_limit == facts.smem_per_cta_max,
        ProvenanceDep::MemoryBandwidth => {
            facts.dram_bytes_per_sec.is_some() && spec.memory_bandwidth == facts.dram_bytes_per_sec
        }
        ProvenanceDep::L2Bytes => facts.l2_bytes.is_some() && spec.l2_bytes == facts.l2_bytes,
        ProvenanceDep::L2Partitions => facts.l2_partitions.is_some() && spec.l2_partitions == facts.l2_partitions,
        _ => false,
    };

    let mut out = Vec::new();
    let mut deps = Vec::new();
    for row in &facts.rows {
        let Some(units) = pinned_row_unit(&row.name) else {
            continue;
        };
        let dep = match pinned_leaf(&row.name) {
            Some(ProvenanceDep::ClockHz) => clock_mhz_dep.clone(),
            Some(dep) if projected(&dep) => dep,
            _ => ProvenanceDep::CatalogSource,
        };
        let sku = row
            .measured_on
            .as_deref()
            .unwrap_or(&spec.device_kind)
            .to_string();
        let src = if row.source_loc.is_empty() {
            row.source_ref.clone()
        } else {
            format!("{}: {}", row.source_ref, row.source_loc)
        };
        out.push(FactProvenance {
            field: row.name.clone(),
            provenance: Provenance {
                kind: row.kind,
                subject_sku: sku,
                units,
                source: src,
            },
        });
        deps.push(dep);
    }
    (out, deps)
}

fn empty_spec(generation: String, device_kind: String) -> TargetSpec {
    TargetSpec {
        generation,
        device_kind,
        shared_limit: None,
        dense_peaks: BTreeMap::new(),
        aliases: Vec::new(),
        multiprocessors: None,
        clock_hz: None,
        memory_bandwidth: None,
        memory: None,
        l2_bytes: None,
        l2_partitions: None,
        measured: BTreeMap::new(),
        clocked: BTreeMap::new(),
        int8_triton_gemm: false,
        triton_gemm_fusions: false,
        dot_merger: false,
        vmem_rate: None,
        compile_topology: None,
        host_links: BTreeMap::new(),
        provenance: Vec::new(),
    }
}

fn a100_sxm4_clocked() -> Clocked {
    Clocked {
        step: Some(5.96e-6),
        kernel_step: Some(225.3e-9),
        copy: Some((41.1e-9, 18.22e-12)),
        ..Clocked::default()
    }
}

fn h100_pcie_measured() -> Measured {
    Measured {
        fixed: Some(2.11e-6),
        bytes_per_second: Some(1.980e12),
        handoff: Some(0.695e-6),
        ..Measured::default()
    }
}

fn h200_measured() -> Measured {
    Measured {
        fixed: Some(2.81e-6),
        bytes_per_second: Some(4.617e12),
        ..Measured::default()
    }
}

fn gh200_measured() -> Measured {
    Measured {
        fixed: Some(2.51e-6),
        bytes_per_second: Some(3.812e12),
        launch: Some(0.86e-6),
        handoff: Some(0.71e-6),
        loaded_clock: Some(1.358e9),
        copy: Some((464.5e-9, 5.17e-12)),
        summed_walks: true,
        ..Measured::default()
    }
}

fn gh200_clocked() -> Clocked {
    Clocked {
        step: Some(3.00e-6),
        kernel_step: Some(153.7e-9),
        product: Some((20.6e-9, 1.156e-9)),
        barrier: Some(85.0e-9),
        ..Clocked::default()
    }
}

fn build_sku_from_pinned_facts(
    facts: &crate::nvgpu_lean::NvgpuLeanFacts,
) -> Result<((String, String), CatalogTarget), FactsError> {
    let sku = facts.part.to_ascii_lowercase();
    let isa = facts
        .target_isa
        .clone()
        .ok_or_else(|| FactsError::InvalidJson(format!("pinned facts for {sku:?} missing target ISA")))?;
    let generation = TargetSm::parse_exact(&isa)?
        .catalog_generation()
        .ok_or_else(|| FactsError::UnknownTarget(isa.clone()))?
        .to_string();
    let mut spec = TargetSpec {
        shared_limit: facts.smem_per_cta_max,
        multiprocessors: facts.sms,
        clock_hz: facts.clock_mhz.map(|mhz| mhz * 1e6),
        memory_bandwidth: facts.dram_bytes_per_sec,
        l2_bytes: facts.l2_bytes,
        l2_partitions: facts.l2_partitions,
        ..empty_spec(generation, sku.clone())
    };

    // Apply only separately-sourced deployment/runtime telemetry and documented SKU overlays.
    match sku.as_str() {
        "a100-40" => {
            spec.device_kind = "NVIDIA A100-SXM4-40GB".into();
            if let Some(clock_hz) = spec.clock_hz {
                spec.dense_peaks
                    .insert("NVIDIA A100".into(), derived_peaks_for_clock(facts, clock_hz));
            }
            spec.memory = Some(40 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = named(&[("NVIDIA A100", 32e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA A100-SXM4-40GB".into(),
                Measured {
                    fixed: Some(6.04e-6),
                    bytes_per_second: Some(1.486e12),
                    launch: Some(2.11e-6),
                    l2_bytes_per_second: Some(2.827e12),
                    ..Measured::default()
                },
            )]);
            spec.clocked = BTreeMap::from([("NVIDIA A100-SXM4".into(), a100_sxm4_clocked())]);
        }
        "a100-80" => {
            spec.device_kind = "NVIDIA A100-SXM4-80GB".into();
            if let Some(clock_hz) = spec.clock_hz {
                spec.dense_peaks
                    .insert("NVIDIA A100".into(), derived_peaks_for_clock(facts, clock_hz));
            }
            spec.memory = Some(80 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = named(&[("NVIDIA A100", 32e9)]);
            spec.clocked = BTreeMap::from([("NVIDIA A100-SXM4".into(), a100_sxm4_clocked())]);
        }
        "h100" => {
            let sxm_peaks = derived_peaks_for_clock(facts, H100_SUSTAINED_CLOCK_HZ);
            spec.device_kind = "NVIDIA H100 80GB HBM3".into();
            spec.dense_peaks = peaks_map(&[
                ("NVIDIA H100 PCIe", &[("bf16", 756e12), ("fp8", 1513e12)]),
                ("NVIDIA H100 NVL", &[("bf16", 835e12), ("fp8", 1670.5e12)]),
                ("NVIDIA H200 NVL", &[("bf16", 835e12), ("fp8", 1670.5e12)]),
            ]);
            spec.dense_peaks.insert("NVIDIA H100".into(), sxm_peaks.clone());
            spec.dense_peaks.insert("NVIDIA H200".into(), sxm_peaks.clone());
            spec.dense_peaks.insert("NVIDIA GH200".into(), sxm_peaks);
            // Sustained SXM5 datasheet pricing clock override over boost clock (1980 MHz);
            // memory_bandwidth comes directly from pinned facts (`mem.dramBytesPerSec`).
            spec.clock_hz = Some(H100_SUSTAINED_CLOCK_HZ);
            spec.memory = Some(80 * 1_000_000_000);
            spec.l2_partitions = None;
            spec.dot_merger = true;
            spec.host_links = named(&[
                ("NVIDIA H100", 64e9),
                ("NVIDIA H200", 64e9),
                ("NVIDIA GH200", 450e9),
            ]);
            spec.measured = BTreeMap::from([
                (
                    "NVIDIA H100 80GB HBM3".into(),
                    Measured {
                        fixed: Some(1.87e-6),
                        bytes_per_second: Some(3.190e12),
                        launch: Some(1.02e-6),
                        handoff: Some(0.78e-6),
                        ..Measured::default()
                    },
                ),
                ("NVIDIA H100 PCIe".into(), h100_pcie_measured()),
                ("NVIDIA GH200 480GB".into(), gh200_measured()),
                ("NVIDIA H200".into(), h200_measured()),
            ]);
            spec.clocked = BTreeMap::from([
                (
                    "NVIDIA H100 80GB HBM3".into(),
                    Clocked {
                        step: Some(4.93e-6),
                        kernel_step: Some(142.7e-9),
                        product: Some((25.6e-9, 1.099e-9)),
                        barrier: Some(62.8e-9),
                        mma: Some((0.0, 1.675e-9)),
                        fence: Some((47e-9, 5.2e-12)),
                        store: Some((32.5e-9, 15.8e-12)),
                        store_reduce: Some((36.7e-9, 19.74e-12)),
                        ..Clocked::default()
                    },
                ),
                ("NVIDIA GH200 480GB".into(), gh200_clocked()),
            ]);
        }
        "h100-pcie" => {
            spec.device_kind = "NVIDIA H100 PCIe".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA H100 PCIe", &[("bf16", 756e12), ("fp8", 1513e12)])]);
            spec.memory = Some(80 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = named(&[("NVIDIA H100 PCIe", 64e9)]);
            spec.measured = BTreeMap::from([("NVIDIA H100 PCIe".into(), h100_pcie_measured())]);
        }
        "h100-nvl" => {
            spec.device_kind = "NVIDIA H100 NVL".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA H100 NVL", &[("bf16", 835e12), ("fp8", 1670.5e12)])]);
            spec.memory = Some(94 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = named(&[("NVIDIA H100 NVL", 64e9)]);
        }
        "h200" => {
            spec.device_kind = "NVIDIA H200".into();
            spec.dense_peaks.insert(
                "NVIDIA H200".into(),
                derived_peaks_for_clock(facts, H100_SUSTAINED_CLOCK_HZ),
            );
            spec.memory = Some(141 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = named(&[("NVIDIA H200", 64e9)]);
            spec.measured = BTreeMap::from([("NVIDIA H200".into(), h200_measured())]);
        }
        "gh200" => {
            spec.device_kind = "NVIDIA GH200 480GB".into();
            spec.dense_peaks.insert(
                "NVIDIA GH200".into(),
                derived_peaks_for_clock(facts, H100_SUSTAINED_CLOCK_HZ),
            );
            spec.memory = Some(96 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = named(&[("NVIDIA GH200", 450e9)]);
            spec.measured = BTreeMap::from([("NVIDIA GH200 480GB".into(), gh200_measured())]);
            spec.clocked = BTreeMap::from([("NVIDIA GH200 480GB".into(), gh200_clocked())]);
        }
        "b200" => {
            let (fixed, launch, handoff) = B200_MEASURED_OVERHEAD;
            spec.device_kind = "NVIDIA B200".into();
            spec.dense_peaks = peaks_map(&[(
                "NVIDIA B200",
                &[("bf16", 2.25e15), ("fp8", 4.5e15), ("nvfp4", 9.0e15)],
            )]);
            // Driver-captured HBM capacity & L2 bytes; memory_bandwidth comes directly from pinned facts.
            spec.memory = Some(180 * 1_000_000_000);
            spec.l2_bytes = Some(132_644_864);
            spec.l2_partitions = None;
            spec.triton_gemm_fusions = true;
            spec.host_links = named(&[("NVIDIA B200", 64e9), ("NVIDIA GB200", 450e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA B200".into(),
                Measured {
                    fixed: Some(fixed),
                    bytes_per_second: Some(6.593e12),
                    launch: Some(launch),
                    handoff: Some(handoff),
                    loaded_clock: Some(B200_LOADED_CLOCK_HZ),
                    ..Measured::default()
                },
            )]);
            spec.clocked = BTreeMap::from([("NVIDIA B200".into(), b200_clocked())]);
        }
        "b300" => {
            let b200_clocks = b200_to_b300_clock_scale();
            spec.device_kind = "NVIDIA B300".into();
            spec.dense_peaks = peaks_map(&[(
                "NVIDIA B300",
                &[("bf16", 2.25e15), ("fp8", 4.5e15), ("nvfp4", 13.5e15)],
            )]);
            // clock_hz (2032 MHz) and memory_bandwidth (7.672 TB/s) come directly from
            // pinned_sku_facts.json; HBM capacity & L2 bytes (132,644,864 B) are driver-captured.
            spec.memory = Some(287_428_640_768);
            spec.l2_bytes = Some(132_644_864);
            spec.l2_partitions = None;
            spec.triton_gemm_fusions = true;
            spec.host_links = named(&[("NVIDIA B300", 64e9), ("NVIDIA GB300", 450e9)]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA B300".into(),
                scale_clocked_for_b300(&b200_clocked(), b200_clocks),
            )]);
        }
        "rtxpro6000" => {
            // Preserve operating-point semantics: pinned facts carry the measured under-load SM
            // clock (`2377 MHz`), kept as `Measured.loaded_clock`, while `clock_hz` holds the
            // documented Server Edition boost clock (`2617 MHz`) with explicit provenance.
            let under_load_hz = facts.clock_mhz.map(|mhz| mhz * 1e6);
            spec.device_kind = "NVIDIA RTX PRO 6000 Blackwell Server Edition".into();
            spec.dense_peaks = peaks_map(&[(
                "NVIDIA RTX PRO 6000 Blackwell",
                &[("bf16", 500e12), ("fp8", 1000e12), ("nvfp4", 2000e12)],
            )]);
            spec.aliases = str_vec(&["gpu:g4", "g4"]);
            spec.clock_hz = Some(2617e6);
            spec.memory = Some(96 * 1_000_000_000);
            spec.l2_partitions = None;
            spec.triton_gemm_fusions = true;
            spec.host_links = named(&[("NVIDIA RTX PRO 6000 Blackwell", 64e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                Measured {
                    fixed: Some(2.877e-6),
                    bytes_per_second: Some(1.535e12),
                    launch: Some(1.19e-6),
                    handoff: Some(0.50e-6),
                    loaded_clock: under_load_hz,
                    l2_bytes_per_second: Some(6.74e12),
                    copy: Some((476.5e-9, 12.90e-12)),
                    summed_walks: false,
                },
            )]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                Clocked {
                    step: Some(3.68e-6),
                    kernel_step: Some(137.7e-9),
                    product: Some((38.08e-9, 3.607e-9)),
                    barrier: Some(140.0e-9),
                    ..Clocked::default()
                },
            )]);
        }
        _ => {}
    }

    // Bind pinned-facts provenance rows directly to the leaves whose final values match them.
    let (mut provenance, mut provenance_deps) = provenance_from_facts(facts, &spec);
    let mut push_bound = |entry: FactProvenance, dep: ProvenanceDep| {
        provenance.push(entry);
        provenance_deps.push(dep);
    };
    if sku == "b200" {
        push_bound(
            prov(
                "l2_bytes",
                ProvenanceKind::Measured,
                "NVIDIA B200",
                UnitKind::Bytes,
                "NVIDIA B200 driver L2 capacity capture (132,644,864 B)",
            ),
            ProvenanceDep::L2Bytes,
        );
    } else if sku == "b300" {
        push_bound(
            prov(
                "l2_bytes",
                ProvenanceKind::Measured,
                "NVIDIA B300",
                UnitKind::Bytes,
                "NVIDIA B300 driver L2 capacity capture (132,644,864 B)",
            ),
            ProvenanceDep::L2Bytes,
        );
        push_bound(
            prov(
                "memory",
                ProvenanceKind::Measured,
                "NVIDIA B300 SXM6 AC",
                UnitKind::Bytes,
                "HGX B300 driver capture",
            ),
            ProvenanceDep::Memory,
        );
        push_bound(
            prov(
                "clocked.gather",
                ProvenanceKind::Inferred,
                "NVIDIA B200",
                UnitKind::Seconds,
                "B200 TMA gather4 latency scaled by B200/B300 SM clock ratio pending native B300 gather4 capture",
            ),
            ProvenanceDep::ClockedGatherScaledByClock,
        );
    } else if sku == "h100" {
        push_bound(
            prov(
                "clock_hz",
                ProvenanceKind::Documented,
                "NVIDIA H100 80GB HBM3",
                UnitKind::Hertz,
                "NVIDIA H100 SXM5 sustained datasheet override over boost 1980 MHz",
            ),
            ProvenanceDep::ClockHz,
        );
    } else if sku == "rtxpro6000" {
        push_bound(
            prov(
                "clock_hz",
                ProvenanceKind::Documented,
                "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                UnitKind::Hertz,
                "NVIDIA RTX PRO 6000 Blackwell Server Edition datasheet boost clock (2617 MHz); under-load measured clock (2377 MHz) retained in loaded_clock",
            ),
            ProvenanceDep::ClockHz,
        );
    }
    spec.provenance = provenance;

    Ok((
        (sku, isa),
        CatalogTarget {
            spec,
            provenance_deps,
        },
    ))
}

/// Single target-qualified catalog keyed by `(sku_id, isa)` paired with projection-bound
/// provenance dependencies.
pub fn catalog_skus_with_deps() -> BTreeMap<(String, String), CatalogTarget> {
    skus().clone()
}

/// The catalog by `(sku_id, isa)`, built once from the pinned facts: every lookup of a compile reads it.
pub(crate) fn skus() -> &'static BTreeMap<(String, String), CatalogTarget> {
    static SKUS: OnceLock<BTreeMap<(String, String), CatalogTarget>> = OnceLock::new();
    SKUS.get_or_init(built_skus)
}

fn built_skus() -> BTreeMap<(String, String), CatalogTarget> {
    let mut map: BTreeMap<(String, String), CatalogTarget> = BTreeMap::new();
    for doc in pinned_sku_facts() {
        let (key, target) =
            build_sku_from_pinned_facts(doc).expect("pinned SKU facts must build cleanly");
        map.insert(key, target);
    }

    let uncovered: Vec<((&str, &str), TargetSpec)> = vec![
        (
            ("t4", "sm_75"),
            TargetSpec {
                shared_limit: Some(64 * 1024),
                dense_peaks: peaks_map(&[("Tesla T4", &[]), ("NVIDIA Tesla T4", &[])]),
                aliases: str_vec(&["gpu:t4", "t4"]),
                multiprocessors: NonZeroU32::new(40),
                clock_hz: Some(1590e6),
                memory_bandwidth: Some(320e9),
                memory: Some(16 * 1_000_000_000),
                l2_bytes: Some(4 * 1024 * 1024),
                triton_gemm_fusions: true,
                host_links: named(&[("Tesla T4", 16e9), ("NVIDIA Tesla T4", 16e9)]),
                provenance: vec![
                    prov("clock_hz", ProvenanceKind::Documented, "Tesla T4", UnitKind::Hertz, "NVIDIA T4 datasheet"),
                    prov("memory_bandwidth", ProvenanceKind::Documented, "Tesla T4", UnitKind::BytesPerSecond, "NVIDIA T4 datasheet"),
                    prov("l2_bytes", ProvenanceKind::Documented, "Tesla T4", UnitKind::Bytes, "NVIDIA Turing architecture whitepaper (TU104, 4096 KB L2)"),
                ],
                ..empty_spec("sm75".into(), "Tesla T4".into())
            },
        ),
        (
            ("a10", "sm_86"),
            TargetSpec {
                shared_limit: Some(99 * 1024),
                dense_peaks: peaks_map(&[
                    ("NVIDIA A10", &[("bf16", 125e12), ("fp16", 125e12), ("tf32", 62.5e12)]),
                    ("NVIDIA GeForce RTX 3090", &[("bf16", 71e12)]),
                    ("NVIDIA RTX A6000", &[("bf16", 154.8e12)]),
                ]),
                multiprocessors: NonZeroU32::new(72),
                clock_hz: Some(1695e6),
                memory_bandwidth: Some(600e9),
                memory: Some(24 * 1_000_000_000),
                l2_bytes: Some(6 * 1024 * 1024),
                triton_gemm_fusions: true,
                host_links: named(&[
                    ("NVIDIA A10", 32e9),
                    ("NVIDIA GeForce RTX 3090", 32e9),
                    ("NVIDIA RTX A6000", 32e9),
                ]),
                provenance: vec![
                    prov("dense_peaks", ProvenanceKind::Documented, "NVIDIA A10", UnitKind::OpsPerSecond,
                         "https://www.nvidia.com/en-us/data-center/products/a10-gpu/ (Tensor Core rates without sparsity)"),
                    prov("clock_hz", ProvenanceKind::Documented, "NVIDIA A10", UnitKind::Hertz, "NVIDIA A10 datasheet"),
                    prov("l2_bytes", ProvenanceKind::Documented, "NVIDIA A10", UnitKind::Bytes, "NVIDIA Ampere GA102 whitepaper (6144 KB L2)"),
                ],
                ..empty_spec("sm86".into(), "NVIDIA A10".into())
            },
        ),
        (
            ("l4", "sm_89"),
            TargetSpec {
                shared_limit: Some(99 * 1024),
                dense_peaks: peaks_map(&[
                    ("NVIDIA L4", &[("bf16", 121e12), ("fp8", 242.5e12)]),
                    ("NVIDIA GeForce RTX 4080", &[("bf16", 97.5e12)]),
                ]),
                aliases: str_vec(&["gpu:l4", "l4"]),
                multiprocessors: NonZeroU32::new(58),
                clock_hz: Some(2040e6),
                memory_bandwidth: Some(300e9),
                memory: Some(16 * 1_000_000_000),
                l2_bytes: Some(48 * 1024 * 1024),
                host_links: named(&[("NVIDIA L4", 32e9), ("NVIDIA GeForce RTX 4080", 32e9)]),
                provenance: vec![
                    prov("clock_hz", ProvenanceKind::Documented, "NVIDIA L4", UnitKind::Hertz, "NVIDIA L4 datasheet"),
                    prov("l2_bytes", ProvenanceKind::Documented, "NVIDIA L4", UnitKind::Bytes, "NVIDIA Ada Lovelace architecture whitepaper (AD104, 48 MB L2)"),
                ],
                ..empty_spec("sm89".into(), "NVIDIA L4".into())
            },
        ),
        (
            ("v2", "v2"),
            TargetSpec {
                dense_peaks: peaks_map(&[("TPU v2", &[("bf16", 22.5e12)])]),
                triton_gemm_fusions: true,
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v2", UnitKind::OpsPerSecond, "Google TPU docs")],
                ..empty_spec("v2".into(), "TPU v2".into())
            },
        ),
        (
            ("v3", "v3"),
            TargetSpec {
                dense_peaks: peaks_map(&[("TPU v3", &[("bf16", 61.5e12)])]),
                triton_gemm_fusions: true,
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v3", UnitKind::OpsPerSecond, "Google TPU docs")],
                ..empty_spec("v3".into(), "TPU v3".into())
            },
        ),
        (
            ("v4", "v4"),
            TargetSpec {
                dense_peaks: peaks_map(&[("TPU v4", &[("bf16", 275e12)])]),
                triton_gemm_fusions: true,
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v4", UnitKind::OpsPerSecond, "Google TPU docs")],
                ..empty_spec("v4".into(), "TPU v4".into())
            },
        ),
        (
            ("v5e", "v5e"),
            TargetSpec {
                dense_peaks: peaks_map(&[("TPU v5 lite", &[("bf16", 197e12)])]),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: Some(197e12 / 131072.0),
                memory_bandwidth: Some(800.0 * ((1u64 << 30) as f64)),
                clocked: BTreeMap::from([(
                    "TPU v5 lite".into(),
                    Clocked {
                        step: Some(1.77e-6 / 2.0),
                        kernel_step: Some(133.8e-9),
                        ..Clocked::default()
                    },
                )]),
                triton_gemm_fusions: true,
                vmem_rate: Some(6.5e12),
                compile_topology: Some("v5e:2x2".into()),
                provenance: vec![
                    prov("dense_peaks", ProvenanceKind::Documented, "TPU v5 lite", UnitKind::OpsPerSecond, "Google TPU v5e docs"),
                    prov("vmem_rate", ProvenanceKind::Measured, "TPU v5 lite", UnitKind::BytesPerSecond, "Pallas VMEM probe"),
                ],
                ..empty_spec("v5e".into(), "TPU v5 lite".into())
            },
        ),
        (
            ("v5p", "v5p"),
            TargetSpec {
                dense_peaks: peaks_map(&[
                    ("TPU v5", &[("bf16", 459e12)]),
                    ("TPU v5p", &[("bf16", 459e12)]),
                ]),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: Some(459e12 / (2.0 * 4.0 * 128.0 * 128.0 * 2.0)),
                memory_bandwidth: Some(2765e9),
                triton_gemm_fusions: true,
                compile_topology: Some("v5p:2x2x1".into()),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v5p", UnitKind::OpsPerSecond, "Google TPU v5p docs")],
                ..empty_spec("v5p".into(), "TPU v5".into())
            },
        ),
        (
            ("v6e", "v6e"),
            TargetSpec {
                dense_peaks: peaks_map(&[("TPU v6 lite", &[("bf16", 918e12)])]),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: Some(918e12 / 524288.0),
                memory_bandwidth: Some(1638e9),
                clocked: BTreeMap::from([(
                    "TPU v6 lite".into(),
                    Clocked {
                        step: Some(2.45e-6 / 2.0),
                        kernel_step: Some(141.1e-9),
                        ..Clocked::default()
                    },
                )]),
                triton_gemm_fusions: true,
                vmem_rate: Some(1.5e13),
                compile_topology: Some("v6e:2x2".into()),
                host_links: named(&[("TPU v6 lite", 32e9)]),
                provenance: vec![
                    prov("dense_peaks", ProvenanceKind::Documented, "TPU v6 lite", UnitKind::OpsPerSecond, "Google TPU v6e docs"),
                    prov("vmem_rate", ProvenanceKind::Measured, "TPU v6 lite", UnitKind::BytesPerSecond, "Pallas VMEM probe"),
                ],
                ..empty_spec("v6e".into(), "TPU v6 lite".into())
            },
        ),
        (
            ("tpu7x", "tpu7x"),
            TargetSpec {
                dense_peaks: peaks_map(&[(
                    "TPU7x",
                    &[("bf16", 2307e12 / 2.0), ("fp8", 4614e12 / 2.0)],
                )]),
                multiprocessors: NonZeroU32::new(1),
                memory_bandwidth: Some(7380e9 / 2.0),
                triton_gemm_fusions: true,
                compile_topology: Some("tpu7x:2x2x1".into()),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU7x", UnitKind::OpsPerSecond, "Google TPU7x docs")],
                ..empty_spec("tpu7x".into(), "TPU7x".into())
            },
        ),
    ];
    for ((sku, isa), spec) in uncovered {
        let provenance_deps = spec
            .provenance
            .iter()
            .map(|p| {
                ProvenanceDep::infer_for_custom_field(&spec, &p.field)
                    .expect("uncovered catalog provenance fields must map to known leaves")
            })
            .collect();
        map.insert(
            (sku.to_string(), isa.to_string()),
            CatalogTarget {
                spec,
                provenance_deps,
            },
        );
    }
    map
}

/// Single target-qualified catalog keyed by `(sku_id, isa)`.
pub fn catalog_skus() -> BTreeMap<(String, String), TargetSpec> {
    skus().iter().map(|(k, t)| (k.clone(), t.spec.clone())).collect()
}

/// Looks up one catalog target (with projection-bound provenance deps) strictly by `(sku_id, isa)`.
pub fn target_with_deps_by_sku(sku_id: &str, isa: &str) -> Result<CatalogTarget, FactsError> {
    let key = (sku_id.to_ascii_lowercase(), isa.to_string());
    skus()
        .get(&key)
        .cloned()
        .ok_or_else(|| FactsError::UnknownTarget(format!("{sku_id}@{isa}")))
}

/// Looks up one target strictly by `(sku_id, isa)` without cross-SKU or `sm_90 -> sm_90a` promotion.
pub fn target_by_sku(sku_id: &str, isa: &str) -> Result<TargetSpec, FactsError> {
    target_with_deps_by_sku(sku_id, isa).map(|t| t.spec)
}

/// The SKU, and its ISA, that the catalog prices each generation as.
const DEFAULT_SKUS: &[(&str, &str, &str)] = &[
    ("sm75", "t4", "sm_75"),
    ("sm80", "a100-40", "sm_80"),
    ("sm86", "a10", "sm_86"),
    ("sm89", "l4", "sm_89"),
    ("sm90", "h100", "sm_90a"),
    ("sm100", "b200", "sm_100a"),
    ("sm103", "b300", "sm_103a"),
    ("sm120", "rtxpro6000", "sm_120a"),
    ("v2", "v2", "v2"),
    ("v3", "v3", "v3"),
    ("v4", "v4", "v4"),
    ("v5e", "v5e", "v5e"),
    ("v5p", "v5p", "v5p"),
    ("v6e", "v6e", "v6e"),
    ("tpu7x", "tpu7x", "tpu7x"),
];

/// The SKU the catalog prices `generation` as (`target_by_generation`).
pub fn default_sku(generation: &str) -> Option<&'static str> {
    DEFAULT_SKUS.iter().find(|(own, ..)| *own == generation).map(|(_, sku, _)| *sku)
}

/// Generation-indexed catalog targets paired with projection-bound provenance dependencies.
pub fn catalog_targets_with_deps() -> Vec<(String, CatalogTarget)> {
    generations().clone()
}

/// The catalog by generation, built once from the catalog by SKU.
fn generations() -> &'static Vec<(String, CatalogTarget)> {
    static GENERATIONS: OnceLock<Vec<(String, CatalogTarget)>> = OnceLock::new();
    GENERATIONS.get_or_init(built_generations)
}

fn built_generations() -> Vec<(String, CatalogTarget)> {
    let skus = skus();
    let mut out = Vec::with_capacity(DEFAULT_SKUS.len());
    for &(generation, sku, isa) in DEFAULT_SKUS {
        let mut target = skus
            .get(&(sku.to_string(), isa.to_string()))
            .expect("default catalog SKU must exist")
            .clone();
        if generation == "sm80" {
            // Preserve the default `sm80` generation descriptor & aliases (`a100`).
            target.spec.device_kind = "NVIDIA A100-SXM4-80GB".into();
            target.spec.aliases = str_vec(&["gpu:a100", "a100"]);
        }
        out.push((generation.to_string(), target));
    }
    out
}

/// Returns the generation-indexed view of the unified SKU catalog consumed by `targets.TARGETS`
/// in canonical insertion order (`sm75`, `sm80`, `sm86`, `sm89`, `sm90`, `sm100`, `sm103`,
/// `sm120`, `v2`, `v3`, `v4`, `v5e`, `v5p`, `v6e`, `tpu7x`).
pub fn catalog_targets() -> Vec<(String, TargetSpec)> {
    generations().iter().map(|(g, t)| (g.clone(), t.spec.clone())).collect()
}

pub fn target_with_deps_by_generation(generation: &str) -> Result<CatalogTarget, FactsError> {
    generations()
        .iter()
        .find(|(gen_key, _)| gen_key == generation)
        .map(|(_, target)| target.clone())
        .or_else(|| {
            capability(generation)?;
            architecture_for(generation)?;
            Some(CatalogTarget {
                spec: empty_spec(generation.to_owned(), generation.to_owned()),
                provenance_deps: Vec::new(),
            })
        })
        .ok_or_else(|| FactsError::UnknownTarget(generation.to_string()))
}

/// Resolves a generation key (`"sm80"`, `"sm86"`, `"sm89"`, `"sm90"`, `"sm100"`, `"sm103"`,
/// `"sm120"`, ...) for a generation name, canonical SKU / alias, or non-SKU device display name
/// (such as `"NVIDIA A100"`, `"NVIDIA A100-PCIE-40GB"`, `"NVIDIA GeForce RTX 3090"`,
/// `"NVIDIA RTX A6000"`, `"NVIDIA GeForce RTX 4080"`, or `"NVIDIA RTX PRO 6000 Blackwell"`) using
/// token-boundary prefix matching so `"NVIDIA A100"` never collides with `"NVIDIA A10"` and
/// `"NVIDIA L40S"` never collides with `"NVIDIA L4"`.
pub fn resolve_generation(identifier: &str) -> Option<String> {
    if let Some((major, minor)) = capability(identifier) {
        let generation = format!("sm{major}{minor}");
        return architecture_for(&generation).map(|_| generation);
    }
    let gens = generations();
    if let Some((gen_key, _)) = gens.iter().find(|(gen_key, _)| gen_key == identifier) {
        return Some(gen_key.clone());
    }
    if let Some(gen_key) = crate::quote::sku_generation(identifier) {
        return Some(gen_key.to_string());
    }
    if let Some((gen_key, _)) = gens.iter().find(|(_, t)| {
        t.spec
            .aliases
            .iter()
            .any(|a| identifier.eq_ignore_ascii_case(a))
    }) {
        return Some(gen_key.clone());
    }
    gens.iter()
        .flat_map(|(gen_key, t)| {
            let spec = &t.spec;
            spec.dense_peaks
                .keys()
                .chain(spec.host_links.keys())
                .chain(spec.measured.keys())
                .chain(spec.clocked.keys())
                .map(String::as_str)
                .chain(std::iter::once(spec.device_kind.as_str()))
                .filter(|prefix| device_prefix_matches(identifier, prefix))
                .map(move |prefix| (prefix.len(), gen_key.as_str()))
        })
        .max_by_key(|&(len, _)| len)
        .map(|(_, gen_key)| gen_key.to_string())
}

pub fn target_by_generation(generation: &str) -> Result<TargetSpec, FactsError> {
    target_with_deps_by_generation(generation).map(|t| t.spec)
}

/// Catalog facts describing the exact target `sm`, through `TargetSm::catalog_generation`.
pub fn target_for_sm(sm: TargetSm) -> Result<TargetSpec, FactsError> {
    let generation = sm
        .catalog_generation()
        .ok_or_else(|| FactsError::UnknownTarget(sm.to_string()))?;
    target_by_generation(generation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b300_retains_native_driver_clock_and_portable_cluster_bound() {
        let b300 = target_by_generation("sm103").unwrap();
        assert_eq!(b300.clock_hz, Some(2032e6));
        assert_eq!(b300.multiprocessors, NonZeroU32::new(148));
        assert_eq!(b300.memory, Some(287_428_640_768));
        assert_eq!(b300.l2_bytes, Some(132_644_864));
        assert_eq!(b300.l2_partitions, None);
        let unit_for = |field: &str| {
            b300.provenance
                .iter()
                .find(|p| p.field == field)
                .map(|p| p.provenance.units)
        };
        assert_eq!(unit_for("clockMHz"), Some(UnitKind::Megahertz));
        assert_eq!(unit_for("mem.l1BytesPerCycle"), Some(UnitKind::BytesPerCycle));
        assert_eq!(unit_for("tensor.fmaPerCycleF64"), Some(UnitKind::FmaPerCyclePerSm));
        assert_eq!(unit_for("sync.flagHopPs"), Some(UnitKind::Picoseconds));
        assert_eq!(unit_for("launch.kernelGapPs"), Some(UnitKind::Picoseconds));
        let arch = b300.architecture();
        assert_eq!(arch.legality.portable_max_cluster_ctas, 8);
        assert_eq!(arch.legality.nonportable_max_cluster_ctas, 16);
        assert_eq!(arch.rates.exponentials_per_clock, Some(32.0));
        assert_eq!(unit_for("tensor.fmaPerCycle4K96"), Some(UnitKind::FmaPerCyclePerSm));
        assert_eq!(unit_for("tensor.tcgen05MinCycles"), Some(UnitKind::Cycles));
        assert_eq!(pinned_facts_for("b300").and_then(|p| p.tensor_tcgen05_min_cycles), Some(45));
        assert_eq!(arch.rates.tensor_rates.get("nvfp4_k96"), Some(&49152));
        let sm120 = architecture_for("sm120").unwrap();
        assert_eq!(sm120.rates.tensor_rates.get("nvfp4"), Some(&4096));
    }

    #[test]
    fn driver_must_offer_tensor_memory_and_the_instruction_that_uses_it() {
        let spec = target_by_generation("sm100").unwrap();
        let arch = spec.architecture();
        assert!(arch.tcgen05());
        for missing_issuer in [false, true] {
            let mut advertised = arch.clone();
            if missing_issuer {
                advertised.legality.issuers.retain(|name| name != "tcgen05");
            } else {
                advertised.legality.tmem_columns = None;
            }
            let device = DeviceTarget::from_driver(spec.clone(), advertised, 228 * 1024, (9, 0)).unwrap();
            assert!(device.code.supports_tcgen05());
            assert_eq!(device.architecture.legality.tmem_columns, None);
            assert_eq!(device.architecture.family(), Some("mma.sync"));
        }
    }

    #[test]
    fn unknown_future_capability_never_guesses_consumer_blackwell() {
        for (generation, floor) in [("sm150", (12, 1)), ("sm91", (9, 0))] {
            let mut spec = target_by_generation(generation).unwrap();
            assert!(spec.architecture().multiprocessor.is_none());
            assert!(spec.architecture().rates.tensor_rates.is_empty());
            spec.multiprocessors = NonZeroU32::new(79);
            spec.shared_limit = Some(65_536);
            let probe = crate::online_cal::SiliconProbeReading {
                sku: generation.into(), sm_clock_mhz: 1700.0,
                dram_bytes_per_s: Some(1.25e12), l2_bytes_per_s: Some(4.6e12),
                tensor16_flops_per_s: Some(3.5e14), launch_gap_seconds: Some(2.2e-6),
            };
            let device = DeviceTarget::from_driver(spec, arch_hopper(), 96 * 1024, (9, 0)).unwrap()
                .calibrated(&probe).unwrap();
            assert_eq!(device.spec.bf16_peak(), probe.tensor16_flops_per_s);
            assert_eq!(device.spec.memory_rate(), probe.dram_bytes_per_s);
            assert_eq!(device.spec.launch_seconds(), probe.launch_gap_seconds);
            assert_eq!(device.code.compute_capability(), Some(floor));
            assert!(!device.code.is_arch_accelerated());
            assert_eq!(device.spec.shared_limit, Some(65_536));
            assert!(!device.architecture.wgmma());
            assert_eq!(device.architecture.legality.tmem_columns, None);
            let older = TargetSm::compatible_ptx(capability(generation).unwrap(), (8, 1)).unwrap();
            assert_eq!(older.compute_capability(), Some((8, 9)));
        }
        // A CUDA generation the catalog has no target for is still CUDA, of its capability.
        assert_eq!((capability("sm70"), capability("sm_91a")), (Some((7, 0)), Some((9, 1))));
        assert!(architecture_for("sm87").is_some());
        assert_eq!(family_for("sm87").as_deref(), Some("mma.sync"));
        assert_eq!(family_for("sm90").as_deref(), Some("wgmma"));
        assert_eq!(family_for("sm100").as_deref(), Some("tcgen05"));
        assert_eq!(family_for("sm103").as_deref(), Some("tcgen05"));
        let keys: Vec<String> = catalog_targets().into_iter().map(|(k, _)| k).collect();
        assert_eq!(
            keys,
            vec![
                "sm75", "sm80", "sm86", "sm89", "sm90", "sm100", "sm103", "sm120",
                "v2", "v3", "v4", "v5e", "v5p", "v6e", "tpu7x"
            ]
        );
        assert_eq!(family_for("sm120").as_deref(), Some("mma.sync"));
    }

    #[test]
    fn register_raises_and_shared_budget_match() {
        assert_eq!(SETMAXNREG.below(255), 248);
        assert_eq!(SETMAXNREG.below(256), 256);
        assert_eq!(SETMAXNREG.below(300), 256);
        let v5e = target_by_generation("v5e").unwrap();
        assert_eq!(v5e.shared_budget(), 64 * (1 << 20));
        let h100 = target_by_generation("sm90").unwrap();
        assert_eq!(h100.shared_budget(), 227 * 1024);
        assert!(h100.architecture().rates.l2_shares_reductions);
        assert_eq!(h100.architecture().rates.l2_reduction_bytes_per_clock, Some(11.8));
        assert_eq!(h100.store_latency(), Some((32.5e-9, 15.8e-12)));
        assert_eq!(h100.store_reduce_latency(), Some((36.7e-9, 19.74e-12)));

        let b200 = target_by_generation("sm100").unwrap();
        assert_eq!(b200.architecture().multiprocessor.unwrap().issue_interval, Some(4.6));
        assert_eq!(b200.product_latency(), Some((131.3e-9, 1.042e-9)));
        assert_eq!(b200.copy_latency(), Some((204.1e-9, 4.118e-12)));
        let b300 = target_by_generation("sm103").unwrap();
        assert_eq!(b300.step_seconds(), Some(5.41e-6));
        assert_eq!(b300.barrier_seconds(), Some(63e-9 * b200_to_b300_clock_scale()));
        assert_eq!(b200.tmem_load_latency(), None);
        assert_eq!(b300.tmem_load_latency(), None);
        let mut seeded = b200_clocked();
        seeded.tmem_load = Some((80e-9, 2.5e-12));
        let scale = b200_to_b300_clock_scale();
        assert_eq!(
            scale_clocked_for_b300(&seeded, scale).tmem_load,
            Some((80e-9 * scale, 2.5e-12 * scale))
        );
    }

    #[test]
    fn leaf_bound_provenance_tracks_rtx_clocks_and_b300_gather() {
        let has = |spec: &TargetSpec, field: &str| spec.provenance.iter().any(|p| p.field == field);

        let rtx = target_with_deps_by_generation("sm120").unwrap();
        let mut boost_changed = rtx.spec.clone();
        let mut boost_deps = rtx.provenance_deps.clone();
        boost_changed.clock_hz = Some(2.5e9);
        boost_changed.retain_valid_provenance(&mut boost_deps, &rtx.spec);
        assert!(!has(&boost_changed, "clock_hz"));
        assert!(has(&boost_changed, "clockMHz"));

        let mut loaded_changed = rtx.spec.clone();
        let mut loaded_deps = rtx.provenance_deps.clone();
        loaded_changed
            .measured
            .get_mut(&rtx.spec.device_kind)
            .unwrap()
            .loaded_clock = Some(2.1e9);
        loaded_changed.retain_valid_provenance(&mut loaded_deps, &rtx.spec);
        assert!(has(&loaded_changed, "clock_hz"));
        assert!(!has(&loaded_changed, "clockMHz"));

        let h100 = target_with_deps_by_generation("sm90").unwrap();
        let mut h100_reclocked = h100.spec.clone();
        let mut h100_deps = h100.provenance_deps.clone();
        h100_reclocked.clock_hz = Some(1.7e9);
        h100_reclocked.retain_valid_provenance(&mut h100_deps, &h100.spec);
        assert!(!has(&h100_reclocked, "clock_hz"));
        assert!(has(&h100_reclocked, "clockMHz"));

        let b300 = target_with_deps_by_generation("sm103").unwrap();
        let mut bw_changed = b300.spec.clone();
        let mut bw_deps = b300.provenance_deps.clone();
        bw_changed.memory_bandwidth = Some(7.0e12);
        bw_changed.retain_valid_provenance(&mut bw_deps, &b300.spec);
        assert!(!has(&bw_changed, "mem.dramBytesPerSec"));
        assert!(has(&bw_changed, "mem.dramStreamBytesPerSec"));

        let mut store_only = b300.spec.clone();
        let mut store_deps = b300.provenance_deps.clone();
        store_only
            .clocked
            .get_mut(&b300.spec.device_kind)
            .unwrap()
            .store = Some((1.2e-7, 3.0e-12));
        store_only.retain_valid_provenance(&mut store_deps, &b300.spec);
        assert!(has(&store_only, "clocked.gather"));

        let mut gather_changed = b300.spec.clone();
        let mut gather_deps = b300.provenance_deps.clone();
        gather_changed
            .clocked
            .get_mut(&b300.spec.device_kind)
            .unwrap()
            .gather = Some((1.0e-7, 2.0e-9));
        gather_changed.retain_valid_provenance(&mut gather_deps, &b300.spec);
        assert!(!has(&gather_changed, "clocked.gather"));
        assert!(has(&gather_changed, "clockMHz"));

        // B200 and B300 documented mem.l2Bytes (132,120,576) differ from driver-captured l2_bytes
        // (132,644,864) -> overriding l2_bytes drops driver l2_bytes and keeps CatalogSource
        // mem.l2Bytes.
        let b200 = target_with_deps_by_generation("sm100").unwrap();
        let mut b200_l2 = b200.spec.clone();
        let mut b200_deps = b200.provenance_deps.clone();
        b200_l2.l2_bytes = Some(100_000_000);
        b200_l2.retain_valid_provenance(&mut b200_deps, &b200.spec);
        assert!(!has(&b200_l2, "l2_bytes"));
        assert!(has(&b200_l2, "mem.l2Bytes"));

        let mut b300_l2 = b300.spec.clone();
        let mut b300_l2_deps = b300.provenance_deps.clone();
        b300_l2.l2_bytes = Some(100_000_000);
        b300_l2.retain_valid_provenance(&mut b300_l2_deps, &b300.spec);
        assert!(!has(&b300_l2, "l2_bytes"));
        assert!(has(&b300_l2, "mem.l2Bytes"));
        assert!(has(&b300_l2, "memory"));

        // Custom unrecognized, unresolved, or ambiguous provenance fields are refused when deps
        // are omitted; dotted device keys (e.g. MIG profiles) resolve unambiguously and round-trip.
        assert!(ProvenanceDep::infer_for_custom_field(&b300.spec, "clocked.store").is_ok());
        assert!(ProvenanceDep::infer_for_custom_field(&b300.spec, "unknown.custom_metric").is_err());
        assert!(ProvenanceDep::parse_exact("host_links_entry:").is_err());
        assert!(ProvenanceDep::parse_exact("dense_peaks_entry:99:DevA:bf16").is_err());

        let mig = "NVIDIA A100-SXM4-40GB MIG 1g.5gb";
        let mut mig_spec = b300.spec.clone();
        mig_spec.dense_peaks = peaks_map(&[
            (mig, &[("bf16", 78e12)]),
            ("Other", &[("bf16", 100e12)]),
        ]);
        mig_spec.host_links = named(&[(mig, 32e9), ("Other", 64e9)]);
        let mig_dev = ProvenanceDep::infer_for_custom_field(
            &mig_spec,
            &format!("dense_peaks.{mig}"),
        )
        .unwrap();
        assert_eq!(mig_dev, ProvenanceDep::DensePeaksDevice(mig.to_string()));
        assert_eq!(ProvenanceDep::parse_exact(&mig_dev.as_str()).unwrap(), mig_dev);
        let mig_entry = ProvenanceDep::infer_for_custom_field(
            &mig_spec,
            &format!("dense_peaks.{mig}.bf16"),
        )
        .unwrap();
        assert_eq!(
            mig_entry,
            ProvenanceDep::DensePeaksEntry(mig.to_string(), "bf16".to_string())
        );
        assert_eq!(
            ProvenanceDep::parse_exact(&mig_entry.as_str()).unwrap(),
            mig_entry
        );
        // Unresolved qualified key is rejected instead of silently binding to a nonexistent pair.
        assert!(
            ProvenanceDep::infer_for_custom_field(&mig_spec, "dense_peaks.Missing.bf16").is_err()
        );

        // 1-field B200 `tmem_load` override changes `semantic_key_digest`/`semantic_key`, and
        // `clocked.tmem_load` provenance round-trips and invalidates independently of sibling clocks.
        let mut b200_tmem = b200.spec.clone();
        b200_tmem
            .clocked
            .get_mut(&b200.spec.device_kind)
            .unwrap()
            .tmem_load = Some((9.0e-8, 2.5e-12));
        assert_ne!(b200.spec.semantic_key_digest(), b200_tmem.semantic_key_digest());
        assert_ne!(b200.spec.semantic_key(), b200_tmem.semantic_key());
        let dep = ProvenanceDep::infer_for_custom_field(&b200_tmem, "clocked.tmem_load").unwrap();
        assert_eq!(dep, ProvenanceDep::ClockedTmemLoad);
        assert_eq!(ProvenanceDep::parse_exact(&dep.as_str()).unwrap(), dep);
        let mut tmem_prov_spec = b200_tmem.clone();
        tmem_prov_spec.provenance.push(prov(
            "clocked.tmem_load",
            ProvenanceKind::Measured,
            "NVIDIA B200",
            UnitKind::Seconds,
            "bench",
        ));
        let mut tmem_prov_deps = b200.provenance_deps.clone();
        tmem_prov_deps.push(dep);
        let mut store_only_b200 = tmem_prov_spec.clone();
        let mut store_only_deps = tmem_prov_deps.clone();
        store_only_b200
            .clocked
            .get_mut(&b200.spec.device_kind)
            .unwrap()
            .store = Some((1.2e-7, 3.0e-12));
        store_only_b200.retain_valid_provenance(&mut store_only_deps, &tmem_prov_spec);
        assert!(has(&store_only_b200, "clocked.tmem_load"));
        let mut tmem_changed = tmem_prov_spec.clone();
        let mut tmem_changed_deps = tmem_prov_deps;
        tmem_changed
            .clocked
            .get_mut(&b200.spec.device_kind)
            .unwrap()
            .tmem_load = Some((1.1e-7, 3.0e-12));
        tmem_changed.retain_valid_provenance(&mut tmem_changed_deps, &tmem_prov_spec);
        assert!(!has(&tmem_changed, "clocked.tmem_load"));
    }
}
