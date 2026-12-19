//! Unified hardware target catalog (`TargetCatalog`) with strictly disjoint concerns:
//! 1. `IsaLegality` + `Multiprocessor` (hardware capabilities, portable vs nonportable limits),
//! 2. `ArchitectureRates` + `Control` (per-clock unit throughputs and SASS control costs),
//! 3. `Measured` + `Clocked` + `DeploymentTelemetry` (part-specific telemetry, peaks, host links),
//! 4. Target-qualified `FactProvenance` (native driver captures vs documented vs borrowed rows).

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use crate::{FactsError, Provenance, ProvenanceKind, UnitKind};

pub const CUDA_EXPONENTIALS: f64 = 16.0;
pub const INTEGER_PER_CLOCK: f64 = 64.0;
pub const SHARED_BUDGET: u64 = 99 * 1024;
pub const B200_CLOCKS: f64 = 1965.0 / 2032.0;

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

impl TargetSpec {
    pub fn is_tpu(&self) -> bool {
        is_tpu_kind(&self.device_kind)
    }

    pub fn architecture(&self) -> Architecture {
        architecture_for(&self.generation).unwrap_or_else(Architecture::empty)
    }

    pub fn part_key<'a, T>(&self, map: &'a BTreeMap<String, T>) -> Option<&'a str> {
        map.keys()
            .filter(|prefix| self.device_kind.starts_with(prefix.as_str()))
            .max_by_key(|prefix| prefix.len())
            .map(String::as_str)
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

    pub fn host_link_rate(&self) -> Option<f64> {
        self.part_lookup(&self.host_links).copied()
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

/// Parses CUDA compute capability `(major, minor)` from a generation string (`"sm89"` -> `(8, 9)`).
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

fn rate_map(entries: &[(&str, i64)]) -> BTreeMap<String, i64> {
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
            tensor_rates: rate_map(&[("16bit", 1024)]),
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

fn arch_ampere() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["mma.sync"]),
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: rate_map(&[("16bit", 2048), ("tf32", 1024)]),
            vector_per_clock: Some(128.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            global_reduction_requests_per_clock: Some(3.0 / 16.0),
            whole_reduction_requests_per_clock: Some(0.34),
            ..ArchitectureRates::default()
        },
        multiprocessor: Some(Multiprocessor {
            resident_threads: 2048,
            resident_blocks: 32,
            register_raises: None,
            issue_interval: Some(8.7),
            resident_issue_share: 0.17,
            ..Multiprocessor::default()
        }),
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
            tensor_rates: rate_map(&[("16bit", 1024), ("tf32", 512)]),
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
            tensor_rates: rate_map(&[("16bit", 1024), ("tf32", 512), ("8bit", 2048)]),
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

fn arch_hopper() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["wgmma", "mma.sync"]),
            tma: true,
            dependent_launch: true,
            cluster: 2,
            portable_max_cluster_ctas: 8,
            nonportable_max_cluster_ctas: 16,
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: rate_map(&[("16bit", 4096), ("tf32", 2048), ("8bit", 8192)]),
            vector_per_clock: Some(256.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            global_reduction_requests_per_clock: Some(2.23e9 / (33.2e-3 * 132.0 * 1.83e9)),
            whole_reduction_requests_per_clock: None,
            pair_reduction_requests_per_clock: Some(1.1157e9 / (35.76e6 * 132.0)),
            l2_reduction_bytes_per_clock: Some(11.8),
            l2_shares_reductions: true,
        },
        multiprocessor: Some(Multiprocessor {
            resident_threads: 2048,
            resident_blocks: 32,
            issue_interval: Some(4.6),
            ..Multiprocessor::default()
        }),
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

fn arch_blackwell_base() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["tcgen05", "mma.sync"]),
            tma: true,
            dependent_launch: true,
            tmem_columns: Some(512),
            cluster: 2,
            portable_max_cluster_ctas: 8,
            nonportable_max_cluster_ctas: 16,
            block_scales: true,
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: rate_map(&[("16bit", 8192), ("tf32", 4096), ("8bit", 16384)]),
            vector_per_clock: Some(256.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            ..ArchitectureRates::default()
        },
        multiprocessor: Some(Multiprocessor {
            resident_threads: 2048,
            resident_blocks: 32,
            issue_interval: Some(4.6),
            ..Multiprocessor::default()
        }),
        control: None,
    }
}

fn arch_b200() -> Architecture {
    let mut a = arch_blackwell_base();
    a.rates.tensor_rates.insert("nvfp4".into(), 32768);
    a
}

fn arch_b300() -> Architecture {
    let mut a = arch_b200();
    a.rates.tensor_rates.insert("nvfp4_k96".into(), 49152);
    a.rates.exponentials_per_clock = Some(2.0 * CUDA_EXPONENTIALS);
    a
}

fn arch_blackwell_consumer() -> Architecture {
    Architecture {
        legality: IsaLegality {
            issuers: str_vec(&["mma.sync"]),
            tma: true,
            dependent_launch: true,
            portable_max_cluster_ctas: 8,
            nonportable_max_cluster_ctas: 8,
            ..IsaLegality::default()
        },
        rates: ArchitectureRates {
            tensor_rates: rate_map(&[("16bit", 1024), ("tf32", 512), ("8bit", 2048)]),
            vector_per_clock: Some(256.0),
            exponentials_per_clock: Some(CUDA_EXPONENTIALS),
            integer_per_clock: Some(INTEGER_PER_CLOCK),
            integer_multiply_adds_per_clock: Some(INTEGER_PER_CLOCK),
            global_reduction_requests_per_clock: Some(0.2695),
            whole_reduction_requests_per_clock: Some(0.2192),
            pair_reduction_requests_per_clock: Some(0.2190),
            l2_reduction_bytes_per_clock: Some(7.04),
            l2_shares_reductions: false,
        },
        multiprocessor: Some(Multiprocessor {
            resident_blocks: 24,
            ..Multiprocessor::default()
        }),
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
                tensor_rates: rate_map(&[("16bit", 131072)]),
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
                tensor_rates: rate_map(&[("16bit", 524288)]),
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
                tensor_rates: rate_map(&[("16bit", 2 * 4 * 128 * 128 * 2)]),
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

/// Strict architecture lookup by generation name.
///
/// Explicitly rejects unknown future compute capabilities (returns `None` instead of guessing
/// consumer Blackwell). Every known SM family (`7.5`, `8.0`, `8.6`, `8.7`, `8.9`, `9.0`, `10.0`,
/// `10.3`, `11.0`, `12.0`, `12.1`) and TPU (`v5e`, `v6e`, `v5p`, `tpu7x`) is explicitly enumerated.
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
        (10, 0) => Some(arch_b200()),
        (10, 3) => Some(arch_b300()),
        (11, 0) => Some(arch_blackwell_base()),
        (12, 0) | (12, 1) => Some(arch_blackwell_consumer()),
        _ => None,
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

fn links_map(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
    entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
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

fn generation_for_isa(isa: &str) -> Result<String, FactsError> {
    match isa {
        "sm_75" => Ok("sm75".into()),
        "sm_80" => Ok("sm80".into()),
        "sm_86" => Ok("sm86".into()),
        "sm_89" => Ok("sm89".into()),
        "sm_90a" | "sm_90" => Ok("sm90".into()),
        "sm_100a" | "sm_100" => Ok("sm100".into()),
        "sm_103a" | "sm_103" => Ok("sm103".into()),
        "sm_120a" | "sm_120" => Ok("sm120".into()),
        other => Err(FactsError::UnknownTarget(other.to_string())),
    }
}

fn provenance_from_facts(facts: &crate::nvgpu_lean::NvgpuLeanFacts, subject: &str) -> Vec<FactProvenance> {
    let mut out = Vec::new();
    for row in &facts.rows {
        let units = match row.name.as_str() {
            "clockMHz" => UnitKind::Hertz,
            "sms" | "smsps" | "maxClusterCtas" | "mem.l2Partitions" => UnitKind::Count,
            "smemPerSM" | "smemPerCtaMax" | "mem.l2Bytes" => UnitKind::Bytes,
            "mem.dramBytesPerSec" | "mem.dramStreamBytesPerSec" => UnitKind::BytesPerSecond,
            _ => continue,
        };
        let sku = row
            .measured_on
            .as_deref()
            .unwrap_or(subject)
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
    }
    out
}

fn build_sku_from_pinned_facts(facts: &crate::nvgpu_lean::NvgpuLeanFacts) -> Result<((String, String), TargetSpec), FactsError> {
    let sku = facts.part.to_ascii_lowercase();
    let isa = facts
        .target_isa
        .clone()
        .ok_or_else(|| FactsError::InvalidJson(format!("pinned facts for {sku:?} missing target ISA")))?;
    let generation = generation_for_isa(&isa)?;
    let mut spec = TargetSpec {
        generation,
        device_kind: sku.clone(),
        shared_limit: facts.smem_per_cta_max,
        dense_peaks: BTreeMap::new(),
        aliases: Vec::new(),
        multiprocessors: facts.sms,
        clock_hz: facts.clock_mhz.map(|mhz| mhz * 1e6),
        memory_bandwidth: facts.dram_bytes_per_sec,
        memory: None,
        l2_bytes: facts.l2_bytes,
        l2_partitions: facts.l2_partitions,
        measured: BTreeMap::new(),
        clocked: BTreeMap::new(),
        int8_triton_gemm: false,
        triton_gemm_fusions: false,
        dot_merger: false,
        vmem_rate: None,
        compile_topology: None,
        host_links: BTreeMap::new(),
        provenance: Vec::new(),
    };

    // Apply only separately-sourced deployment/runtime telemetry and documented SKU overlays.
    match sku.as_str() {
        "a100-40" => {
            spec.device_kind = "NVIDIA A100-SXM4-40GB".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA A100", &[("bf16", 312e12)])]);
            spec.memory = Some(40 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = links_map(&[("NVIDIA A100", 32e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA A100-SXM4-40GB".into(),
                Measured {
                    fixed: Some(6.04e-6),
                    bytes_per_second: Some(1.486e12),
                    launch: Some(2.11e-6),
                    handoff: None,
                    loaded_clock: None,
                    l2_bytes_per_second: Some(2.827e12),
                    copy: None,
                    summed_walks: false,
                },
            )]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA A100-SXM4".into(),
                Clocked {
                    step: Some(5.96e-6),
                    kernel_step: Some(225.3e-9),
                    product: None,
                    barrier: None,
                    copy: Some((41.1e-9, 18.22e-12)),
                    mma: None,
                    fence: None,
                    store: None,
                    store_reduce: None,
                    gather: None,
                },
            )]);
        }
        "a100-80" => {
            spec.device_kind = "NVIDIA A100-SXM4-80GB".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA A100", &[("bf16", 312e12)])]);
            spec.memory = Some(80 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = links_map(&[("NVIDIA A100", 32e9)]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA A100-SXM4".into(),
                Clocked {
                    step: Some(5.96e-6),
                    kernel_step: Some(225.3e-9),
                    product: None,
                    barrier: None,
                    copy: Some((41.1e-9, 18.22e-12)),
                    mma: None,
                    fence: None,
                    store: None,
                    store_reduce: None,
                    gather: None,
                },
            )]);
        }
        "h100" => {
            spec.device_kind = "NVIDIA H100 80GB HBM3".into();
            spec.dense_peaks = peaks_map(&[
                ("NVIDIA H100", &[("bf16", 989e12), ("fp8", 1979e12)]),
                ("NVIDIA H100 PCIe", &[("bf16", 756e12), ("fp8", 1513e12)]),
                ("NVIDIA H100 NVL", &[("bf16", 835e12), ("fp8", 1670.5e12)]),
                ("NVIDIA H200", &[("bf16", 989e12), ("fp8", 1979e12)]),
                ("NVIDIA H200 NVL", &[("bf16", 835e12), ("fp8", 1670.5e12)]),
                ("NVIDIA GH200", &[("bf16", 989e12), ("fp8", 1979e12)]),
            ]);
            // Sustained SXM5 datasheet pricing clock & bandwidth override boost clock (1980 MHz).
            spec.clock_hz = Some(1830e6);
            spec.memory_bandwidth = Some(3350e9);
            spec.memory = Some(80 * 1_000_000_000);
            spec.l2_partitions = None;
            spec.dot_merger = true;
            spec.host_links = links_map(&[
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
                        loaded_clock: None,
                        l2_bytes_per_second: None,
                        copy: None,
                        summed_walks: false,
                    },
                ),
                (
                    "NVIDIA H100 PCIe".into(),
                    Measured {
                        fixed: Some(2.11e-6),
                        bytes_per_second: Some(1.980e12),
                        launch: None,
                        handoff: Some(0.695e-6),
                        loaded_clock: None,
                        l2_bytes_per_second: None,
                        copy: None,
                        summed_walks: false,
                    },
                ),
                (
                    "NVIDIA GH200 480GB".into(),
                    Measured {
                        fixed: Some(2.51e-6),
                        bytes_per_second: Some(3.812e12),
                        launch: Some(0.86e-6),
                        handoff: Some(0.71e-6),
                        loaded_clock: Some(1.358e9),
                        l2_bytes_per_second: None,
                        copy: Some((464.5e-9, 5.17e-12)),
                        summed_walks: true,
                    },
                ),
                (
                    "NVIDIA H200".into(),
                    Measured {
                        fixed: Some(2.81e-6),
                        bytes_per_second: Some(4.617e12),
                        launch: None,
                        handoff: None,
                        loaded_clock: None,
                        l2_bytes_per_second: None,
                        copy: None,
                        summed_walks: false,
                    },
                ),
            ]);
            spec.clocked = BTreeMap::from([
                (
                    "NVIDIA H100 80GB HBM3".into(),
                    Clocked {
                        step: Some(4.93e-6),
                        kernel_step: Some(142.7e-9),
                        product: Some((25.6e-9, 1.099e-9)),
                        barrier: Some(62.8e-9),
                        copy: None,
                        mma: Some((0.0, 1.675e-9)),
                        fence: Some((47e-9, 5.2e-12)),
                        store: Some((32.5e-9, 15.8e-12)),
                        store_reduce: Some((36.7e-9, 19.74e-12)),
                        gather: None,
                    },
                ),
                (
                    "NVIDIA GH200 480GB".into(),
                    Clocked {
                        step: Some(3.00e-6),
                        kernel_step: Some(153.7e-9),
                        product: Some((20.6e-9, 1.156e-9)),
                        barrier: Some(85.0e-9),
                        copy: None,
                        mma: None,
                        fence: None,
                        store: None,
                        store_reduce: None,
                        gather: None,
                    },
                ),
            ]);
        }
        "h100-pcie" => {
            spec.device_kind = "NVIDIA H100 PCIe".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA H100 PCIe", &[("bf16", 756e12), ("fp8", 1513e12)])]);
            spec.memory = Some(80 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = links_map(&[("NVIDIA H100 PCIe", 64e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA H100 PCIe".into(),
                Measured {
                    fixed: Some(2.11e-6),
                    bytes_per_second: Some(1.980e12),
                    launch: None,
                    handoff: Some(0.695e-6),
                    loaded_clock: None,
                    l2_bytes_per_second: None,
                    copy: None,
                    summed_walks: false,
                },
            )]);
        }
        "h100-nvl" => {
            spec.device_kind = "NVIDIA H100 NVL".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA H100 NVL", &[("bf16", 835e12), ("fp8", 1670.5e12)])]);
            spec.memory = Some(94 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = links_map(&[("NVIDIA H100 NVL", 64e9)]);
        }
        "h200" => {
            spec.device_kind = "NVIDIA H200".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA H200", &[("bf16", 989e12), ("fp8", 1979e12)])]);
            spec.memory = Some(141 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = links_map(&[("NVIDIA H200", 64e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA H200".into(),
                Measured {
                    fixed: Some(2.81e-6),
                    bytes_per_second: Some(4.617e12),
                    launch: None,
                    handoff: None,
                    loaded_clock: None,
                    l2_bytes_per_second: None,
                    copy: None,
                    summed_walks: false,
                },
            )]);
        }
        "gh200" => {
            spec.device_kind = "NVIDIA GH200 480GB".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA GH200", &[("bf16", 989e12), ("fp8", 1979e12)])]);
            spec.memory = Some(96 * 1_000_000_000);
            spec.dot_merger = true;
            spec.host_links = links_map(&[("NVIDIA GH200", 450e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA GH200 480GB".into(),
                Measured {
                    fixed: Some(2.51e-6),
                    bytes_per_second: Some(3.812e12),
                    launch: Some(0.86e-6),
                    handoff: Some(0.71e-6),
                    loaded_clock: Some(1.358e9),
                    l2_bytes_per_second: None,
                    copy: Some((464.5e-9, 5.17e-12)),
                    summed_walks: true,
                },
            )]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA GH200 480GB".into(),
                Clocked {
                    step: Some(3.00e-6),
                    kernel_step: Some(153.7e-9),
                    product: Some((20.6e-9, 1.156e-9)),
                    barrier: Some(85.0e-9),
                    copy: None,
                    mma: None,
                    fence: None,
                    store: None,
                    store_reduce: None,
                    gather: None,
                },
            )]);
        }
        "b200" => {
            spec.device_kind = "NVIDIA B200".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA B200", &[("bf16", 2.25e15), ("fp8", 4.5e15)])]);
            // Deployment datasheet peak bandwidth & driver-captured L2 bytes.
            spec.memory_bandwidth = Some(8e12);
            spec.memory = Some(180 * 1_000_000_000);
            spec.l2_bytes = Some(132_644_864);
            spec.l2_partitions = None;
            spec.triton_gemm_fusions = true;
            spec.host_links = links_map(&[("NVIDIA B200", 64e9), ("NVIDIA GB200", 450e9)]);
            spec.measured = BTreeMap::from([(
                "NVIDIA B200".into(),
                Measured {
                    fixed: Some(4.29e-6),
                    bytes_per_second: Some(6.593e12),
                    launch: Some(1.20e-6),
                    handoff: Some(0.651e-6),
                    loaded_clock: Some(1.549e9),
                    l2_bytes_per_second: None,
                    copy: None,
                    summed_walks: false,
                },
            )]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA B200".into(),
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
                },
            )]);
        }
        "b300" => {
            spec.device_kind = "NVIDIA B300".into();
            spec.dense_peaks = peaks_map(&[("NVIDIA B300", &[("bf16", 2.25e15), ("fp8", 4.5e15)])]);
            // HGX B300 SXM6 AC native CUDA driver capture overrides B200-borrowed 1965 MHz.
            spec.clock_hz = Some(2032e6);
            spec.memory_bandwidth = Some(7.67232e12);
            spec.memory = Some(287_428_640_768);
            spec.l2_bytes = None;
            spec.l2_partitions = None;
            spec.triton_gemm_fusions = true;
            spec.host_links = links_map(&[("NVIDIA B300", 64e9)]);
            spec.clocked = BTreeMap::from([(
                "NVIDIA B300".into(),
                Clocked {
                    step: Some(5.41e-6),
                    kernel_step: Some(144.0e-9 * B200_CLOCKS),
                    product: Some((131.3e-9 * B200_CLOCKS, 1.042e-9 * B200_CLOCKS)),
                    barrier: Some(63e-9 * B200_CLOCKS),
                    copy: Some((204.1e-9 * B200_CLOCKS, 4.118e-12 * B200_CLOCKS)),
                    mma: Some((0.0, 2.397e-9 * B200_CLOCKS)),
                    fence: Some((82.3e-9 * B200_CLOCKS, 9.50e-12 * B200_CLOCKS)),
                    store: None,
                    store_reduce: None,
                    gather: None,
                },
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
                &[("bf16", 500e12), ("fp8", 1000e12)],
            )]);
            spec.aliases = str_vec(&["gpu:g4", "g4"]);
            spec.clock_hz = Some(2617e6);
            spec.memory = Some(96 * 1_000_000_000);
            spec.l2_partitions = None;
            spec.triton_gemm_fusions = true;
            spec.host_links = links_map(&[("NVIDIA RTX PRO 6000 Blackwell", 64e9)]);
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
                    copy: None,
                    mma: None,
                    fence: None,
                    store: None,
                    store_reduce: None,
                    gather: None,
                },
            )]);
        }
        _ => {}
    }

    spec.provenance = provenance_from_facts(facts, &spec.device_kind);
    if sku == "b300" {
        spec.provenance.push(prov(
            "clock_hz",
            ProvenanceKind::Measured,
            "NVIDIA B300 SXM6 AC",
            UnitKind::Hertz,
            "HGX B300 driver capture override over B200-borrowed 1965 MHz",
        ));
        spec.provenance.push(prov(
            "memory",
            ProvenanceKind::Measured,
            "NVIDIA B300 SXM6 AC",
            UnitKind::Bytes,
            "HGX B300 driver capture",
        ));
    } else if sku == "h100" {
        spec.provenance.push(prov(
            "clock_hz",
            ProvenanceKind::Documented,
            "NVIDIA H100 80GB HBM3",
            UnitKind::Hertz,
            "NVIDIA H100 SXM5 sustained datasheet override over boost 1980 MHz",
        ));
    } else if sku == "rtxpro6000" {
        spec.provenance.push(prov(
            "clock_hz",
            ProvenanceKind::Documented,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            UnitKind::Hertz,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition datasheet boost clock (2617 MHz); under-load measured clock (2377 MHz) retained in loaded_clock",
        ));
    }

    Ok(((sku, isa), spec))
}

/// Single target-qualified catalog keyed by `(sku_id, isa)`.
///
/// Covered NVIDIA SKUs (`a100-40`, `a100-80`, `h100`, `h100-pcie`, `h100-nvl`, `h200`, `gh200`,
/// `b200`, `b300`, `rtxpro6000`) load their factual hardware specs directly from
/// `PINNED_SKU_FACTS_JSON` through `nvgpu_lean::parse_pinned_sku_facts_bundle`, layered with
/// separately sourced runtime/deployment overrides; non-covered SKUs (`t4`, `a10`, `l4`, TPUs)
/// live beside them in the same map with explicit provenance.
pub fn catalog_skus() -> BTreeMap<(String, String), TargetSpec> {
    let mut map: BTreeMap<(String, String), TargetSpec> = BTreeMap::new();
    let pinned = crate::nvgpu_lean::parse_pinned_sku_facts_bundle(PINNED_SKU_FACTS_JSON)
        .expect("embedded pinned_sku_facts.json must be valid");
    for doc in &pinned {
        let (key, spec) =
            build_sku_from_pinned_facts(doc).expect("pinned SKU facts must build cleanly");
        map.insert(key, spec);
    }

    let uncovered: Vec<((&str, &str), TargetSpec)> = vec![
        (
            ("t4", "sm_75"),
            TargetSpec {
                generation: "sm75".into(),
                device_kind: "Tesla T4".into(),
                shared_limit: Some(64 * 1024),
                dense_peaks: peaks_map(&[("Tesla T4", &[]), ("NVIDIA Tesla T4", &[])]),
                aliases: str_vec(&["gpu:t4", "t4"]),
                multiprocessors: NonZeroU32::new(40),
                clock_hz: Some(1590e6),
                memory_bandwidth: Some(320e9),
                memory: Some(16 * 1_000_000_000),
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::new(),
                int8_triton_gemm: false,
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: None,
                host_links: links_map(&[("Tesla T4", 16e9), ("NVIDIA Tesla T4", 16e9)]),
                provenance: vec![
                    prov("clock_hz", ProvenanceKind::Documented, "Tesla T4", UnitKind::Hertz, "NVIDIA T4 datasheet"),
                    prov("memory_bandwidth", ProvenanceKind::Documented, "Tesla T4", UnitKind::BytesPerSecond, "NVIDIA T4 datasheet"),
                ],
            },
        ),
        (
            ("a10", "sm_86"),
            TargetSpec {
                generation: "sm86".into(),
                device_kind: "NVIDIA A10".into(),
                shared_limit: Some(99 * 1024),
                dense_peaks: peaks_map(&[
                    ("NVIDIA A10", &[]),
                    ("NVIDIA GeForce RTX 3090", &[("bf16", 71e12)]),
                    ("NVIDIA RTX A6000", &[("bf16", 154.8e12)]),
                ]),
                aliases: Vec::new(),
                multiprocessors: NonZeroU32::new(72),
                clock_hz: Some(1695e6),
                memory_bandwidth: Some(600e9),
                memory: Some(24 * 1_000_000_000),
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::new(),
                int8_triton_gemm: false,
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: None,
                host_links: links_map(&[
                    ("NVIDIA A10", 32e9),
                    ("NVIDIA GeForce RTX 3090", 32e9),
                    ("NVIDIA RTX A6000", 32e9),
                ]),
                provenance: vec![prov(
                    "clock_hz",
                    ProvenanceKind::Documented,
                    "NVIDIA A10",
                    UnitKind::Hertz,
                    "NVIDIA A10 datasheet",
                )],
            },
        ),
        (
            ("l4", "sm_89"),
            TargetSpec {
                generation: "sm89".into(),
                device_kind: "NVIDIA L4".into(),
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
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::new(),
                int8_triton_gemm: false,
                triton_gemm_fusions: false,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: None,
                host_links: links_map(&[("NVIDIA L4", 32e9), ("NVIDIA GeForce RTX 4080", 32e9)]),
                provenance: vec![prov(
                    "clock_hz",
                    ProvenanceKind::Documented,
                    "NVIDIA L4",
                    UnitKind::Hertz,
                    "NVIDIA L4 datasheet",
                )],
            },
        ),
        (
            ("v2", "v2"),
            TargetSpec {
                generation: "v2".into(),
                device_kind: "TPU v2".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[("TPU v2", &[("bf16", 22.5e12)])]),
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
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: None,
                host_links: BTreeMap::new(),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v2", UnitKind::OpsPerSecond, "Google TPU docs")],
            },
        ),
        (
            ("v3", "v3"),
            TargetSpec {
                generation: "v3".into(),
                device_kind: "TPU v3".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[("TPU v3", &[("bf16", 61.5e12)])]),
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
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: None,
                host_links: BTreeMap::new(),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v3", UnitKind::OpsPerSecond, "Google TPU docs")],
            },
        ),
        (
            ("v4", "v4"),
            TargetSpec {
                generation: "v4".into(),
                device_kind: "TPU v4".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[("TPU v4", &[("bf16", 275e12)])]),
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
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: None,
                host_links: BTreeMap::new(),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v4", UnitKind::OpsPerSecond, "Google TPU docs")],
            },
        ),
        (
            ("v5e", "v5e"),
            TargetSpec {
                generation: "v5e".into(),
                device_kind: "TPU v5 lite".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[("TPU v5 lite", &[("bf16", 197e12)])]),
                aliases: Vec::new(),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: Some(197e12 / 131072.0),
                memory_bandwidth: Some(800.0 * ((1u64 << 30) as f64)),
                memory: None,
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::from([(
                    "TPU v5 lite".into(),
                    Clocked {
                        step: Some(1.77e-6 / 2.0),
                        kernel_step: Some(133.8e-9),
                        ..Clocked::default()
                    },
                )]),
                int8_triton_gemm: false,
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: Some(6.5e12),
                compile_topology: Some("v5e:2x2".into()),
                host_links: BTreeMap::new(),
                provenance: vec![
                    prov("dense_peaks", ProvenanceKind::Documented, "TPU v5 lite", UnitKind::OpsPerSecond, "Google TPU v5e docs"),
                    prov("vmem_rate", ProvenanceKind::Measured, "TPU v5 lite", UnitKind::BytesPerSecond, "Pallas VMEM probe"),
                ],
            },
        ),
        (
            ("v5p", "v5p"),
            TargetSpec {
                generation: "v5p".into(),
                device_kind: "TPU v5".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[
                    ("TPU v5", &[("bf16", 459e12)]),
                    ("TPU v5p", &[("bf16", 459e12)]),
                ]),
                aliases: Vec::new(),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: Some(459e12 / (2.0 * 4.0 * 128.0 * 128.0 * 2.0)),
                memory_bandwidth: Some(2765e9),
                memory: None,
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::new(),
                int8_triton_gemm: false,
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: Some("v5p:2x2x1".into()),
                host_links: BTreeMap::new(),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU v5p", UnitKind::OpsPerSecond, "Google TPU v5p docs")],
            },
        ),
        (
            ("v6e", "v6e"),
            TargetSpec {
                generation: "v6e".into(),
                device_kind: "TPU v6 lite".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[("TPU v6 lite", &[("bf16", 918e12)])]),
                aliases: Vec::new(),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: Some(918e12 / 524288.0),
                memory_bandwidth: Some(1638e9),
                memory: None,
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::from([(
                    "TPU v6 lite".into(),
                    Clocked {
                        step: Some(2.45e-6 / 2.0),
                        kernel_step: Some(141.1e-9),
                        ..Clocked::default()
                    },
                )]),
                int8_triton_gemm: false,
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: Some(1.5e13),
                compile_topology: Some("v6e:2x2".into()),
                host_links: links_map(&[("TPU v6 lite", 32e9)]),
                provenance: vec![
                    prov("dense_peaks", ProvenanceKind::Documented, "TPU v6 lite", UnitKind::OpsPerSecond, "Google TPU v6e docs"),
                    prov("vmem_rate", ProvenanceKind::Measured, "TPU v6 lite", UnitKind::BytesPerSecond, "Pallas VMEM probe"),
                ],
            },
        ),
        (
            ("tpu7x", "tpu7x"),
            TargetSpec {
                generation: "tpu7x".into(),
                device_kind: "TPU7x".into(),
                shared_limit: None,
                dense_peaks: peaks_map(&[(
                    "TPU7x",
                    &[("bf16", 2307e12 / 2.0), ("fp8", 4614e12 / 2.0)],
                )]),
                aliases: Vec::new(),
                multiprocessors: NonZeroU32::new(1),
                clock_hz: None,
                memory_bandwidth: Some(7380e9 / 2.0),
                memory: None,
                l2_bytes: None,
                l2_partitions: None,
                measured: BTreeMap::new(),
                clocked: BTreeMap::new(),
                int8_triton_gemm: false,
                triton_gemm_fusions: true,
                dot_merger: false,
                vmem_rate: None,
                compile_topology: Some("tpu7x:2x2x1".into()),
                host_links: BTreeMap::new(),
                provenance: vec![prov("dense_peaks", ProvenanceKind::Documented, "TPU7x", UnitKind::OpsPerSecond, "Google TPU7x docs")],
            },
        ),
    ];
    for ((sku, isa), spec) in uncovered {
        map.insert((sku.to_string(), isa.to_string()), spec);
    }
    map
}

/// Looks up one target strictly by `(sku_id, isa)` without cross-SKU or `sm_90 -> sm_90a` promotion.
pub fn target_by_sku(sku_id: &str, isa: &str) -> Result<TargetSpec, FactsError> {
    let key = (sku_id.to_ascii_lowercase(), isa.to_string());
    catalog_skus()
        .remove(&key)
        .ok_or_else(|| FactsError::UnknownTarget(format!("{sku_id}@{isa}")))
}

/// Returns the generation-indexed view of the unified SKU catalog consumed by `targets.TARGETS`
/// in canonical insertion order (`sm75`, `sm80`, `sm86`, `sm89`, `sm90`, `sm100`, `sm103`,
/// `sm120`, `v2`, `v3`, `v4`, `v5e`, `v5p`, `v6e`, `tpu7x`).
pub fn catalog_targets() -> Vec<(String, TargetSpec)> {
    let skus = catalog_skus();
    let defaults: &[(&str, &str, &str)] = &[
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
    let mut out = Vec::with_capacity(defaults.len());
    for &(generation, sku, isa) in defaults {
        let mut spec = skus
            .get(&(sku.to_string(), isa.to_string()))
            .expect("default catalog SKU must exist")
            .clone();
        if generation == "sm80" {
            // Preserve the default `sm80` generation descriptor & aliases (`a100`).
            spec.device_kind = "NVIDIA A100-SXM4-80GB".into();
            spec.aliases = str_vec(&["gpu:a100", "a100"]);
        }
        out.push((generation.to_string(), spec));
    }
    out
}

pub fn target_by_generation(generation: &str) -> Result<TargetSpec, FactsError> {
    catalog_targets()
        .into_iter()
        .find(|(gen_key, _)| gen_key == generation)
        .map(|(_, spec)| spec)
        .ok_or_else(|| FactsError::UnknownTarget(generation.to_string()))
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
        let arch = b300.architecture();
        assert_eq!(arch.legality.portable_max_cluster_ctas, 8);
        assert_eq!(arch.legality.nonportable_max_cluster_ctas, 16);
        assert_eq!(arch.rates.exponentials_per_clock, Some(32.0));
        assert_eq!(arch.rates.tensor_rates.get("nvfp4_k96"), Some(&49152));
    }

    #[test]
    fn unknown_future_capability_never_guesses_consumer_blackwell() {
        assert!(architecture_for("sm150").is_none());
        assert!(architecture_for("sm91").is_none());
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
        assert_eq!(b300.barrier_seconds(), Some(63e-9 * B200_CLOCKS));
    }
}
