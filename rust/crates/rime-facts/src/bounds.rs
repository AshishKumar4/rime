//! Unified exact roofline/chain lower-bound algebra (aligned with `nvgpu-lean` `NV.Bounds`) and
//! regularized probabilistic residual calibration (`(mu_seconds, sigma_seconds)`).
//!
//! Hardware capacities come from `NvgpuLeanFacts`.
//! Rational rate arithmetic uses exact `u128` GCD reduction so
//! `ExactRate::per_second` preserves `units * (clock_mhz * 1_000_000) == units_per_sec * cycles`.

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::calibrator_bytes::{self, Fitted, Row};
use crate::catalog::pinned_facts_for;
use crate::gbdt::{GbdtConfig, GbdtEnsemble};
use crate::nvgpu_lean::NvgpuLeanFacts;
use crate::FactsError;

/// Error returned by exact roofline/chain bounds or residual calibration.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BoundsError {
    #[error(transparent)]
    Facts(#[from] FactsError),
    #[error("invalid bounds or residual model: {0}")]
    InvalidModel(String),
}

/// Exact ceiling division `ceil(a / b)` without overflow on `a + b - 1`.
#[inline]
pub const fn cdiv(a: u128, b: u128) -> u128 {
    if a == 0 || b == 0 {
        0
    } else {
        (a - 1) / b + 1
    }
}

/// Exact greatest common divisor over `u128`.
#[inline]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact rational throughput rate: `units` served per `cycles` SM cycles (`NV.Core.Rate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExactRate {
    pub units: u128,
    pub cycles: u128,
}

impl ExactRate {
    /// Constructs a reduced rational rate, rejecting zero cycle denominators.
    pub fn new(units: u128, cycles: u128) -> Result<Self, FactsError> {
        if cycles == 0 {
            return Err(FactsError::InvalidRate { rate: "cycles" });
        }
        if units == 0 {
            return Ok(Self {
                units: 0,
                cycles: 1,
            });
        }
        let g = gcd_u128(units, cycles);
        Ok(Self {
            units: units / g,
            cycles: cycles / g,
        })
    }

    /// Converts `units` per cycle at `ref_mhz` into an exact rate per SM cycle at `clock_mhz`
    /// (`NV.Core.Rate.atClock`).
    pub fn at_clock(units: u128, ref_mhz: u128, clock_mhz: u128) -> Result<Self, FactsError> {
        if clock_mhz == 0 {
            return Err(FactsError::InvalidRate { rate: "clock_mhz" });
        }
        let num = units
            .checked_mul(ref_mhz)
            .ok_or(FactsError::UnrepresentableRate { rate: "at_clock" })?;
        Self::new(num, clock_mhz)
    }

    /// Converts a per-second rate and SM clock (MHz) into an exact reduced per-cycle rate
    /// (`NV.Core.Rate.perSecond`). Preserves `rate.units * (clock_mhz * 1_000_000) == units_per_sec * rate.cycles`.
    pub fn per_second(units_per_sec: u128, clock_mhz: u128) -> Result<Self, FactsError> {
        if clock_mhz == 0 {
            return Err(FactsError::InvalidRate { rate: "clock_mhz" });
        }
        let denom = clock_mhz
            .checked_mul(1_000_000)
            .ok_or(FactsError::UnrepresentableRate { rate: "clock_hz" })?;
        Self::new(units_per_sec, denom)
    }

    /// Floating-point units served per SM cycle.
    pub fn per_cycle_f64(self) -> f64 {
        self.units as f64 / self.cycles as f64
    }
}

/// `instances` parallel copies of a resource, each serving at `rate` (`NV.Bounds.Capacity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Capacity {
    pub instances: u128,
    pub rate: ExactRate,
}

impl Capacity {
    /// Fewest SM cycles required to move `work` units (`NV.Bounds.Capacity.minCycles`).
    pub fn min_cycles(self, work: u128) -> Result<u128, FactsError> {
        if work == 0 {
            return Ok(0);
        }
        let denom = self
            .instances
            .checked_mul(self.rate.units)
            .filter(|&d| d > 0)
            .ok_or(FactsError::InvalidRate { rate: "capacity" })?;
        let num = work
            .checked_mul(self.rate.cycles)
            .ok_or(FactsError::UnrepresentableRate { rate: "work" })?;
        Ok(cdiv(num, denom))
    }

    /// Aggregate floating-point units per SM cycle across all `instances`.
    pub fn aggregate_per_cycle_f64(self) -> f64 {
        self.instances as f64 * self.rate.per_cycle_f64()
    }
}

/// Fewest SM cycles for `instances` pipe copies of interval `interval` to issue `count` requests
/// (`NV.Bounds.pipeCycles`).
pub fn pipe_cycles(instances: u128, interval: u128, count: u128) -> Result<u128, FactsError> {
    if count == 0 {
        return Ok(0);
    }
    if instances == 0 || interval == 0 {
        return Err(FactsError::InvalidRate { rate: "pipe" });
    }
    let per_copy = cdiv(count, instances);
    (per_copy - 1)
        .checked_mul(interval)
        .and_then(|v| v.checked_add(1))
        .ok_or(FactsError::UnrepresentableRate { rate: "pipe" })
}

/// Named rated hardware resource (`NV.Bounds.Resource`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatedResource {
    pub name: String,
    pub unit: String,
    pub capacity: Capacity,
}

/// Named pipe-like hardware resource (`NV.Bounds.PipeResource`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeResource {
    pub name: String,
    pub unit: String,
    pub instances: u128,
    pub interval: u128,
}

impl PipeResource {
    pub fn min_cycles(&self, count: u128) -> Result<u128, FactsError> {
        pipe_cycles(self.instances, self.interval, count)
    }
}

/// One instruction node in a fixed straight-line dependence/resource stream (`NV.Bounds.Node`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamNode {
    /// Predecessor instruction indices with minimum issue-to-issue latency in cycles.
    pub preds: Vec<(usize, u128)>,
    /// Cycles from this instruction's issue until its result/effect is complete.
    pub done: u128,
    /// `(resource_id, hold_cycles)` entries held by this instruction.
    pub uses: Vec<(u32, u128)>,
}

/// Fixed instruction stream (`NV.Bounds.Stream`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Stream {
    pub nodes: Vec<StreamNode>,
}

impl Stream {
    /// Earliest cycle each instruction can issue respecting predecessor edges (`NV.Bounds.Stream.depths`).
    pub fn depths(&self) -> Vec<u128> {
        let mut d: Vec<u128> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut earliest = 0u128;
            for &(pred_idx, lat) in &node.preds {
                if pred_idx < d.len() {
                    earliest = earliest.max(d[pred_idx].saturating_add(lat));
                }
            }
            d.push(earliest);
        }
        d
    }

    /// Critical-path completion cycle following dependences alone (`NV.Bounds.Stream.critical`).
    pub fn critical(&self) -> u128 {
        let d = self.depths();
        self.nodes
            .iter()
            .enumerate()
            .fold(0u128, |best, (j, node)| {
                best.max(d[j].saturating_add(node.done))
            })
    }

    /// Total cycles of work the stream places on `resource_id` (`NV.Bounds.Stream.load`).
    pub fn load(&self, resource_id: u32) -> u128 {
        self.nodes.iter().fold(0u128, |acc, node| {
            let node_cost = node
                .uses
                .iter()
                .filter(|&&(r, _)| r == resource_id)
                .fold(0u128, |s, &(_, c)| s.saturating_add(c));
            acc.saturating_add(node_cost)
        })
    }

    /// Lower bound over any valid schedule respecting dependences and chained service of `resources`
    /// (`NV.Bounds.Stream.bound`).
    pub fn bound(&self, resources: &[u32]) -> u128 {
        let max_load = resources
            .iter()
            .fold(0u128, |best, &r| best.max(self.load(r)));
        self.critical().max(max_load)
    }
}

/// Composable lower-bound demand algebra (`NV.Bounds.Demand`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Demand {
    Rate(Capacity, u128),
    Pipe {
        instances: u128,
        interval: u128,
        count: u128,
    },
    Stream {
        stream: Stream,
        resources: Vec<u32>,
    },
    Chain(Vec<u128>),
    Seq(Box<Demand>, Box<Demand>),
    Both(Box<Demand>, Box<Demand>),
}

impl Demand {
    /// Exact cycle lower bound (`NV.Bounds.Demand.cycles`).
    pub fn cycles(&self) -> Result<u128, FactsError> {
        match self {
            Self::Rate(cap, work) => cap.min_cycles(*work),
            Self::Pipe {
                instances,
                interval,
                count,
            } => pipe_cycles(*instances, *interval, *count),
            Self::Stream { stream, resources } => Ok(stream.bound(resources)),
            Self::Chain(lats) => Ok(lats.iter().copied().fold(0u128, u128::saturating_add)),
            Self::Seq(a, b) => Ok(a.cycles()?.saturating_add(b.cycles()?)),
            Self::Both(a, b) => Ok(a.cycles()?.max(b.cycles()?)),
        }
    }
}

/// One named resource term inside a `Bound` (`NV.Bounds.Term`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundTerm {
    pub resource: String,
    pub unit: String,
    pub demand: Demand,
}

/// Multi-resource roofline/chain lower bound (`NV.Bounds.Bound`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bound {
    pub spec: String,
    pub gpu: String,
    pub terms: Vec<BoundTerm>,
}

impl Bound {
    /// Largest lower bound across all terms (`NV.Bounds.Bound.cycles`).
    pub fn cycles(&self) -> Result<u128, FactsError> {
        let mut best = 0u128;
        for term in &self.terms {
            best = best.max(term.demand.cycles()?);
        }
        Ok(best)
    }

    /// Binding resource term and its cycle bound (`NV.Bounds.Bound.binding`).
    pub fn binding(&self) -> Result<Option<(&BoundTerm, u128)>, FactsError> {
        let mut best: Option<(&BoundTerm, u128)> = None;
        for term in &self.terms {
            let cyc = term.demand.cycles()?;
            if best.is_none_or(|(_, prev)| cyc > prev) {
                best = Some((term, cyc));
            }
        }
        Ok(best)
    }
}

/// Workload counts fed into `SkuBounds::roofline_bound`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorkloadDemands {
    pub dram_bytes: u128,
    pub l2_bytes: u128,
    pub l1_bytes: u128,
    pub sm_in_bytes: u128,
    pub tma_bytes: u128,
    pub macs_16: u128,
    pub macs_tf32: u128,
    pub macs_8: u128,
    pub macs_4: u128,
    pub macs_4_k96: u128,
    pub macs_f64: u128,
    pub issued_warps: u128,
    pub pipe_warps: BTreeMap<String, u128>,
    pub chain_latencies: Vec<u128>,
}

/// Exact hardware resource capacities and execution pipes derived directly from `NvgpuLeanFacts`
/// (`NV.Bounds.Part`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkuBounds {
    pub sku: String,
    pub sms: u32,
    pub smsps: u32,
    pub clock_mhz: u64,
    pub dram: Option<RatedResource>,
    pub dram_stream: Option<RatedResource>,
    pub l2: Option<RatedResource>,
    pub l1: Option<RatedResource>,
    pub sm_in: Option<RatedResource>,
    pub tma_issue: Option<RatedResource>,
    pub tensor_macs_16: Option<RatedResource>,
    pub tensor_macs_tf32: Option<RatedResource>,
    pub tensor_macs_8: Option<RatedResource>,
    pub tensor_macs_4: Option<RatedResource>,
    pub tensor_macs_4_k96: Option<RatedResource>,
    pub tensor_macs_f64: Option<RatedResource>,
    pub issue: PipeResource,
    pub pipes: BTreeMap<String, PipeResource>,
}

fn round_positive_u128(v: Option<f64>) -> Option<u128> {
    v.filter(|x| x.is_finite() && *x > 0.0)
        .map(|x| x.round() as u128)
        .filter(|&x| x > 0)
}

fn positive_i64_u128(v: Option<i64>) -> Option<u128> {
    v.filter(|&x| x > 0).map(|x| x as u128)
}

pub(crate) fn sku_core_geometry(facts: &NvgpuLeanFacts) -> Result<(u32, u32, u64), BoundsError> {
    let sms = facts
        .sms
        .map(std::num::NonZeroU32::get)
        .ok_or_else(|| BoundsError::InvalidModel(format!("facts for {:?} missing sms", facts.part)))?;
    let smsps = facts
        .smsps
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| BoundsError::InvalidModel(format!("facts for {:?} missing smsps", facts.part)))?;
    let clock_mhz = facts
        .clock_mhz
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.round() as u64)
        .filter(|&v| v > 0)
        .ok_or_else(|| BoundsError::InvalidModel(format!("facts for {:?} missing clockMHz", facts.part)))?;
    Ok((sms, smsps, clock_mhz))
}

impl SkuBounds {
    /// Constructs exact `NV.Bounds` capacities directly from parsed `nvgpu-lean` facts.
    pub fn from_facts(facts: &NvgpuLeanFacts) -> Result<Self, BoundsError> {
        let (sms, smsps, clock_mhz) = sku_core_geometry(facts)?;

        let clock_u = u128::from(clock_mhz);
        let sms_u = u128::from(sms);
        let subpartitions = sms_u * u128::from(smsps);

        let dram = round_positive_u128(facts.dram_bytes_per_sec)
            .map(|bps| {
                Ok::<_, FactsError>(RatedResource {
                    name: "DRAM".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: 1,
                        rate: ExactRate::per_second(bps, clock_u)?,
                    },
                })
            })
            .transpose()?;

        let dram_stream = round_positive_u128(facts.dram_stream_bytes_per_sec)
            .map(|bps| {
                Ok::<_, FactsError>(RatedResource {
                    name: "DRAM stream".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: 1,
                        rate: ExactRate::per_second(bps, clock_u)?,
                    },
                })
            })
            .transpose()?;

        let l2 = if let Some((instances, units, cycles)) = facts.l2_resource {
            Some(RatedResource {
                name: "L2 slices".into(),
                unit: "bytes".into(),
                capacity: Capacity {
                    instances: u128::from(instances),
                    rate: ExactRate::new(u128::from(units), u128::from(cycles))?,
                },
            })
        } else {
            positive_i64_u128(facts.l2_slices)
                .zip(positive_i64_u128(facts.l2_slice_bytes_per_cycle))
                .map(|(slices, bpc)| RatedResource {
                    name: "L2 slices".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: slices,
                        rate: ExactRate {
                            units: bpc,
                            cycles: 1,
                        },
                    },
                })
        };

        let l1 = positive_i64_u128(facts.l1_bytes_per_cycle).map(|bpc| RatedResource {
            name: "L1/shared data".into(),
            unit: "bytes".into(),
            capacity: Capacity {
                instances: sms_u,
                rate: ExactRate {
                    units: bpc,
                    cycles: 1,
                },
            },
        });

        let sm_in = positive_i64_u128(facts.xbar_bytes_per_cycle).map(|bpc| RatedResource {
            name: "SM inbound (crossbar)".into(),
            unit: "bytes".into(),
            capacity: Capacity {
                instances: sms_u,
                rate: ExactRate {
                    units: bpc,
                    cycles: 1,
                },
            },
        });

        let tma_issue = round_positive_u128(facts.tma_issue_bytes_per_sec)
            .map(|bps| {
                Ok::<_, FactsError>(RatedResource {
                    name: "TMA issue".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: sms_u,
                        rate: ExactRate::per_second(bps, clock_u)?,
                    },
                })
            })
            .transpose()?;

        let mac_res = |label: &str, fma_per_sm: Option<i64>| -> Option<RatedResource> {
            positive_i64_u128(fma_per_sm).map(|fma| RatedResource {
                name: format!("tensor MACs ({label})"),
                unit: "multiply-adds".into(),
                capacity: Capacity {
                    instances: sms_u,
                    rate: ExactRate {
                        units: fma,
                        cycles: 1,
                    },
                },
            })
        };

        let (fp4, k96) = facts.packed_rates();

        let issue = PipeResource {
            name: "issue".into(),
            unit: "warp instructions".into(),
            instances: subpartitions,
            interval: 1,
        };

        let pipes = facts
            .pipes
            .iter()
            .map(|(opcode, spec)| {
                (
                    opcode.clone(),
                    PipeResource {
                        name: format!("{opcode} pipe"),
                        unit: format!("{opcode} warp instructions"),
                        instances: subpartitions,
                        interval: u128::from(spec.interval),
                    },
                )
            })
            .collect();

        Ok(Self {
            sku: facts.part.clone(),
            sms,
            smsps,
            clock_mhz,
            dram,
            dram_stream,
            l2,
            l1,
            sm_in,
            tma_issue,
            tensor_macs_16: mac_res("16bit", facts.tensor_fma_per_cycle_16),
            tensor_macs_tf32: mac_res("tf32", facts.tensor_fma_per_cycle_tf32),
            tensor_macs_8: mac_res("8bit", facts.tensor_fma_per_cycle_8),
            tensor_macs_4: mac_res("nvfp4", fp4),
            tensor_macs_4_k96: mac_res("nvfp4_k96", k96),
            tensor_macs_f64: mac_res("f64", facts.tensor_fma_per_cycle_f64),
            issue,
            pipes,
        })
    }

    /// Loads exact bounds directly from the pinned `nvgpu-lean` SKU facts bundle.
    pub fn for_sku(sku: &str) -> Result<Self, BoundsError> {
        let facts =
            pinned_facts_for(sku).ok_or_else(|| FactsError::UnknownTarget(sku.to_string()))?;
        Self::from_facts(facts)
    }

    /// Converts SM cycles to seconds at the SKU's clock frequency.
    pub fn cycles_to_seconds(&self, cycles: u128) -> f64 {
        cycles as f64 / (self.clock_mhz as f64 * 1e6)
    }

    /// Evaluates a workload's multi-resource lower bound (`Bound`).
    pub fn roofline_bound(&self, spec: &str, workload: &WorkloadDemands) -> Result<Bound, BoundsError> {
        let mut terms = Vec::new();
        let mut push_rated = |res: Option<&RatedResource>, work: u128, label: &str| -> Result<(), BoundsError> {
            if work == 0 {
                return Ok(());
            }
            let r = res.ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} has no {label} resource", self.sku))
            })?;
            terms.push(BoundTerm {
                resource: r.name.clone(),
                unit: r.unit.clone(),
                demand: Demand::Rate(r.capacity, work),
            });
            Ok(())
        };

        push_rated(self.dram.as_ref(), workload.dram_bytes, "DRAM")?;
        push_rated(self.l2.as_ref(), workload.l2_bytes, "L2")?;
        push_rated(self.l1.as_ref(), workload.l1_bytes, "L1/shared")?;
        push_rated(self.sm_in.as_ref(), workload.sm_in_bytes, "SM inbound")?;
        push_rated(self.tma_issue.as_ref(), workload.tma_bytes, "TMA issue")?;
        push_rated(self.tensor_macs_16.as_ref(), workload.macs_16, "16-bit tensor")?;
        push_rated(self.tensor_macs_tf32.as_ref(), workload.macs_tf32, "TF32 tensor")?;
        push_rated(self.tensor_macs_8.as_ref(), workload.macs_8, "FP8 tensor")?;
        push_rated(self.tensor_macs_4.as_ref(), workload.macs_4, "FP4 tensor")?;
        push_rated(self.tensor_macs_4_k96.as_ref(), workload.macs_4_k96, "FP4 K96 tensor")?;
        push_rated(self.tensor_macs_f64.as_ref(), workload.macs_f64, "FP64 tensor")?;

        if workload.issued_warps > 0 {
            terms.push(BoundTerm {
                resource: self.issue.name.clone(),
                unit: self.issue.unit.clone(),
                demand: Demand::Pipe {
                    instances: self.issue.instances,
                    interval: self.issue.interval,
                    count: workload.issued_warps,
                },
            });
        }
        for (op, &count) in &workload.pipe_warps {
            if count == 0 {
                continue;
            }
            let pipe = self.pipes.get(op).ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} has no pipe fact for opcode {op:?}", self.sku))
            })?;
            terms.push(BoundTerm {
                resource: pipe.name.clone(),
                unit: pipe.unit.clone(),
                demand: Demand::Pipe {
                    instances: pipe.instances,
                    interval: pipe.interval,
                    count,
                },
            });
        }
        if !workload.chain_latencies.is_empty() {
            terms.push(BoundTerm {
                resource: "dependent-latency chain".into(),
                unit: "cycles".into(),
                demand: Demand::Chain(workload.chain_latencies.clone()),
            });
        }

        Ok(Bound {
            spec: spec.to_string(),
            gpu: self.sku.clone(),
            terms,
        })
    }
}

/// Probabilistic runtime estimate combining physics time with a hierarchical empirical-Bayes
/// log-space residual distribution `log(t) ~ N(log_mu, log_sigma^2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualEstimate {
    pub physics_seconds: f64,
    pub mu_seconds: f64,
    pub sigma_seconds: f64,
    pub log_mu: f64,
    pub log_sigma: f64,
}

impl ResidualEstimate {
    /// Constructs a validated lognormal runtime estimate from `(physics_seconds, log_mu, log_sigma)`.
    pub fn from_lognormal(
        physics_seconds: f64,
        log_mu: f64,
        log_sigma: f64,
    ) -> Result<Self, BoundsError> {
        if !physics_seconds.is_finite()
            || physics_seconds <= 0.0
            || !log_mu.is_finite()
            || !log_sigma.is_finite()
            || log_sigma < 0.0
        {
            return Err(BoundsError::InvalidModel(
                "ResidualEstimate requires positive finite physics_seconds, finite log_mu, and non-negative finite log_sigma"
                    .into(),
            ));
        }
        let var = log_sigma * log_sigma;
        let mu_seconds = if var == 0.0 && log_mu == physics_seconds.ln() {
            physics_seconds
        } else {
            (log_mu + 0.5 * var).exp()
        };
        let sigma_seconds = if var == 0.0 {
            0.0
        } else {
            mu_seconds * var.exp_m1().sqrt()
        };
        Ok(Self {
            physics_seconds,
            mu_seconds,
            sigma_seconds,
            log_mu,
            log_sigma,
        })
    }
}

/// One labeled timing observation `(sku, family, physics_seconds, observed_seconds, features,
/// base_is_rime, group_id)` used to fit `ResidualCalibrator::fit`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualObservation {
    pub sku: String,
    pub family: String,
    pub physics_seconds: f64,
    pub observed_seconds: f64,
    pub features: Option<Vec<f64>>,
    /// Whether `physics_seconds` came from Rime's family/emission price (`true`) rather than a
    /// lean-only fallback (`false`). Layer 2 GBDT counts and trains strictly on `base_is_rime`
    /// feature-bearing rows; lean-only observations stay in Layer 1.
    pub base_is_rime: bool,
    /// Optional workload/shape group identifier for within-group pairwise LambdaMART ranking loss
    /// and group-intact bootstrap OOB calibration (scoped by `(sku, family, group_id)`).
    pub group_id: Option<String>,
}

impl ResidualObservation {
    /// Refuses, naming it as the `idx`th, an observation with a time that is not positive and finite,
    /// an empty `group_id`, or features that are not whole or contradict `base_is_rime`.
    pub(crate) fn validate(&self, idx: usize) -> Result<(), BoundsError> {
        if !self.physics_seconds.is_finite()
            || self.physics_seconds <= 0.0
            || !self.observed_seconds.is_finite()
            || self.observed_seconds <= 0.0
        {
            return Err(BoundsError::InvalidModel(format!(
                "observation {idx} must have strictly positive finite timings"
            )));
        }
        if self.group_id.as_ref().is_some_and(String::is_empty) {
            return Err(BoundsError::InvalidModel(format!(
                "observation {idx} group_id must be non-empty"
            )));
        }
        if let Some(features) = &self.features {
            let feat_rime = crate::gbdt::features_indicate_rime_base(features)?;
            if self.base_is_rime != feat_rime {
                return Err(BoundsError::InvalidModel(format!(
                    "observation {idx} base_is_rime={} contradicts features[rime_priced]={}",
                    self.base_is_rime,
                    features[crate::gbdt::RIME_PRICED_FEATURE_IDX]
                )));
            }
        }
        Ok(())
    }
}

/// How a [`ResidualCalibrator`] is fitted: how strongly each Layer 1 level is held to the one above
/// it, and Layer 2's ensemble.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitConfig {
    pub prior_weight: f64,
    pub family_shrinkage: f64,
    pub sku_shrinkage: f64,
    pub cell_shrinkage: f64,
    pub var_prior_weight: f64,
    pub gbdt: GbdtConfig,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            prior_weight: 1.0,
            family_shrinkage: 3.0,
            sku_shrinkage: 3.0,
            cell_shrinkage: 5.0,
            var_prior_weight: 4.0,
            gbdt: GbdtConfig::default(),
        }
    }
}

/// Shrunk log-residual mean, calibrated variance, and observation count for one hierarchy cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualCell {
    pub bias: f64,
    pub variance: f64,
    pub count: u64,
}

/// Precomputed between-cell bias variances derived once at calibration/deserialization so
/// `ResidualCalibrator::predict` performs zero heap allocations on exact pair hits or backoffs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct BackoffVariances {
    tau_sku_sq: f64,
    tau_fam_sq: f64,
    tau_pair_sq: f64,
    tau_pair_resid_sq: f64,
    mean_pair_var: f64,
}

/// Hierarchical empirical-Bayes log-residual calibrator over `(sku, family)` cells hosting
/// `(mu_seconds, sigma_seconds)` on top of `rime-facts` physics runtime estimates, with an
/// optional Layer 2 pure-Rust histogram GBDT residual gated strictly to `(sku, family)` cells
/// with at least `min_gbdt_cell_rows` feature-bearing observations (default `8`).
///
/// Layer 1 shrinks every cell and backoff bias toward the zero-residual physics prior (`0.0`),
/// so every Layer 1 bias stays strictly within the prior-inclusive support
/// `[min(0.0, min_log_residual), max(0.0, max_log_residual)]`. On unseen or sparse cells, the
/// Layer 2 GBDT gate stays OFF and prediction falls back identically to Layer 1 plus precomputed
/// between-cell bias variance. With zero observations (`ResidualCalibrator::pure_physics`),
/// `predict` reduces identically to exact physics (`mu_seconds == physics_seconds`, `sigma == 0`).
///
/// Contiguous arena mirror of a validated [`GbdtEnsemble`] eliminating per-tree `Vec<TreeNode>`
/// heap indirection while preserving bit-identical IEEE f64 evaluation.
#[derive(Debug, Clone, PartialEq)]
struct FlatGbdt {
    feature_dim: usize,
    oob_var: f64,
    lo: f64,
    hi: f64,
    nodes: Vec<crate::gbdt::TreeNode>,
    tree_offsets: Vec<usize>,
    members: Vec<(f64, usize, usize)>,
}

/// Shared ensemble member aggregation: validates `features`, evaluates `n_members` clamped
/// member predictions with zero heap allocation for `<= 16` members, and returns
/// `(mean, epistemic_var + oob_var)`.
pub(crate) fn eval_ensemble_members(
    feature_dim: usize,
    features: &[f64],
    oob_var: f64,
    lo: f64,
    hi: f64,
    n_members: usize,
    mut eval: impl FnMut(usize) -> f64,
) -> Result<(f64, f64), BoundsError> {
    if features.len() != feature_dim || features.iter().any(|v| !v.is_finite()) {
        return Err(BoundsError::InvalidModel(format!(
            "expected {feature_dim} finite features, got {}",
            features.len()
        )));
    }
    let mut stack_preds = [0.0f64; 16];
    let mut heap_preds;
    let preds: &mut [f64] = if n_members <= stack_preds.len() {
        &mut stack_preds[..n_members]
    } else {
        heap_preds = vec![0.0f64; n_members];
        &mut heap_preds
    };
    for (i, slot) in preds.iter_mut().enumerate() {
        *slot = eval(i).clamp(lo, hi);
    }
    let (mean, epistemic_var) = sample_mean_and_variance(preds);
    Ok((mean, (epistemic_var + oob_var).max(0.0)))
}

impl FlatGbdt {
    fn from_ensemble(ens: &GbdtEnsemble) -> Self {
        let total_trees: usize = ens.members.iter().map(|m| m.trees.len()).sum();
        let total_nodes: usize = ens
            .members
            .iter()
            .flat_map(|m| &m.trees)
            .map(|t| t.nodes.len())
            .sum();
        let mut nodes = Vec::with_capacity(total_nodes);
        let mut tree_offsets = Vec::with_capacity(total_trees + 1);
        let mut members = Vec::with_capacity(ens.members.len());
        tree_offsets.push(0);
        for m in &ens.members {
            let start_tree = tree_offsets.len() - 1;
            for t in &m.trees {
                nodes.extend_from_slice(&t.nodes);
                tree_offsets.push(nodes.len());
            }
            let end_tree = tree_offsets.len() - 1;
            members.push((m.base_score, start_tree, end_tree));
        }
        Self {
            feature_dim: ens.feature_dim,
            oob_var: ens.oob_var,
            lo: ens.min_target - 0.5,
            hi: ens.max_target + 0.5,
            nodes,
            tree_offsets,
            members,
        }
    }

    fn predict_mean_and_var(&self, features: &[f64]) -> Result<(f64, f64), BoundsError> {
        let mut feat = [0.0f64; 32];
        let use_stack_feat = self.feature_dim <= feat.len() && features.len() == self.feature_dim;
        if use_stack_feat {
            feat[..self.feature_dim].copy_from_slice(features);
        }
        let nodes = self.nodes.as_slice();
        let offsets = self.tree_offsets.as_slice();
        eval_ensemble_members(
            self.feature_dim,
            features,
            self.oob_var,
            self.lo,
            self.hi,
            self.members.len(),
            |m| {
                let (base, t_start, t_end) = self.members[m];
                let mut out = base;
                let mut t = t_start;
                if use_stack_feat {
                    let step = |root: usize, idx: usize, node: crate::gbdt::TreeNode| -> usize {
                        let next = root
                            + usize::from(
                                if feat[usize::from(node.feature) & 31] <= node.value {
                                    node.left
                                } else {
                                    node.right
                                },
                            );
                        if node.left != 0 { next } else { idx }
                    };
                    while t + 4 <= t_end {
                        let (r0, r1, r2, r3) =
                            (offsets[t], offsets[t + 1], offsets[t + 2], offsets[t + 3]);
                        let (mut i0, mut i1, mut i2, mut i3) = (r0, r1, r2, r3);
                        loop {
                            let (n0, n1, n2, n3) = (nodes[i0], nodes[i1], nodes[i2], nodes[i3]);
                            if (n0.left | n1.left | n2.left | n3.left) == 0 {
                                break;
                            }
                            i0 = step(r0, i0, n0);
                            i1 = step(r1, i1, n1);
                            i2 = step(r2, i2, n2);
                            i3 = step(r3, i3, n3);
                        }
                        out = (((out + nodes[i0].value) + nodes[i1].value) + nodes[i2].value)
                            + nodes[i3].value;
                        t += 4;
                    }
                    while t < t_end {
                        let root = offsets[t];
                        let mut idx = root;
                        while nodes[idx].left != 0 {
                            idx = step(root, idx, nodes[idx]);
                        }
                        out += nodes[idx].value;
                        t += 1;
                    }
                } else {
                    while t < t_end {
                        let root = offsets[t];
                        let mut idx = root;
                        while nodes[idx].left != 0 {
                            let node = nodes[idx];
                            idx = root
                                + usize::from(if features[usize::from(node.feature)] <= node.value {
                                    node.left
                                } else {
                                    node.right
                                });
                        }
                        out += nodes[idx].value;
                        t += 1;
                    }
                }
                out
            },
        )
    }
}

/// What it predicts by is derived from the fitted state once, where it is constructed, so that state
/// is only read (`Self::sku_cells` and the rest) and never changed in place.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualCalibrator {
    global_bias: f64,
    global_var: f64,
    global_count: u64,
    min_log_residual: f64,
    max_log_residual: f64,
    sku_cells: BTreeMap<String, ResidualCell>,
    family_cells: BTreeMap<String, ResidualCell>,
    pair_cells: BTreeMap<(String, String), ResidualCell>,
    feature_cell_counts: BTreeMap<(String, String), u64>,
    min_gbdt_cell_rows: u64,
    gbdt: Option<GbdtEnsemble>,
    flat_gbdt: Option<FlatGbdt>,
    eligible_gbdt_cells: BTreeMap<String, BTreeSet<String>>,
    backoff: BackoffVariances,
}

fn validate_cell(label: &str, cell: ResidualCell) -> Result<(), BoundsError> {
    if !cell.bias.is_finite() || !cell.variance.is_finite() || cell.variance < 0.0 {
        return Err(BoundsError::InvalidModel(format!(
            "residual cell {label} must have finite bias and non-negative finite variance"
        )));
    }
    Ok(())
}

pub(crate) fn sample_mean_and_variance(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    if vals.len() < 2 {
        return (mean, 0.0);
    }
    let ss: f64 = vals.iter().map(|&v| (v - mean) * (v - mean)).sum();
    (mean, (ss / (vals.len() - 1) as f64).max(0.0))
}

pub(crate) fn sample_variance(values: impl Iterator<Item = f64>) -> f64 {
    let vals: Vec<f64> = values.collect();
    sample_mean_and_variance(&vals).1
}

/// Family name reserved for XLA-fused work timing rows (`FusedSchedule`). Fused rows calibrate
/// `(sku, "fused")` pair cells independently so they never shift native global/SKU cells or
/// native hierarchical backoff variances.
pub const FUSED_FAMILY: &str = "fused";

/// Whether `family` belongs to the native kernel-family hierarchy (not XLA-fused work).
#[inline]
pub fn is_native_family(family: &str) -> bool {
    family != FUSED_FAMILY
}

fn compute_backoff_variances(
    global_bias: f64,
    sku_cells: &BTreeMap<String, ResidualCell>,
    family_cells: &BTreeMap<String, ResidualCell>,
    pair_cells: &BTreeMap<(String, String), ResidualCell>,
) -> BackoffVariances {
    let tau_sku_sq = sample_variance(sku_cells.values().map(|c| c.bias));
    let tau_fam_sq = sample_variance(
        family_cells
            .iter()
            .filter(|(f, _)| is_native_family(f))
            .map(|(_, c)| c.bias),
    );
    let native_pairs = pair_cells
        .iter()
        .filter(|((_, f), _)| is_native_family(f));
    let tau_pair_sq = sample_variance(native_pairs.clone().map(|(_, c)| c.bias));
    let tau_pair_resid_sq = sample_variance(native_pairs.clone().filter_map(|((s, f), cell)| {
        let sc = sku_cells.get(s)?;
        let fc = family_cells.get(f)?;
        Some(cell.bias - (sc.bias + fc.bias - global_bias))
    }));
    let (pair_var_sum, pair_count) = native_pairs.fold((0.0, 0usize), |(acc, n), (_, c)| {
        (acc + c.variance, n + 1)
    });
    let mean_pair_var = if pair_count == 0 {
        0.0
    } else {
        pair_var_sum / pair_count as f64
    };
    BackoffVariances {
        tau_sku_sq,
        tau_fam_sq,
        tau_pair_sq,
        tau_pair_resid_sq,
        mean_pair_var,
    }
}

fn shrunk_cell(
    residuals: &[f64],
    prior_bias: f64,
    bias_shrinkage: f64,
    prior_var: f64,
    var_prior_weight: f64,
) -> ResidualCell {
    let n = residuals.len() as f64;
    let sum: f64 = residuals.iter().sum();
    let bias = (sum + bias_shrinkage * prior_bias) / (n + bias_shrinkage).max(1.0);
    let ss: f64 = residuals.iter().map(|&r| (r - bias) * (r - bias)).sum();
    let variance = ((ss + var_prior_weight * prior_var) / (n + var_prior_weight).max(1.0)).max(0.0);
    ResidualCell {
        bias,
        variance,
        count: residuals.len() as u64,
    }
}

impl ResidualCalibrator {
    /// Zero-residual pure-physics baseline (`mu == physics_seconds`, `sigma == 0.0`).
    pub fn pure_physics() -> Self {
        Self {
            global_bias: 0.0,
            global_var: 0.0,
            global_count: 0,
            min_log_residual: 0.0,
            max_log_residual: 0.0,
            sku_cells: BTreeMap::new(),
            family_cells: BTreeMap::new(),
            pair_cells: BTreeMap::new(),
            feature_cell_counts: BTreeMap::new(),
            min_gbdt_cell_rows: GbdtConfig::default().min_cell_rows,
            gbdt: None,
            flat_gbdt: None,
            eligible_gbdt_cells: BTreeMap::new(),
            backoff: BackoffVariances::default(),
        }
    }

    /// Lower and upper bounds of the zero-residual-prior-inclusive log-residual support.
    pub fn prior_support(&self) -> (f64, f64) {
        (self.min_log_residual.min(0.0), self.max_log_residual.max(0.0))
    }

    /// Constructs a validated Layer 1 + optional Layer 2 calibrator from explicit fitted state,
    /// precomputing between-cell backoff variances once.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cells_with_gbdt(
        global_bias: f64,
        global_var: f64,
        global_count: u64,
        min_log_residual: f64,
        max_log_residual: f64,
        sku_cells: BTreeMap<String, ResidualCell>,
        family_cells: BTreeMap<String, ResidualCell>,
        pair_cells: BTreeMap<(String, String), ResidualCell>,
        feature_cell_counts: BTreeMap<(String, String), u64>,
        min_gbdt_cell_rows: u64,
        gbdt: Option<GbdtEnsemble>,
    ) -> Result<Self, BoundsError> {
        if !global_bias.is_finite()
            || !global_var.is_finite()
            || global_var < 0.0
            || !min_log_residual.is_finite()
            || !max_log_residual.is_finite()
            || min_log_residual > max_log_residual
        {
            return Err(BoundsError::InvalidModel(
                "residual calibrator global parameters must be finite with non-negative variance and ordered residual bounds".into(),
            ));
        }
        if min_gbdt_cell_rows == 0 {
            return Err(BoundsError::InvalidModel(
                "min_gbdt_cell_rows must be positive".into(),
            ));
        }
        for (k, &cell) in &sku_cells {
            validate_cell(k, cell)?;
        }
        for (k, &cell) in &family_cells {
            validate_cell(k, cell)?;
        }
        for ((s, f), &cell) in &pair_cells {
            validate_cell(&format!("{s}/{f}"), cell)?;
        }
        if let Some(ref ensemble) = gbdt {
            if ensemble.feature_dim != crate::gbdt::RESIDUAL_FEATURE_COUNT {
                return Err(BoundsError::InvalidModel(format!(
                    "residual calibrator gbdt feature_dim must be {}, got {}",
                    crate::gbdt::RESIDUAL_FEATURE_COUNT,
                    ensemble.feature_dim
                )));
            }
            ensemble.validate()?;
        }
        // Normalize splitless (feature-blind) ensembles once at construction so both fresh fits
        // and restored legacy bundles drop them cleanly, and precompute the eligible cell index so
        // `gbdt_active_for` never scans all cells or walks trees.
        let gbdt = gbdt.filter(GbdtEnsemble::has_learned_splits);
        let flat_gbdt = gbdt.as_ref().map(FlatGbdt::from_ensemble);
        let mut eligible_gbdt_cells: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        if gbdt.is_some() {
            for ((sku, fam), &cnt) in &feature_cell_counts {
                if cnt >= min_gbdt_cell_rows {
                    eligible_gbdt_cells
                        .entry(sku.clone())
                        .or_default()
                        .insert(fam.clone());
                }
            }
        }
        let backoff = compute_backoff_variances(global_bias, &sku_cells, &family_cells, &pair_cells);
        Ok(Self {
            global_bias,
            global_var,
            global_count,
            min_log_residual,
            max_log_residual,
            sku_cells,
            family_cells,
            pair_cells,
            feature_cell_counts,
            min_gbdt_cell_rows,
            gbdt,
            flat_gbdt,
            eligible_gbdt_cells,
            backoff,
        })
    }

    #[inline]
    pub fn global_bias(&self) -> f64 {
        self.global_bias
    }

    #[inline]
    pub fn global_var(&self) -> f64 {
        self.global_var
    }

    #[inline]
    pub fn global_count(&self) -> u64 {
        self.global_count
    }

    #[inline]
    pub fn min_log_residual(&self) -> f64 {
        self.min_log_residual
    }

    #[inline]
    pub fn max_log_residual(&self) -> f64 {
        self.max_log_residual
    }

    #[inline]
    pub fn sku_cells(&self) -> &BTreeMap<String, ResidualCell> {
        &self.sku_cells
    }

    #[inline]
    pub fn family_cells(&self) -> &BTreeMap<String, ResidualCell> {
        &self.family_cells
    }

    #[inline]
    pub fn pair_cells(&self) -> &BTreeMap<(String, String), ResidualCell> {
        &self.pair_cells
    }

    /// Exact `(sku, "fused")` pair cell if calibrated for `sku` (`None` when absent; never falls
    /// back to native SKU or global bias cells).
    #[inline]
    pub fn fused_cell(&self, sku: &str) -> Option<&ResidualCell> {
        self.pair_cells.get(&(sku.to_owned(), FUSED_FAMILY.to_owned()))
    }

    /// Immutable view of the validated, split-normalized Layer 2 GBDT ensemble.
    #[inline]
    pub fn gbdt(&self) -> Option<&GbdtEnsemble> {
        self.gbdt.as_ref()
    }

    /// Immutable view of per-`(sku, family)` Rime-priced feature observation counts.
    #[inline]
    pub fn feature_cell_counts(&self) -> &BTreeMap<(String, String), u64> {
        &self.feature_cell_counts
    }

    /// Minimum Rime-priced feature observations required in a `(sku, family)` cell to activate
    /// Layer 2 GBDT.
    #[inline]
    pub fn min_gbdt_cell_rows(&self) -> u64 {
        self.min_gbdt_cell_rows
    }

    /// Returns a copy with `gbdt` replaced through full validation and splitless normalization.
    pub fn with_gbdt(&self, gbdt: Option<GbdtEnsemble>) -> Result<Self, BoundsError> {
        Self::from_cells_with_gbdt(
            self.global_bias,
            self.global_var,
            self.global_count,
            self.min_log_residual,
            self.max_log_residual,
            self.sku_cells.clone(),
            self.family_cells.clone(),
            self.pair_cells.clone(),
            self.feature_cell_counts.clone(),
            self.min_gbdt_cell_rows,
            gbdt,
        )
    }

    /// The canonical bytes (`rimecal1`) of the fitted state and the ensemble: one calibrator, bit for
    /// bit, has one, and [`Self::from_bytes`] reads it back, deriving again what it predicts by.
    pub fn to_bytes(&self) -> Vec<u8> {
        let row = |sku: &str, family: &str, cell: ResidualCell| Row {
            sku: sku.into(),
            family: family.into(),
            bias: cell.bias,
            variance: cell.variance,
            count: cell.count,
        };
        let fitted = Fitted {
            global_bias: self.global_bias,
            global_var: self.global_var,
            global_count: self.global_count,
            min_log_residual: self.min_log_residual,
            max_log_residual: self.max_log_residual,
            min_gbdt_cell_rows: self.min_gbdt_cell_rows,
            skus: self.sku_cells.iter().map(|(sku, &cell)| row(sku, "", cell)).collect(),
            families: self
                .family_cells
                .iter()
                .map(|(family, &cell)| row("", family, cell))
                .collect(),
            pairs: self
                .pair_cells
                .iter()
                .map(|((sku, family), &cell)| row(sku, family, cell))
                .collect(),
            feature_counts: self
                .feature_cell_counts
                .iter()
                .map(|((sku, family), &count)| {
                    let (bias, variance) = (0.0, 0.0);
                    row(sku, family, ResidualCell { bias, variance, count })
                })
                .collect(),
        };
        calibrator_bytes::encode(&fitted, self.gbdt.as_ref())
    }

    /// The calibrator [`Self::to_bytes`] wrote, validated as every other is; any other bytes are
    /// refused, whatever they would read as.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BoundsError> {
        let refused = || BoundsError::InvalidModel("not the bytes of a residual calibrator".into());
        let name = |text: Vec<u8>| String::from_utf8(text).map_err(|_| refused());
        let cell = |row: &Row| ResidualCell {
            bias: row.bias,
            variance: row.variance,
            count: row.count,
        };
        let (fitted, gbdt) = calibrator_bytes::decode(bytes).ok_or_else(refused)?;
        let mut sku_cells = BTreeMap::new();
        for row in fitted.skus {
            let cell = cell(&row);
            sku_cells.insert(name(row.sku)?, cell);
        }
        let mut family_cells = BTreeMap::new();
        for row in fitted.families {
            let cell = cell(&row);
            family_cells.insert(name(row.family)?, cell);
        }
        let mut pair_cells = BTreeMap::new();
        for row in fitted.pairs {
            let cell = cell(&row);
            pair_cells.insert((name(row.sku)?, name(row.family)?), cell);
        }
        let mut feature_cell_counts = BTreeMap::new();
        for row in fitted.feature_counts {
            feature_cell_counts.insert((name(row.sku)?, name(row.family)?), row.count);
        }
        let read = Self::from_cells_with_gbdt(
            fitted.global_bias,
            fitted.global_var,
            fitted.global_count,
            fitted.min_log_residual,
            fitted.max_log_residual,
            sku_cells,
            family_cells,
            pair_cells,
            feature_cell_counts,
            fitted.min_gbdt_cell_rows,
            gbdt,
        )?;
        // Names out of order or given twice, a name or number where the format has none, an ensemble
        // with no split: `to_bytes` writes none of them.
        if read.to_bytes() == bytes {
            Ok(read)
        } else {
            Err(refused())
        }
    }

    /// Constructs a validated Layer 1 hierarchical calibrator from explicit fitted cells.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cells(
        global_bias: f64,
        global_var: f64,
        global_count: u64,
        min_log_residual: f64,
        max_log_residual: f64,
        sku_cells: BTreeMap<String, ResidualCell>,
        family_cells: BTreeMap<String, ResidualCell>,
        pair_cells: BTreeMap<(String, String), ResidualCell>,
    ) -> Result<Self, BoundsError> {
        Self::from_cells_with_gbdt(
            global_bias,
            global_var,
            global_count,
            min_log_residual,
            max_log_residual,
            sku_cells,
            family_cells,
            pair_cells,
            BTreeMap::new(),
            GbdtConfig::default().min_cell_rows,
            None,
        )
    }

    /// Fits Layer 1's shrunk per-`(sku, family)` log-bias and spread and, where a cell holds at least
    /// `config.gbdt.min_cell_rows` Rime-priced feature vectors, Layer 2's gated in-cell GBDT residual.
    pub fn fit(
        observations: &[ResidualObservation],
        config: &FitConfig,
    ) -> Result<Self, BoundsError> {
        Self::fit_rows(&observations.iter().collect::<Vec<_>>(), config)
    }

    /// [`Self::fit`] of rows held elsewhere.
    pub(crate) fn fit_rows(
        observations: &[&ResidualObservation],
        config: &FitConfig,
    ) -> Result<Self, BoundsError> {
        let FitConfig {
            prior_weight,
            family_shrinkage,
            sku_shrinkage,
            cell_shrinkage,
            var_prior_weight,
            gbdt: ref gbdt_config,
        } = *config;
        gbdt_config.validate()?;
        if observations.is_empty() {
            return Err(BoundsError::InvalidModel(
                "residual calibration requires at least one observation".into(),
            ));
        }
        for (name, val) in [
            ("prior_weight", prior_weight),
            ("family_shrinkage", family_shrinkage),
            ("sku_shrinkage", sku_shrinkage),
            ("cell_shrinkage", cell_shrinkage),
            ("var_prior_weight", var_prior_weight),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(BoundsError::InvalidModel(format!(
                    "{name} must be finite and non-negative"
                )));
            }
        }

        let mut native_r = Vec::with_capacity(observations.len());
        let mut by_sku: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut by_family: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut by_pair: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
        let mut fused_all: Vec<f64> = Vec::new();
        let mut fused_by_sku: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut feature_cell_counts: BTreeMap<(String, String), u64> = BTreeMap::new();
        let mut obs_r = Vec::with_capacity(observations.len());
        let mut native_min_r = f64::INFINITY;
        let mut native_max_r = f64::NEG_INFINITY;
        let mut fused_min_r = f64::INFINITY;
        let mut fused_max_r = f64::NEG_INFINITY;

        for (idx, obs) in observations.iter().enumerate() {
            obs.validate(idx)?;
            let r = (obs.observed_seconds / obs.physics_seconds).ln();
            obs_r.push(r);
            if !is_native_family(&obs.family) {
                fused_min_r = fused_min_r.min(r);
                fused_max_r = fused_max_r.max(r);
                fused_all.push(r);
                fused_by_sku.entry(obs.sku.clone()).or_default().push(r);
                continue;
            }
            if obs.base_is_rime && obs.features.is_some() {
                *feature_cell_counts
                    .entry((obs.sku.clone(), obs.family.clone()))
                    .or_insert(0) += 1;
            }
            native_min_r = native_min_r.min(r);
            native_max_r = native_max_r.max(r);
            native_r.push(r);
            by_sku.entry(obs.sku.clone()).or_default().push(r);
            by_family.entry(obs.family.clone()).or_default().push(r);
            by_pair
                .entry((obs.sku.clone(), obs.family.clone()))
                .or_default()
                .push(r);
        }

        let n = native_r.len();
        let (global_bias, global_var, min_r, max_r) = if n > 0 {
            let sum_all: f64 = native_r.iter().sum();
            let gb = sum_all / (n as f64 + prior_weight).max(1.0);
            let gv = if n > 1 {
                let ss: f64 = native_r.iter().map(|&r| (r - gb) * (r - gb)).sum();
                (ss / (n - 1) as f64).max(0.0)
            } else {
                0.0
            };
            (gb, gv, native_min_r, native_max_r)
        } else {
            (0.0, 0.0, fused_min_r, fused_max_r)
        };
        let support_lo = min_r.min(0.0);
        let support_hi = max_r.max(0.0);

        let sku_cells: BTreeMap<String, ResidualCell> = by_sku
            .into_iter()
            .map(|(sku, rs)| {
                (
                    sku,
                    shrunk_cell(&rs, global_bias, sku_shrinkage, global_var, var_prior_weight),
                )
            })
            .collect();
        let mut family_cells: BTreeMap<String, ResidualCell> = by_family
            .into_iter()
            .map(|(fam, rs)| {
                (
                    fam,
                    shrunk_cell(&rs, global_bias, family_shrinkage, global_var, var_prior_weight),
                )
            })
            .collect();
        let mut pair_cells: BTreeMap<(String, String), ResidualCell> = by_pair
            .into_iter()
            .map(|((sku, fam), rs)| {
                let s_cell = sku_cells[&sku];
                let f_cell = family_cells[&fam];
                let prior_bias =
                    (s_cell.bias + f_cell.bias - global_bias).clamp(support_lo, support_hi);
                let prior_var = 0.5 * (s_cell.variance + f_cell.variance);
                let cell = shrunk_cell(&rs, prior_bias, cell_shrinkage, prior_var, var_prior_weight);
                ((sku, fam), cell)
            })
            .collect();
        if !fused_all.is_empty() {
            let fused_var = sample_variance(fused_all.iter().copied());
            let fused_fam =
                shrunk_cell(&fused_all, 0.0, family_shrinkage, fused_var, var_prior_weight);
            family_cells.insert(FUSED_FAMILY.into(), fused_fam);
            for (sku, rs) in fused_by_sku {
                let cell = shrunk_cell(
                    &rs,
                    fused_fam.bias,
                    cell_shrinkage,
                    fused_fam.variance,
                    var_prior_weight,
                );
                pair_cells.insert((sku, FUSED_FAMILY.into()), cell);
            }
        }

        let has_eligible_cell = feature_cell_counts
            .values()
            .any(|&cnt| cnt >= gbdt_config.min_cell_rows);
        let gbdt = if has_eligible_cell {
            let mut feat_rows = Vec::new();
            let mut deltas = Vec::new();
            let mut base_offsets = Vec::new();
            let mut group_ids = Vec::new();
            let mut group_map: BTreeMap<(String, String, String), usize> = BTreeMap::new();
            let mut has_any_group = false;
            for (obs, &r) in observations.iter().zip(obs_r.iter()) {
                if is_native_family(&obs.family)
                    && obs.base_is_rime
                    && let Some(ref feats) = obs.features
                {
                    let cell_bias = pair_cells
                        .get(&(obs.sku.clone(), obs.family.clone()))
                        .map_or(global_bias, |c| c.bias);
                    feat_rows.push(feats.clone());
                    deltas.push(r - cell_bias);
                    base_offsets.push(obs.physics_seconds.ln() + cell_bias);
                    let gid = obs.group_id.as_ref().map(|g| {
                        has_any_group = true;
                        let next_id = group_map.len();
                        *group_map
                            .entry((obs.sku.clone(), obs.family.clone(), g.clone()))
                            .or_insert(next_id)
                    });
                    group_ids.push(gid);
                }
            }
            if feat_rows.len() as u64 >= gbdt_config.min_cell_rows {
                Some(GbdtEnsemble::fit_grouped(
                    &feat_rows,
                    &deltas,
                    Some(&base_offsets),
                    if has_any_group {
                        Some(&group_ids)
                    } else {
                        None
                    },
                    gbdt_config,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        Self::from_cells_with_gbdt(
            global_bias,
            global_var,
            n as u64,
            min_r,
            max_r,
            sku_cells,
            family_cells,
            pair_cells,
            feature_cell_counts,
            gbdt_config.min_cell_rows,
            gbdt,
        )
    }

    /// Returns whether this calibrator holds a Layer 2 GBDT ensemble with at least one learned
    /// feature split (enforced as a construction invariant in `from_cells_with_gbdt`).
    #[inline]
    pub fn has_learned_gbdt(&self) -> bool {
        self.gbdt.is_some()
    }

    /// Returns whether Layer 2 GBDT activates for `(sku, family)` via the precomputed eligible
    /// cell index (zero allocation, zero tree walk, zero full-map scan).
    pub fn gbdt_active_for(&self, sku: Option<&str>, family: Option<&str>) -> bool {
        let (Some(s), Some(f)) = (sku, family) else {
            return false;
        };
        self.eligible_gbdt_cells
            .get(s)
            .is_some_and(|fams| fams.contains(f))
    }

    /// Evaluates calibrated `(mu_seconds, sigma_seconds)` for a physics runtime estimate, optional
    /// `(sku, family)` context, optional dimensionless feature vector, and `base_is_rime`
    /// provenance flag.
    ///
    /// Layer 2 GBDT activates strictly when `base_is_rime` is `true`, `features` is `Some`, a
    /// fitted `gbdt` exists, and `(sku, family)` has `>= min_gbdt_cell_rows` Rime-priced
    /// feature-bearing observations; lean-only candidates and sparse/unseen cells use Layer 1
    /// hierarchical backoff with precomputed between-cell bias variance.
    pub fn predict_with_features(
        &self,
        physics_seconds: f64,
        sku: Option<&str>,
        family: Option<&str>,
        features: Option<&[f64]>,
        base_is_rime: bool,
    ) -> Result<ResidualEstimate, BoundsError> {
        if !physics_seconds.is_finite() || physics_seconds <= 0.0 {
            return Err(BoundsError::InvalidModel(
                "physics_seconds must be strictly positive and finite".into(),
            ));
        }
        if let Some(x) = features {
            let feat_rime = crate::gbdt::features_indicate_rime_base(x)?;
            if base_is_rime != feat_rime {
                return Err(BoundsError::InvalidModel(format!(
                    "predict base_is_rime={base_is_rime} contradicts features[rime_priced]={}",
                    x[crate::gbdt::RIME_PRICED_FEATURE_IDX]
                )));
            }
        }
        let (l1_bias, l1_var, l1_count) = if self.global_count == 0
            && self.sku_cells.is_empty()
            && self.family_cells.is_empty()
            && self.pair_cells.is_empty()
        {
            (self.global_bias, self.global_var, self.global_count)
        } else {
            let pair_hit = match (sku, family) {
                (Some(s), Some(f)) => self
                    .pair_cells
                    .iter()
                    .find(|((ks, kf), _)| ks.as_str() == s && kf.as_str() == f)
                    .map(|(_, &c)| c),
                _ => None,
            };
            let sku_hit = sku.and_then(|s| self.sku_cells.get(s).copied());
            let fam_hit = family.and_then(|f| self.family_cells.get(f).copied());
            let (support_lo, support_hi) = self.prior_support();
            let b = self.backoff;

            let (raw_bias, raw_var, n_eff) = match (pair_hit, sku_hit, fam_hit) {
                (Some(cell), _, _) => (cell.bias, cell.variance, cell.count),
                (None, Some(sc), Some(fc)) => (
                    (sc.bias + fc.bias - self.global_bias).clamp(support_lo, support_hi),
                    0.5 * (sc.variance + fc.variance) + b.tau_pair_resid_sq,
                    sc.count.min(fc.count),
                ),
                (None, None, Some(fc)) => (
                    fc.bias,
                    fc.variance + b.tau_sku_sq + b.tau_pair_resid_sq,
                    fc.count,
                ),
                (None, Some(sc), None) => (
                    sc.bias,
                    sc.variance + b.tau_fam_sq + b.tau_pair_resid_sq,
                    sc.count,
                ),
                (None, None, None) => (
                    self.global_bias,
                    self.global_var.max(b.mean_pair_var + b.tau_pair_sq),
                    self.global_count,
                ),
            };
            let scale = 1.0 + 1.0 / (n_eff as f64 + 1.0);
            (raw_bias, (raw_var * scale).max(0.0), n_eff)
        };

        let (bias, pred_var) = match (self.flat_gbdt.as_ref(), features) {
            (Some(ensemble), Some(x)) if base_is_rime && self.gbdt_active_for(sku, family) => {
                let (delta_mu, gbdt_var) = ensemble.predict_mean_and_var(x)?;
                let (support_lo, support_hi) = self.prior_support();
                let total_bias = (l1_bias + delta_mu).clamp(support_lo - 0.5, support_hi + 0.5);
                let mean_est_var = l1_var / (l1_count as f64 + 1.0);
                (total_bias, (gbdt_var + mean_est_var).max(0.0))
            }
            _ => (l1_bias, l1_var),
        };

        let log_sigma = pred_var.sqrt();
        let log_mu = physics_seconds.ln() + bias;
        ResidualEstimate::from_lognormal(physics_seconds, log_mu, log_sigma)
    }

    /// Evaluates calibrated `(mu_seconds, sigma_seconds)` using Layer 1 hierarchical backoff.
    pub fn predict(
        &self,
        physics_seconds: f64,
        sku: Option<&str>,
        family: Option<&str>,
    ) -> Result<ResidualEstimate, BoundsError> {
        self.predict_with_features(physics_seconds, sku, family, None, false)
    }
}

/// Candidate ranking and pruning summary under lognormal runtime uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateSelection {
    /// Monte Carlo probability `P(T_j == min_k T_k)` for each candidate `j`.
    pub prob_best: Vec<f64>,
    /// Expected relative regret `E[(T_j - min_k T_k) / min_k T_k]` for each candidate `j`.
    pub expected_regret: Vec<f64>,
    /// Index of the candidate minimizing expected relative regret.
    pub best_regret_index: usize,
    /// Candidate indices with `prob_best >= min_prob_best` (always including `best_regret_index`),
    /// ordered by ascending `expected_regret`.
    pub shortlist: Vec<usize>,
}

pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_open(&mut self) -> f64 {
        // Strictly inside (0, 1) so ln(u1) is always finite.
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_unit_open();
        let u2 = self.next_unit_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Evaluates minimum expected relative regret and `P(best) >= min_prob_best` candidate pruning
/// deterministically over independent lognormal candidate distributions.
pub fn select_candidates(
    estimates: &[ResidualEstimate],
    min_prob_best: f64,
    num_draws: usize,
    seed: u64,
) -> Result<CandidateSelection, BoundsError> {
    if estimates.is_empty() {
        return Err(BoundsError::InvalidModel(
            "candidate selection requires at least one estimate".into(),
        ));
    }
    if !min_prob_best.is_finite() || !(0.0..=1.0).contains(&min_prob_best) {
        return Err(BoundsError::InvalidModel(
            "min_prob_best must be finite and in [0.0, 1.0]".into(),
        ));
    }
    if num_draws == 0 {
        return Err(BoundsError::InvalidModel(
            "num_draws must be positive".into(),
        ));
    }
    for (idx, e) in estimates.iter().enumerate() {
        if !e.log_mu.is_finite() || !e.log_sigma.is_finite() || e.log_sigma < 0.0 {
            return Err(BoundsError::InvalidModel(format!(
                "estimate {idx} must have finite log_mu and non-negative finite log_sigma"
            )));
        }
    }

    let k = estimates.len();
    let all_deterministic = estimates.iter().all(|e| e.log_sigma == 0.0);
    let (prob_best, expected_regret) = if all_deterministic {
        let best_log = estimates
            .iter()
            .map(|e| e.log_mu)
            .fold(f64::INFINITY, f64::min);
        let probs: Vec<f64> = estimates
            .iter()
            .map(|e| if e.log_mu == best_log { 1.0 } else { 0.0 })
            .collect();
        let regrets: Vec<f64> = estimates
            .iter()
            .map(|e| (e.log_mu - best_log).exp_m1().max(0.0))
            .collect();
        (probs, regrets)
    } else {
        let mut rng = SplitMix64(seed ^ 0x517C_C1B7_2722_0A95);
        let mut wins = vec![0u64; k];
        let mut regret_sum = vec![0.0f64; k];
        let mut sampled = vec![0.0f64; k];
        let mut spare: Option<f64> = None;

        for _ in 0..num_draws {
            let mut best_log = f64::INFINITY;
            for (j, e) in estimates.iter().enumerate() {
                let z = if e.log_sigma == 0.0 {
                    0.0
                } else if let Some(cached) = spare.take() {
                    cached
                } else {
                    let (z0, z1) = rng.next_normal_pair();
                    spare = Some(z1);
                    z0
                };
                let t_log = e.log_mu + e.log_sigma * z;
                sampled[j] = t_log;
                if t_log < best_log {
                    best_log = t_log;
                }
            }
            for j in 0..k {
                if sampled[j] == best_log {
                    wins[j] += 1;
                }
                regret_sum[j] += (sampled[j] - best_log).exp_m1().max(0.0);
            }
        }
        let denom = num_draws as f64;
        let probs = wins.into_iter().map(|w| (w as f64) / denom).collect();
        let regrets = regret_sum.into_iter().map(|s| s / denom).collect();
        (probs, regrets)
    };

    let mut best_regret_index = 0usize;
    let mut best_regret = expected_regret[0];
    for (j, &reg) in expected_regret.iter().enumerate().skip(1) {
        if reg < best_regret {
            best_regret = reg;
            best_regret_index = j;
        }
    }

    let mut shortlist: Vec<usize> = (0..k)
        .filter(|&j| prob_best[j] >= min_prob_best || j == best_regret_index)
        .collect();
    shortlist.sort_by(|&a, &b| {
        expected_regret[a]
            .total_cmp(&expected_regret[b])
            .then_with(|| a.cmp(&b))
    });

    Ok(CandidateSelection {
        prob_best,
        expected_regret,
        best_regret_index,
        shortlist,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_gbdt(gbdt: GbdtConfig) -> FitConfig {
        FitConfig {
            gbdt,
            ..FitConfig::default()
        }
    }

    #[test]
    fn exact_rate_per_second_satisfies_lean_per_second_exact_identity() {
        for &(bps, clock_mhz) in &[
            (7_672_000_000_000u128, 2032u128),
            (3_350_000_000_000u128, 1980u128),
            (1_555_000_000_000u128, 1410u128),
            (259_600_000_000u128, 2032u128),
        ] {
            let rate = ExactRate::per_second(bps, clock_mhz).unwrap();
            assert_eq!(rate.units * (clock_mhz * 1_000_000), bps * rate.cycles);
            assert_eq!(gcd_u128(rate.units, rate.cycles), 1);
        }
    }

    #[test]
    fn b300_bounds_match_measured_rates_and_stream_chain_laws() {
        let b300 = SkuBounds::for_sku("b300").unwrap();
        assert_eq!(b300.sms, 148);
        assert_eq!(b300.smsps, 4);
        assert_eq!(b300.clock_mhz, 2032);
        assert_eq!(b300.pipes.get("MUFU.EX2").map(|p| p.interval), Some(4));
        assert_eq!(b300.pipes.get("MUFU").map(|p| p.interval), Some(8));
        assert_eq!(b300.issue.instances, 148 * 4);

        // Pipe bound: 593 requests across 592 subpartitions with interval 4 -> 2 waves -> (2-1)*4+1 = 5 cycles.
        assert_eq!(pipe_cycles(592, 4, 0).unwrap(), 0);
        assert_eq!(pipe_cycles(592, 4, 592).unwrap(), 1);
        assert_eq!(pipe_cycles(592, 4, 593).unwrap(), 5);

        // Stream bound: max(critical path, busiest resource load).
        let stream = Stream {
            nodes: vec![
                StreamNode {
                    preds: vec![],
                    done: 4,
                    uses: vec![(0, 1), (1, 4)],
                },
                StreamNode {
                    preds: vec![(0, 14)],
                    done: 4,
                    uses: vec![(0, 1), (1, 4)],
                },
                StreamNode {
                    preds: vec![(0, 4)],
                    done: 4,
                    uses: vec![(0, 1), (1, 4)],
                },
            ],
        };
        assert_eq!(stream.depths(), vec![0, 14, 4]);
        assert_eq!(stream.critical(), 18);
        assert_eq!(stream.load(1), 12);
        assert_eq!(stream.bound(&[0, 1]), 18);

        let workload = WorkloadDemands {
            dram_bytes: 16 * 1024 * 1024,
            macs_16: 64 * 1024 * 1024,
            pipe_warps: BTreeMap::from([("MUFU.EX2".into(), 100_000)]),
            chain_latencies: vec![63, 332],
            ..WorkloadDemands::default()
        };
        let bound = b300.roofline_bound("softmax-tile", &workload).unwrap();
        let (binding, cycles) = bound.binding().unwrap().unwrap();
        assert_eq!(binding.resource, "DRAM");
        assert_eq!(cycles, bound.cycles().unwrap());
        let secs = b300.cycles_to_seconds(cycles);
        // 16 MiB / 7.672 TB/s ~= 2.187 us
        let expected_secs = (16.0 * 1024.0 * 1024.0) / 7.672e12;
        assert!((secs - expected_secs).abs() / expected_secs < 1e-3);

        let l2_bound = b300
            .roofline_bound(
                "l2-tile",
                &WorkloadDemands {
                    l2_bytes: 64 * 1024 * 1024,
                    ..WorkloadDemands::default()
                },
            )
            .unwrap();
        let (l2_binding, l2_cycles) = l2_bound.binding().unwrap().unwrap();
        assert_eq!(l2_binding.resource, b300.l2.as_ref().unwrap().name);
        assert!(l2_cycles > 0);
    }

    #[test]
    fn hierarchical_calibrator_shrinks_by_sku_family_and_prunes_by_regret() {
        let pure = ResidualCalibrator::pure_physics();
        let est = pure.predict(2.5e-6, Some("b300"), Some("gemm")).unwrap();
        assert_eq!(est.mu_seconds, 2.5e-6);
        assert_eq!(est.sigma_seconds, 0.0);

        let obs = vec![
            ResidualObservation {
                sku: "b200".into(),
                family: "gemm".into(),
                physics_seconds: 1.0e-4,
                observed_seconds: 1.24e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
            ResidualObservation {
                sku: "b200".into(),
                family: "gemm".into(),
                physics_seconds: 2.0e-4,
                observed_seconds: 2.50e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
            ResidualObservation {
                sku: "b200".into(),
                family: "gemm".into(),
                physics_seconds: 4.0e-4,
                observed_seconds: 4.92e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
            ResidualObservation {
                sku: "gh200".into(),
                family: "gemm".into(),
                physics_seconds: 1.0e-4,
                observed_seconds: 0.76e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
            ResidualObservation {
                sku: "gh200".into(),
                family: "gemm".into(),
                physics_seconds: 2.0e-4,
                observed_seconds: 1.54e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
            ResidualObservation {
                sku: "b200".into(),
                family: "recurrence".into(),
                physics_seconds: 1.0e-4,
                observed_seconds: 1.45e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
        ];
        let cal = ResidualCalibrator::fit(&obs, &FitConfig::default()).unwrap();
        let b200_gemm = cal.predict(1.0e-4, Some("b200"), Some("gemm")).unwrap();
        let gh200_gemm = cal.predict(1.0e-4, Some("gh200"), Some("gemm")).unwrap();
        let unseen_sku = cal.predict(1.0e-4, Some("b300"), Some("gemm")).unwrap();
        let unseen_fam = cal.predict(1.0e-4, Some("b200"), Some("attention")).unwrap();
        let unseen = cal.predict(1.0e-4, Some("b300"), Some("attention")).unwrap();
        // B200 under-prices (observed > physics) while GH200 over-prices (observed < physics).
        assert!(b200_gemm.mu_seconds > 1.0e-4);
        assert!(gh200_gemm.mu_seconds < 1.0e-4);
        assert!(b200_gemm.sigma_seconds > 0.0);
        // Backoff to SKU, family, or global widens log_sigma with between-cell bias variance.
        assert!(unseen_sku.log_sigma > b200_gemm.log_sigma);
        assert!(unseen_fam.log_sigma > b200_gemm.log_sigma);
        assert!(unseen.log_sigma > b200_gemm.log_sigma);
        // Unseen (sku, family) stays strictly inside the zero-residual-prior-inclusive support.
        let (sup_lo, sup_hi) = cal.prior_support();
        assert!(unseen.log_mu >= (1.0e-4f64).ln() + sup_lo - 1e-12);
        assert!(unseen.log_mu <= (1.0e-4f64).ln() + sup_hi + 1e-12);
        assert!(cal.predict(0.0, Some("b200"), Some("gemm")).is_err());

        // One-sided single observation (physics=1, observed=2) stays strictly inside prior_support.
        let one_sided = ResidualCalibrator::fit(
            &[ResidualObservation {
                sku: "b200".into(),
                family: "gemm".into(),
                physics_seconds: 1.0,
                observed_seconds: 2.0,
                features: None,
                base_is_rime: false,
                group_id: None,
            }],
            &FitConfig::default(),
        )
        .unwrap();
        let (os_lo, os_hi) = one_sided.prior_support();
        assert_eq!(os_lo, 0.0);
        assert!((os_hi - 2.0f64.ln()).abs() < 1e-12);
        let os_unseen = one_sided.predict(1.0, Some("b300"), Some("attention")).unwrap();
        assert!(os_unseen.log_mu >= os_lo - 1e-12 && os_unseen.log_mu <= os_hi + 1e-12);

        // Candidate selection: clear fast pair stays in shortlist, slow candidate gets pruned.
        let fast = cal.predict(1.0e-4, Some("b200"), Some("gemm")).unwrap();
        let close = cal.predict(1.03e-4, Some("b200"), Some("gemm")).unwrap();
        let slow = cal.predict(3.0e-4, Some("b200"), Some("gemm")).unwrap();
        let sel = select_candidates(&[slow, close, fast], 0.05, 512, 7).unwrap();
        assert_eq!(sel.best_regret_index, 2);
        assert!(sel.shortlist.contains(&2));
        assert!(sel.shortlist.contains(&1));
        assert!(!sel.shortlist.contains(&0));
        assert_eq!(sel, select_candidates(&[slow, close, fast], 0.05, 512, 7).unwrap());

        // Equal deterministic fastest candidates both get credit and stay in the shortlist.
        let det_a = ResidualEstimate::from_lognormal(1.0e-4, (1.0e-4f64).ln(), 0.0).unwrap();
        let det_b = ResidualEstimate::from_lognormal(1.0e-4, (1.0e-4f64).ln(), 0.0).unwrap();
        let det_slow = ResidualEstimate::from_lognormal(2.0e-4, (2.0e-4f64).ln(), 0.0).unwrap();
        let tied = select_candidates(&[det_a, det_b, det_slow], 0.05, 256, 0).unwrap();
        assert_eq!(tied.prob_best, vec![1.0, 1.0, 0.0]);
        assert_eq!(tied.best_regret_index, 0);
        assert_eq!(tied.shortlist, vec![0, 1]);

        // Equal deterministic candidates alongside a stochastic candidate receive identical P(best).
        let stoch = ResidualEstimate::from_lognormal(1.0e-4, (1.0e-4f64).ln(), 0.25).unwrap();
        let mixed = select_candidates(&[det_a, det_b, stoch], 0.05, 512, 11).unwrap();
        assert_eq!(mixed.prob_best[0], mixed.prob_best[1]);
        assert!(mixed.prob_best[0] > 0.2 && mixed.prob_best[2] > 0.2);
        assert!(mixed.shortlist.contains(&0) && mixed.shortlist.contains(&1));
        assert!(mixed.shortlist.contains(&2));

        // Layer 2 GBDT distinguishes equal-physics candidates inside a >= 8-row cell while
        // keeping the gate strictly OFF on sparse (< 8) and unseen cells.
        let mut feat_obs = Vec::new();
        for i in 0..24 {
            let high_pressure = i >= 12;
            let mut f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
            f[13] = if high_pressure { 0.92 } else { 0.18 };
            f[10] = if high_pressure { 1.45 } else { 1.02 };
            f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
            let mult = if high_pressure { 1.65 } else { 0.85 };
            feat_obs.push(ResidualObservation {
                sku: "b200".into(),
                family: "gemm".into(),
                physics_seconds: 1.0e-4,
                observed_seconds: 1.0e-4 * mult,
                features: Some(f),
                base_is_rime: true,
                group_id: None,
            });
        }
        // Sparse cell (< 8 Rime-priced rows) on ("b200", "recurrence").
        for i in 0..3 {
            let mut f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
            f[13] = 0.2 * (i as f64 + 1.0);
            f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
            feat_obs.push(ResidualObservation {
                sku: "b200".into(),
                family: "recurrence".into(),
                physics_seconds: 1.0e-4,
                observed_seconds: 1.2e-4,
                features: Some(f),
                base_is_rime: true,
                group_id: None,
            });
        }
        // Cell with >= 8 feature-bearing rows that are ALL lean-only fallbacks (`base_is_rime = false`,
        // `features[rime_priced] = 0.0`): stays in Layer 1 and must NOT activate Layer 2 GBDT.
        for i in 0..10 {
            let mut f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
            f[13] = if i >= 5 { 0.90 } else { 0.15 };
            feat_obs.push(ResidualObservation {
                sku: "b200".into(),
                family: "rows".into(),
                physics_seconds: 1.0e-4,
                observed_seconds: if i >= 5 { 1.7e-4 } else { 0.9e-4 },
                features: Some(f),
                base_is_rime: false,
                group_id: None,
            });
        }
        let gated_cal = ResidualCalibrator::fit(&feat_obs, &FitConfig::default()).unwrap();
        assert!(gated_cal.gbdt.is_some());
        assert!(gated_cal.gbdt_active_for(Some("b200"), Some("gemm")));
        assert!(!gated_cal.gbdt_active_for(Some("b200"), Some("recurrence")));
        assert!(!gated_cal.gbdt_active_for(Some("b200"), Some("rows")));
        assert!(!gated_cal.gbdt_active_for(Some("b300"), Some("gemm")));

        let mut low_f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
        low_f[13] = 0.15;
        low_f[10] = 1.0;
        low_f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
        let mut high_f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
        high_f[13] = 0.95;
        high_f[10] = 1.5;
        high_f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
        let mut fallback_high_f = high_f.clone();
        fallback_high_f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 0.0;

        // Inside the >= 8-row Rime-priced cell: identical physics_seconds yields distinct distributions.
        let est_low = gated_cal
            .predict_with_features(1.0e-4, Some("b200"), Some("gemm"), Some(&low_f), true)
            .unwrap();
        let est_high = gated_cal
            .predict_with_features(1.0e-4, Some("b200"), Some("gemm"), Some(&high_f), true)
            .unwrap();
        assert!(est_high.mu_seconds > est_low.mu_seconds * 1.4);

        // Lean-only candidate (`base_is_rime = false`, `rime_priced = 0.0`) queried inside an
        // otherwise eligible cell keeps the gate strictly OFF and matches Layer 1 identically.
        let gemm_l1 = gated_cal.predict(1.0e-4, Some("b200"), Some("gemm")).unwrap();
        let gemm_fallback = gated_cal
            .predict_with_features(
                1.0e-4,
                Some("b200"),
                Some("gemm"),
                Some(&fallback_high_f),
                false,
            )
            .unwrap();
        assert_eq!(gemm_fallback, gemm_l1);

        // Contradictory `base_is_rime` vs `features[rime_priced]` fails loudly on both fit and predict.
        assert!(
            gated_cal
                .predict_with_features(1.0e-4, Some("b200"), Some("gemm"), Some(&fallback_high_f), true)
                .is_err()
        );
        assert!(
            gated_cal
                .predict_with_features(1.0e-4, Some("b200"), Some("gemm"), Some(&high_f), false)
                .is_err()
        );
        let bad_obs = vec![ResidualObservation {
            sku: "b200".into(),
            family: "gemm".into(),
            physics_seconds: 1.0e-4,
            observed_seconds: 1.2e-4,
            features: Some(fallback_high_f),
            base_is_rime: true,
            group_id: None,
        }];
        assert!(ResidualCalibrator::fit(&bad_obs, &FitConfig::default()).is_err());

        // Cell populated only by >= 8 fallback receipts keeps the gate strictly OFF even if queried
        // with `base_is_rime = true`.
        let rows_l1 = gated_cal.predict(1.0e-4, Some("b200"), Some("rows")).unwrap();
        let rows_with_feat = gated_cal
            .predict_with_features(1.0e-4, Some("b200"), Some("rows"), Some(&high_f), true)
            .unwrap();
        assert_eq!(rows_with_feat, rows_l1);

        // Fallback-only dataset (>= 8 fallback rows, 0 Rime-priced rows) fits no GBDT at all.
        let fallback_only: Vec<ResidualObservation> = feat_obs
            .iter()
            .filter(|o| !o.base_is_rime)
            .cloned()
            .collect();
        let fallback_cal =
            ResidualCalibrator::fit(&fallback_only, &FitConfig::default()).unwrap();
        assert!(fallback_cal.gbdt.is_none());
        assert!(!fallback_cal.gbdt_active_for(Some("b200"), Some("rows")));

        // Sparse cell (< 8 rows) and unseen SKU: gate is strictly OFF -> identical to Layer 1.
        let sparse_l1 = gated_cal.predict(1.0e-4, Some("b200"), Some("recurrence")).unwrap();
        let sparse_low = gated_cal
            .predict_with_features(1.0e-4, Some("b200"), Some("recurrence"), Some(&low_f), true)
            .unwrap();
        let sparse_high = gated_cal
            .predict_with_features(1.0e-4, Some("b200"), Some("recurrence"), Some(&high_f), true)
            .unwrap();
        assert_eq!(sparse_low, sparse_l1);
        assert_eq!(sparse_high, sparse_l1);
        let unseen_l1 = gated_cal.predict(1.0e-4, Some("b300"), Some("gemm")).unwrap();
        let unseen_high = gated_cal
            .predict_with_features(1.0e-4, Some("b300"), Some("gemm"), Some(&high_f), true)
            .unwrap();
        assert_eq!(unseen_high, unseen_l1);

        // Standalone generic `GbdtEnsemble` supports arbitrary feature widths (e.g. 2), while
        // `ResidualCalibrator::from_cells_with_gbdt` rejects any width != `RESIDUAL_FEATURE_COUNT`.
        let small_gbdt = GbdtEnsemble::from_parts(
            2,
            0.01,
            -1.0,
            1.0,
            vec![crate::gbdt::GbdtMember {
                base_score: 0.0,
                trees: vec![crate::gbdt::RegressionTree {
                    nodes: vec![crate::gbdt::TreeNode {
                        feature: u16::MAX,
                        left: 0,
                        right: 0,
                        value: 0.0,
                    }],
                }],
            }],
        )
        .expect("standalone GbdtEnsemble remains generic over feature_dim");
        let bad_restore = ResidualCalibrator::from_cells_with_gbdt(
            gated_cal.global_bias,
            gated_cal.global_var,
            gated_cal.global_count,
            gated_cal.min_log_residual,
            gated_cal.max_log_residual,
            gated_cal.sku_cells.clone(),
            gated_cal.family_cells.clone(),
            gated_cal.pair_cells.clone(),
            gated_cal.feature_cell_counts.clone(),
            gated_cal.min_gbdt_cell_rows,
            Some(small_gbdt),
        );
        assert!(
            matches!(bad_restore, Err(BoundsError::InvalidModel(_))),
            "ResidualCalibrator restore must reject non-23-feature GBDT ensembles"
        );

        // Exactly 8 feature rows (paired fast/slow INSIDE every group so ranking Hessians are
        // non-trivial) with default min_samples_leaf=8 cannot learn any split:
        // fit must drop the 0-split ensemble and keep gbdt_active_for == false.
        let eight_rows: Vec<ResidualObservation> = (0..8)
            .map(|i| {
                let is_high = i % 2 == 1;
                let mut f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
                f[13] = if is_high { 0.92 } else { 0.15 };
                f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
                ResidualObservation {
                    sku: "b200".into(),
                    family: "gemm".into(),
                    physics_seconds: 1.0e-4,
                    observed_seconds: if is_high { 1.65e-4 } else { 0.85e-4 },
                    features: Some(f),
                    base_is_rime: true,
                    group_id: Some(format!("shape_{}", i / 2)),
                }
            })
            .collect();
        let eight_default = ResidualCalibrator::fit(&eight_rows, &FitConfig::default()).unwrap();
        assert!(eight_default.gbdt().is_none());
        assert!(!eight_default.has_learned_gbdt());
        assert!(!eight_default.gbdt_active_for(Some("b200"), Some("gemm")));
        assert_eq!(
            eight_default
                .predict_with_features(1.0e-4, Some("b200"), Some("gemm"), Some(&high_f), true)
                .unwrap(),
            eight_default.predict(1.0e-4, Some("b200"), Some("gemm")).unwrap(),
        );
        // Same 8 rows with min_samples_leaf=2 DO learn real splits and activate Layer 2.
        let leaf2_cfg = GbdtConfig {
            min_samples_leaf: 2,
            ..GbdtConfig::default()
        };
        let eight_split = ResidualCalibrator::fit(&eight_rows, &with_gbdt(leaf2_cfg)).unwrap();
        assert!(eight_split.has_learned_gbdt());
        assert!(eight_split.gbdt_active_for(Some("b200"), Some("gemm")));

        // Public ResidualCalibrator::fit + predict_with_features end-to-end ranking flip:
        // non-uniform physics_seconds inside each group with slow-tail L2 noise on feature 10.
        // With tight tree budget, ranking_weight=0 spends splits on the slow tail and misorders
        // the top pair, while ranking_weight=6.0 flips public calibrated ordering to the true winner.
        let mut ranked_obs = Vec::new();
        for g in 0..16usize {
            let scale = ((g % 4) as f64 - 1.5) * 0.2;
            let specs: [(f64, f64, f64, f64); 6] = [
                (0.10, 0.0, 0.08 + scale, -0.05),
                (0.90, 0.0, 0.00 + scale, 0.25),
                (0.50, 0.1, 1.20 + scale, -0.45),
                (0.50, 0.9, 2.00 + scale, 0.55),
                (0.50, 0.2, 2.80 + scale, -0.40),
                (0.50, 0.8, 3.60 + scale, 0.50),
            ];
            for (f13, f10, log_phys, resid) in specs {
                let mut f = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
                f[13] = f13;
                f[10] = f10;
                f[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
                let phys_s = 1.0e-4 * log_phys.exp();
                let obs_s = phys_s * resid.exp();
                ranked_obs.push(ResidualObservation {
                    sku: "b200".into(),
                    family: "gemm".into(),
                    physics_seconds: phys_s,
                    observed_seconds: obs_s,
                    features: Some(f),
                    base_is_rime: true,
                    group_id: Some(format!("gemm_shape_{g}")),
                });
            }
        }
        let l2_rank_cfg = GbdtConfig {
            num_members: 8,
            max_trees: 3,
            learning_rate: 0.15,
            max_leaf_nodes: 2,
            max_depth: 1,
            min_samples_leaf: 4,
            ranking_weight: 0.0,
            seed: 42,
            ..GbdtConfig::default()
        };
        let lm_rank_cfg = GbdtConfig {
            ranking_weight: 6.0,
            ranking_sigma: 3.0,
            ..l2_rank_cfg
        };
        let cal_l2 = ResidualCalibrator::fit(&ranked_obs, &with_gbdt(l2_rank_cfg)).unwrap();
        let cal_lm = ResidualCalibrator::fit(&ranked_obs, &with_gbdt(lm_rank_cfg)).unwrap();
        let mut q_fast = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
        q_fast[13] = 0.10;
        q_fast[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
        let mut q_spill = vec![0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
        q_spill[13] = 0.90;
        q_spill[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
        let phys_fast = 1.0e-4 * (0.08f64).exp();
        let phys_spill = 1.0e-4;
        let l2_est_fast = cal_l2
            .predict_with_features(phys_fast, Some("b200"), Some("gemm"), Some(&q_fast), true)
            .unwrap();
        let l2_est_spill = cal_l2
            .predict_with_features(phys_spill, Some("b200"), Some("gemm"), Some(&q_spill), true)
            .unwrap();
        let lm_est_fast = cal_lm
            .predict_with_features(phys_fast, Some("b200"), Some("gemm"), Some(&q_fast), true)
            .unwrap();
        let lm_est_spill = cal_lm
            .predict_with_features(phys_spill, Some("b200"), Some("gemm"), Some(&q_spill), true)
            .unwrap();
        assert!(
            l2_est_spill.mu_seconds < l2_est_fast.mu_seconds,
            "pure L2 baseline under tight budget should misorder spilling candidate first: spill={} fast={}",
            l2_est_spill.mu_seconds,
            l2_est_fast.mu_seconds
        );
        assert!(
            lm_est_fast.mu_seconds < lm_est_spill.mu_seconds,
            "LambdaMART must flip public ResidualCalibrator ordering to true fastest: fast={} spill={}",
            lm_est_fast.mu_seconds,
            lm_est_spill.mu_seconds
        );

        // Replacing via `with_gbdt` with a 0-split 23-feature GBDT normalizes cleanly to None
        // and updates `eligible_gbdt_cells` atomically.
        let zero_split_gbdt = GbdtEnsemble::from_parts(
            crate::gbdt::RESIDUAL_FEATURE_COUNT,
            0.01,
            -1.0,
            1.0,
            vec![
                crate::gbdt::GbdtMember {
                    base_score: 0.25,
                    trees: vec![],
                },
                crate::gbdt::GbdtMember {
                    base_score: 0.25,
                    trees: vec![crate::gbdt::RegressionTree {
                        nodes: vec![crate::gbdt::TreeNode {
                            feature: 0,
                            left: 0,
                            right: 0,
                            value: 0.05,
                        }],
                    }],
                },
            ],
        )
        .unwrap();
        let legacy_zero_split = gated_cal.with_gbdt(Some(zero_split_gbdt)).unwrap();
        assert!(legacy_zero_split.gbdt().is_none());
        assert!(!legacy_zero_split.has_learned_gbdt());
        assert!(!legacy_zero_split.gbdt_active_for(Some("b200"), Some("gemm")));
        assert_eq!(
            legacy_zero_split
                .predict_with_features(1.0e-4, Some("b200"), Some("gemm"), Some(&high_f), true)
                .unwrap(),
            legacy_zero_split
                .predict(1.0e-4, Some("b200"), Some("gemm"))
                .unwrap(),
        );

        // Empty group_id is rejected loudly.
        let mut empty_gid = eight_rows[0].clone();
        empty_gid.group_id = Some(String::new());
        assert!(ResidualCalibrator::fit(&[empty_gid], &FitConfig::default()).is_err());

        // Flattened contiguous GBDT arena matches tree-walking `GbdtEnsemble::predict_mean_and_var` bit-for-bit.
        let shipped = crate::quote::shipped();
        let ens = shipped.gbdt.as_ref().expect("shipped calibrator carries GBDT");
        let flat = shipped.flat_gbdt.as_ref().expect("shipped calibrator carries flat GBDT");
        for seed in 0..8u32 {
            let mut x = [0.0f64; crate::gbdt::RESIDUAL_FEATURE_COUNT];
            for (i, slot) in x.iter_mut().enumerate() {
                *slot = ((i as u32 * 37 + seed * 17) % 100) as f64 * 0.01;
            }
            x[crate::gbdt::RIME_PRICED_FEATURE_IDX] = 1.0;
            let (e_mu, e_var) = ens.predict_mean_and_var(&x).expect("ensemble predict");
            let (f_mu, f_var) = flat.predict_mean_and_var(&x).expect("flat predict");
            assert_eq!(f_mu.to_bits(), e_mu.to_bits(), "seed {seed} mean mismatch");
            assert_eq!(f_var.to_bits(), e_var.to_bits(), "seed {seed} var mismatch");
        }
    }
}
