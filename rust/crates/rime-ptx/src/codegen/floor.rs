//! The floor a launch's own work puts under its time (row 20063's gate).
//!
//! nvgpu-lean's `NV.Bounds.launchBound` charges a launch's work (`protocol::emitted_work`, its `NV.Bounds.Work`) the
//! part's capacities: the L2 slices for the distinct bytes it reads and writes, and the active SMs (`min(sms, ctas)`)
//! for its shared bytes, TMA units, and tensor cores so per-SM work bounds and `LOADS_IN_FLIGHT` compare on the same
//! active SM count.
//!
//! Beside those, Little's law for its plain global loads: each sector a plain load is the first of the launch to read
//! leaves an L2 slice for its SM, no sooner than the part's nearest L2 hit, while its warp holds it in flight; an SM
//! holds at most as many CTAs as its threads, shared memory and CTA slots allow, each with at most the sectors its
//! warps had in flight at once. So no run takes fewer cycles than those sectors times the latency over the sectors the
//! SMs the launch occupies hold in flight. A launch bound by that term waits on its loads one at a time, whatever the
//! memory's bandwidth: what row 20063's transposing stager did, at about 170 times the time its bytes needed.

use rime_facts::TargetSm;
use rime_facts::bounds::{Bound, BoundTerm, Capacity, Demand, ExactRate, SkuBounds, WorkloadDemands};
use rime_facts::catalog::pinned_facts_for;
use rime_facts::nvgpu_lean::NvgpuLeanFacts;
use rime_facts::quote::sku_of;

use crate::codegen::ir::GeneratedKernel;
use crate::codegen::protocol::{EmittedWork, emitted_work};
use crate::codegen::tma::{BufferContract, KernelParamBinding};

/// The resource of Little's law's term.
pub const LOADS_IN_FLIGHT: &str = "plain loads in flight";

/// How a launch runs: its CTAs, and the threads and shared bytes of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchShape {
    pub ctas: u64,
    pub threads: u32,
    pub smem_bytes: u32,
}

/// Evidence for the modeled launch of the emitted PTX. Integer buffers
/// use the audit's evenly split offsets, so a data-dependent program's
/// certificate covers that partition only. Collecting this traverses every
/// cluster and belongs in an offline comparison.
#[derive(Debug)]
pub struct Evidence {
    pub digest: [u8; 32],
    pub shape: LaunchShape,
    pub work: EmittedWork,
    pub bound: Bound,
}

impl Evidence {
    /// Count the ABI's launch on the interpreter's inputs, including padding.
    pub fn of(
        generated: &GeneratedKernel,
        args: &[BufferContract],
        results: &[BufferContract],
        scalars: &[KernelParamBinding],
    ) -> Result<Self, String> {
        let abi = &generated.formal_abi;
        let sm = generated.module.target_sm;
        let [kernel] = &generated.module.kernels[..] else {
            return Err("a generated entry must have one body".into());
        };
        let text = generated.module.emit_text()?;
        crate::codegen::abi::verify_ptx_header_matches_abi(&text, &generated.symbol, abi)?;
        let launch = abi.eval_launch(sm, args, results, scalars, None).map_err(|e| e.to_string())?;
        let work = emitted_work((kernel, generated.turns), abi, sm, (args, results), scalars)?;
        let shape = LaunchShape {
            ctas: launch.grid().into_iter().map(u64::from).product(),
            threads: abi.required_block.into_iter().product(),
            smem_bytes: abi.smem_bytes,
        };
        let bound = emitted_floor(sm, &work, shape)?;
        Ok(Self { digest: abi.ptx_blake3, shape, work, bound })
    }
}

/// The inputs to Lean's `Rime.Flight.checkedChoice`, all in clock cycles.
/// Each row carries the launch's floor and quoted price. The price gap
/// applies to the candidate set supplied, subject to the timing hypothesis
/// of `checked_choice_gap`, not to arbitrary implementations of the math.
#[derive(Debug)]
pub struct Choice {
    pub rows: Vec<(u128, u128)>,
    pub selected: usize,
    pub price: u128,
    pub lower: u128,
}

/// Check a selector against the launches it actually considered. Bound
/// each price from below by the corresponding hardware floor. The caller
/// supplies alternative implementations of the same modeled workload.
pub fn certify_choice(choices: &[(&Evidence, u128)], selected: usize) -> Result<Choice, String> {
    check_rows(choices.iter().map(|&(evidence, quoted)| {
        let floor = evidence.bound.cycles().map_err(|e| e.to_string())?;
        Ok((evidence.bound.gpu.as_str(), floor, quoted))
    }), selected)
}

/// A sequence with a dependency between every consecutive pair of
/// launches. `quoted` includes the whole sequence in device cycles.
#[derive(Debug)]
pub struct Serial<'a> {
    pub launches: &'a [&'a Evidence],
    pub quoted: u128,
}

/// The two independent terms of a serial plan's hardware bound.
#[derive(Debug, Clone, Copy)]
pub struct SerialBound<'a> {
    pub gpu: &'a str,
    pub external_bytes: u128,
    pub dram_cycles: u128,
    pub launch_cycles: u128,
}

impl SerialBound<'_> {
    pub fn cycles(&self) -> u128 {
        self.launch_cycles.max(self.dram_cycles)
    }
}

impl Serial<'_> {
    /// NV.Bounds.planCycles for an initially cold device. Every byte
    /// read before any write must have reached the device at least
    /// once. With no cross-launch alias map, earlier writes can account
    /// for at most their total size (`Rime.Flight.external_reads`).
    pub fn cold_bound(&self) -> Result<SerialBound<'_>, String> {
        let first = self.launches.first().ok_or("the sequence has no launch")?;
        let mut cycles = 0u128;
        let mut written = 0u128;
        let mut incoming = 0u128;
        for launch in self.launches {
            if launch.bound.gpu != first.bound.gpu {
                return Err("the serial launches target different devices".into());
            }
            let time = launch.bound.cycles().map_err(|e| e.to_string())?;
            cycles = cycles.checked_add(time).ok_or("serial duration exceeds u128 cycles")?;
            incoming = incoming.max(u128::from(launch.work.dram_candidates).saturating_sub(written));
            written += u128::from(launch.work.write_bytes);
        }
        let hardware = SkuBounds::for_sku(&first.bound.gpu).map_err(|e| e.to_string())?;
        let memory = hardware.roofline_bound("external reads", &WorkloadDemands {
            dram_bytes: incoming,
            ..WorkloadDemands::default()
        }).map_err(|e| e.to_string())?;
        Ok(SerialBound {
            gpu: &first.bound.gpu,
            external_bytes: incoming,
            dram_cycles: memory.cycles().map_err(|e| e.to_string())?,
            launch_cycles: cycles,
        })
    }
}

/// Check a choice of serial implementations of the same workload.
/// This certificate assumes a cold start and does not apply to a
/// graph in which any of a row's launches may overlap.
pub fn certify_serial(choices: &[Serial<'_>], selected: usize) -> Result<Choice, String> {
    check_rows(choices.iter().map(|choice| {
        let bound = choice.cold_bound()?;
        Ok((bound.gpu, bound.cycles(), choice.quoted))
    }), selected)
}

fn check_rows<'a>(
    choices: impl Iterator<Item = Result<(&'a str, u128, u128), String>>,
    selected: usize,
) -> Result<Choice, String> {
    let mut device = None;
    let mut rows = Vec::with_capacity(choices.size_hint().0);
    for choice in choices {
        let (gpu, floor, quoted) = choice?;
        if device.replace(gpu).is_some_and(|previous| previous != gpu) {
            return Err("the choices are for different devices".into());
        }
        rows.push((floor, quoted.max(floor)));
    }
    let &(mut lower, price) = rows.get(selected).ok_or("the selected launch is absent")?;
    for &(floor, other) in &rows {
        if price > other {
            return Err(format!("a launch priced at {other} cycles beats the selection's {price}"));
        }
        lower = lower.min(floor);
    }
    if lower == 0 {
        return Err("a zero cycle floor gives no finite multiplicative gap".into());
    }
    Ok(Choice { rows, selected, price, lower })
}

/// The cycles no run on `sm`'s catalog part of a launch of `shape` that does `work` beats: nvgpu-lean's launch bound of
/// the work and Little's law of its plain loads.
pub fn emitted_floor(sm: TargetSm, work: &EmittedWork, shape: LaunchShape) -> Result<Bound, String> {
    let sku = sku_of(sm).ok_or_else(|| format!("{sm:?} has no catalog part"))?;
    let facts = pinned_facts_for(sku).ok_or_else(|| format!("{sku} has no nvgpu-lean facts"))?;
    let sms = facts.sms.map(|sms| u64::from(sms.get())).ok_or_else(|| format!("{sku} has no SM count"))?;
    let active_sms = sms.min(shape.ctas.max(1));
    let mut active_facts = facts.clone();
    active_facts.sms = std::num::NonZeroU32::new(active_sms as u32);
    let bounds = SkuBounds::from_facts(&active_facts).map_err(|e| format!("{sku}: {e:?}"))?;
    let macs = |bits: u32| u128::from(work.macs.get(&bits).copied().unwrap_or(0));
    let demands = WorkloadDemands {
        l2_bytes: u128::from(work.read_bytes) + u128::from(work.write_bytes),
        l1_bytes: work.shared_bytes.into(),
        tma_bytes: work.tma_bytes.into(),
        macs_16: macs(16),
        macs_tf32: macs(32),
        macs_8: macs(8),
        macs_4: macs(4).checked_sub(work.macs_4_k96.into()).ok_or("K96 work exceeds all FP4 work")?,
        macs_4_k96: work.macs_4_k96.into(),
        macs_f64: macs(64),
        ..WorkloadDemands::default()
    };
    let mut bound = bounds.roofline_bound("emitted", &demands).map_err(|e| format!("{sku}: {e:?}"))?;
    if work.load_sectors > 0 {
        let latency = facts.l2_near_hit_latency.ok_or_else(|| format!("{sku} has no L2 hit latency"))?;
        let resident = resident_ctas(facts, shape).map_err(|missing| format!("{sku} has no {missing}"))?;
        let in_flight = u128::from(resident) * u128::from(work.load_sectors_in_flight);
        let rate = ExactRate::new(in_flight, latency.into()).map_err(|e| format!("{e:?}"))?;
        bound.terms.push(BoundTerm {
            resource: LOADS_IN_FLIGHT.into(),
            unit: "32-byte sectors".into(),
            demand: Demand::Rate(Capacity { instances: active_sms.into(), rate }, work.load_sectors.into()),
        });
    }
    Ok(bound)
}

/// The most CTAs of `shape` one SM holds at once, by its threads, shared memory and CTA slots (registers, which
/// `ptxas` assigns, can only hold fewer); the name of a fact the part lacks otherwise.
fn resident_ctas(facts: &NvgpuLeanFacts, shape: LaunchShape) -> Result<u64, &'static str> {
    let fact = |value: Option<i64>, name: &'static str| value.and_then(|v| u64::try_from(v).ok()).ok_or(name);
    let slots = fact(facts.max_ctas_per_sm, "CTA slots per SM")?;
    let threads = fact(facts.max_threads_per_sm, "threads per SM")? / u64::from(shape.threads.max(1));
    let smem = fact(facts.smem_per_sm, "shared memory per SM")?;
    let reserved = fact(facts.smem_reserved_per_cta, "shared memory reserved per CTA")?;
    let by_smem = smem / (u64::from(shape.smem_bytes) + reserved);
    Ok(slots.min(threads).min(by_smem).max(1))
}

/// Whether the launch is bound by its work rather than by how it waits for it: a floor whose binding term is Little's
/// law of its plain loads is refused, naming the cycles that term needs and those of the term binding beside it.
pub fn work_binds(bound: &Bound) -> Result<(), String> {
    let cycles = |term: &BoundTerm| term.demand.cycles().map_err(|e| format!("{}: {e:?}", term.resource));
    let mut flight = None;
    let mut most: Option<(&str, u128)> = None;
    for term in &bound.terms {
        let need = cycles(term)?;
        if term.resource == LOADS_IN_FLIGHT {
            flight = Some(need);
        } else if most.is_none_or(|(_, cycles)| need > cycles) {
            most = Some((&term.resource, need));
        }
    }
    match (flight, most) {
        (Some(flight), Some((resource, cycles))) if flight > cycles => Err(format!(
            "its plain loads wait one sector batch at a time: {flight} cycles in flight against {cycles} of {resource}"
        )),
        (Some(flight), None) if flight > 0 => Err(format!("its plain loads wait {flight} cycles and nothing else binds")),
        _ => Ok(()),
    }
}
