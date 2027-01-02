//! Turns a program into operations in an order that need not be kept, with a place for everything they compute.
//!
//! What a caller runs is what one device does of the program ([`partition`](crate::partition)), as work in order
//! ([`frames`]). On a device that runs Rime's kernels,
//! composites Rime knows and plain matrix products become kernels of their own, and all else loops that are as few as
//! there need to be ([`fuse`](crate::fuse)). A value that updates another is computed where that is, if nothing needs
//! the other any more, and what is made long before it is needed is held only as long as it takes ([`ahead`]). [`rime_graph`]
//! then finds which operations need their order and packs what only they see, and
//! its checker accepts the plan before anything runs by it.

mod stacks;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use rime_canon::framing::to_hex;
use rime_facts::TargetSm;
pub use rime_facts::{online_cal::NodeSiliconProfile, quote::PlanningContext};
use rime_facts::catalog::{catalog_skus, pinned_facts_for};
use rime_facts::quote::{sku_of, sku_of_device};
use rime_graph::{Access, AccessKind, Memory};
pub use crate::placement::Schedule;
use rime_xla::loops::LoopTarget;
use rime_xla::wire::{ArchSuffix, DeviceTarget};

use crate::Error;
use crate::ahead;
use crate::composed::{compact_zero_scatter_adds, fold_batch_summed_dots, for_kernels, narrow_exact_dots};
use crate::eval::literal;
use crate::exchange::{Exchange, Kind};
use crate::fingerprint::fingerprint;
pub use crate::frames::Constant;
use crate::frames::{Doing, Frame, Turns, Work, frames};
use crate::fuse::{Fuser, Views};
use crate::kernel::{Kernel, Kernels, Plain};
use crate::number::Element;
use crate::options::{Options, inverse_perm, is_canonical_minor_to_major, major_to_minor, permute_dims, unpermute_dims};
use crate::partition::{Local, Speeds, partition};
use crate::program::{Binary, Node, Op, Origin, Param, Program, Shape, Space, Value};
use crate::sharding::{Placements, Split};

type BoundPlain = (Plain, Vec<u64>);

/// What programs are compiled for.
#[derive(Clone, Debug, Default)]
pub struct Target {
    /// The device whose kernels to use, and the only thing to use; `None` where every operation is computed by its
    /// definition.
    pub device: Option<DeviceTarget>,
    /// Driver device name, where known. Cards of one compute capability
    /// can have different memory, tensor core and interconnect rates.
    pub model: String,
    /// Devices that programs can run on.
    pub devices: Vec<i64>,
    /// The owner and local ordinal of each global device. The default
    /// topology has one process and numbers devices by local ordinal.
    pub topology: crate::cluster::Topology,
    /// Directed physical device pairs that can address one another.
    /// Absent links use the transport's registered buffers.
    pub peers: BTreeSet<(i64, i64)>,
    /// Bytes of memory that a program can have on each, with its arguments and results. `None` where nobody has to care.
    pub memory: Option<u64>,
    /// Per-global-device available memory budget in bytes (falls back to `memory` when absent).
    pub device_memory: BTreeMap<i64, u64>,
    /// What its compiles found of Rime's kernels, which the next compile for it takes again; not what it is.
    pub kernels: Kernels,
}

/// Default CUDA driver PTX ISA ceiling shared by live CUDA devices and offline AOT compilation
/// when no explicit `driver_ptx` topology option is supplied (CUDA 12.8 -> PTX 8.7).
pub const DEFAULT_DRIVER_PTX: (u16, u16) = (8, 7);

/// Parses a `"major.minor"` PTX ISA version string (such as `"9.0"` or `"8.8"`).
fn parse_ptx_version(text: &str) -> Result<(u16, u16), Error> {
    let (maj, min) = text
        .trim()
        .split_once('.')
        .ok_or_else(|| Error::invalid(format!("invalid driver_ptx {text:?}: expected \"major.minor\"")))?;
    let major = maj
        .parse::<u16>()
        .map_err(|_| Error::invalid(format!("invalid driver_ptx major in {text:?}")))?;
    let minor = min
        .parse::<u16>()
        .map_err(|_| Error::invalid(format!("invalid driver_ptx minor in {text:?}")))?;
    if major == 0 {
        return Err(Error::invalid(format!("invalid driver_ptx {text:?}: major must be > 0")));
    }
    Ok((major, minor))
}

/// Whether a collective uses the 1-word scalar `rime_word_maximum` direct peer kernel.
pub(crate) fn is_peer_word_maximum(what: &Exchange, shapes: &[Shape]) -> bool {
    matches!(what.peer_route(shapes), Some(crate::exchange::PeerRoute::WordMaximum(_)))
}

/// Whether a direct peer collective uses the pull-based `rime_peer_reduce` kernel
/// (`ReduceScatter` or tensor `AllReduce`), requiring fixed disjoint peer-published source buffers.
pub(crate) fn is_peer_reduce(what: &Exchange, shapes: &[Shape]) -> bool {
    matches!(what.peer_route(shapes), Some(crate::exchange::PeerRoute::Reduce { .. }))
}

impl Target {
    /// Builds an offline CUDA compiler target from a SKU, architecture, or mesh description
    /// (for example `"b300:8"`, `"h100:2x4"`, `"8xB200"`, `"sm_103a"`, or `"NVIDIA H100 80GB HBM3"`)
    /// without opening a CUDA driver or requiring a live GPU. All hardware defaults are derived
    /// from `rime-facts`.
    pub fn cuda_offline(spec: &str, options: &[(String, crate::Value)]) -> Result<Self, Error> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(Error::invalid("offline CUDA topology name must not be empty"));
        }
        let parse_mesh = |mesh: &str| -> Option<usize> {
            let mut total = 1usize;
            for part in mesh.split(['x', 'X']) {
                let n = part.parse::<usize>().ok().filter(|&n| n > 0)?;
                total = total.checked_mul(n)?;
            }
            Some(total)
        };
        let (device_name, spec_count) = if let Some((lhs, rhs)) = trimmed.rsplit_once(':')
            && let Some(n) = parse_mesh(rhs)
        {
            (lhs.trim(), Some(n))
        } else if let Some((lhs, rhs)) = trimmed.split_once(['x', 'X'])
            && let Ok(n) = lhs.trim().parse::<usize>()
            && n > 0
            && !rhs.trim().is_empty()
        {
            (rhs.trim(), Some(n))
        } else {
            (trimmed, None)
        };
        let skus = catalog_skus();
        let resolved_sku = sku_of_device(device_name, None, false);
        let catalog_entry = resolved_sku.as_deref().and_then(|sku| {
            skus.iter().find(|((k, _), _)| k.eq_ignore_ascii_case(sku))
        });
        let (sm, entry) = if let Some(((_, isa), spec)) = catalog_entry {
            let mut sm = TargetSm::parse_exact(isa)
                .map_err(|e| Error::invalid(format!("catalog ISA {isa:?} for {device_name:?}: {e}")))?;
            if let Some((major, minor)) = sm.compute_capability()
                && major >= 9
                && !sm.is_arch_accelerated()
            {
                let accel = format!("sm_{major}{minor}a");
                if let Ok(a) = TargetSm::parse_exact(&accel) {
                    sm = a;
                }
            }
            (sm, Some(spec))
        } else {
            let lower = device_name.to_ascii_lowercase();
            // Bare generation names without an underscore (`sm90`, `sm100`, `sm103`, `sm86`)
            // resolve to their accelerated catalog variant when one exists; explicit PTX targets
            // (`sm_90`, `sm_90a`) stay exact and never silently promote `sm_90` -> `sm_90a`.
            let direct = if let Some(rest) = lower.strip_prefix("sm").filter(|r| !r.starts_with('_')) {
                TargetSm::parse_exact(&format!("sm_{rest}a"))
                    .or_else(|_| TargetSm::parse_exact(&format!("sm_{rest}")))
            } else {
                TargetSm::parse_exact(device_name)
            };
            let sm = direct.map_err(|_| {
                Error::invalid(format!("unknown offline CUDA topology {spec:?}"))
            })?;
            let fallback_sku = sku_of(sm);
            let entry = fallback_sku.and_then(|sku| {
                skus.iter()
                    .find(|((k, _), _)| k.eq_ignore_ascii_case(sku))
                    .map(|(_, s)| s)
            });
            (sm, entry)
        };
        let (major, minor) = sm
            .compute_capability()
            .ok_or_else(|| Error::invalid(format!("target {sm:?} is not a CUDA architecture")))?;
        let sku_key = resolved_sku
            .as_deref()
            .or_else(|| sku_of(sm));
        let pinned = sku_key.and_then(pinned_facts_for);
        let facts = rime_xla::device_facts(sm, 0, 0)
            .map_err(|e| Error::invalid(format!("target {sm:?}: {e}")))?;
        let mut sm_count = entry
            .and_then(|e| e.multiprocessors)
            .or_else(|| pinned.and_then(|p| p.sms))
            .map(std::num::NonZeroU32::get)
            .unwrap_or(facts.multiprocessors);
        let mut smem_per_block_optin = entry
            .and_then(|e| e.shared_limit)
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| pinned.and_then(|p| p.smem_per_cta_max).and_then(|v| u32::try_from(v).ok()))
            .unwrap_or(facts.max_smem_bytes);
        let mut l2_bytes = entry
            .and_then(|e| e.l2_bytes)
            .and_then(|v| u64::try_from(v).ok())
            .or_else(|| pinned.and_then(|p| p.l2_bytes).and_then(|v| u64::try_from(v).ok()))
            .unwrap_or(0);
        let mut memory = entry
            .and_then(|e| e.memory)
            .and_then(|v| u64::try_from(v).ok());
        let set_unique_pos = |slot: &mut Option<usize>, label: &str, name: &str, n: i64| -> Result<(), Error> {
            let parsed = usize::try_from(n)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| Error::invalid(format!("invalid {name}: {n}")))?;
            if let Some(prev) = (*slot).filter(|&prev| prev != parsed) {
                return Err(Error::invalid(format!(
                    "conflicting offline CUDA topology {label}: {prev} vs {parsed}"
                )));
            }
            *slot = Some(parsed);
            Ok(())
        };
        let mut connect_peers = true;
        let mut slice_size_opt: Option<usize> = None;
        let mut opt_count: Option<usize> = None;
        let mut num_slices: Option<usize> = None;
        let mut driver_ptx: Option<(u16, u16)> = None;
        for (name, value) in options {
            match (name.as_str(), value) {
                ("num_devices" | "device_count", crate::Value::Integer(n)) => {
                    set_unique_pos(&mut opt_count, "device counts", name, *n)?;
                }
                ("num_slices", crate::Value::Integer(n)) => {
                    set_unique_pos(&mut num_slices, "num_slices", name, *n)?;
                }
                ("memory_bytes" | "memory", crate::Value::Integer(n)) => {
                    let bytes = u64::try_from(*n)
                        .map_err(|_| Error::invalid(format!("invalid {name}: {n}")))?;
                    memory = (bytes > 0).then_some(bytes);
                }
                ("sm_count", crate::Value::Integer(n)) => {
                    sm_count = u32::try_from(*n)
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| Error::invalid(format!("invalid sm_count: {n}")))?;
                }
                ("smem_per_block_optin", crate::Value::Integer(n)) => {
                    smem_per_block_optin = u32::try_from(*n)
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| Error::invalid(format!("invalid smem_per_block_optin: {n}")))?;
                }
                ("l2_bytes", crate::Value::Integer(n)) => {
                    l2_bytes = u64::try_from(*n)
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| Error::invalid(format!("invalid l2_bytes: {n}")))?;
                }
                ("driver_ptx", crate::Value::Text(s)) => {
                    driver_ptx = Some(parse_ptx_version(s)?);
                }
                ("peers", crate::Value::Bool(enabled)) => connect_peers = *enabled,
                ("devices_per_slice" | "slice_size", crate::Value::Integer(n)) => {
                    set_unique_pos(&mut slice_size_opt, "devices_per_slice", name, *n)?;
                }
                _ => {
                    return Err(Error::invalid(format!(
                        "offline CUDA topology has no option {name} of {value:?}"
                    )));
                }
            }
        }
        let slice_size = slice_size_opt.unwrap_or(8);
        let slice_total = match num_slices {
            Some(slices) => Some(
                slices
                    .checked_mul(slice_size)
                    .ok_or_else(|| Error::invalid("num_slices * devices_per_slice overflows usize"))?,
            ),
            None => None,
        };
        let mut reconciled: Option<usize> = None;
        for explicit in [spec_count, opt_count, slice_total].into_iter().flatten() {
            if let Some(prev) = reconciled.filter(|&prev| prev != explicit) {
                return Err(Error::invalid(format!(
                    "conflicting offline CUDA topology device counts: {prev} vs {explicit}"
                )));
            }
            reconciled = Some(explicit);
        }
        let count = reconciled.unwrap_or(1);
        let arch_suffix = if sm.is_arch_accelerated() || major >= 9 {
            ArchSuffix::Accelerated
        } else {
            ArchSuffix::Base
        };
        let min_ptx = sm
            .min_ptx_isa()
            .map(|(maj, min)| (maj as u16, min as u16))
            .unwrap_or(DEFAULT_DRIVER_PTX);
        let (ptx_major, ptx_minor) = driver_ptx.unwrap_or_else(|| DEFAULT_DRIVER_PTX.max(min_ptx));
        let device = DeviceTarget {
            sm_major: major as u16,
            sm_minor: minor as u16,
            arch_suffix,
            sm_count,
            clock_mhz: 0,
            smem_per_block_optin,
            l2_bytes,
            driver_ptx_major: ptx_major,
            driver_ptx_minor: ptx_minor,
        };
        let devices: Vec<i64> = (0..count as i64).collect();
        let mut peers = BTreeSet::new();
        if connect_peers {
            for slice in devices.chunks(slice_size) {
                for &src in slice {
                    for &dst in slice {
                        if src != dst {
                            peers.insert((src, dst));
                        }
                    }
                }
            }
        }
        let topology = if count > slice_size {
            let owners = (0..count)
                .map(|id| crate::cluster::Location {
                    process: (id / slice_size) as i32,
                    ordinal: (id % slice_size) as i32,
                    partition: (id / slice_size) as i32,
                })
                .collect();
            crate::cluster::Topology::with_owners(0, owners)
        } else {
            crate::cluster::Topology::default()
        };
        let model = entry
            .map(|e| e.device_kind.clone())
            .unwrap_or_else(|| format!("NVIDIA sm_{major}{minor}"));
        Ok(Self {
            device: Some(device),
            model,
            devices,
            topology,
            peers,
            memory,
            device_memory: BTreeMap::new(),
            kernels: Kernels::default(),
        })
    }

    /// Available memory budget for one global device id, falling back to `self.memory`.
    pub(crate) fn memory_of(&self, device: i64) -> Option<u64> {
        self.device_memory.get(&device).copied().or(self.memory)
    }

    /// The global devices assigned to a program with `partitions` partitions under `requested`.
    pub(crate) fn assigned_devices<'a>(&'a self, partitions: u32, requested: &'a [i64]) -> &'a [i64] {
        if requested.is_empty() {
            &self.devices[..self.devices.len().min(partitions as usize)]
        } else {
            requested
        }
    }

    /// Minimum memory budget across `assigned` global device ids and the limiting local device
    /// ordinal (or `-1` if no local assigned device attains the global minimum).
    pub(crate) fn memory_for(&self, assigned: &[i64]) -> (Option<u64>, i64) {
        let mut limit: Option<u64> = None;
        let mut limiting_local: Option<(u64, i64)> = None;
        for &id in assigned {
            let Some(bytes) = self.memory_of(id) else {
                continue;
            };
            limit = Some(limit.map_or(bytes, |cur| cur.min(bytes)));
            if let Ok(ord) = self.topology.local(id) {
                let ord = ord as i64;
                if limiting_local.is_none_or(|(best, best_ord)| bytes < best || (bytes == best && ord < best_ord)) {
                    limiting_local = Some((bytes, ord));
                }
            }
        }
        let limit = limit.or(self.memory);
        let ordinal = limiting_local
            .filter(|&(bytes, _)| Some(bytes) == limit)
            .map_or(-1, |(_, ord)| ord);
        (limit, ordinal)
    }

    /// All ranks in a direct group must be able to address each
    /// other, including when every device belongs to one process.
    fn connected(&self, devices: &[i64], what: &Exchange) -> bool {
        what.groups.iter().all(|group| group.iter().all(|&src| group.iter().all(|&dst| {
            src == dst || devices.get(src as usize).zip(devices.get(dst as usize))
                .is_some_and(|(&a, &b)| self.peers.contains(&(a, b)))
        })))
    }

    /// The catalog part used for pricing. An offline compile that names
    /// only the architecture uses its representative part.
    pub(crate) fn sku(&self) -> Option<String> {
        let sm = self.device?.to_target_sm()?;
        if self.model.is_empty() {
            return rime_facts::quote::sku_of(sm).map(str::to_owned);
        }
        // The link catalog also distinguishes form factors without
        // their own compute entry (notably A100 PCIe).
        Some(rime_facts::quote::sku_of_device(&self.model, None, false)
            .unwrap_or_else(|| self.model.clone()))
    }

    /// All ranks of a group must be able to access each other's devices directly over NVLink/P2P.
    /// Singleton groups only move their own data.
    fn direct(&self, devices: &[i64], what: &Exchange, shapes: &[Shape], speeds: &Speeds) -> bool {
        if self.device.is_none() || !self.connected(devices, what) {
            return false;
        }
        let max_group = what.groups.iter().map(Vec::len).max().unwrap_or(0);
        let peer_reduce_elem = |e: Element| {
            matches!(e, Element::F32 | Element::Bf16 | Element::F16 | Element::S32 | Element::U32)
        };
        let peer_reduce_op = |by: Binary| matches!(by, Binary::Add | Binary::Maximum | Binary::Minimum);
        match what.peer_route(shapes) {
            Some(
                crate::exchange::PeerRoute::AllGather
                | crate::exchange::PeerRoute::AllToAll
                | crate::exchange::PeerRoute::Permute
                | crate::exchange::PeerRoute::WordMaximum(_),
            ) => true,
            Some(crate::exchange::PeerRoute::Reduce { by, scatter: true }) => {
                // Direct pull-reduce reads `(R - 1)/R * B` bytes per rank — identical peer traffic
                // to ring ReduceScatter with 1 parallel pull instead of `R - 1` sequential hops.
                peer_reduce_op(by)
                    && !shapes.is_empty()
                    && shapes.iter().all(|s| peer_reduce_elem(s.element) && s.count() > 0)
            }
            Some(crate::exchange::PeerRoute::Reduce { by, scatter: false }) => {
                if !peer_reduce_op(by)
                    || shapes.is_empty()
                    || !shapes.iter().all(|s| peer_reduce_elem(s.element) && s.count() > 0)
                {
                    return false;
                }
                // Direct pull-reduce reads `(R - 1) * B` bytes per rank vs ring's `2*(R - 1)/R * B`.
                // For `R <= 2`, excess traffic is zero; for `R > 2`, direct pull wins when excess
                // peer traffic `((R - 1)*(R - 2)/R) * B / link_rate` fits inside NCCL launch
                // overhead (`speeds.start`), honoring caller-measured `rime.links` as well as SKU.
                if max_group <= 2 {
                    return true;
                }
                let link = speeds.link_rate(&what.groups);
                if !link.is_finite() || link <= 0.0 {
                    return false;
                }
                let total_bytes: f64 = shapes.iter().map(|s| s.bytes() as f64).sum();
                let r = max_group as f64;
                let extra_bytes = ((r - 1.0) * (r - 2.0) / r) * total_bytes;
                extra_bytes / link <= speeds.start
            }
            None => false,
        }
    }

    /// Loading the same code onto a different topology can change which
    /// tensors need registered storage. Replan when a used route changes.
    pub(crate) fn same_routes(&self, steps: &[Step], devices: &[i64], links: &[(Vec<u32>, f64)]) -> bool {
        let speeds = Speeds::of(self, links);
        self.same_routes_with(steps, devices, &speeds)
    }

    fn same_routes_with(&self, steps: &[Step], devices: &[i64], speeds: &Speeds) -> bool {
        steps.iter().all(|step| match &step.action {
            Action::Peer(what, shapes) => self.direct(devices, what, shapes, speeds),
            Action::Exchange(what, _) if what.kind == Kind::RaggedAllToAll => self.connected(devices, what),
            Action::Exchange(what, shapes) => !self.direct(devices, what, shapes, speeds),
            Action::Loop { steps, .. } => self.same_routes_with(steps, devices, speeds),
            _ => true,
        })
    }
}

/// Runtime active-CTA calculation for a dynamic-work-gated [`Loops`] launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageTilesPlan {
    pub expr: crate::program::DimExpr,
    pub gate: rime_ptx::codegen::loops::LinearDim0Gate,
}

impl StageTilesPlan {
    /// Active CTAs needed to cover rows `0..expr.eval(dynamic_extents).min(bound_0)`.
    pub fn eval(&self, dynamic_extents: &[u32]) -> u32 {
        self.gate.active_ctas(self.expr.eval(dynamic_extents))
    }

    /// Zero-allocation active-CTA evaluation reusing caller-provided `scratch` for `> 64`-node DAGs.
    pub fn eval_with_scratch(&self, dynamic_extents: &[u32], scratch: &mut Vec<i64>) -> u32 {
        self.gate.active_ctas(self.expr.eval_with_scratch(dynamic_extents, scratch))
    }

}

/// A program ready to run.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub program: Program,
    pub steps: Vec<Step>,
    /// What the host executes, or the checked per-rank CUDA placements.
    pub schedule: Schedule,
    /// Bytes of the two arenas together, on the rank needing the most.
    pub workspace: u64,
    /// Bytes held outside those arenas, including arguments and results.
    pub(crate) external: u64,
    pub tensors: Vec<Tensor>,
    /// The tensor of each argument and of each result.
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// The logical shapes of its results (with physical storage in `tensors[outputs[i]]` per `output_layouts`).
    pub results: Vec<Shape>,
    /// The part of each argument and of each result that each device has, where that is not all of it. All shapes here
    /// are of those parts.
    pub splits: (Vec<Option<Split>>, Vec<Option<Split>>),
    /// Additional global placement constraints on the caller's signature.
    pub(crate) placements: (Placements, Placements),
    /// The result that takes over each argument's memory, where one does.
    pub aliases: Vec<Option<usize>>,
    /// The same for the same program, options and target, whatever its values are called.
    pub fingerprint: String,
    pub(crate) sku: Option<String>,
    /// Per-stage active-CTA evaluators for dynamic-work-gated `Loops` launches, indexed by `Constant::StageTiles`.
    pub stage_tiles: Vec<StageTilesPlan>,
    /// Unique physical CTA projections of directly bound extents, with
    /// no per-launch stage-table entry.
    pub direct_tiles: Vec<StageTilesPlan>,
    /// Non-canonical dense `minor_to_major` layouts for `main` inputs (empty when all canonical).
    pub input_layouts: Vec<Option<Vec<usize>>>,
    /// Non-canonical dense `minor_to_major` layouts for `main` user outputs (empty when all canonical).
    pub output_layouts: Vec<Option<Vec<usize>>>,
}

/// Memory that steps work on.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Shape,
    /// What it holds before any step, unless that is up to the caller.
    pub constant: Option<Constant>,
    /// The memory it is in. One in the host's that the caller does not give is the executable's, apart from the plan's,
    /// as what the program offloads there is (`spaces`).
    pub space: Space,
    /// Whether this allocation is charged to the planned workspace.
    /// A view owns no allocation and inherits its root's charge.
    pub in_workspace: bool,
    /// Where what it holds was made, where the program says.
    pub origin: Option<Origin>,
    /// The root tensor and byte offset of a view. An in-place update may write the view once
    /// the old bytes are dead. The graph orders accesses against the root.
    pub within: Option<(usize, u64)>,
}

impl Tensor {
    pub(crate) fn root(tensors: &[Self], id: usize) -> usize {
        tensors[id].within.map_or(id, |(of, _)| of)
    }

    /// Its elements in row-major order, where they are the same in every run of the program's device number `device`.
    pub fn content(&self, device: u32, partitions: u32) -> Result<Option<Vec<u8>>, Error> {
        match &self.constant {
            None | Some(Constant::DynamicDim(_) | Constant::StageTiles(_) | Constant::LoopPasses(_) | Constant::Work(_)) => Ok(None),
            Some(Constant::Literal(elements)) => literal(elements, &self.shape).map(Some),
            Some(Constant::Device) => Ok(Some((device % partitions).to_le_bytes().to_vec())),
            Some(Constant::Replica) => Ok(Some((device / partitions).to_le_bytes().to_vec())),
        }
    }
}

/// One operation, or one kernel, and the tensors it works on.
#[derive(Clone, Debug)]
pub struct Step {
    pub action: Action,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
    /// Logical definitions by write position. Physical slots can be
    /// renamed and reused after this step without losing provenance.
    pub(crate) definitions: Vec<(usize, Value)>,
    /// Complete stacks whose initial seed was elided before this straight-line launch:
    /// each `(tensor, remaining)` counts how many subsequent in-place launches complete coverage.
    pub assembling: Vec<(usize, usize)>,
    /// True when this step was cloned by Rime's memory-budget rematerialization (`ahead::replay`).
    pub(crate) recomputed: bool,
}

impl Step {
    fn copy(from: usize, to: usize) -> Self {
        Self {
            action: Action::Copy,
            reads: vec![from],
            writes: vec![to],
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Action {
    /// Computed by its definition.
    Define(Node),
    /// It writes the kernels' results, and then their scratch.
    Launch(Arc<Kernel>),
    /// The one tensor it reads becomes the one it writes.
    Copy,
    /// The one tensor it writes becomes all zeros.
    Zero,
    /// Each tensor it writes is what the device gets of the one it reads at that place, all of them as rows of elements:
    /// parts of or for other devices lie one after the other; or, of a ragged all-to-all, the rows of the first land in
    /// the one it writes. Beside it, the shape of each tensor it reads as the program has it: a tensor may be in the
    /// memory of another, of which it has the bytes and not the type or the dimensions.
    Exchange(Exchange, Vec<Shape>),
    /// Land gathered sources locally, using each sender's descriptors.
    Land { sources: u32, shapes: Vec<Shape> },
    /// A direct distribution into disjoint receiver intervals, including
    /// a one-word maximum that reduces the gathered words locally.
    Peer(Exchange, Vec<Shape>),
    /// Steps taken in order, again and again. It reads and writes what they do, but for tensors of its `own`, which hold
    /// nothing from one turn to the next.
    Loop {
        until: Until,
        own: Vec<usize>,
        steps: Vec<Step>,
        /// State slots this loop stacks, in state order.
        stacks: Vec<Stack>,
    },
    /// Sends the first tensor it reads to the host on `channel`, or receives from there the first it writes where it is
    /// not `to_host`, with whatever the host does with that ([`client::Transfers`](crate::client::Transfers)). Of the
    /// others, tokens, of no bytes, what it reads orders it after what wrote them, and what it writes, what reads them
    /// after it.
    Transfer { channel: i64, to_host: bool },
    /// Invokes a registered external custom call (typed XLA FFI or legacy untyped).
    CustomCall(Box<crate::program::CustomCall>),
    /// The same storage after a cut in the optimization schedule.
    Barrier,
}

#[derive(Clone, Debug)]
pub struct Stack {
    pub tensor: usize,
    /// Whether the writer is independent of the previous occupant.
    pub complete: bool,
    /// For a removed seed, how many in-place launches finish coverage.
    pub suffix: Option<usize>,
}

/// How long a loop goes on.
#[derive(Clone, Copy, Debug)]
pub enum Until {
    Count(u32),
    /// Invariant runtime trip count in a U32 dynamic-work table word.
    Extent(usize),
    /// Until the one `U32` of this tensor is zero, which is looked at before each turn.
    Zero(usize),
    /// A single pass through mutually exclusive arms, each a loop of zero
    /// or one turn. Together the arms define every result.
    Choice,
    /// Single native device-side `CU_GRAPH_COND_TYPE_IF` (`steps.len() == 2`, arm 0 when nonzero,
    /// arm 1 when zero) or `CU_GRAPH_COND_TYPE_SWITCH` (`steps.len() >= 3`, arm `selector`) driven
    /// by `selector` (`U32[1]`), visiting arms in strict `0..steps.len()` pre-order with zero
    /// per-arm flag clears.
    Select(usize),
    /// One mutually exclusive arm body inside an [`Until::Select`] conditional node, executing
    /// zero or one time according to the enclosing selector.
    Arm,
}

/// Bind an operating point for the whole compilation, from partition
/// candidates to admission and emission. Workers inherit this scope,
/// and the caller's prior scope is restored on all exits.
pub fn compile_with_context(
    program: Program, options: &Options, target: &Target, context: &PlanningContext,
) -> Result<Compiled, Error> {
    context.run(|| compile(program, options, target))
}

/// Compiles `program` for `target` with the caller's active pricing.
pub fn compile(mut program: Program, options: &Options, target: &Target) -> Result<Compiled, Error> {
    if let Some(profile) = PlanningContext::current().profile() {
        let sku = target.sku().ok_or_else(|| Error::invalid("a silicon profile needs a device target"))?;
        if !sku.eq_ignore_ascii_case(profile.sku()) {
            return Err(Error::invalid(format!("profile for {} cannot price target {sku}", profile.sku())));
        }
    }
    fit(&program, options)?;
    let main = &mut program.functions[program.main];
    for (arg, layout) in main.params.iter_mut().zip(&options.argument_layouts) {
        if let Some(space) = layout.space { arg.space = space; }
    }
    for (result, layout) in main.spaces.iter_mut().zip(&options.result_layouts) {
        if let Some(space) = layout.space { *result = space; }
    }
    let assigned = target.assigned_devices(program.devices(), &options.devices);
    let (limit, device_ordinal) = target.memory_for(assigned);
    let fits = |compiled: &Compiled| limit.is_none_or(|most| compiled.bytes() <= most);
    let mut least: Option<u64> = None;
    let found = each_way(&program, options, target, &mut |compiled| {
        least = Some(least.map_or(compiled.bytes(), |least| least.min(compiled.bytes())));
        fits(&compiled).then_some(compiled)
    })?;
    // What does not fit fails where it is compiled, as it would where it ran, and says by how much.
    let (least, most) = (least.unwrap_or_default(), limit.unwrap_or_default());
    found.ok_or_else(|| {
        Error::exhausted_memory(
            format!("the program takes {least} bytes of each device's memory at least, of {most} it can have"),
            device_ordinal,
            least,
            false,
            "rime",
        )
    })
}

/// Refuses `options` that ask `program` to run with different replica or partition counts than
/// it was built for. Its compile and a load of what it compiled to read them alike.
pub(crate) fn fit(program: &Program, options: &Options) -> Result<(), Error> {
    options.devices_count()?;
    if options.replicas != program.replicas {
        let (asked, own) = (options.replicas, program.replicas);
        return Err(Error::invalid(format!("a program for {own} replicas is to be compiled for {asked}")));
    }
    if options.partitions != program.partitions {
        let (asked, own) = (options.partitions, program.partitions);
        return Err(Error::invalid(format!("a program for {own} partitions is to be compiled for {asked}")));
    }
    let main_body = program.body_of(program.main);
    let outputs = main_body.results.len().saturating_sub(program.hidden_dim_outputs);
    for (layouts, values) in [
        (&options.argument_layouts, main_body.args.as_slice()),
        (&options.result_layouts, &main_body.results[..outputs]),
    ] {
        if !layouts.is_empty() && layouts.len() != values.len() {
            return Err(Error::invalid(format!("{} layouts for {} values", layouts.len(), values.len())));
        }
        for (layout, &v) in layouts.iter().zip(values) {
            layout.resolve(&program.values[v])?;
        }
    }
    Ok(())
}

/// Of the ways `program` compiles for `target`, the one that takes the least of a device's memory.
#[cfg(test)]
pub(crate) fn least(program: Program, options: &Options, target: &Target) -> Result<Compiled, Error> {
    let mut least: Option<Compiled> = None;
    each_way(&program, options, target, &mut |compiled| {
        if least.as_ref().is_none_or(|least| compiled.bytes() < least.bytes()) {
            least = Some(compiled);
        }
        None
    })?;
    least.ok_or_else(|| Error::internal("no program was compiled"))
}

/// Compiles `program` for `target` in each of its ways, from the one that likely runs fastest to the one that takes the
/// least memory, until `take` takes one, which is returned: loops that gather for their next turns hold two turns'
/// worth, and where that is too much they stay as they are; then what was gathered whole before a loop is gathered in
/// each turn.
fn each_way(
    program: &Program,
    options: &Options,
    target: &Target,
    take: &mut dyn FnMut(Compiled) -> Option<Compiled>,
) -> Result<Option<Compiled>, Error> {
    let fingerprint = to_hex(&fingerprint(program, options, target));
    let assigned = target.assigned_devices(program.devices(), &options.devices);
    let (limit, _) = target.memory_for(assigned);
    let measured = PlanningContext::cache_id() != 0;
    let narrowed = (measured || assigned != target.devices.as_slice() || limit != target.memory).then(|| Target {
        devices: assigned.to_vec(),
        memory: limit,
        kernels: if measured { Kernels::default() } else { target.kernels.clone() },
        ..target.clone()
    });
    let target = narrowed.as_ref().unwrap_or(target);
    for hoist in [true, false] {
        let local = partition(program, options, target, hoist)?;
        let hoists = local.hoists;
        let mut tries = Vec::with_capacity(2);
        if target.device.is_some() {
            let mut ahead = local.clone();
            if crate::next::ahead(&mut ahead)? {
                tries.push(ahead);
            }
        }
        tries.push(local);
        for local in tries {
            let compiled = finish_with_layouts(
                local,
                (target, options.deterministic),
                (&options.argument_layouts, &options.result_layouts),
                fingerprint.clone(),
            )?;
            if let Some(taken) = take(compiled) {
                return Ok(Some(taken));
            }
        }
        // Only what was exchanged once before a loop could take less memory in each turn instead.
        if target.device.is_none() || !hoists {
            break;
        }
    }
    Ok(None)
}

/// The arguments of `program` in the device's memory: what is side by side in one, or in a version of it that a run
/// makes in place, may be read where it is, a view of it (`Fuser::may_view`).
fn viewable(program: &Program) -> HashSet<Value> {
    let args = program.bodies[program.main().body].args.iter();
    let on_device = |(_, param): &(&Value, &Param)| param.space == Space::Device;
    args.zip(&program.main().params).filter(on_device).map(|(arg, _)| *arg).collect()
}

fn main_aliases_of(program: &Program, args: &[Value], results: &[Value]) -> Vec<(Value, Value)> {
    program
        .main()
        .params
        .iter()
        .enumerate()
        .filter_map(|(param_idx, param)| {
            let res_idx = param.alias?;
            let arg = args[param_idx];
            let res = results[res_idx];
            (program.values[arg].bytes() == program.values[res].bytes()
                && param.space == program.main().spaces[res_idx])
                .then_some((res, arg))
        })
        .collect()
}

/// Wraps `main` inputs and user outputs with fusible boundary `Op::Transpose` nodes whenever the
/// caller requested non-canonical dense `minor_to_major` layouts, keeping internal computation in
/// canonical row-major order and exposing normalized layout tables.
type BoundaryLayouts = Vec<Option<Vec<usize>>>;
type LayoutPair = (BoundaryLayouts, BoundaryLayouts);
type LayoutSlices<'a> = (&'a [crate::options::BoundaryLayout], &'a [crate::options::BoundaryLayout]);

fn apply_boundary_layouts(
    program: &mut Program,
    arg_layouts: &[crate::options::BoundaryLayout],
    res_layouts: &[crate::options::BoundaryLayout],
) -> LayoutPair {
    let main_body = program.main().body;
    let user_outputs = program.bodies[main_body].results.len().saturating_sub(program.hidden_dim_outputs);
    let mut norm_inputs: Vec<Option<Vec<usize>>> = Vec::new();
    if !arg_layouts.is_empty() {
        let mut prefix = Vec::new();
        let orig_args = program.bodies[main_body].args.clone();
        norm_inputs.reserve(orig_args.len());
        for (i, &logical_arg) in orig_args.iter().enumerate() {
            let custom = arg_layouts
                .get(i)
                .and_then(|spec| spec.order.as_ref())
                .filter(|m2m| !is_canonical_minor_to_major(m2m))
                .cloned();
            if let Some(m2m) = custom {
                let logical_shape = program.values[logical_arg].clone();
                let p = major_to_minor(&m2m);
                let inv_p = inverse_perm(&p);
                let phys_dims = permute_dims(&logical_shape.dims, &m2m);
                let phys_shape = Shape { element: logical_shape.element, dims: phys_dims.clone() };
                let phys_arg = program.values.len();
                program.values.push(phys_shape);
                program.bodies[main_body].args[i] = phys_arg;
                prefix.push(Node {
                    op: Op::transpose(inv_p, &phys_dims),
                    operands: vec![phys_arg],
                    results: vec![logical_arg],
                    captures: Vec::new(),
                });
                norm_inputs.push(Some(m2m));
            } else {
                norm_inputs.push(None);
            }
        }
        if !prefix.is_empty() {
            let old = std::mem::take(&mut program.bodies[main_body].nodes);
            prefix.extend(old);
            program.bodies[main_body].nodes = prefix;
        }
        if norm_inputs.iter().all(Option::is_none) {
            norm_inputs.clear();
        }
    }
    let mut norm_outputs: Vec<Option<Vec<usize>>> = Vec::new();
    if !res_layouts.is_empty() {
        norm_outputs.reserve(user_outputs);
        for j in 0..user_outputs {
            let custom = res_layouts
                .get(j)
                .and_then(|spec| spec.order.as_ref())
                .filter(|m2m| !is_canonical_minor_to_major(m2m))
                .cloned();
            if let Some(m2m) = custom {
                let logical_res = program.bodies[main_body].results[j];
                let logical_shape = program.values[logical_res].clone();
                let p = major_to_minor(&m2m);
                let phys_dims = permute_dims(&logical_shape.dims, &m2m);
                let phys_shape = Shape { element: logical_shape.element, dims: phys_dims };
                let phys_res = program.values.len();
                program.values.push(phys_shape);
                program.bodies[main_body].nodes.push(Node {
                    op: Op::transpose(p.clone(), &logical_shape.dims),
                    operands: vec![logical_res],
                    results: vec![phys_res],
                    captures: Vec::new(),
                });
                program.bodies[main_body].results[j] = phys_res;
                if p.first() == Some(&0)
                    && let Some(expr) = program.dynamic_dim0.get(&logical_res).cloned()
                {
                    program.dynamic_dim0.insert(phys_res, expr);
                }
                if let Some(origin) = program.origins.get(&logical_res).cloned() {
                    program.origins.insert(phys_res, origin);
                }
                norm_outputs.push(Some(m2m));
            } else {
                norm_outputs.push(None);
            }
        }
        if norm_outputs.iter().all(Option::is_none) {
            norm_outputs.clear();
        }
    }
    (norm_inputs, norm_outputs)
}

#[cfg(test)]
pub(crate) fn finish(
    local: Local,
    (target, deterministic): (&Target, bool),
    fingerprint: String,
) -> Result<Compiled, Error> {
    finish_with_layouts(local, (target, deterministic), (&[], &[]), fingerprint)
}

fn finish_with_layouts(
    mut local: Local,
    (target, deterministic): (&Target, bool),
    (arg_layouts, res_layouts): LayoutSlices<'_>,
    fingerprint: String,
) -> Result<Compiled, Error> {
    let (input_layouts, output_layouts) = apply_boundary_layouts(&mut local.program, arg_layouts, res_layouts);
    // What Rime's recognition finds of its kernels becomes their composites, before products are put in their order:
    // of each layer of a scan, written out turn by turn, as of a program that has its layers apart.
    let viewable = viewable(&local.program);
    let loops = target.device.as_ref().map(|device| LoopTarget::new(device, target.sku().as_deref()))
        .transpose().map_err(|why| Error::unimplemented(why.to_string()))?;
    if let (Some(device), Some(loop_target)) = (&target.device, &loops) {
        crate::apart::write_out(&mut local, &viewable)?;
        // A one-turn loop can return to device memory. Derive residency
        // after expansion, before introducing copies for actual consumers.
        crate::spaces::stage(&mut local.program);
        narrow_exact_dots(&mut local.program);
        fold_batch_summed_dots(&mut local.program, deterministic);
        compact_zero_scatter_adds(&mut local.program);
        crate::simplify::simplify(&mut local.program)?;
        if crate::composed::prepare_dots_for_fusion(&mut local.program, device, deterministic)? {
            crate::simplify::simplify(&mut local.program)?;
        }
        let winning_tile_values = crate::fusion::partition_unified(
            &mut local.program,
            device,
            &target.kernels,
            loop_target.parallelism(),
            deterministic,
        )?;
        for_kernels(&mut local.program, device, deterministic, &winning_tile_values)?;
        crate::simplify::simplify_preserving(&mut local.program, &winning_tile_values)?;
    }
    let (mut without, mut declined, mut refused) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let hosted = crate::spaces::pinned(&local.program);
    let mut stacks = stacks::analyze(&local.program);
    let mut main = frames(
        &mut local,
        &hosted,
        loops.as_ref().map(LoopTarget::parallelism),
        (target, deterministic),
        &mut without,
        &mut declined,
        &mut refused,
    )?;
    // Of what nothing here computes, only what runs is refused: a composite a kernel takes never runs its definition.
    let unknown = crate::frames::unknown(&local.program, &main, target.device.is_some());
    if !unknown.is_empty() {
        let unknown: Vec<String> = unknown.into_iter().collect();
        return Err(Error::unimplemented(format!("these operations: {}", unknown.join(", "))));
    }
    if !declined.is_empty() {
        let declined: Vec<String> = declined.into_iter().collect();
        return Err(Error::unimplemented(format!("these composites, which no kernel takes: {}", declined.join("; "))));
    }
    if !refused.is_empty() {
        let refused: Vec<String> = refused.into_iter().collect();
        return Err(Error::unimplemented(format!("over several devices: {}", refused.join("; "))));
    }
    let mut views = Views::default();
    if let Some(device) = &loops {
        let refused = BTreeSet::new();
        let hosted = &hosted;
        let parallel = device.parallelism();
        let viewable = &viewable;
        let updated = HashMap::new();
        let main_aliases = main_aliases_of(&local.program, &main.args, &main.results);
        let program = &mut local.program;
        let constants = crate::flat::constants(program);
        let mut fuser = Fuser {
            program,
            parallel,
            views,
            constants,
            viewable,
            updated,
            refused,
            hosted,
            fresh: &mut stacks.fresh,
        };
        main = fuser.frame(main, &main_aliases);
        if !fuser.refused.is_empty() {
            let refused: Vec<String> = without.into_iter().chain(fuser.refused).collect();
            return Err(Error::unimplemented(format!("these operations on this device: {}", refused.join(", "))));
        }
        views = fuser.views;
        crate::simplify::propagate_same_origins(&mut local.program, &views.same);
    }
    place(local, main, views, (hosted, stacks), (target, loops.as_ref()), (input_layouts, output_layouts), fingerprint)
}

type ReadSlot = (usize, usize);
type SpanMap<T> = BTreeMap<(u64, u64), T>;

struct ReadBucket {
    start: u64,
    end: u64,
    /// `(wi, slot)` reads in ascending `wi` order.
    reads: Vec<ReadSlot>,
}

#[derive(Default)]
struct BaseReads {
    /// Whole-base reads (`start == 0 && len >= base_bytes`), in ascending `wi` order.
    whole: Vec<ReadSlot>,
    /// Strict sub-slice reads (`0 < len < base_bytes`), sorted by `(start, end)`.
    slices: Vec<ReadBucket>,
    /// `prefix_max_end[i] = max_{j <= i} slices[j].end`.
    prefix_max_end: Vec<u64>,
}

impl BaseReads {
    fn has_overlap_from(&self, at: u64, end: u64, from_wi: usize, allow: &impl Fn(usize, usize) -> bool) -> bool {
        let p = self.whole.partition_point(|&(wi, _)| wi < from_wi);
        if self.whole[p..].iter().any(|&(wi, slot)| allow(wi, slot)) {
            return true;
        }
        let mut i = self.slices.partition_point(|b| b.start < end);
        while i > 0 {
            i -= 1;
            if self.prefix_max_end[i] <= at {
                break;
            }
            if self.slices[i].end > at {
                let rs = &self.slices[i].reads;
                let rp = rs.partition_point(|&(wi, _)| wi < from_wi);
                if rs[rp..].iter().any(|&(wi, slot)| allow(wi, slot)) {
                    return true;
                }
            }
        }
        false
    }
}

#[derive(Default)]
struct BaseResults {
    whole: bool,
    slices: Vec<(u64, u64)>,
    prefix_max_end: Vec<u64>,
}

impl BaseResults {
    fn overlaps(&self, at: u64, end: u64) -> bool {
        if self.whole {
            return true;
        }
        let i = self.slices.partition_point(|&(s, _)| s < end);
        i > 0 && self.prefix_max_end[i - 1] > at
    }
}

/// Inverted `(time, byte-interval)` indices over a single `Frame` used by `Placer::settle` and
/// `Placer::update_parts` so both per-value lookup and disjoint-slice overlap queries are `O(log N)`.
struct FrameUseIndex {
    /// First work index in `frame.work` that writes each `Value`.
    writer_of: HashMap<Value, usize>,
    /// Non-empty result intervals grouped by their `Views::viewed` base value.
    result_views: HashMap<Value, BaseResults>,
    /// Non-empty work reads grouped by base value and byte interval, ordered by `wi`.
    base_reads: HashMap<Value, BaseReads>,
    /// Exact zero-byte results and reads (which only overlap identically numbered values).
    zero_results: HashSet<Value>,
    zero_reads: HashMap<Value, Vec<ReadSlot>>,
}

impl FrameUseIndex {
    fn build(frame: &Frame, views: &Views, program: &Program) -> Self {
        let mut writer_of = HashMap::with_capacity(frame.work.len());
        let mut whole_reads: HashMap<Value, Vec<ReadSlot>> = HashMap::new();
        let mut slice_reads: HashMap<Value, SpanMap<Vec<ReadSlot>>> = HashMap::new();
        let mut zero_reads: HashMap<Value, Vec<ReadSlot>> = HashMap::new();
        for (wi, work) in frame.work.iter().enumerate() {
            for &v in &work.writes {
                writer_of.entry(v).or_insert(wi);
            }
            for (slot, &value) in work.reads.iter().enumerate() {
                let len = program.values[value].bytes() as u64;
                if len == 0 {
                    zero_reads.entry(value).or_default().push((wi, slot));
                    continue;
                }
                let (base, start) = views.viewed(value);
                let base_bytes = program.values[base].bytes() as u64;
                if start == 0 && len >= base_bytes {
                    whole_reads.entry(base).or_default().push((wi, slot));
                } else {
                    slice_reads.entry(base).or_default().entry((start, start + len)).or_default().push((wi, slot));
                }
            }
        }
        let mut base_reads: HashMap<Value, BaseReads> = HashMap::with_capacity(whole_reads.len().max(slice_reads.len()));
        for (base, whole) in whole_reads {
            base_reads.entry(base).or_default().whole = whole;
        }
        for (base, map) in slice_reads {
            let entry = base_reads.entry(base).or_default();
            entry.slices.reserve(map.len());
            entry.prefix_max_end.reserve(map.len());
            let mut max_end = 0u64;
            for ((start, end), reads) in map {
                max_end = max_end.max(end);
                entry.slices.push(ReadBucket { start, end, reads });
                entry.prefix_max_end.push(max_end);
            }
        }

        let mut whole_results: HashSet<Value> = HashSet::new();
        let mut slice_results: HashMap<Value, BTreeSet<(u64, u64)>> = HashMap::new();
        let mut zero_results: HashSet<Value> = HashSet::new();
        for &value in &frame.results {
            let len = program.values[value].bytes() as u64;
            if len == 0 {
                zero_results.insert(value);
                continue;
            }
            let (base, start) = views.viewed(value);
            let base_bytes = program.values[base].bytes() as u64;
            if start == 0 && len >= base_bytes {
                whole_results.insert(base);
            } else {
                slice_results.entry(base).or_default().insert((start, start + len));
            }
        }
        let mut result_views: HashMap<Value, BaseResults> =
            HashMap::with_capacity(whole_results.len().max(slice_results.len()));
        for base in whole_results {
            result_views.entry(base).or_default().whole = true;
        }
        for (base, set) in slice_results {
            let entry = result_views.entry(base).or_default();
            if entry.whole {
                continue;
            }
            entry.slices.reserve(set.len());
            entry.prefix_max_end.reserve(set.len());
            let mut max_end = 0u64;
            for (start, end) in set {
                max_end = max_end.max(end);
                entry.slices.push((start, end));
                entry.prefix_max_end.push(max_end);
            }
        }
        Self { writer_of, result_views, base_reads, zero_results, zero_reads }
    }

    fn has_overlapping_use(
        &self,
        views: &Views,
        program: &Program,
        value: Value,
        from_wi: usize,
        allow: impl Fn(usize, usize) -> bool,
    ) -> bool {
        let len = program.values[value].bytes() as u64;
        if len == 0 {
            if self.zero_results.contains(&value) {
                return true;
            }
            let Some(rs) = self.zero_reads.get(&value) else {
                return false;
            };
            let p = rs.partition_point(|&(wi, _)| wi < from_wi);
            return rs[p..].iter().any(|&(wi, slot)| allow(wi, slot));
        }
        let (base, at) = views.viewed(value);
        let end = at + len;
        if self.result_views.get(&base).is_some_and(|rs| rs.overlaps(at, end)) {
            return true;
        }
        self.base_reads
            .get(&base)
            .is_some_and(|br| br.has_overlap_from(at, end, from_wi, &allow))
    }

    /// Whether nothing in `frame` needs `value` after its work number `nth`, itself or a view of it.
    fn is_over(&self, views: &Views, program: &Program, value: Value, nth: usize) -> bool {
        !self.has_overlapping_use(views, program, value, nth + 1, |_, _| true)
    }

    /// Whether any read from `from_wi` onward (excluding `first` and `skip_other`) or any frame
    /// result overlaps `value`.
    fn used_from(
        &self,
        views: &Views,
        program: &Program,
        value: Value,
        first: (usize, usize),
        skip_other: Option<(usize, usize)>,
    ) -> bool {
        self.has_overlapping_use(views, program, value, first.0, |wi, ri| {
            (wi, ri) != first && skip_other != Some((wi, ri))
        })
    }
}

#[derive(Clone, Copy)]
enum LoadedBy {
    One(usize),
    Many,
}

/// Frame-local inverted indices maintained incrementally by `Placer::direct_parts`.
struct DirectIndex {
    /// Root tensors referenced by `frame.results`.
    result_roots: HashSet<usize>,
    /// Ordered work indices writing / reading / touching each root tensor.
    root_writes: HashMap<usize, BTreeSet<usize>>,
    root_reads: HashMap<usize, BTreeSet<usize>>,
    root_touches: HashMap<usize, BTreeSet<usize>>,
    /// Ordered work indices with opaque (Barrier/Loop/Choose) or whole-root interval touches.
    root_whole: HashMap<usize, BTreeSet<usize>>,
    /// Ordered work indices with strict sub-slice touches `(off, end)` per root tensor.
    root_slices: HashMap<usize, SpanMap<BTreeSet<usize>>>,
    /// Maximum sub-slice length `end - off` currently indexed in `root_slices[root]`.
    root_max_slice: HashMap<usize, u64>,
}

impl DirectIndex {
    fn build(placer: &Placer<'_>, frame: &Frame) -> (Self, HashSet<Value>, HashMap<Value, usize>) {
        let mut result_roots = HashSet::with_capacity(frame.results.len());
        for &r in &frame.results {
            if let Some((root, _, _)) = placer.value_interval(r) {
                result_roots.insert(root);
            }
        }
        let track_fresh = !placer.stacks.fresh.is_empty();
        let mut loop_writes = HashSet::new();
        let mut last_val_writer = HashMap::new();
        let mut this = Self {
            result_roots,
            root_writes: HashMap::new(),
            root_reads: HashMap::new(),
            root_touches: HashMap::new(),
            root_whole: HashMap::new(),
            root_slices: HashMap::new(),
            root_max_slice: HashMap::new(),
        };
        for (wi, w) in frame.work.iter().enumerate() {
            if track_fresh {
                if matches!(w.doing, Doing::Loop { .. }) {
                    loop_writes.extend(w.writes.iter().copied());
                }
                for &v in &w.writes {
                    last_val_writer.insert(v, wi);
                }
            }
            for &v in &w.writes {
                if let Some((r, _, _)) = placer.value_interval(v) {
                    this.root_writes.entry(r).or_default().insert(wi);
                    this.root_touches.entry(r).or_default().insert(wi);
                }
            }
            for &v in &w.reads {
                if let Some((r, _, _)) = placer.value_interval(v) {
                    this.root_reads.entry(r).or_default().insert(wi);
                    this.root_touches.entry(r).or_default().insert(wi);
                }
            }
            placer.visit_work_intervals(w, None, true, true, |r, span| {
                let root_bytes = placer.tensors[r].shape.bytes() as u64;
                this.record_interval(r, wi, span, root_bytes);
            });
        }
        (this, loop_writes, last_val_writer)
    }

    fn record_interval(&mut self, root: usize, wi: usize, span: Option<(u64, u64)>, root_bytes: u64) {
        match span {
            None => {
                self.root_whole.entry(root).or_default().insert(wi);
            }
            Some((_, 0)) => {}
            Some((_, len)) if len >= root_bytes => {
                self.root_whole.entry(root).or_default().insert(wi);
            }
            Some((off, len)) => {
                self.root_slices.entry(root).or_default().entry((off, off + len)).or_default().insert(wi);
                self.root_max_slice.entry(root).and_modify(|m| *m = (*m).max(len)).or_insert(len);
            }
        }
    }

    fn first_touch(&self, root: usize) -> Option<usize> {
        self.root_touches.get(&root).and_then(|ts| ts.first().copied())
    }

    fn touches_root(&self, wi: usize, root: usize) -> bool {
        self.root_touches.get(&root).is_some_and(|ts| ts.contains(&wi))
    }

    fn any_whole_in(&self, root: usize, lo: usize, hi: usize, mut pred: impl FnMut(usize) -> bool) -> bool {
        lo <= hi
            && self
                .root_whole
                .get(&root)
                .is_some_and(|ws| ws.range(lo..=hi).copied().any(&mut pred))
    }

    fn any_interval_touch_in(
        &self,
        root: usize,
        lo: usize,
        hi: usize,
        (slice_off, slice_len): (u64, u64),
        mut pred: impl FnMut(usize) -> bool,
    ) -> bool {
        if lo > hi {
            return false;
        }
        if self.any_whole_in(root, lo, hi, &mut pred) {
            return true;
        }
        let (Some(slices), Some(&max_len)) = (self.root_slices.get(&root), self.root_max_slice.get(&root)) else {
            return false;
        };
        let slice_end = slice_off.saturating_add(slice_len);
        let min_off = slice_off.saturating_sub(max_len.saturating_sub(1));
        for (&(off, end), wis) in slices.range((min_off, 0)..(slice_end, 0)) {
            if end > slice_off && off < slice_end && wis.range(lo..=hi).copied().any(&mut pred) {
                return true;
            }
        }
        false
    }

    fn redirect(
        &mut self,
        tmp: usize,
        root_dst: usize,
        (slice_off, slice_len): (u64, u64),
        root_bytes: u64,
        frame: &Frame,
    ) {
        if let Some(ws) = self.root_writes.remove(&tmp) {
            self.root_writes.entry(root_dst).or_default().extend(ws);
        }
        if let Some(rs) = self.root_reads.remove(&tmp) {
            self.root_reads.entry(root_dst).or_default().extend(rs);
        }
        self.root_whole.remove(&tmp);
        self.root_slices.remove(&tmp);
        self.root_max_slice.remove(&tmp);
        if let Some(ts) = self.root_touches.remove(&tmp) {
            for &wi in &ts {
                let span = if matches!(
                    frame.work[wi].doing,
                    Doing::Node(Node { op: Op::Barrier, .. }) | Doing::Loop { .. } | Doing::Choose { .. }
                ) {
                    None
                } else {
                    Some((slice_off, slice_len))
                };
                self.record_interval(root_dst, wi, span, root_bytes);
            }
            self.root_touches.entry(root_dst).or_default().extend(ts);
        }
    }
}

/// Gives every value that is used a tensor, and says what each step does with them.
#[derive(Clone)]
struct Placer<'p> {
    program: &'p Program,
    device: Option<&'p LoopTarget>,
    target: &'p Target,
    speeds: &'p Speeds,
    views: Views,
    /// Base values referenced by `views.within`, computed once per program.
    views_within_bases: HashSet<Value>,
    tensors: Vec<Tensor>,
    memory: Vec<Memory>,
    of: HashMap<Value, usize>,
    /// Reverse index of `of`: tensor -> values currently bound to it.
    values_of: HashMap<usize, Vec<Value>>,
    /// Tensors that already parent a materialized `Tensor.within` view.
    within_parents: HashSet<usize>,
    /// Tensors that loops have for the time of a turn.
    inside: BTreeSet<usize>,
    /// Values in the host's memory (`spaces`), and the tensors that the caller gives.
    hosted: HashSet<Value>,
    given: BTreeSet<usize>,
    stacks: stacks::Stacks,
    stage_tiles: Vec<StageTilesPlan>,
    direct_tiles: Vec<StageTilesPlan>,
}

/// Where a frame's result goes.
#[derive(Clone, Copy)]
struct Goal {
    tensor: usize,
    /// The value that is there until something else is.
    old: Option<Value>,
}

impl Placer<'_> {
    fn add(&mut self, shape: &Shape, constant: Option<Constant>, memory: Memory, space: Space) -> usize {
        let in_workspace = matches!(memory, Memory::Workspace { .. });
        self.tensors.push(Tensor { shape: shape.clone(), constant, space, in_workspace, origin: None, within: None });
        self.memory.push(memory);
        self.tensors.len() - 1
    }

    fn workspace(&mut self, shape: &Shape) -> usize {
        let bytes = shape.bytes() as u64;
        // An empty tensor needs no producer to initialize its storage. A
        // token still has an identity for the waits between its users.
        let memory = if bytes == 0 { Memory::Elsewhere } else { Memory::Workspace { bytes, least: bytes } };
        self.add(shape, None, memory, Space::Device)
    }

    /// The memory that `value` is in.
    fn space(&self, value: Value) -> Space {
        if self.hosted.contains(&self.views.is(value)) { Space::PinnedHost } else { Space::Device }
    }

    /// A new tensor for `value`: workspace, or one of the host's memory apart from the plan where the program keeps it
    /// there.
    fn fresh(&mut self, value: Value) -> usize {
        let shape = self.program.values[value].clone();
        let tensor = match self.space(value) {
            Space::Device => self.workspace(&shape),
            Space::PinnedHost => self.add(&shape, None, Memory::Elsewhere, Space::PinnedHost),
        };
        self.tensors[tensor].origin = self.program.origins.get(&self.views.is(value)).cloned();
        tensor
    }

    fn bind(&mut self, value: Value, tensor: usize) {
        if let Some(prev) = self.of.insert(value, tensor) {
            if prev == tensor {
                return;
            }
            if let Some(list) = self.values_of.get_mut(&prev) {
                list.retain(|&v| v != value);
                if list.is_empty() {
                    self.values_of.remove(&prev);
                }
            }
        }
        self.values_of.entry(tensor).or_default().push(value);
    }

    fn set_within(&mut self, tensor: usize, root: usize, offset: u64) {
        self.tensors[tensor].within = Some((root, offset));
        self.within_parents.insert(root);
    }

    fn redirect_of(&mut self, tmp: usize, view: usize) {
        if let Some(vals) = self.values_of.remove(&tmp) {
            for &v in &vals {
                self.of.insert(v, view);
            }
            self.values_of.entry(view).or_default().extend(vals);
        }
    }

    fn has_views_within_child(&self, tensor: usize) -> bool {
        self.values_of
            .get(&tensor)
            .is_some_and(|vs| vs.iter().any(|v| self.views_within_bases.contains(v)))
    }

    /// The tensor that `value` is in. One of no bytes is computed by nothing.
    fn tensor(&mut self, value: Value) -> usize {
        let value = self.views.is(value);
        if let Some((of, from)) = self.views.within.get(&value).copied() {
            let of = self.tensor(of);
            let (of, from) = self.tensors[of].within.map_or((of, from), |(within, at)| (within, at + from));
            if let Some(&cached) = self.of.get(&value)
                && self.tensors[cached].within == Some((of, from))
            {
                return cached;
            }
            let shape = self.program.values[value].clone();
            let tensor = self.add(&shape, None, Memory::Elsewhere, self.tensors[of].space);
            self.set_within(tensor, of, from);
            self.bind(value, tensor);
            return tensor;
        }
        if let Some(&tensor) = self.of.get(&value) {
            return tensor;
        }
        let tensor = self.fresh(value);
        self.bind(value, tensor);
        tensor
    }

    fn all(&mut self, values: &[Value]) -> Vec<usize> {
        values.iter().map(|value| self.tensor(*value)).collect()
    }

    /// Whether the caller gives this storage, including the base of a view.
    fn is_given(&self, tensor: usize) -> bool {
        self.given.contains(&Tensor::root(&self.tensors, tensor))
    }

    /// Has `value` computed in `tensor`, where `old` is until then, if that is right: `frame` computes it, and by then
    /// is done with `old`. What it is an update of is then computed there too, as far as that is.
    fn settle(&mut self, frame: &mut Frame, index: &FrameUseIndex, value: Value, Goal { tensor, old }: Goal) -> bool {
        let mut next = Some(value);
        while let Some(value) = next.take() {
            let made = index.writer_of.get(&value).copied();
            // A tensor is in one memory, that of every value in it.
            let there = self.space(value) == self.tensors[tensor].space;
            let Some(nth) = made.filter(|_| there && !self.of.contains_key(&value)) else {
                break;
            };
            let fixed_result = match &frame.work[nth].doing {
                Doing::Agreed { .. } => true,
                Doing::Exchange(what) if what.kind == Kind::RaggedAllToAll => {
                    what.groups.iter().any(|group| group.len() > 1)
                        && self.target.connected(&self.target.devices, what)
                }
                Doing::Exchange(_) => true,
                _ => false,
            };
            if fixed_result && self.is_given(tensor) {
                break;
            }
            if let Some(old) = old
                && !(index.is_over(&self.views, self.program, old, nth) && self.updates(&mut frame.work[nth], value, old))
            {
                break;
            }
            self.bind(value, tensor);
            let work = &frame.work[nth];
            let from = work.updates().into_iter().find(|(to, _)| work.writes[*to] == value);
            next = from.map(|(_, from)| self.views.is(work.reads[from]));
            next = next.filter(|from| {
                index.is_over(&self.views, self.program, *from, nth) && self.reads(work, *from).len() == 1
            });
        }
        self.of.get(&value) == Some(&tensor)
    }

    /// The places at which `work` reads `value`, itself or a view of it.
    fn reads(&self, work: &Work, value: Value) -> Vec<usize> {
        crate::fuse::reads_overlapping(work, value, &self.views, self.program)
    }

    /// Whether `work` can compute `value` where `old` is: it does not read that, or only what it is about to replace.
    fn updates(&self, work: &mut Work, value: Value, old: Value) -> bool {
        crate::fuse::try_update_work(work, value, old, &self.views, self.program)
    }

    /// The steps that `frame` is, with a result in each of `goals`. What it starts from has tensors.
    fn frame(&mut self, mut frame: Frame, goals: &[Goal]) -> Result<Vec<Step>, Error> {
        self.open(&frame);
        let index = FrameUseIndex::build(&frame, &self.views, self.program);
        for (nth, goal) in goals.iter().enumerate() {
            let value = self.views.is(frame.results[nth]);
            self.settle(&mut frame, &index, value, *goal);
        }
        self.steps(frame, goals, index)
    }

    /// Gives the constants of `frame` tensors, and has nothing else of it computed anywhere yet.
    fn open(&mut self, frame: &Frame) {
        // One that is written out more than once has new tensors each time, including elided
        // `within` / `same` views rooted in any value redefined by this frame.
        let redefined: HashSet<Value> = frame.work.iter().flat_map(|work| &work.writes).copied().collect();
        if !redefined.is_empty() && !self.of.is_empty() {
            let mut dropped = Vec::new();
            self.of.retain(|&value, &mut tensor| {
                let root = self.views.viewed(value).0;
                let keep = !redefined.contains(&value) && !redefined.contains(&root);
                if !keep {
                    dropped.push((value, tensor));
                }
                keep
            });
            for (value, tensor) in dropped {
                if let Some(list) = self.values_of.get_mut(&tensor) {
                    list.retain(|&v| v != value);
                    if list.is_empty() {
                        self.values_of.remove(&tensor);
                    }
                }
            }
        }
        for (value, constant) in frame.constants() {
            let shape = self.program.values[value].clone();
            let tensor = self.add(&shape, Some(constant), Memory::Elsewhere, Space::Device);
            self.tensors[tensor].origin = self.program.origins.get(&value).cloned();
            self.bind(value, tensor);
        }
    }

    /// A donated stack can be returned by updating its slices directly. Each producer must
    /// already admit the exact input/output alias, and the assembly must put that entire slice
    /// back at its own byte offset. Reads through other views, including captures and carried
    /// state of a later loop, keep the old interval live. Unrelated slices can be read later.
    fn update_parts(&mut self, frame: &mut Frame, index: &FrameUseIndex) -> bool {
        if self.views.within.is_empty() {
            return false;
        }
        let mut last_writer: HashMap<usize, usize> = HashMap::new();
        for (wi, work) in frame.work.iter().enumerate() {
            for &v in &work.writes {
                if let Some(&t) = self.of.get(&v) {
                    last_writer.insert(t, wi);
                }
            }
        }
        let mut producers = HashMap::new();
        let mut placed = HashSet::new();
        for (nth, work) in frame.work.iter().enumerate() {
            let updates = work.updates();
            if !matches!(work.doing, Doing::Exchange(_) | Doing::Agreed { .. }) {
                for &(output, input) in &updates {
                    producers.insert(work.writes[output], (nth, input));
                }
            }
            let Doing::Loops(loops) = &work.doing else { continue };
            for (output, &result) in work.writes.iter().enumerate() {
                let Some(&destination) = self.of.get(&result) else { continue };
                if !self.is_given(destination) {
                    continue;
                }
                let prior = updates.iter().find_map(|&(out, input)| (output == out).then_some(input));
                let Some(parts) = crate::fuse::assembled(loops, output, prior) else { continue };
                let changes = last_writer.get(&destination).is_some_and(|&hi| hi > nth);
                let fits = |(input, offset): (usize, u64)| {
                    let mut value = self.views.is(work.reads[input]);
                    if changes && !index.is_over(&self.views, self.program, value, nth) {
                        return None;
                    }
                    // A layer may pass through several admitted updates. Each consumes the last
                    // use of its predecessor. Only the final value may escape to another reader.
                    let mut chain = Vec::new();
                    let (old, writer, from) = loop {
                        let &(writer, from) = producers.get(&value)?;
                        let producer = &frame.work[writer];
                        let old = self.views.is(producer.reads[from]);
                        if self.of.contains_key(&value) || self.program.values[old].bytes() != self.program.values[value].bytes() {
                            return None;
                        }
                        chain.push(value);
                        if self.views.within.contains_key(&old) {
                            break (old, writer, from);
                        }
                        if !index.is_over(&self.views, self.program, old, writer) || self.reads(producer, old) != [from] {
                            return None;
                        }
                        value = old;
                    };
                    let (base, at) = self.views.viewed(old);
                    let same = match prior {
                        Some(slot) => base == self.views.is(work.reads[slot]),
                        None => frame.args.contains(&base),
                    };
                    if !same || self.of.get(&base) != Some(&destination) || offset != at {
                        return None;
                    }
                    // An update of the stack passes its other bytes through; it reads none of
                    // the layer itself. The same is not true for any other input of this work.
                    let used = index.used_from(
                        &self.views,
                        self.program,
                        old,
                        (writer, from),
                        prior.map(|slot| (nth, slot)),
                    );
                    (!used).then_some((chain, old))
                };
                if let Some(layers) = parts.into_iter().map(fits).collect::<Option<Vec<_>>>() {
                    for (chain, old) in layers {
                        let view = self.tensor(old);
                        for value in chain {
                            self.bind(value, view);
                            if let Some(&w) = index.writer_of.get(&value) {
                                last_writer.entry(view).and_modify(|hi| *hi = (*hi).max(w)).or_insert(w);
                            }
                        }
                    }
                    placed.insert(result);
                }
            }
        }
        if !placed.is_empty() {
            frame.work.retain_mut(|work| crate::fuse::omit_assembled(work, &placed));
            return true;
        }
        false
    }

    /// A private intermediate with a single consumer can die at the
    /// consumer's stores without introducing an order between readers.
    /// Count every read of a view and every value that escapes the frame.
    fn single_use(&self, frame: &Frame) -> HashSet<Value> {
        let mut uses = HashMap::new();
        for work in &frame.work {
            for &value in &work.writes {
                uses.insert(value, 0usize);
            }
        }
        for &value in frame.work.iter().flat_map(|work| &work.reads).chain(&frame.results) {
            if let Some(count) = uses.get_mut(&self.views.viewed(value).0) {
                *count += 1;
            }
        }
        uses.into_iter().filter_map(|(value, count)| (count == 1).then_some(value)).collect()
    }

    /// Use the same per-element alias proof as a donated result. Only a
    /// whole intermediate still awaiting placement can take the new slot.
    fn reuse(&self, work: &mut Work, result: Value, single: &HashSet<Value>) {
        if !matches!(work.doing, Doing::Loops(_) | Doing::Phases(_)) {
            return;
        }
        let bytes = self.program.values[result].bytes();
        for index in 0..work.reads.len() {
            let old = self.views.is(work.reads[index]);
            if single.contains(&old) && !self.of.contains_key(&old)
                && self.program.values[old].bytes() == bytes && self.space(old) == self.space(result)
                && self.updates(work, result, old)
            {
                return;
            }
        }
    }

    /// Redirects single-writer slice producers of constant-offset `DynamicUpdateSlice` and
    /// `Concatenate` assemblies to write directly into `within(root_dst, offset)` views of the
    /// bank's settled storage, eliminating both the temporary slice buffer and the copy launch.
    /// Returns `(min_work, max_work, require_seed)` for each root tensor whose surviving writers
    /// form a complete straight-line assembly eligible for `Assembly::elide`.
    fn direct_parts(&mut self, frame: &mut Frame) -> BTreeMap<usize, (usize, usize, bool)> {
        type AssemblyCandidate = (usize, Value, Option<usize>, Vec<(usize, u64)>);
        if self.device.is_none() {
            return BTreeMap::new();
        }
        let mut candidates_by_work: Vec<(usize, Vec<AssemblyCandidate>)> = Vec::new();
        for nth in (0..frame.work.len()).rev() {
            let Doing::Loops(loops) = &frame.work[nth].doing else { continue };
            let updates = frame.work[nth].updates();
            let candidates: Vec<AssemblyCandidate> = frame.work[nth]
                .writes
                .iter()
                .enumerate()
                .filter_map(|(output, &result)| {
                    let prior = updates.iter().find_map(|&(out, input)| (output == out).then_some(input));
                    let parts = crate::fuse::assembled(loops, output, prior)?;
                    Some((output, result, prior, parts))
                })
                .collect();
            if !candidates.is_empty() {
                candidates_by_work.push((nth, candidates));
            }
        }
        if candidates_by_work.is_empty() {
            return BTreeMap::new();
        }
        let (mut index, loop_writes, last_val_writer) = DirectIndex::build(self, frame);
        let mut fresh_roots: HashMap<usize, usize> = HashMap::new();
        for (&first_val, &tail_val) in &self.stacks.fresh {
            if let (Some(&r1), Some(&r2)) = (self.of.get(&first_val), self.of.get(&tail_val))
                && Tensor::root(&self.tensors, r1) == r1
                && r1 == r2
                && !loop_writes.contains(&first_val)
                && let Some(&tail_wi) = last_val_writer.get(&tail_val)
            {
                fresh_roots
                    .entry(r1)
                    .and_modify(|max_wi| *max_wi = (*max_wi).max(tail_wi))
                    .or_insert(tail_wi);
            }
        }
        let mut placed: HashSet<Value> = HashSet::new();
        // `root -> (max_orig_wi, require_seed)` for surviving-writer span reconstruction.
        let mut redirected_roots: HashMap<usize, (usize, bool)> = HashMap::new();
        let mut hoisted_roots: BTreeSet<usize> = BTreeSet::new();
        // Cache each bank's pre-redirect pure `Doing::Zero` seed before any earlier slice writer
        // is redirected into `within(root_dst, ...)` and precedes the seed prior to hoisting.
        let mut seed_zero_of: HashMap<usize, Option<usize>> = HashMap::new();

        for (nth, candidates) in candidates_by_work {
            let mut nth_read_roots: HashMap<usize, usize> = HashMap::with_capacity(frame.work[nth].reads.len());
            for &v in &frame.work[nth].reads {
                if let Some((root, _, _)) = self.value_interval(v) {
                    *nth_read_roots.entry(root).or_insert(0) += 1;
                }
            }
            let mut nth_write_roots: HashMap<usize, usize> = HashMap::with_capacity(frame.work[nth].writes.len());
            for &v in &frame.work[nth].writes {
                if let Some(&t) = self.of.get(&self.views.is(v)) {
                    *nth_write_roots.entry(Tensor::root(&self.tensors, t)).or_insert(0) += 1;
                }
            }
            let mut input_outputs: HashMap<usize, LoadedBy> = HashMap::new();
            if let Doing::Loops(loops) = &frame.work[nth].doing {
                for part in &loops.parts {
                    let mut part_out = None;
                    for s in &part.stores {
                        part_out = Some(match part_out {
                            None => LoadedBy::One(s.output),
                            Some(LoadedBy::One(o)) if o == s.output => LoadedBy::One(o),
                            Some(_) => LoadedBy::Many,
                        });
                    }
                    let Some(kind) = part_out else { continue };
                    for n in &part.nodes {
                        if let rime_xla::loops::Node::Load { input, .. } = *n {
                            input_outputs
                                .entry(input)
                                .and_modify(|cur| {
                                    if !matches!((*cur, kind), (LoadedBy::One(a), LoadedBy::One(b)) if a == b) {
                                        *cur = LoadedBy::Many;
                                    }
                                })
                                .or_insert(kind);
                        }
                    }
                }
            }
            for (output, result, prior, parts) in candidates {
                let Some(&dst) = self.of.get(&result) else { continue };
                let (root_dst, base_off) = self.tensors[dst].within.unwrap_or((dst, 0));
                if self.tensors[root_dst].space != Space::Device {
                    continue;
                }
                if let Some(prior_idx) = prior {
                    let prior_val = self.views.is(frame.work[nth].reads[prior_idx]);
                    if self.of.get(&prior_val) != Some(&dst) {
                        continue;
                    }
                }
                if prior.is_none() && dst != root_dst && !self.is_given(root_dst) {
                    continue;
                }
                let root_bytes = self.tensors[root_dst].shape.bytes() as u64;
                let seed_zero = *seed_zero_of.entry(root_dst).or_insert_with(|| {
                    index.first_touch(root_dst).filter(|&i| {
                        matches!(frame.work[i].doing, Doing::Zero)
                            && frame.work[i].reads.is_empty()
                            && frame.work[i].writes.len() == 1
                            && self.of.get(&self.views.is(frame.work[i].writes[0])) == Some(&root_dst)
                    })
                });

                let mut seen_tmps: HashSet<usize> = HashSet::new();
                let mut seen_users: HashSet<usize> = HashSet::new();
                let mut pieces: Vec<(usize, u64, u64, usize, usize)> = Vec::with_capacity(parts.len());
                let mut ok = true;
                for &(input_idx, off_k) in &parts {
                    let slice_val = self.views.is(frame.work[nth].reads[input_idx]);
                    let Some(&tmp) = self.of.get(&slice_val) else {
                        ok = false;
                        break;
                    };
                    if tmp == root_dst
                        || self.is_given(tmp)
                        || self.tensors[tmp].within.is_some()
                        || self.tensors[tmp].space != Space::Device
                        || !seen_tmps.insert(tmp)
                        || self.within_parents.contains(&tmp)
                        || self.has_views_within_child(tmp)
                        || index.result_roots.contains(&tmp)
                    {
                        ok = false;
                        break;
                    }
                    let slice_off = base_off + off_k;
                    let slice_len = self.tensors[tmp].shape.bytes() as u64;
                    if slice_len == 0
                        || !slice_off.is_multiple_of(rime_graph::ALIGN)
                        || slice_off.checked_add(slice_len).is_none_or(|end| end > root_bytes)
                    {
                        ok = false;
                        break;
                    }
                    let writes_tmp_at_nth = index.root_writes.get(&tmp).is_some_and(|ws| ws.contains(&nth));
                    let reads_tmp_elsewhere_at_nth = nth_read_roots.get(&tmp).copied().unwrap_or(0) > 1;
                    if writes_tmp_at_nth || reads_tmp_elsewhere_at_nth {
                        ok = false;
                        break;
                    }
                    // If another surviving output of `work[nth]` (fused via `beside`) also loads
                    // `reads[input_idx]`, record `nth` as an active reader of `tmp` so hazard and
                    // zero-seed checks account for the surviving read of `view_k`.
                    let shared_in_nth = match input_outputs.get(&input_idx) {
                        Some(LoadedBy::Many) => true,
                        Some(LoadedBy::One(o)) => *o != output,
                        None => false,
                    };
                    let Some(writers) = index.root_writes.get(&tmp).filter(|ws| ws.len() == 1) else {
                        ok = false;
                        break;
                    };
                    let writer = *writers.first().expect("single writer");
                    if writer >= nth {
                        ok = false;
                        break;
                    }
                    let single_write_slot = frame.work[writer]
                        .writes
                        .iter()
                        .filter(|&&v| self.value_interval(v).is_some_and(|(r, _, _)| r == tmp))
                        .count()
                        == 1;
                    let has_tmp_update = frame.work[writer].updates().into_iter().any(|(out, _)| {
                        self.value_interval(frame.work[writer].writes[out])
                            .is_some_and(|(r, _, _)| r == tmp)
                    });
                    let eligible_writer = single_write_slot
                        && !has_tmp_update
                        && match &frame.work[writer].doing {
                            Doing::Loops(_) | Doing::Phases(_) => true,
                            Doing::Zero => {
                                frame.work[writer].reads.is_empty() && frame.work[writer].writes.len() == 1
                            }
                            Doing::Kernel(k) => frame.work[writer]
                                .writes
                                .iter()
                                .position(|&v| self.value_interval(v).is_some_and(|(r, _, _)| r == tmp))
                                .and_then(|out_pos| stacks::kernel_slice_writes(k, out_pos))
                                .is_some(),
                            _ => false,
                        };
                    if !eligible_writer {
                        ok = false;
                        break;
                    }
                    let readers = index.root_reads.get(&tmp);
                    if std::iter::once(writer)
                        .chain(
                            readers
                                .into_iter()
                                .flat_map(|rs| rs.iter().copied())
                                .filter(|&wi| wi != nth),
                        )
                        .any(|u| !seen_users.insert(u) || index.touches_root(u, root_dst))
                    {
                        ok = false;
                        break;
                    }
                    let mut last_user = readers
                        .and_then(|rs| rs.iter().copied().rev().find(|&wi| wi != nth))
                        .unwrap_or(writer);
                    if shared_in_nth {
                        last_user = last_user.max(nth);
                        // If `work[nth]` has another output touching `root_dst`, forbid sharing.
                        if nth_write_roots.get(&root_dst).copied().unwrap_or(0) > 1 {
                            ok = false;
                            break;
                        }
                    }
                    pieces.push((tmp, slice_off, slice_len, writer, last_user));
                }
                if !ok || pieces.is_empty() {
                    continue;
                }
                let min_writer = pieces.iter().map(|p| p.3).min().unwrap();
                let max_writer = pieces.iter().map(|p| p.3).max().unwrap();
                if prior.is_none() && !self.is_given(root_dst) {
                    // Workspace `Concatenate` has no zero seed: require no prior or intervening
                    // touches of `root_dst` in `..=max_writer` and no non-`nth` readers of any
                    // piece inside `..=max_writer` so `Assembly` covers the entire bank cleanly.
                    if index.first_touch(root_dst).is_some_and(|first| first <= max_writer)
                        || pieces.iter().any(|&(tmp, _, _, writer, _)| {
                            index.root_reads.get(&tmp).is_some_and(|rs| {
                                rs.range(..=max_writer).any(|&wi| wi != writer && wi != nth)
                            })
                        })
                    {
                        continue;
                    }
                }
                for &(_, slice_off, slice_len, writer, last_user) in &pieces {
                    let span_end = last_user.max(nth);
                    if index.any_whole_in(root_dst, writer, span_end, |wi| {
                        matches!(frame.work[wi].doing, Doing::Loop { .. } | Doing::Choose { .. })
                    }) {
                        ok = false;
                        break;
                    }
                    if index.any_interval_touch_in(root_dst, writer, nth - 1, (slice_off, slice_len), |wi| {
                        Some(wi) != seed_zero
                            && self.work_touches_root_interval(
                                &frame.work[wi],
                                root_dst,
                                (slice_off, slice_len),
                                true,
                                true,
                            )
                    }) {
                        ok = false;
                        break;
                    }
                    if index.any_interval_touch_in(root_dst, nth + 1, last_user, (slice_off, slice_len), |wi| {
                        self.work_touches_root_interval(
                            &frame.work[wi],
                            root_dst,
                            (slice_off, slice_len),
                            false,
                            false,
                        )
                    }) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                for &(tmp, slice_off, slice_len, _, _) in &pieces {
                    let shape = self.tensors[tmp].shape.clone();
                    let view = self.add(&shape, None, Memory::Elsewhere, Space::Device);
                    self.set_within(view, root_dst, slice_off);
                    self.redirect_of(tmp, view);
                    index.redirect(tmp, root_dst, (slice_off, slice_len), root_bytes, frame);
                    if let Some(c) = nth_read_roots.remove(&tmp) {
                        *nth_read_roots.entry(root_dst).or_insert(0) += c;
                    }
                }
                placed.insert(result);
                if seed_zero.is_some_and(|z| min_writer < z) {
                    hoisted_roots.insert(root_dst);
                }
                if prior.is_none() && dst == root_dst && !self.is_given(root_dst) {
                    redirected_roots.insert(root_dst, (nth, false));
                } else if let Some(&tail_wi) = fresh_roots.get(&root_dst) {
                    redirected_roots.entry(root_dst).or_insert((tail_wi, true));
                }
            }
        }
        if placed.is_empty() {
            return BTreeMap::new();
        }
        let mut tagged: Vec<(usize, Work)> = frame.work.drain(..).enumerate().collect();
        tagged.retain_mut(|(_, work)| crate::fuse::omit_assembled(work, &placed));
        if !hoisted_roots.is_empty() {
            let mut first_touch: HashMap<usize, usize> = HashMap::with_capacity(hoisted_roots.len());
            let mut seed_idx: HashMap<usize, usize> = HashMap::with_capacity(hoisted_roots.len());
            for (i, (_, w)) in tagged.iter().enumerate() {
                for &v in w.reads.iter().chain(&w.writes) {
                    if let Some((r, _, _)) = self.value_interval(v)
                        && hoisted_roots.contains(&r)
                    {
                        first_touch.entry(r).or_insert(i);
                    }
                }
                if matches!(w.doing, Doing::Zero)
                    && w.reads.is_empty()
                    && w.writes.len() == 1
                    && let Some(&r) = self.of.get(&self.views.is(w.writes[0]))
                    && first_touch.get(&r).is_some_and(|&ft| i > ft)
                {
                    seed_idx.entry(r).or_insert(i);
                }
            }
            let mut before: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut removed: HashSet<usize> = HashSet::new();
            for &root in &hoisted_roots {
                if let (Some(&ft), Some(&z)) = (first_touch.get(&root), seed_idx.get(&root)) {
                    before.entry(ft).or_default().push(z);
                    removed.insert(z);
                }
            }
            if !removed.is_empty() {
                let mut slots: Vec<Option<(usize, Work)>> = tagged.into_iter().map(Some).collect();
                let mut rebuilt = Vec::with_capacity(slots.len());
                for i in 0..slots.len() {
                    if let Some(seeds) = before.get(&i) {
                        for &z in seeds {
                            rebuilt.push(slots[z].take().expect("hoisted seed present"));
                        }
                    }
                    if !removed.contains(&i) {
                        rebuilt.push(slots[i].take().expect("unremoved work present"));
                    }
                }
                tagged = rebuilt;
            }
        }
        let mut out = BTreeMap::new();
        if !redirected_roots.is_empty() {
            for (wi, &(orig_wi, ref w)) in tagged.iter().enumerate() {
                let pure_zero_root = (matches!(w.doing, Doing::Zero)
                    && w.reads.is_empty()
                    && w.writes.len() == 1)
                    .then(|| self.of.get(&self.views.is(w.writes[0])).copied())
                    .flatten();
                for &v in &w.writes {
                    let Some(&t) = self.of.get(&self.views.is(v)) else { continue };
                    let root = Tensor::root(&self.tensors, t);
                    let Some(&(max_orig_wi, require_seed)) = redirected_roots.get(&root) else { continue };
                    if orig_wi > max_orig_wi || (require_seed && pure_zero_root == Some(root)) {
                        continue;
                    }
                    out.entry(root)
                        .and_modify(|e: &mut (usize, usize, bool)| e.1 = wi)
                        .or_insert((wi, wi, require_seed));
                }
            }
        }
        frame.work = tagged.into_iter().map(|(_, w)| w).collect();
        out
    }

    /// Resolves `value` to `(root_tensor, byte_offset, byte_len)`, accounting for both settled
    /// tensors (`self.of` + `Tensor.within`) and lazy read views (`self.views.within`) not yet
    /// materialized by `Placer::tensor`.
    fn value_interval(&self, value: Value) -> Option<(usize, u64, u64)> {
        let canonical = self.views.is(value);
        let len = self.program.values[canonical].bytes() as u64;
        if let Some(&t) = self.of.get(&canonical) {
            let (root, off) = self.tensors[t].within.unwrap_or((t, 0));
            return Some((root, off, len));
        }
        let (base, view_off) = self.views.viewed(canonical);
        let &t = self.of.get(&base)?;
        let (root, base_off) = self.tensors[t].within.unwrap_or((t, 0));
        Some((root, base_off + view_off, len))
    }

    /// Visits every effective `(root, Option<(off, len)>)` interval accessed by `work` (`None`
    /// denotes an opaque whole-root `Barrier`, `Loop`, or `Choose` touch). Single source of truth
    /// shared by `DirectIndex::build` and `work_touches_root_interval`.
    fn visit_work_intervals(
        &self,
        work: &Work,
        filter_root: Option<usize>,
        include_reads: bool,
        include_barriers: bool,
        mut emit: impl FnMut(usize, Option<(u64, u64)>),
    ) {
        let opaque = match &work.doing {
            Doing::Node(Node { op: Op::Barrier, .. }) => {
                if !include_barriers {
                    return;
                }
                true
            }
            Doing::Loop { .. } | Doing::Choose { .. } => true,
            _ => false,
        };
        if opaque {
            for &v in work.reads.iter().chain(&work.writes) {
                if let Some((r, _, _)) = self.value_interval(v)
                    && filter_root.is_none_or(|want| r == want)
                {
                    emit(r, None);
                }
            }
            return;
        }
        let updates = work.updates();
        if include_reads {
            let loaded_inputs: Option<HashSet<usize>> = if let Doing::Loops(loops) = &work.doing
                && !updates.is_empty()
            {
                Some(
                    loops
                        .parts
                        .iter()
                        .flat_map(|p| &p.nodes)
                        .filter_map(|n| match *n {
                            rime_xla::loops::Node::Load { input, .. } => Some(input),
                            _ => None,
                        })
                        .collect(),
                )
            } else {
                None
            };
            for (ri, &v) in work.reads.iter().enumerate() {
                let Some((r, off, len)) = self.value_interval(v) else { continue };
                if filter_root.is_some_and(|want| r != want) {
                    continue;
                }
                // An in-place alias pass-through whose input is already in the destination tensor
                // (no implicit `Step::copy`) and is never loaded does not read bytes.
                if let Some(loaded) = &loaded_inputs
                    && !loaded.contains(&ri)
                    && let Some(&t) = self.of.get(&self.views.is(v))
                    && updates.iter().any(|&(oi, input)| {
                        input == ri && self.of.get(&self.views.is(work.writes[oi])) == Some(&t)
                    })
                {
                    continue;
                }
                emit(r, Some((off, len)));
            }
        }
        for (oi, &v) in work.writes.iter().enumerate() {
            let Some((r, off, len)) = self.value_interval(v) else { continue };
            if filter_root.is_some_and(|want| r != want) {
                continue;
            }
            if let Doing::Loops(loops) = &work.doing
                && let Some(&t) = self.of.get(&self.views.is(v))
            {
                let prior = updates.iter().find_map(|&(out, input)| (out == oi).then_some(input));
                let in_place_prior = prior.is_none_or(|pi| {
                    self.of.get(&self.views.is(work.reads[pi])) == Some(&t)
                });
                if in_place_prior
                    && let Some(parts) = crate::fuse::assembled(loops, oi, prior)
                {
                    for (in_idx, p_off) in parts {
                        let p_val = self.views.is(work.reads[in_idx]);
                        let p_len = self.program.values[p_val].bytes() as u64;
                        emit(r, Some((off + p_off, p_len)));
                    }
                    continue;
                }
            }
            emit(r, Some((off, len)));
        }
    }

    fn work_touches_root_interval(
        &self,
        work: &Work,
        root: usize,
        (slice_off, slice_len): (u64, u64),
        include_reads: bool,
        include_barriers: bool,
    ) -> bool {
        let mut hit = false;
        self.visit_work_intervals(work, Some(root), include_reads, include_barriers, |_, span| {
            hit |= span.is_none_or(|(off, len)| rime_graph::overlap(off, len, slice_off, slice_len));
        });
        hit
    }

    /// The steps that `frame` is once those of its results that can be computed in `goals` are settled there.
    fn steps(&mut self, mut frame: Frame, goals: &[Goal], mut index: FrameUseIndex) -> Result<Vec<Step>, Error> {
        if self.update_parts(&mut frame, &index) {
            index = FrameUseIndex::build(&frame, &self.views, self.program);
        }
        let single = self.single_use(&frame);
        let results: Vec<Value> = frame.results.iter().map(|value| self.views.is(*value)).collect();
        for nth in (0..frame.work.len()).rev() {
            for wi in 0..frame.work[nth].writes.len() {
                let value = frame.work[nth].writes[wi];
                if !self.of.contains_key(&value) {
                    self.reuse(&mut frame.work[nth], value, &single);
                    let tensor = self.fresh(value);
                    self.settle(&mut frame, &index, value, Goal { tensor, old: None });
                }
            }
        }
        let direct = self.direct_parts(&mut frame);
        let mut direct_lo: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut direct_hi: HashMap<usize, Vec<(usize, bool)>> = HashMap::new();
        for (&root, &(lo, hi, require_seed)) in &direct {
            direct_lo.entry(lo).or_default().push(root);
            direct_hi.entry(hi).or_default().push((root, require_seed));
        }
        let bound = self.compile_plains(&frame.work)?;
        let mut steps = Vec::with_capacity(frame.work.len());
        let mut assembly = stacks::Assembly::default();
        let mut direct_starts: HashMap<usize, usize> = HashMap::new();
        for (wi, (work, parameterized)) in frame.work.into_iter().zip(bound).enumerate() {
            self.work(work, parameterized, &mut steps, &mut assembly)?;
            if let Some(emitted) = steps.len().checked_sub(1) {
                if let Some(roots) = direct_lo.get(&wi) {
                    for &root in roots {
                        direct_starts.insert(root, emitted);
                    }
                }
                if let Some(roots) = direct_hi.get(&wi) {
                    for &(root, require_seed) in roots {
                        if let Some(&start_step) = direct_starts.get(&root) {
                            assembly.register_direct(start_step, root, emitted, require_seed);
                        }
                    }
                }
            }
        }
        assembly.elide(&mut steps, &self.tensors);
        // Those that are what the frame started from may be gone once others are in place.
        let goal_olds: HashSet<Value> = goals.iter().filter_map(|other| other.old).collect();
        let mut late = Vec::new();
        for (value, goal) in results.iter().zip(goals) {
            let from = self.tensor(*value);
            if from == goal.tensor || goal.old == Some(*value) {
                continue;
            }
            if goal_olds.contains(&self.views.viewed(*value).0) {
                let between = self.fresh(*value);
                steps.push(Step::copy(from, between));
                late.push(Step::copy(between, goal.tensor));
            } else {
                late.push(Step::copy(from, goal.tensor));
            }
        }
        steps.append(&mut late);
        Ok(steps)
    }

    fn registered(&mut self, steps: &mut Vec<Step>, from: &mut [usize]) {
        // NCCL captures addresses, including those of views.
        for nth in 0..from.len() {
            if self.is_given(from[nth]) || from[..nth].contains(&from[nth]) {
                let shape = self.tensors[from[nth]].shape.clone();
                let own = self.workspace(&shape);
                steps.push(Step::copy(from[nth], own));
                from[nth] = own;
            }
        }
    }

    /// NCCL records fixed counts. Exchange the descriptors in sender
    /// order and bring the sources together, then use the same indexed
    /// device writes as a single-rank ragged exchange. No update size
    /// or offset is read by the host, including inside dynamic loops.
    fn remote_rows(
        &mut self, steps: &mut Vec<Step>, what: Exchange, shapes: &[Shape], from: &mut Vec<usize>,
    ) -> Result<Action, Error> {
        let count = what.groups[0].len() as u64;
        let mut rows = shapes[0].clone();
        rows.dims[0] = rows.dims[0].checked_mul(count).ok_or_else(|| Error::exhausted("ragged row count"))?;
        let mut inputs = vec![from[0], from[2], from[3], from[4]];
        self.registered(steps, &mut inputs);
        let sources = self.workspace(&rows);
        let offsets: Vec<_> = shapes[2..5].iter().map(|shape| self.workspace(shape)).collect();
        let gather = Exchange { kind: Kind::AllGather { dim: 0 }, groups: what.groups.clone() };
        let scatter = Exchange { kind: Kind::AllToAll { split: 0, concat: 0 }, groups: what.groups };
        steps.push(Step {
            action: Action::Exchange(gather, vec![shapes[0].clone()]), reads: vec![inputs[0]],
            writes: vec![sources], definitions: vec![], assembling: Vec::new(), recomputed: false,
        });
        steps.push(Step {
            action: Action::Exchange(scatter, shapes[2..5].to_vec()), reads: inputs[1..].to_vec(),
            writes: offsets.clone(), definitions: vec![], assembling: Vec::new(), recomputed: false,
        });
        // The gather and descriptor transpose have matching sender
        // order, so one block per update can land every sender's rows.
        *from = vec![sources, from[1]];
        from.extend(offsets);
        Ok(Action::Land { sources: count as u32, shapes: shapes[..5].to_vec() })
    }

    fn dynamic_gate_for(
        &self,
        writes: &[Value],
        loops: &rime_xla::loops::Loops,
    ) -> Option<(crate::program::DimExpr, rime_ptx::codegen::loops::LinearDim0Gate)> {
        if self.program.dynamic_dim0.is_empty() || writes.is_empty() {
            return None;
        }
        let parallel = self.device?.parallelism();
        let mut combined: Option<(crate::program::DimExpr, u64)> = None;
        for &w in writes {
            let expr = self
                .program
                .dynamic_dim0
                .get(&w)
                .or_else(|| self.program.dynamic_dim0.get(&self.views.is(w)))?;
            let bound_0 = *self.program.values[w].dims.first()?;
            combined = match combined {
                None => Some((expr.clone(), bound_0)),
                Some((prev_expr, prev_b0)) if prev_b0 == bound_0 => {
                    Some((crate::program::DimExpr::extent_max(&prev_expr, expr), prev_b0))
                }
                Some(_) => return None,
            };
        }
        let (expr, bound_0) = combined?;
        let gate = rime_ptx::codegen::loops::linear_dim0_gate_layout(loops, parallel, bound_0)?;
        Some((expr, gate))
    }

    fn work(
        &mut self,
        work: Work,
        parameterized: Option<(Plain, Vec<u64>)>,
        steps: &mut Vec<Step>,
        assembly: &mut stacks::Assembly,
    ) -> Result<(), Error> {
        let updates = work.required_updates();
        let Work { reads, writes, doing, folded } = work;
        if matches!(
            &doing,
            Doing::Node(Node { op: Op::Constant(_) | Op::PartitionId | Op::ReplicaId | Op::DynamicDim { .. } | Op::Work(_), .. })
        ) {
            return Ok(());
        }
        let mut from = self.all(&reads);
        let mut to = self.all(&writes);
        // Where a result is wanted that MUST update something else, that is there first.
        // Optional aliases (`required == false`) execute cleanly with separate buffers when
        // placement could not share storage (for example, an undonated parameter).
        for (write, read) in updates {
            if from[read] != to[write] {
                steps.push(Step::copy(from[read], to[write]));
                from[read] = to[write];
            }
        }
        let action = match doing {
            Doing::Node(Node { op: Op::Barrier, .. }) if self.device.is_some() => {
                to.clone_from(&from);
                Action::Barrier
            }
            Doing::Node(Node { op: Op::Reshape | Op::Bitcast | Op::BitcastBytes, .. }) => Action::Copy,
            Doing::Node(node) => Action::Define(node),
            Doing::Kernel(kernel) => {
                // Its scratch, which only its launches use, comes after its results.
                let scratch = kernel.scratch.iter().map(|bytes| Shape { element: Element::U8, dims: vec![*bytes] });
                let scratch: Vec<Shape> = scratch.collect();
                to.extend(scratch.iter().map(|shape| self.workspace(shape)));
                Action::Launch(kernel)
            }
            Doing::Loops(loops) => {
                let kernel = if let Some((expr, gate)) = self.dynamic_gate_for(&writes, &loops) {
                    let plan = StageTilesPlan { expr, gate };
                    if let Some(slot) = plan.expr.as_input() {
                        if !self.direct_tiles.contains(&plan) {
                            self.direct_tiles.push(plan);
                        }
                        // Device-side work derivation: read `aux[slot]` directly and derive active
                        // CTAs on device (zero `StageTilesPlan` slots, O(1) host patch per replay).
                        let extent = self.add(
                            &Shape { element: Element::U32, dims: vec![1] },
                            Some(Constant::DynamicDim(slot)),
                            Memory::Elsewhere,
                            Space::Device,
                        );
                        from.push(extent);
                        match parameterized {
                            Some((plain @ Plain::GatedLoops(_, Some(g)), scalars)) if g == gate => {
                                self.kernel(plain)?.with_scalars(scalars)?
                            }
                            _ => self.kernel(Plain::GatedLoops(*loops, Some(gate)))?,
                        }
                    } else {
                        let stage_idx = match self.stage_tiles.iter().position(|existing| existing == &plan) {
                            Some(existing) => existing,
                            None => {
                                let idx = self.stage_tiles.len();
                                self.stage_tiles.push(plan);
                                idx
                            }
                        };
                        let limit = self.add(
                            &Shape { element: Element::U32, dims: vec![1] },
                            Some(Constant::StageTiles(stage_idx)),
                            Memory::Elsewhere,
                            Space::Device,
                        );
                        from.push(limit);
                        match parameterized {
                            Some((plain @ Plain::GatedLoops(_, None), scalars)) => {
                                self.kernel(plain)?.with_scalars(scalars)?
                            }
                            _ => self.kernel(Plain::GatedLoops(*loops, None))?,
                        }
                    }
                } else {
                    match parameterized {
                        Some((plain, scalars)) => self.kernel(plain)?.with_scalars(scalars)?,
                        None => self.kernel(Plain::Loops(*loops))?,
                    }
                };
                let kernel = if folded.hardware_flops > 0.0 { kernel.with_cost(folded) } else { kernel };
                Action::Launch(kernel)
            }
            Doing::Phases(phases) => {
                let kernel = match parameterized {
                    Some((plain, scalars)) => self.kernel(plain)?.with_scalars(scalars)?,
                    None => self.kernel(Plain::Phases(*phases))?,
                };
                let kernel = if folded.hardware_flops > 0.0 { kernel.with_cost(folded) } else { kernel };
                Action::Launch(kernel)
            }
            Doing::Sort(sort) => Action::Launch(self.kernel(Plain::Sort(*sort))?),
            Doing::Exchange(what) | Doing::Agreed { what, .. } => {
                let shapes: Vec<_> = reads.iter().map(|value| self.program.values[*value].clone()).collect();
                if self.target.direct(&self.target.devices, &what, &shapes, self.speeds) {
                    if is_peer_reduce(&what, &shapes) {
                        self.registered(steps, &mut from);
                        for nth in 0..from.len() {
                            let froot = Tensor::root(&self.tensors, from[nth]);
                            if to.iter().any(|&dst| Tensor::root(&self.tensors, dst) == froot) {
                                let shape = self.tensors[from[nth]].shape.clone();
                                let own = self.workspace(&shape);
                                steps.push(Step::copy(from[nth], own));
                                from[nth] = own;
                            }
                        }
                    }
                    Action::Peer(what, shapes)
                } else if what.kind == Kind::RaggedAllToAll && !self.target.connected(&self.target.devices, &what) {
                    self.remote_rows(steps, what, &shapes, &mut from)?
                } else {
                    if what.kind != Kind::RaggedAllToAll {
                        self.registered(steps, &mut from);
                    }
                    Action::Exchange(what, shapes)
                }
            }
            Doing::Loop { turns, body } => {
                if matches!(turns, Turns::Count(_)) {
                    assembly.begin(&self.stacks.fresh, &writes, &to, steps.len());
                }
                self.turns(turns, body, &to, steps)?;
                let Some(Step { action: Action::Loop { stacks, .. }, writes: slots, definitions, .. }) = steps.last_mut()
                else { unreachable!() };
                for (&value, tensor) in writes.iter().zip(to) {
                    let source = if let Some(&row) = self.stacks.results.get(&value) {
                        stacks.push(Stack { tensor, complete: false, suffix: None });
                        row
                    } else { value };
                    if self.program.origins.contains_key(&source)
                        && let Some(position) = slots.iter().position(|&id| id == tensor)
                    {
                        definitions.push((position, source));
                    }
                }
                return Ok(());
            }
            Doing::Transfer { channel, to_host } => Action::Transfer { channel, to_host },
            Doing::CustomCall(call) => Action::CustomCall(call),
            Doing::Zero => Action::Zero,
            Doing::Choose { kind, frames } => {
                let mut arms = Vec::with_capacity(frames.len());
                let mut goals: Vec<_> = to.iter().map(|&tensor| {
                    let prior = from.iter().position(|&id| Tensor::root(&self.tensors, id) == tensor);
                    let old = prior.map(|nth| self.views.viewed(reads[nth]).0);
                    Goal { tensor, old }
                }).collect();
                match kind {
                    crate::frames::ChooseKind::Select(sel) => {
                        let selector = self.tensor(sel);
                        for frame in frames {
                            let first = self.tensors.len();
                            let turn = self.frame(frame, &goals)?;
                            arms.push(self.turn(first, Until::Arm, turn));
                        }
                        Action::Loop { until: Until::Select(selector), own: Vec::new(), steps: arms, stacks: Vec::new() }
                    }
                    crate::frames::ChooseKind::Flags(flags) => {
                        for (flag, frame) in flags.iter().zip(frames) {
                            let flag = self.tensor(*flag);
                            let first = self.tensors.len();
                            goals.push(Goal { tensor: flag, old: None });
                            let turn = self.frame(frame, &goals)?;
                            goals.pop();
                            arms.push(self.turn(first, Until::Zero(flag), turn));
                            to.push(flag);
                        }
                        Action::Loop { until: Until::Choice, own: Vec::new(), steps: arms, stacks: Vec::new() }
                    }
                }
            }
        };
        assembly.begin(&self.stacks.fresh, &writes, &to, steps.len());
        assembly.finish(&writes, &to, steps.len());
        let definitions = writes.into_iter().enumerate().filter(|(_, v)| self.program.origins.contains_key(v)).collect();
        steps.push(Step { action, reads: from, writes: to, definitions, assembling: Vec::new(), recomputed: false });
        Ok(())
    }

    fn start(&mut self, args: &[Value], state: &[usize]) {
        for (&arg, &tensor) in args.iter().zip(state) {
            self.bind(arg, tensor);
        }
    }

    /// A loop of `body`, whose state is in `state`.
    fn turns(&mut self, turns: Turns, body: Frame, state: &[usize], steps: &mut Vec<Step>) -> Result<(), Error> {
        let (until, condition) = match turns {
            Turns::Count(count) => (Until::Count(count), None),
            Turns::Extent(slot) => {
                // Reuse the primary loop count. Independent nested counts
                // continue to address their own invariant extent words.
                let primary = self.tensors.iter().enumerate().find_map(|(id, t)| match t.constant {
                    Some(Constant::LoopPasses(s)) => Some((id, s)),
                    _ => None,
                });
                let limit = match primary {
                    Some((id, s)) if s == slot => id,
                    _ => self.add(
                        &Shape { element: Element::U32, dims: vec![1] },
                        Some(if primary.is_none() { Constant::LoopPasses(slot) } else { Constant::DynamicDim(slot) }),
                        Memory::Elsewhere,
                        Space::Device,
                    ),
                };
                (Until::Extent(limit), None)
            }
            Turns::While(condition) => {
                let flag = self.workspace(&self.program.values[condition.results[0]].clone());
                self.start(&condition.args, state);
                steps.extend(self.frame(condition.clone(), &[Goal { tensor: flag, old: None }])?);
                (Until::Zero(flag), Some((condition, flag)))
            }
        };
        let first = self.tensors.len();
        self.start(&body.args, state);
        let goals = body.args.iter().zip(state).map(|(arg, tensor)| Goal { tensor: *tensor, old: Some(*arg) });
        let goals: Vec<Goal> = goals.collect();
        let mut turn = self.frame(body, &goals)?;
        if let Some((condition, flag)) = condition {
            self.start(&condition.args, state);
            turn.extend(self.frame(condition, &[Goal { tensor: flag, old: None }])?);
        }
        steps.push(self.turn(first, until, turn));
        Ok(())
    }

    /// The step that takes the steps of `turn` again and again. Tensors from number `first` on are for one turn.
    fn turn(&mut self, first: usize, until: Until, turn: Vec<Step>) -> Step {
        let new = first..self.tensors.len();
        let own = new.filter(|nth| matches!(self.memory[*nth], Memory::Workspace { .. }) && !self.inside.contains(nth));
        let own: Vec<usize> = own.collect();
        self.inside.extend(&own);
        let all = |of: fn(&Step) -> &Vec<usize>| -> Vec<usize> {
            // Ownership follows the root. Keep the actual views in the
            // summary so a parent can still tell donated layers apart.
            let all: BTreeSet<usize> = turn.iter().flat_map(of).copied().collect();
            all.into_iter().filter(|&id| !self.inside.contains(&Tensor::root(&self.tensors, id))).collect()
        };
        let (mut reads, writes) = (all(|step| &step.reads), all(|step| &step.writes));
        if let Until::Zero(flag) | Until::Extent(flag) = until
            && !reads.contains(&flag)
        {
            reads.push(flag);
        }
        Step {
            action: Action::Loop { until, own, steps: turn, stacks: Vec::new() },
            reads,
            writes,
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        }
    }

    /// Deduplicates structurally identical `Loops` and `Phases` in `work` by hoisting varying
    /// scalar constants and affine offsets into runtime scalar parameters, then compiles all
    /// distinct uncached `Plain` kernels across CPU cores in deterministic order.
    fn compile_plains(&mut self, work: &[Work]) -> Result<Vec<Option<BoundPlain>>, Error> {
        let mut bound: Vec<Option<BoundPlain>> = vec![None; work.len()];
        let Some(device) = self.device else {
            return Ok(bound);
        };
        let Some(device_target) = self.target.device else {
            return Ok(bound);
        };
        let sku = self.target.sku();
        let (mut loop_indices, mut loop_refs) = (Vec::new(), Vec::new());
        let (mut gated_indices, mut gated_refs, mut gated_linear) = (Vec::new(), Vec::new(), Vec::new());
        let (mut phase_indices, mut phase_refs) = (Vec::new(), Vec::new());
        for (idx, item) in work.iter().enumerate() {
            match &item.doing {
                Doing::Loops(loops) => {
                    if let Some((expr, gate)) = self.dynamic_gate_for(&item.writes, loops) {
                        gated_indices.push(idx);
                        gated_refs.push(loops.as_ref());
                        gated_linear.push(expr.as_input().map(|_| gate));
                    } else {
                        loop_indices.push(idx);
                        loop_refs.push(loops.as_ref());
                    }
                }
                Doing::Phases(phases) => {
                    phase_indices.push(idx);
                    phase_refs.push(phases.as_ref());
                }
                _ => {}
            }
        }
        for (work_idx, entry) in loop_indices.into_iter().zip(rime_xla::loops::parameterize_loops(&loop_refs)) {
            if let Some((template, scalars)) = entry {
                bound[work_idx] = Some((Plain::Loops(template), scalars));
            }
        }
        for ((work_idx, linear), entry) in gated_indices
            .into_iter()
            .zip(gated_linear)
            .zip(rime_ptx::codegen::loops::parameterize_loops_with_extra_inputs(&gated_refs, 1))
        {
            if let Some((template, scalars)) = entry {
                bound[work_idx] = Some((Plain::GatedLoops(template, linear), scalars));
            }
        }
        for (work_idx, entry) in phase_indices.into_iter().zip(rime_xla::loops::parameterize_phases(&phase_refs)) {
            if let Some((template, scalars)) = entry {
                bound[work_idx] = Some((Plain::Phases(template), scalars));
            }
        }

        let mut seen = HashSet::new();
        let mut unique = Vec::new();
        for (idx, item) in work.iter().enumerate() {
            let plain = if let Some((plain, _)) = &bound[idx] {
                plain.clone()
            } else {
                match &item.doing {
                    Doing::Loops(loops) => {
                        if let Some((expr, gate)) = self.dynamic_gate_for(&item.writes, loops) {
                            Plain::GatedLoops((**loops).clone(), expr.as_input().map(|_| gate))
                        } else {
                            Plain::Loops((**loops).clone())
                        }
                    }
                    Doing::Phases(phases) => Plain::Phases((**phases).clone()),
                    Doing::Sort(sort) => Plain::Sort((**sort).clone()),
                    _ => continue,
                }
            };
            if seen.insert(plain.clone()) {
                unique.push(plain);
            }
        }
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(unique.len());
        if workers <= 1 {
            return Ok(bound);
        }
        let cache = &self.target.kernels;
        let loop_weight = |l: &rime_xla::loops::Loops| -> usize {
            l.parts
                .iter()
                .map(|p| p.nodes.len() + if p.fold.is_some() { 8 } else { 0 })
                .sum::<usize>()
                .max(1)
        };
        rime_xla::try_map_lpt(
            &unique,
            workers,
            |plain| match plain {
                Plain::Loops(l) | Plain::GatedLoops(l, _) => loop_weight(l),
                Plain::Phases(p) => p.phases.iter().map(loop_weight).sum::<usize>().max(1),
                Plain::Sort(_) => 16,
            },
            |plain| cache.plain(plain.clone(), device_target, sku.clone(), device).map(|_| ()),
        )?;
        Ok(bound)
    }

    /// The kernel for `plain`, cached across compiles on `self.target.kernels`.
    fn kernel(&mut self, plain: Plain) -> Result<Arc<Kernel>, Error> {
        let (Some(device), Some(device_target)) = (self.device, self.target.device) else {
            return Err(Error::internal("loops are for a device that runs kernels"));
        };
        self.target.kernels.plain(plain, device_target, self.target.sku(), device)
    }

    /// What `step` does with each tensor, for the graph.
    fn accesses(&self, step: &Step) -> Vec<Access> {
        // A loop may take no turns, or leave some of what it writes as it was.
        let (own, whole) = match &step.action {
            Action::Loop { until, own, .. } => (&own[..], matches!(until, Until::Choice | Until::Select(_))),
            _ => (&[][..], true),
        };
        let of = |tensor: &usize| Tensor::root(&self.tensors, *tensor);
        let reads: Vec<usize> = step.reads.iter().map(of).collect();
        let writes: Vec<usize> = step.writes.iter().map(of).collect();
        let mut found: Vec<Access> = Vec::new();
        for tensor in reads.iter().filter(|tensor| !writes.contains(tensor)) {
            if !found.iter().any(|access| access.tensor == *tensor) {
                found.push(Access { tensor: *tensor, kind: AccessKind::Read });
            }
        }
        for (&tensor, &slot) in writes.iter().zip(&step.writes) {
            if found.iter().any(|access| access.tensor == tensor) {
                continue;
            }
            let all = whole && tensor == slot;
            let kind = AccessKind::Write { reads: !all || reads.contains(&tensor), all };
            found.push(Access { tensor, kind });
        }
        found.extend(own.iter().map(|tensor| Access {
            tensor: *tensor,
            kind: AccessKind::Write { reads: false, all: true },
        }));
        found
    }

    fn plan(&self, steps: &[Step]) -> Result<Schedule, Error> {
        if self.device.is_some() {
            return crate::placement::device(steps, &self.tensors, &self.memory, self.program.devices());
        }
        let ops = steps.iter().map(|step| self.accesses(step)).collect();
        let graph = rime_graph::Program { tensors: self.memory.clone(), ops };
        let plan = rime_graph::plan(&graph).map_err(crate::placement::unplanned)?;
        rime_graph::check(&graph, &plan).map_err(|why| Error::internal(why.to_string()))?;
        Ok(Schedule::Host(plan))
    }

    /// `steps` with what they make long before it is needed held no longer than it takes, and made again for later uses where
    /// the program has more than `most` bytes on the device otherwise, no more of it than keeps it to `most`, or all of it
    /// that takes less memory where nothing does; and their plan.
    fn held(
        &mut self,
        steps: Vec<Step>,
        most: Option<u64>,
        speeds: &Speeds,
    ) -> Result<(Vec<Step>, Schedule), Error> {
        let (steps, schedule) = self.prefetched(steps, most, speeds)?;
        let Some(budget) = most else { return Ok((steps, schedule)) };
        let mut bytes = footprint(&self.tensors, &self.memory, schedule.workspace()?);
        if bytes <= budget { return Ok((steps, schedule)); }
        let mut releases = ahead::Releases::new(&steps, &self.tensors, &self.memory, speeds)?;
        let known = self.tensors.len();
        let mut best = None;
        // The live profile proposes cuts. Only a strict reduction in the
        // checked physical allocations, including loop frames on every
        // rank and communication storage, can replace the incumbent.
        // Alignment and independent operations can keep an arena at the
        // same size past the first cut. Move on to the next live peak in
        // that case, each proposal adding at least one new decision.
        let pack = |placer: &mut Self, releases: &ahead::Releases, since| {
            placer.tensors.truncate(known);
            placer.memory.truncate(known);
            let mut next = steps.clone();
            releases.install(&mut next, &mut placer.tensors, &mut placer.memory, since);
            placer.repacked(known, next)
        };
        let mut proposals = 0;
        while bytes > budget && releases.advance(bytes - budget, proposals)? {
            proposals += 1;
            let next = pack(self, &releases, 0)?;
            if next.bytes < bytes {
                bytes = next.bytes;
                best = Some(next);
            }
        }
        // Earlier cuts can shorten logical lifetimes yet increase
        // physical storage when a replay can run alongside an earlier
        // reader. Check suffixes even when no cumulative plan fits.
        // Each longer suffix adds work, so stop at the first fit.
        for since in (1..proposals).rev() {
            let suffix = pack(self, &releases, since)?;
            if suffix.bytes <= budget {
                best = Some(suffix);
                break;
            }
            if suffix.bytes < bytes {
                bytes = suffix.bytes;
                best = Some(suffix);
            }
        }
        Ok(self.install(known, best, (steps, schedule)))
    }

    fn prefetched(
        &mut self,
        mut steps: Vec<Step>,
        most: Option<u64>,
        speeds: &Speeds,
    ) -> Result<(Vec<Step>, Schedule), Error> {
        let first = steps.clone();
        let budget = match most {
            Some(limit) => ahead::OverlapBudget::Limit(limit.saturating_sub(footprint(&self.tensors, &self.memory, 0))),
            None => ahead::OverlapBudget::Unbounded,
        };
        ahead::share(&mut steps, &mut self.tensors, &mut self.memory, speeds, budget);
        let schedule = self.plan(&steps)?;
        let workspace = schedule.workspace()?;
        let Some(most) = most.filter(|most| footprint(&self.tensors, &self.memory, workspace) > *most) else {
            return Ok((steps, schedule));
        };
        // Made again, what would be held the longest first, as little as fits: the least that does is the most of `cuts`
        // whose plan fits, where it takes the more memory the less is made again.
        let made = ahead::made(&first, &self.tensors, &self.memory, speeds);
        let cuts = ahead::cuts(&made);
        let known = self.tensors.len();
        let base_footprint = footprint(&self.tensors, &self.memory, 0);
        let remade = |placer: &mut Self, least: f64, budget: ahead::OverlapBudget| -> Result<Option<Remade>, Error> {
            placer.tensors.truncate(known);
            placer.memory.truncate(known);
            let mut again = first.clone();
            if !ahead::remake(&mut again, &mut placer.tensors, &mut placer.memory, &made, least) {
                return Ok(None);
            }
            ahead::share(&mut again, &mut placer.tensors, &mut placer.memory, speeds, budget);
            placer.repacked(known, again).map(Some)
        };
        let mut found = remade(self, cuts[0], ahead::OverlapBudget::PrefetchOnly)?;
        let mut found_cut = cuts[0];
        // Where all that can be made again does not fit, the program takes the least memory so, if less.
        if found.as_ref().is_some_and(|all| all.bytes <= most) {
            // The plan at `cuts[low]` fits, and at `cuts[high]`, where nothing is made again, it does not.
            let (mut low, mut high) = (0, cuts.len() - 1);
            while high - low > 1 {
                let middle = (low + high) / 2;
                match remade(self, cuts[middle], ahead::OverlapBudget::PrefetchOnly)? {
                    Some(fits) if fits.bytes <= most => {
                        low = middle;
                        found = Some(fits);
                        found_cut = cuts[middle];
                    }
                    _ => high = middle,
                }
            }
            // Recover whole-graph compute/NCCL overlap on the winning remat cut strictly within `most`.
            let overlap_budget = ahead::OverlapBudget::Limit(most.saturating_sub(base_footprint));
            if let Some(overlapped) = remade(self, found_cut, overlap_budget)?
                && overlapped.bytes <= most
            {
                found = Some(overlapped);
            }
        }
        let best = found.filter(|remade| remade.bytes < footprint(&self.tensors[..known], &self.memory[..known], workspace));
        Ok(self.install(known, best, (steps, schedule)))
    }

    fn repacked(&self, known: usize, steps: Vec<Step>) -> Result<Remade, Error> {
        let schedule = self.plan(&steps)?;
        let bytes = footprint(&self.tensors, &self.memory, schedule.workspace()?);
        let tensors = (self.tensors[known..].to_vec(), self.memory[known..].to_vec());
        Ok(Remade { steps, schedule, bytes, tensors })
    }

    fn install(&mut self, known: usize, best: Option<Remade>, original: (Vec<Step>, Schedule)) -> (Vec<Step>, Schedule) {
        self.tensors.truncate(known);
        self.memory.truncate(known);
        match best {
            Some(Remade { steps, schedule, tensors: (tensors, memory), .. }) => {
                self.tensors.extend(tensors);
                self.memory.extend(memory);
                (steps, schedule)
            }
            None => original,
        }
    }
}

/// Steps that make again some of what they make ahead, with their plan, its workspace's bytes, the bytes of the
/// device's memory they have so, and the tensors and their memory that making again adds.
struct Remade {
    steps: Vec<Step>,
    schedule: Schedule,
    bytes: u64,
    tensors: (Vec<Tensor>, Vec<Memory>),
}

/// The bytes that a program of `tensors` in `memory` has of a device's memory with `workspace` bytes of workspace:
/// those of its tensors apart from the plan that are in the device's memory, and the workspace's.
fn footprint(tensors: &[Tensor], memory: &[Memory], workspace: u64) -> u64 {
    // A view of another has no bytes of its own.
    let outside = tensors.iter().zip(memory).filter(|(tensor, memory)| {
        matches!(memory, Memory::Elsewhere) && tensor.space == Space::Device && tensor.within.is_none()
    });
    outside.map(|(tensor, _)| tensor.shape.bytes() as u64).sum::<u64>().saturating_add(workspace)
}

impl Compiled {
    /// Number of user-visible `main` outputs (excluding trailing hidden `S32` dynamic-dim results).
    pub fn user_outputs(&self) -> usize {
        self.results.len().saturating_sub(self.program.hidden_dim_outputs)
    }

    /// Non-canonical dense `minor_to_major` layout expected for input `index`, or `None` for canonical row-major.
    pub fn input_layout(&self, index: usize) -> Option<&[usize]> {
        self.input_layouts.get(index).and_then(Option::as_deref)
    }

    /// Non-canonical dense `minor_to_major` layout produced for user output `index`, or `None` for canonical row-major.
    pub fn output_layout(&self, index: usize) -> Option<&[usize]> {
        self.output_layouts.get(index).and_then(Option::as_deref)
    }

    /// Logical shape of input `index` (unpermuted from physical storage when `input_layout(index)` is set).
    pub fn input_logical_shape(&self, index: usize) -> Shape {
        let phys = &self.tensors[self.inputs[index]].shape;
        match self.input_layout(index) {
            Some(m2m) => Shape { element: phys.element, dims: unpermute_dims(&phys.dims, m2m) },
            None => phys.clone(),
        }
    }

    /// A sharded computation can be entirely local on every rank.
    /// Only actual exchanges need a distributed submission order.
    pub fn communicates(&self) -> bool {
        fn shared(what: &Exchange) -> bool { what.groups.iter().any(|group| group.len() > 1) }
        fn on_device(steps: &[Step]) -> bool {
            steps.iter().any(|op| match &op.action {
                Action::Exchange(what, _) | Action::Peer(what, _) => shared(what),
                Action::Loop { steps, .. } => on_device(steps),
                _ => false,
            })
        }
        match &self.schedule {
            Schedule::Device { .. } => on_device(&self.steps),
            Schedule::Host(_) => self.program.bodies.iter().flat_map(|body| &body.nodes)
                .any(|node| matches!(&node.op, Op::Exchange(what) if shared(what))),
        }
    }

    /// The bytes it has of a device's memory.
    pub(crate) fn bytes(&self) -> u64 {
        self.external.saturating_add(self.workspace)
    }
}

/// Gives `main` its arguments and results, and all that it computes a place.
fn place(
    local: Local,
    mut main: Frame,
    views: Views,
    (hosted, stacks): (HashSet<Value>, stacks::Stacks),
    (target, device): (&Target, Option<&LoopTarget>),
    (input_layouts, output_layouts): LayoutPair,
    fingerprint: String,
) -> Result<Compiled, Error> {
    let Local { program, inputs: input_splits, outputs: output_splits, speeds, .. } = local;
    let views_within_bases: HashSet<Value> = views.within.values().map(|&(base, _)| views.viewed(base).0).collect();
    let mut placer = Placer {
        program: &program,
        device,
        target,
        speeds: &speeds,
        views,
        views_within_bases,
        tensors: Vec::new(),
        memory: Vec::new(),
        of: HashMap::new(),
        values_of: HashMap::new(),
        within_parents: HashSet::new(),
        inside: BTreeSet::new(),
        hosted,
        stacks,
        given: BTreeSet::new(),
        stage_tiles: Vec::new(),
        direct_tiles: Vec::new(),
    };
    for (param, own) in main.args.iter().zip(&program.main().params) {
        let tensor = placer.add(&program.values[*param], None, Memory::Elsewhere, own.space);
        placer.bind(*param, tensor);
        placer.given.insert(tensor);
    }
    let inputs: Vec<usize> = main.args.iter().map(|param| placer.of[param]).collect();
    let mut aliases = vec![None; inputs.len()];
    placer.open(&main);
    let index = FrameUseIndex::build(&main, &placer.views, placer.program);
    let mut alias_for = vec![None; main.results.len()];
    let mut donors_by_key: HashMap<(usize, Space), BTreeSet<usize>> = HashMap::new();
    for (param_idx, own) in program.main().params.iter().enumerate() {
        if let Some(res_idx) = own.alias
            && let Some(slot) = alias_for.get_mut(res_idx)
        {
            slot.get_or_insert(param_idx);
        }
        if own.donor {
            donors_by_key
                .entry((program.values[main.args[param_idx]].bytes(), own.space))
                .or_default()
                .insert(param_idx);
        }
    }
    let mut goals = Vec::with_capacity(main.results.len());
    for nth in 0..main.results.len() {
        // A result takes an argument's memory over where the caller allows it and that is right.
        let value = placer.views.is(main.results[nth]);
        // Of as many bytes, in the memory the result is to be in.
        let (bytes, space) = (program.values[main.results[nth]].bytes(), program.main().spaces[nth]);
        let fits = |param: &usize| {
            program.values[main.args[*param]].bytes() == bytes && program.main().params[*param].space == space
        };
        let alias = alias_for[nth].filter(fits);
        let mut takes = |param: &usize| {
            let goal = Goal { tensor: inputs[*param], old: Some(main.args[*param]) };
            placer.settle(&mut main, &index, value, goal)
        };
        // Where it names none, an argument that the caller lets go of for whichever result of as many bytes.
        let taken = alias.filter(&mut takes).or_else(|| {
            donors_by_key
                .get(&(bytes, space))
                .and_then(|set| set.iter().copied().find(|param| takes(param)))
        });
        if let Some(param) = taken
            && let Some(set) = donors_by_key.get_mut(&(bytes, space))
        {
            set.remove(&param);
        }
        goals.push(match taken {
            Some(param) => {
                aliases[param] = Some(nth);
                Goal { tensor: inputs[param], old: None }
            }
            None => {
                let tensor = placer.add(&program.values[main.results[nth]], None, Memory::Elsewhere, space);
                placer.tensors[tensor].origin = program.origins.get(&value).cloned();
                placer.given.insert(tensor);
                placer.settle(&mut main, &index, value, Goal { tensor, old: None });
                Goal { tensor, old: None }
            }
        });
    }
    let outputs: Vec<usize> = goals.iter().map(|goal| goal.tensor).collect();
    let results: Vec<Shape> = main
        .results
        .iter()
        .enumerate()
        .map(|(j, value)| {
            let phys = &program.values[*value];
            match output_layouts.get(j).and_then(Option::as_deref) {
                Some(m2m) => Shape { element: phys.element, dims: unpermute_dims(&phys.dims, m2m) },
                None => phys.clone(),
            }
        })
        .collect();
    // The same logical results and donation decisions admit different
    // initialization schedules. Compare after packing: an early fill
    // can occupy a hole or extend registration across another exchange.
    let alternative = device.and_then(|_| main.initialized(&placer.views)).map(|frame| (placer.clone(), frame));
    let steps = placer.steps(main, &goals, index)?;
    let (mut steps, mut schedule) = if device.is_some() {
        placer.held(steps, target.memory, &speeds)?
    } else {
        let schedule = placer.plan(&steps)?;
        (steps, schedule)
    };
    if let Some((mut candidate, frame)) = alternative {
        let uses = FrameUseIndex::build(&frame, &candidate.views, candidate.program);
        let next = candidate.steps(frame, &goals, uses)?;
        let (next, packed) = candidate.held(next, target.memory, &speeds)?;
        if packed.workspace()? <= schedule.workspace()?
            && ahead::elapsed(&next, &candidate.tensors, &speeds) <= ahead::elapsed(&steps, &placer.tensors, &speeds)
        {
            (placer, steps, schedule) = (candidate, next, packed);
        }
    }
    let workspace = schedule.workspace()?;
    let external = footprint(&placer.tensors, &placer.memory, 0);
    let tensors = placer.tensors;
    let stage_tiles = placer.stage_tiles;
    let direct_tiles = placer.direct_tiles;
    let splits = (input_splits, output_splits);
    Ok(Compiled {
        program,
        steps,
        schedule,
        workspace,
        external,
        tensors,
        inputs,
        outputs,
        results,
        splits,
        placements: local.placements,
        aliases,
        fingerprint,
        sku: target.sku(),
        stage_tiles,
        direct_tiles,
        input_layouts,
        output_layouts,
    })
}

#[cfg(test)]
mod tests {
    use rime_graph::{Access, AccessKind, Memory, Program};

    #[test]
    #[cfg(not(miri))]
    fn compile_scopes_measured_rates_and_keeps_cache_identity_reproducible() {
        use super::{NodeSiliconProfile, PlanningContext, Target, compile, compile_with_context};
        use crate::options::Options;
        use rime_facts::online_cal::SiliconProbeReading;
        let target = Target::cuda_offline("h100", &[]).unwrap();
        let gpu = NodeSiliconProfile::catalog("h100").unwrap();
        let slow = NodeSiliconProfile::from_probe(&SiliconProbeReading {
            sku: "h100".into(), sm_clock_mhz: gpu.spec_clock_mhz() * 0.75,
            dram_bytes_per_s: None, l2_bytes_per_s: None, tensor16_flops_per_s: None,
            launch_gap_seconds: Some(gpu.launch_gap_seconds() * 2.0),
        }).unwrap();
        let program = crate::program::Program::read(br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2048x2048xbf16>, tensor<2048x2048xbf16>) -> tensor<2048x2048xf32>}> ({
          ^bb0(%a: tensor<2048x2048xbf16>, %b: tensor<2048x2048xbf16>):
            %v = "stablehlo.dot_general"(%a, %b) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<2048x2048xbf16>, tensor<2048x2048xbf16>) -> tensor<2048x2048xf32>
            "func.return"(%v) : (tensor<2048x2048xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#).unwrap();
        let measure = |plan: super::Compiled| {
            let seconds = plan.steps.iter().filter_map(|s| match &s.action {
                super::Action::Launch(k) => k.estimated_seconds,
                _ => None,
            }).sum::<f64>();
            (plan.fingerprint, seconds)
        };
        let options = Options::default();
        let reference = || measure(compile(program.clone(), &options, &target).unwrap());
        let measured = || measure(compile_with_context(
            program.clone(), &options, &target, &PlanningContext::new(slow.clone(), None),
        ).unwrap());
        let catalog = reference();
        let local = measured();
        assert!(catalog.1 > 0.0 && local.1 > catalog.1);
        assert_ne!(catalog.0, local.0);
        assert_eq!(local, measured());
        let wrong = PlanningContext::new(NodeSiliconProfile::catalog("b300").unwrap(), None);
        assert!(compile_with_context(program.clone(), &options, &target, &wrong).is_err());
        assert_eq!(catalog, reference());
    }

    /// Scratch live on either side of a registered exchange can occupy
    /// the registered ranges when their lifetimes permit it.
    #[test]
    fn the_buffers_of_an_exchange_lend_their_free_intervals_to_scratch() {
        let kib = Memory::Workspace { bytes: 1024, least: 1024 };
        let write = |tensor| Access { tensor, kind: AccessKind::Write { reads: false, all: true } };
        let read = |tensor| Access { tensor, kind: AccessKind::Read };
        // Scratch 0 makes the exchange's 1, which it makes its 2 of, which makes scratch 3.
        let ops = vec![
            vec![write(0)],
            vec![read(0), write(1)],
            vec![read(1), write(2)],
            vec![read(2), write(3)],
            vec![read(3)],
        ];
        let graph = Program { tensors: vec![kib; 4], ops };
        let plan = rime_graph::plan(&graph).expect("a plan");
        assert_eq!(plan.bytes, 2048);
        let separate = [false, true, true, false];
        let memory = |id: usize| (graph.tensors[id], separate[id]);
        let (_, mut local, mut exchanged) = rime_graph::placement::Placement::split(graph.ops, memory, []);
        let (packed, _) = rime_graph::placement::Placement::make(&local, &exchanged, &[]).unwrap();
        let mut invalid = packed.clone();
        invalid.borrowed.push(1);
        assert!(invalid.check(&mut local.clone(), &mut exchanged.clone()).is_err());
        packed.check(&mut local, &mut exchanged).unwrap();
        assert_eq!(packed.bytes().unwrap(), plan.bound.bytes);
        assert_eq!(packed.local.waits, plan.waits);
    }

    #[test]
    fn a_smaller_turn_preserves_the_original_parent_packing() {
        use rime_graph::placement::{Placement, read, write};
        let slot = |n| {
            let bytes = n * rime_graph::ALIGN;
            Memory::Workspace { bytes, least: bytes }
        };
        let child = vec![vec![write(0), write(1)], vec![read(0), write(2)]];
        let memory = |id| (slot(if id == 0 { 4 } else { 2 }), id == 2);
        let (_, mut local, mut net) = Placement::split(child, memory, []);
        let (turn, before) = Placement::make(&local, &net, &[]).unwrap();
        turn.check(&mut local, &mut net).unwrap();
        assert!(turn.local.bytes < before);
        // Three five-block buffers. The first and the turn may overlap.
        // The second waits for both, and the last waits only for the first.
        // The turn used to be largest, so shrinking it changes the order.
        let ops = vec![
            vec![write(0), write(3)],
            vec![write(4)],
            vec![read(3), read(4), write(1)],
            vec![read(3), write(2)],
        ];
        let memory = |id| (if id < 3 { slot(5) } else { Memory::Elsewhere }, false);
        let (_, mut local, mut net) = Placement::split(ops, memory, [(1, &turn.local, &turn.exchanged)]);
        let (parent, _) = Placement::make(&local, &net, &[before]).unwrap();
        parent.check(&mut local, &mut net).unwrap();
        // The turn and the second buffer can share the first six blocks.
        // The first and last buffers can share the other five.
        assert!(parent.local.bytes <= 11 * rime_graph::ALIGN);
    }

    /// Explicit `rime.links` link speeds override SKU catalog link rates in both `Target::direct`
    /// and reload `Target::same_routes`: on 4×B200 with a 1 MiB `AllReduce(Sum)`, NVLink catalog
    /// (`900 GB/s`, excess `~1.75 us <= 10 us`) selects direct `Action::Peer`, whereas a caller-
    /// measured `10 GB/s` link (`~157 us > 10 us`) routes to NCCL `Action::Exchange`.
    #[test]
    fn direct_all_reduce_and_same_routes_honor_measured_program_links() {
        use std::slice::from_ref;
        use super::{Action, Step, Target};
        use crate::exchange::{Exchange, Kind};
        use crate::number::Element;
        use crate::partition::Speeds;
        use crate::program::{Binary, Shape};

        let target = Target::cuda_offline("b200:4", &[]).expect("offline 4xB200 target");
        let devices = [0i64, 1, 2, 3];
        let exchange = Exchange { kind: Kind::AllReduce(Binary::Add), groups: vec![vec![0, 1, 2, 3]] };
        let shapes = vec![Shape { element: Element::F32, dims: vec![256 * 1024] }]; // 1 MiB

        let nvlink = Speeds::of(&target, &[]);
        let slow_links = vec![(vec![0u32, 1, 2, 3], 10e9)];
        let slow = Speeds::of(&target, &slow_links);

        assert!(target.direct(&devices, &exchange, &shapes, &nvlink), "4xB200 NVLink 1 MiB AllReduce must use direct peer");
        assert!(!target.direct(&devices, &exchange, &shapes, &slow), "4-rank 10 GB/s 1 MiB AllReduce must use NCCL");

        let peer_step = Step {
            action: Action::Peer(exchange.clone(), shapes.clone()),
            reads: vec![], writes: vec![], definitions: vec![], assembling: vec![], recomputed: false,
        };
        let nccl_step = Step {
            action: Action::Exchange(exchange, shapes),
            reads: vec![], writes: vec![], definitions: vec![], assembling: vec![], recomputed: false,
        };
        assert!(target.same_routes(from_ref(&peer_step), &devices, &[]));
        assert!(!target.same_routes(from_ref(&peer_step), &devices, &slow_links));
        assert!(target.same_routes(from_ref(&nccl_step), &devices, &slow_links));
        assert!(!target.same_routes(from_ref(&nccl_step), &devices, &[]));
    }
}
