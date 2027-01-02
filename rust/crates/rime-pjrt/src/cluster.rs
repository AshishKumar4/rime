//! One compiler target across processes. Device ids are global, device
//! ordinals belong to the owning process, and partition ids follow the
//! executable's assignment even when it interleaves several processes.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::sync::atomic::{AtomicU64, Ordering};

use rime_canon::framing::{DigestWriter, to_hex};
use rime_xla::wire::DeviceTarget;

use crate::compile::Target;
use crate::exchange::{Message, Peer, Room};
use crate::{BUILD, Error, Value};

mod link;
#[cfg(test)]
mod tests;
pub(crate) use link::{Question, Answer, Session};
use link::{Link, Submission};
pub use link::Permit;

/// One process's description, before numbering the devices globally.
pub(crate) struct Node {
    pub(crate) process: i32,
    pub(crate) partition: Option<i32>,
    pub(crate) count: i32,
    pub(crate) model: String,
    pub(crate) device: Option<DeviceTarget>,
    pub(crate) memory: Option<u64>,
    pub(crate) device_memory: Vec<u64>,
    pub(crate) links: Vec<(i64, i64)>,
    pub(crate) build: String,
    pub(crate) host: String,
    pub(crate) namespace: u64,
    pub(crate) addresses: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct Location {
    pub process: i32,
    pub ordinal: i32,
    pub partition: i32,
}

#[derive(Clone, Debug, Default)]
pub struct Topology {
    pub process: i32,
    owners: Vec<Location>,
}

impl Topology {
    pub(crate) fn standalone(&mut self, count: usize, partition: Option<i32>) {
        if let Some(partition) = partition {
            self.owners = (0..count).map(|ordinal| Location { process: 0, ordinal: ordinal as i32, partition }).collect();
        }
    }

    pub(crate) fn with_owners(process: i32, owners: Vec<Location>) -> Self {
        Self { process, owners }
    }

    pub(crate) fn owners(&self) -> &[Location] {
        &self.owners
    }

    pub(crate) fn described(&self) -> bool { !self.owners.is_empty() }

    pub fn location(&self, device: i64) -> Option<Location> {
        let ordinal = i32::try_from(device).ok().filter(|id| *id >= 0)?;
        if self.owners.is_empty() {
            Some(Location { process: 0, ordinal, partition: 0 })
        } else {
            self.owners.get(ordinal as usize).copied()
        }
    }

    /// Translate slice-local device ordinals while preserving replica-major
    /// assignment order. A flat origin counts devices. A two-coordinate
    /// origin addresses a slice and an ordinal within it.
    pub(crate) fn bind(&self, devices: &[i64], requested: &[i64], origin: &[i32]) -> Result<Vec<i64>, Error> {
        let invalid = || Error::invalid(format!("computation origin {origin:?} is outside the topology"));
        let offset = match origin {
            [] => return Ok(requested.to_vec()),
            [flat] => usize::try_from(*flat).map_err(|_| invalid())?,
            [slice, local] => devices.iter().position(|&device| {
                self.location(device).is_some_and(|at| (at.partition, at.ordinal) == (*slice, *local))
            }).ok_or_else(invalid)?,
            [slice, process, local] => devices.iter().position(|&device| {
                self.location(device).is_some_and(|at| (at.partition, at.process, at.ordinal) == (*slice, *process, *local))
            }).ok_or_else(invalid)?,
            _ => return Err(invalid()),
        };
        requested.iter().map(|&id| {
            usize::try_from(id).ok().and_then(|i| offset.checked_add(i)).and_then(|i| devices.get(i)).copied().ok_or_else(invalid)
        }).collect()
    }

    pub fn local(&self, device: i64) -> Result<usize, Error> {
        let at = self.location(device).ok_or_else(|| Error::not_found(format!("no device {device}")))?;
        if at.process != self.process {
            return Err(Error::invalid(format!("device {device} is on process {}, not {}", at.process, self.process)));
        }
        Ok(at.ordinal as usize)
    }
}

/// PJRT supplies the store for the lifetime of the client. A load
/// borrows it and an executable never retains its callbacks.
pub trait Store {
    fn get(&self, key: &str) -> Result<Vec<u8>, Error>;
    fn put(&self, key: &str, value: &[u8]) -> Result<(), Error>;
}

#[derive(Default)]
pub(crate) struct Processes {
    pub(crate) process: i32,
    pub(crate) count: i32,
    pub(crate) partition: Option<i32>,
}

impl Processes {
    pub(crate) fn parse(options: &mut Vec<(String, Value)>) -> Result<Self, Error> {
        let mut nodes = Self { count: 1, ..Self::default() };
        for (name, value) in options.extract_if(.., |(name, _)| {
            matches!(name.as_str(), "node_id" | "num_nodes" | "partition_index")
        }) {
            let Value::Integer(value) = value else {
                return Err(Error::invalid(format!("{name} must be an integer")));
            };
            let number = i32::try_from(value).ok().filter(|n| *n >= 0)
                .ok_or_else(|| Error::invalid(format!("invalid {name}: {value}")))?;
            match name.as_str() {
                "node_id" => nodes.process = number,
                "num_nodes" => nodes.count = number,
                _ => nodes.partition = Some(number),
            }
        }
        nodes.check()?;
        Ok(nodes)
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        if !(0..self.count).contains(&self.process) || self.partition.is_some_and(|id| id < 0) {
            return Err(Error::invalid(format!("invalid node {} of {} in {:?}", self.process, self.count, self.partition)));
        }
        Ok(())
    }
}

pub(crate) struct Cluster {
    link: Arc<Link>,
    loads: Mutex<HashMap<String, u64>>,
    incarnations: Mutex<HashMap<i32, u64>>,
}

impl Cluster {
    /// A disconnected process and its replacement have different
    /// communicators. The old ones must not wait for the new process.
    pub(crate) fn update(&self, process: i32, current: Option<u64>) {
        let mut known = self.incarnations.lock().unwrap_or_else(PoisonError::into_inner);
        let previous = match current {
            Some(id) => known.insert(process, id),
            None => known.remove(&process),
        };
        drop(known);
        if current.is_none() || previous.is_some() && previous != current { self.link.lost(process); }
    }

    /// Publish first, then read in process order. All participants see
    /// the same peer graph and compile against the same memory budget.
    pub(crate) fn connect(target: &mut Target, nodes: Processes, store: &dyn Store) -> Result<Self, Error> {
        let key = |process| format!("rime/topology/{process}");
        use std::os::unix::fs::MetadataExt;
        let count = i32::try_from(target.devices.len()).map_err(|_| Error::invalid("too many PJRT device ids"))?;
        let device_memory: Vec<u64> = if target.device_memory.is_empty() {
            Vec::new()
        } else {
            target
                .devices
                .iter()
                .filter_map(|&id| target.memory_of(id))
                .collect()
        };
        let local = Node {
            process: nodes.process,
            partition: nodes.partition,
            count,
            model: target.model.clone(),
            device: target.device,
            memory: target.memory,
            device_memory,
            links: target.peers.iter().copied().collect(),
            build: BUILD.to_owned(),
            host: std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
                .map_err(|why| Error::unavailable(format!("cannot identify the host: {why}")))?,
            namespace: std::fs::metadata("/proc/self/ns/net")
                .map_err(|why| Error::unavailable(format!("cannot identify the network namespace: {why}")))?.ino(),
            addresses: crate::abi::interfaces()?,
        };
        store.put(&key(local.process), &local.encode()?)?;
        let mut all = Vec::new();
        let mut total = 0i32;
        for process in 0..nodes.count {
            let node = Node::decode(&store.get(&key(process))?)?;
            if node.process != process || node.count <= 0 || node.build != BUILD || node.device != local.device
                || node.model != local.model || node.partition.is_some() != local.partition.is_some()
            {
                return Err(Error::precondition(format!("incompatible PJRT topology on process {process}")));
            }
            total = total.checked_add(node.count).ok_or_else(|| Error::invalid("too many PJRT device ids"))?;
            all.push(node);
        }
        // Assign consecutive ids to a fabric partition, then to a process.
        let one_host = all.iter().all(|node| node.host == local.host && node.namespace == local.namespace);
        let addresses = endpoints(&all, one_host)?;
        if local.partition.is_none() {
            let mut hosts = HashMap::new();
            for node in &mut all {
                let next = hosts.len() as i32;
                node.partition = Some(*hosts.entry(node.host.clone()).or_insert(next));
            }
        }
        all.sort_by_key(|node| node.partition);
        target.devices = (0..i64::from(total)).collect();
        target.peers.clear();
        target.device_memory.clear();
        target.memory = None;
        target.topology.process = nodes.process;
        let owners = &mut target.topology.owners;
        owners.clear();
        for node in all {
            let base = owners.len() as i64;
            let valid = 0..i64::from(node.count);
            for (a, b) in node.links {
                if !valid.contains(&a) || !valid.contains(&b) {
                    return Err(Error::invalid(format!("unknown local peer on process {}", node.process)));
                }
                target.peers.insert((base + a, base + b));
            }
            if !node.device_memory.is_empty() && node.device_memory.len() != node.count as usize {
                return Err(Error::invalid(format!(
                    "mismatched per-device memory table on process {}",
                    node.process
                )));
            }
            for ordinal in 0..node.count {
                if let Some(bytes) = node.device_memory.get(ordinal as usize).copied().or(node.memory) {
                    target.device_memory.insert(base + i64::from(ordinal), bytes);
                    target.memory = Some(target.memory.map_or(bytes, |n| n.min(bytes)));
                }
            }
            owners.extend((0..node.count).map(|ordinal| Location {
                process: node.process, ordinal, partition: node.partition.expect("assigned above"),
            }));
        }
        let link = Link::open(nodes.process, nodes.count, &addresses, store)?;
        Ok(Self { link: Arc::new(link), loads: Mutex::default(), incarnations: Mutex::default() })
    }
}

/// Publish all addresses of the coordinator on a common IP family.
/// A bridge's private gateway can be identical on multiple hosts and
/// cannot identify a peer. Never use a loopback address across namespaces.
fn endpoints(nodes: &[Node], one_host: bool) -> Result<Vec<std::net::IpAddr>, Error> {
    use std::net::{IpAddr, Ipv4Addr};
    if one_host { return Ok(vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]); }
    let root = &nodes[0];
    let mut addresses = Vec::new();
    for value in &root.addresses {
        let ip = value.parse::<IpAddr>().map_err(|_| Error::invalid("invalid interface address"))?;
        let reachable = |node: &Node| {
            (node.host == root.host && node.namespace == root.namespace)
                || (!node.addresses.contains(value) && node.addresses.iter()
                    .any(|s| s.parse::<IpAddr>().is_ok_and(|a| a.is_ipv4() == ip.is_ipv4())))
        };
        if nodes.iter().all(reachable) { addresses.push(ip); }
    }
    if addresses.is_empty() { return Err(Error::unavailable("no shared IP family for distributed PJRT")); }
    Ok(addresses)
}

/// The immutable mapping from each local launcher to a global program
/// rank. A new load of an identical program gets its own sequence.
#[derive(Clone)]
pub struct Team {
    devices: Vec<i64>,
    ranks: Vec<u32>,
    across: Option<Arc<Across>>,
}

struct Across {
    link: Arc<Link>,
    name: String,
    next: AtomicU64,
    process: u32,
    participants: Vec<i32>,
    owners: Vec<i32>,
}

impl Team {
    pub(crate) fn new(
        devices: &[i64], topology: &Topology, cluster: Option<&Cluster>, fingerprint: &str,
    ) -> Result<Self, Error> {
        let mut ranks = Vec::new();
        for (rank, &id) in (0..).zip(devices) {
            let at = topology.location(id).ok_or_else(|| Error::invalid(format!("no device {id}")))?;
            if at.process == topology.process { ranks.push(rank); }
        }
        let across = cluster.filter(|_| !ranks.is_empty() && ranks.len() < devices.len()).map(|cluster| {
            let mut key = DigestWriter::new(b"rime.distributed.load");
            key.write_str(fingerprint);
            for &device in devices { key.write_i64(device); }
            let key = to_hex(&key.finalize().0);
            let mut loads = cluster.loads.lock().unwrap_or_else(PoisonError::into_inner);
            let serial = loads.entry(key.clone()).or_default();
            *serial += 1;
            let mut owners: Vec<_> = devices.iter().map(|&id| topology.location(id).expect("device checked").process).collect();
            let placement = owners.clone();
            owners.sort_unstable();
            owners.dedup();
            let process = owners.partition_point(|&owner| owner < topology.process) as u32;
            Arc::new(Across {
                link: cluster.link.clone(), name: format!("{key}/{serial}"), next: AtomicU64::new(0),
                process, participants: owners, owners: placement,
            })
        });
        Ok(Self { devices: devices.to_vec(), ranks, across })
    }

    pub fn ranks(&self) -> &[u32] { &self.ranks }

    pub fn local_devices(&self) -> impl Iterator<Item = i64> + '_ {
        self.ranks.iter().map(|&rank| self.devices[rank as usize])
    }

    pub fn distributed(&self) -> bool { self.across.is_some() }

    /// The returned subscription lives beside the program whose
    /// communicators it stops on process loss.
    pub fn on_loss(&self, stop: impl Fn() + Send + Sync + 'static) -> Option<Arc<dyn Send + Sync>> {
        let across = self.across.as_ref()?;
        Some(across.link.watch(across.participants.clone(), stop))
    }

    pub(crate) fn begin(&self, launch: i32) -> Invocation {
        let Some(across) = &self.across else {
            return Invocation { turn: 0, launch, entry: None };
        };
        let turn = across.next.fetch_add(1, Ordering::Relaxed) + 1;
        let id = (format!("{}/entry", across.name), turn);
        let entry = Session::new(across.link.clone(), id, across.participants.clone());
        Invocation { turn, launch, entry: Some((across.clone(), entry)) }
    }

    pub fn build<T: Send, R: Send>(
        &self, instance: u64, devices: Vec<T>, each: impl Fn(Peer<'_>, T) -> Result<R, Error> + Sync,
    ) -> Result<Vec<R>, Error> {
        let session = self.across.as_ref().map(|across| {
            let id = (format!("{}/graph", across.name), instance);
            Session::new(across.link.clone(), id, across.owners.clone())
        });
        Room::among(&self.ranks, session, devices, each)
    }

    fn session(&self, turn: u64) -> Option<Session> {
        self.across.as_ref().map(|across| {
            Session::new(across.link.clone(), (across.name.clone(), turn), across.owners.clone())
        })
    }

    pub(crate) fn run<T: Send, R: Send>(
        &self, mut invocation: Invocation, devices: Vec<T>, each: impl Fn(Peer<'_>, T) -> Result<R, Error> + Sync,
    ) -> Result<Vec<R>, Error> {
        invocation.admit(false)?;
        Room::among(&self.ranks, self.session(invocation.turn), devices, each)
    }
}

/// Every invocation reserves its sequence at entry, before validating
/// arguments. Failing any local check retires the same turn everywhere.
#[derive(Default)]
pub struct Invocation {
    turn: u64,
    launch: i32,
    entry: Option<(Arc<Across>, Session)>,
}

impl Drop for Invocation {
    fn drop(&mut self) {
        if let Some((across, entry)) = self.entry.take() {
            entry.notify(across.process, Message::Leave { failed: true });
        }
    }
}

impl Invocation {
    pub fn distributed(&self) -> bool { self.entry.is_some() }

    pub(crate) fn launch_id(&self) -> i32 { self.launch }

    /// Exchanges per-process metadata on the already-open `entry` meeting before `admit`/`instance`.
    /// Any earlier local validation error drops `Invocation` and emits `Leave { failed: true }`,
    /// unblocking peer processes without deadlock.
    pub(crate) fn exchange_entry(&mut self, mine: Vec<u8>) -> Result<Vec<Vec<u8>>, Error> {
        let Some((across, entry)) = self.entry.as_ref() else {
            return Ok(vec![mine]);
        };
        let group = (0..across.participants.len() as u32).collect();
        let message = Message::Gather { group, result: None, mine };
        match entry.submit(across.process, message, false) {
            Ok((all, _)) => Ok(all.into_iter().map(Arc::unwrap_or_clone).collect()),
            Err(err) => {
                if let Some((across, entry)) = self.entry.take() {
                    entry.notify(across.process, Message::Leave { failed: true });
                }
                Err(err)
            }
        }
    }

    fn agree(&mut self, mine: Vec<u8>, ordered: bool) -> Submission {
        let Some((across, entry)) = self.entry.take() else { return Ok((Vec::new(), None)) };
        let group = (0..across.participants.len() as u32).collect();
        let message = Message::Gather { group, result: Some(self.launch as usize), mine };
        let answer = entry.submit(across.process, message, ordered);
        entry.notify(across.process, Message::Leave { failed: answer.is_err() });
        answer
    }

    pub fn admit(&mut self, ordered: bool) -> Result<Option<Permit>, Error> {
        self.agree(Vec::new(), ordered).map(|(_, grant)| grant)
    }

    /// The coordinator picks a graph that every participant has
    /// released, or names a fresh one after this invocation.
    pub fn instance(&mut self, idle: &[u64]) -> Result<u64, Error> {
        let mine = idle.iter().flat_map(|id| id.to_le_bytes()).collect();
        let (all, _) = self.agree(mine, false)?;
        Ok(idle.iter().copied().filter(|id| {
            all.iter().all(|list| list.as_chunks::<8>().0.contains(&id.to_le_bytes()))
        }).min().unwrap_or(self.turn))
    }

    pub fn transfers(&self, team: &Team) -> Option<Arc<Transfers>> {
        let session = team.session(self.turn)?;
        Some(Arc::new(Transfers { session, ranks: team.ranks.clone(), failed: false.into() }))
    }
}

pub struct Transfers {
    session: Session,
    ranks: Vec<u32>,
    failed: std::sync::atomic::AtomicBool,
}

impl Transfers {
    pub fn ready(&self, local: usize, group: &[usize], piece: usize) -> Result<Option<Permit>, Error> {
        if self.failed.load(Ordering::Acquire) { return Err(crate::exchange::left_alone()); }
        let first = group.iter().find_map(|&rank| self.ranks.binary_search(&(rank as u32)).ok());
        let group = group.iter().map(|&rank| rank as u32).collect();
        let message = Message::Gather { group, result: Some(piece), mine: vec![] };
        let (_, permit) = self.session.submit(self.ranks[local], message, first == Some(local))?;
        Ok(permit)
    }

    pub fn fail(&self) {
        if !self.failed.swap(true, Ordering::AcqRel) {
            // A sibling can still be inside a callback. Keep its
            // membership until the last local worker has returned.
            self.session.notify(self.ranks[0], Message::Cancel);
        }
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        let failed = self.failed.load(Ordering::Acquire);
        for &rank in &self.ranks { self.session.notify(rank, Message::Leave { failed }); }
    }
}
