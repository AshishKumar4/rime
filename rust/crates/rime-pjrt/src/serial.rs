//! Compiled programs as bytes and back: what `PJRT_Executable_Serialize` gives a frontend to keep, which
//! `PJRT_Executable_DeserializeAndLoad` makes the same executable of again in another process, with nothing compiled.
//!
//! The bytes start with what made them: the format, this crate's version, its build (`BUILD`, a digest of the sources it
//! was compiled from) and the device it was compiled for. Bytes that another build or another device made are refused for that, by name,
//! before anything of them is read as a program, so that a frontend's cache never gives one a program it cannot run.
//! Each field is then written in the order its type declares it, numbers as little-endian words and lists after their
//! lengths; kernels, which steps share, once each.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use rime_facts::TargetSm;
use rime_graph::placement::Placement;
use rime_graph::{Bound, Plan};
use rime_ptx::codegen::abi::{FormalKernelAbi, decode_formal_abi, encode_formal_abi};
use rime_ptx::codegen::tma::{BufferContract, BufferDType};
use rime_xla::loops::Pass;
use rime_xla::wire::{ArchSuffix, DeviceTarget, ScratchZeroRegion};

use crate::{BUILD, Error};
use crate::compile::{Action, Compiled, Constant, Schedule, Stack, Step, Tensor, Until};
use crate::exchange::{Exchange, Kind};
use crate::kernel::{Code, Kernel, KernelCost, Launch};
use crate::number::Element;
use crate::program::{
    Along, Binary, Body, Compare, Composite, CustomCall, CustomConfig, Dot, FfiAttr, Function, Gather, Grouped,
    Literal, Node, Op, Origin, Param, Program, Scatter, Setting, Shape, Space, Unary,
};
use crate::sharding::{Axis, Dim, Sharding, Split};

/// What the bytes say they are.
const DOMAIN: &str = "rime.pjrt.executable";
const TOPOLOGY_DOMAIN: &str = "rime.pjrt.topology";
const TOPOLOGY_FORMAT: u32 = 2;

/// The layout of what follows the domain, which changes whenever a type here does.
const FORMAT: u32 = 26;

/// What an executable was made from and for, beside its program.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Made {
    /// The program it was compiled from, and the options, a serialized `CompileOptionsProto`.
    pub(crate) code: Vec<u8>,
    pub(crate) options: Vec<u8>,
    /// The devices it runs on, each by its number in the program.
    pub(crate) devices: Vec<i64>,
}

/// `compiled` as bytes, compiled from `code` under `options` for `devices` of `target`.
pub(crate) fn write(
    compiled: &Compiled,
    (code, options): (&[u8], &[u8]),
    devices: &[i64],
    target: Option<&DeviceTarget>,
) -> Result<Vec<u8>, Error> {
    let mut out = Writer::default();
    out.text(DOMAIN);
    FORMAT.put(&mut out)?;
    out.text(env!("CARGO_PKG_VERSION"));
    out.text(BUILD);
    target.copied().put(&mut out)?;
    out.text(code);
    out.text(options);
    list(devices, &mut out)?;
    // Code objects before kernels, and kernels before steps, each written once however many share it.
    let mut codes: Vec<&Arc<Code>> = Vec::new();
    let mut kernels: Vec<&Arc<Kernel>> = Vec::new();
    each_kernel(&compiled.steps, &mut |kernel| {
        if let Entry::Vacant(place) = out.kernels.entry(Arc::as_ptr(kernel)) {
            place.insert(kernels.len());
            kernels.push(kernel);
            for launch in &kernel.launches {
                if let Entry::Vacant(code_place) = out.codes.entry(Arc::as_ptr(&launch.code)) {
                    code_place.insert(codes.len());
                    codes.push(&launch.code);
                }
            }
        }
    });
    codes.len().put(&mut out)?;
    for code in codes {
        Code::put(code, &mut out)?;
    }
    kernels.len().put(&mut out)?;
    for kernel in kernels {
        Kernel::put(kernel, &mut out)?;
    }
    compiled.put(&mut out)?;
    Ok(out.bytes)
}

/// Whether an executable compiled for `made_for` can legally run on `target`.
/// Codegen correctness depends on architecture, SM count, sufficient opt-in SMEM, and a live
/// driver PTX ISA at least as new as the ISA compiled against; `clock_mhz` and `l2_bytes` are
/// cost-model/tiling hints that never invalidate emitted PTX or ABI compatibility.
pub(crate) fn compatible_target(made_for: Option<&DeviceTarget>, target: Option<&DeviceTarget>) -> bool {
    match (made_for, target) {
        (None, None) => true,
        (Some(made), Some(live)) => {
            (
                made.sm_major,
                made.sm_minor,
                made.arch_suffix,
                made.sm_count,
            ) == (
                live.sm_major,
                live.sm_minor,
                live.arch_suffix,
                live.sm_count,
            ) && made.smem_per_block_optin <= live.smem_per_block_optin
                && ((live.driver_ptx_major == 0 && live.driver_ptx_minor == 0)
                    || (live.driver_ptx_major, live.driver_ptx_minor)
                        >= (made.driver_ptx_major, made.driver_ptx_minor))
        }
        _ => false,
    }
}

/// What `bytes` that [`write`] made hold: the program and what it was made of, which a device of `target` runs. Bytes
/// of another format, version, build or device are refused, saying which.
pub(crate) fn read(bytes: &[u8], target: Option<&DeviceTarget>) -> Result<(Compiled, Made), Error> {
    let (compiled, made, made_for) = whole(bytes)?;
    if !compatible_target(made_for.as_ref(), target) {
        return Err(Error::invalid(format!(
            "the executable was compiled for {made_for:?}, and this plugin's devices are {target:?}"
        )));
    }
    Ok((compiled, made))
}

/// A plan can be inspected from the PJRT serialization itself, or
/// from the IFRT serialization returned by a JAX client. The plugin's
/// own load entry point continues to take the PJRT format alone.
pub(crate) fn for_plan(bytes: &[u8]) -> Result<Compiled, Error> {
    let native = bytes.strip_prefix(&(DOMAIN.len() as u64).to_le_bytes())
        .is_some_and(|rest| rest.starts_with(DOMAIN.as_bytes()));
    let payload = if native { bytes } else { crate::options::ifrt_payload(bytes)? };
    whole(payload).map(|(compiled, _, _)| compiled)
}

/// [`read`], for whichever device the executable was compiled for, which it says.
fn whole(bytes: &[u8]) -> Result<(Compiled, Made, Option<DeviceTarget>), Error> {
    let mut from = Reader { bytes, at: 0, codes: Vec::new(), kernels: Vec::new() };
    let domain: String = from.field("domain")?;
    if domain != DOMAIN {
        return Err(Error::invalid(format!("the bytes are no serialized executable of Rime's but of `{domain}`")));
    }
    let format: u32 = from.field("format")?;
    let version: String = from.field("version")?;
    let made_by: String = from.field("build")?;
    let own = env!("CARGO_PKG_VERSION");
    if format != FORMAT {
        return Err(Error::invalid(format!(
            "the executable was serialized by Rime {version} of format {format}, build {made_by}, and this plugin is \
             Rime {own} of format {FORMAT}, build {BUILD}"
        )));
    }
    let made_for: Option<DeviceTarget> = from.field("target")?;
    let made = Made { code: from.field("code")?, options: from.field("options")?, devices: from.field("devices")? };
    let code_count: usize = from.field("codes")?;
    for _ in 0..code_count {
        let code = Arc::new(from.field("code_entry")?);
        from.codes.push(code);
    }
    let count: usize = from.field("kernels")?;
    for _ in 0..count {
        let kernel = Arc::new(from.field("kernel")?);
        from.kernels.push(kernel);
    }
    let compiled = from.field("program")?;
    if from.at > bytes.len() {
        return Err(Error::invalid(format!("{} bytes follow the serialized executable", bytes.len() - from.at)));
    }
    Ok((compiled, made, made_for))
}

/// Serializes an offline or live topology description for caching and cross-process transfer.
pub(crate) fn write_topology(
    name: &str,
    version: &str,
    target: &crate::compile::Target,
) -> Result<Vec<u8>, Error> {
    let mut out = Writer::default();
    out.text(TOPOLOGY_DOMAIN);
    TOPOLOGY_FORMAT.put(&mut out)?;
    out.text(env!("CARGO_PKG_VERSION"));
    out.text(BUILD);
    out.text(name);
    out.text(version);
    target.device.put(&mut out)?;
    out.text(&target.model);
    list(&target.devices, &mut out)?;
    target.topology.process.put(&mut out)?;
    list(target.topology.owners(), &mut out)?;
    let peers: Vec<(i64, i64)> = target.peers.iter().copied().collect();
    list(&peers, &mut out)?;
    target.memory.put(&mut out)?;
    let device_memory: Vec<(i64, u64)> = target.device_memory.iter().map(|(&k, &v)| (k, v)).collect();
    list(&device_memory, &mut out)?;
    Ok(out.bytes)
}

/// Deserializes a topology description produced by [`write_topology`].
pub(crate) fn read_topology(bytes: &[u8]) -> Result<(String, String, crate::compile::Target), Error> {
    let mut from = Reader { bytes, at: 0, codes: Vec::new(), kernels: Vec::new() };
    let domain: String = from.field("domain")?;
    if domain != TOPOLOGY_DOMAIN {
        return Err(Error::invalid("the bytes are not a serialized topology of Rime"));
    }
    let format: u32 = from.field("format")?;
    let version: String = from.field("version")?;
    let made_by: String = from.field("build")?;
    if (format, version.as_str(), made_by.as_str()) != (TOPOLOGY_FORMAT, env!("CARGO_PKG_VERSION"), BUILD) {
        let own = env!("CARGO_PKG_VERSION");
        return Err(Error::invalid(format!(
            "the topology was serialized by Rime {version} of format {format}, build {made_by}, and this plugin is \
             Rime {own} of format {TOPOLOGY_FORMAT}, build {BUILD}"
        )));
    }
    let name: String = from.field("name")?;
    let platform_version: String = from.field("platform_version")?;
    let device: Option<DeviceTarget> = from.field("device")?;
    let model: String = from.field("model")?;
    let devices: Vec<i64> = from.field("devices")?;
    let process: i32 = from.field("process")?;
    let owners: Vec<crate::cluster::Location> = from.field("owners")?;
    let peers: Vec<(i64, i64)> = from.field("peers")?;
    let memory: Option<u64> = from.field("memory")?;
    let device_memory: Vec<(i64, u64)> = from.field("device_memory")?;
    if from.at != bytes.len() {
        return Err(Error::invalid(format!("{} bytes follow the serialized topology", bytes.len() - from.at)));
    }
    let target = crate::compile::Target {
        device,
        model,
        devices,
        topology: crate::cluster::Topology::with_owners(process, owners),
        peers: peers.into_iter().collect(),
        memory,
        device_memory: device_memory.into_iter().collect(),
        kernels: crate::kernel::Kernels::default(),
    };
    Ok((name, platform_version, target))
}

/// Calls `visit` with each kernel that `steps` and the loops among them launch.
pub(crate) fn each_kernel<'s>(steps: &'s [Step], visit: &mut impl FnMut(&'s Arc<Kernel>)) {
    for step in steps {
        match &step.action {
            Action::Launch(kernel) => visit(kernel),
            Action::Loop { steps, .. } => each_kernel(steps, visit),
            _ => {}
        }
    }
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    /// The number of each code object written, by where it is.
    codes: HashMap<*const Code, usize>,
    /// The number of each kernel written, by where it is.
    kernels: HashMap<*const Kernel, usize>,
}

impl Writer {
    /// `text`, or other bytes, after their length.
    fn text(&mut self, text: impl AsRef<[u8]>) {
        let text = text.as_ref();
        self.bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
        self.bytes.extend_from_slice(text);
    }
}

/// `items` after their count.
fn list<T: Serial>(items: &[T], out: &mut Writer) -> Result<(), Error> {
    items.len().put(out)?;
    items.iter().try_for_each(|each| each.put(out))
}

struct Reader<'b> {
    bytes: &'b [u8],
    at: usize,
    /// The code objects read so far, in their order.
    codes: Vec<Arc<Code>>,
    /// The kernels read so far, in their order.
    kernels: Vec<Arc<Kernel>>,
}

impl<'b> Reader<'b> {
    /// The next `count` bytes, which hold `what`.
    fn take(&mut self, count: usize, what: &str) -> Result<&'b [u8], Error> {
        let taken = self.at.checked_add(count).and_then(|end| self.bytes.get(self.at..end)).ok_or_else(|| self.short(what))?;
        self.at += count;
        Ok(taken)
    }

    fn short(&self, what: &str) -> Error {
        Error::invalid(format!("the serialized executable ends inside its {what}, at byte {}", self.at))
    }

    /// The next value, which is `what`.
    fn field<T: Serial>(&mut self, what: &str) -> Result<T, Error> {
        T::take(self, what)
    }

    fn word<const N: usize>(&mut self, what: &str) -> Result<[u8; N], Error> {
        let mut word = [0; N];
        word.copy_from_slice(self.take(N, what)?);
        Ok(word)
    }

    fn unknown(&self, what: &str, tag: u8) -> Error {
        Error::invalid(format!("the serialized executable has no {what} numbered {tag}, at byte {}", self.at))
    }
}

/// What is written as bytes and read back as it was. Reading says what is read, for where it fails.
trait Serial: Sized {
    fn put(&self, out: &mut Writer) -> Result<(), Error>;
    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error>;
}

macro_rules! words {
    ($($ty:ty),*) => {$(
        impl Serial for $ty {
            fn put(&self, out: &mut Writer) -> Result<(), Error> {
                out.bytes.extend_from_slice(&self.to_le_bytes());
                Ok(())
            }

            fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
                from.word(what).map(<$ty>::from_le_bytes)
            }
        }
    )*};
}

words!(u8, u16, u32, u64, i32, i64);

impl Serial for usize {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        (*self as u64).put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let number: u64 = from.field(what)?;
        Self::try_from(number).map_err(|_| Error::invalid(format!("the serialized executable's {what} is {number}")))
    }
}

impl Serial for f64 {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.to_bits().put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        from.field(what).map(Self::from_bits)
    }
}

impl Serial for bool {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        u8::from(*self).put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        match from.field::<u8>(what)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(from.unknown(what, other)),
        }
    }
}

impl Serial for String {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        out.text(self);
        Ok(())
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let bytes: Vec<u8> = from.field(what)?;
        Self::from_utf8(bytes).map_err(|_| Error::invalid(format!("the serialized executable's {what} is no text")))
    }
}

impl<T: Serial> Serial for Vec<T> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        list(self, out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let count: usize = from.field(what)?;
        // Each takes a byte at least, so a count beyond what is left is a fault, not a reason to hold that much.
        if count > from.bytes.len() - from.at {
            return Err(from.short(what));
        }
        (0..count).map(|_| from.field(what)).collect()
    }
}

impl<T: Serial> Serial for Box<T> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        (**self).put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        T::take(from, what).map(Self::new)
    }
}

impl<T: Serial> Serial for Option<T> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.is_some().put(out)?;
        self.as_ref().map_or(Ok(()), |each| each.put(out))
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        if from.field(what)? { from.field(what).map(Some) } else { Ok(None) }
    }
}

impl<K: Serial + Ord, V: Serial> Serial for BTreeMap<K, V> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.len().put(out)?;
        self.iter().try_for_each(|(key, value)| {
            key.put(out)?;
            value.put(out)
        })
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        Vec::<(K, V)>::take(from, what).map(|pairs| pairs.into_iter().collect())
    }
}

impl<T: Serial + Ord> Serial for BTreeSet<T> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.len().put(out)?;
        self.iter().try_for_each(|each| each.put(out))
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        Vec::<T>::take(from, what).map(|items| items.into_iter().collect())
    }
}

impl<A: Serial, B: Serial> Serial for (A, B) {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.0.put(out)?;
        self.1.put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        Ok((from.field(what)?, from.field(what)?))
    }
}

impl<const N: usize> Serial for [u64; N] {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.iter().try_for_each(|each| each.put(out))
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let mut all = [0; N];
        for each in &mut all {
            *each = from.field(what)?;
        }
        Ok(all)
    }
}

/// A struct as its fields, in the order they are named.
macro_rules! fields {
    ($ty:ty { $($field:ident),* $(,)? }) => {
        impl Serial for $ty {
            fn put(&self, out: &mut Writer) -> Result<(), Error> {
                $( self.$field.put(out)?; )*
                Ok(())
            }

            fn take(from: &mut Reader<'_>, _: &str) -> Result<Self, Error> {
                Ok(Self { $( $field: from.field(stringify!($field))?, )* })
            }
        }
    };
}

/// An enum as the number of its variant and that variant's fields: those of a tuple variant are named here only to be
/// written and read.
macro_rules! variants {
    ($ty:ty { $( $tag:literal => $variant:ident $( ( $($tuple:ident),* ) )? $( { $($field:ident),* } )? ),* $(,)? }) => {
        impl Serial for $ty {
            fn put(&self, out: &mut Writer) -> Result<(), Error> {
                match self {
                    $( Self::$variant $( ( $($tuple),* ) )? $( { $($field),* } )? => {
                        out.bytes.push($tag);
                        $( $( $tuple.put(out)?; )* )?
                        $( $( $field.put(out)?; )* )?
                    } )*
                }
                Ok(())
            }

            fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
                Ok(match from.field::<u8>(what)? {
                    $( $tag => Self::$variant
                        $( ( $( from.field(stringify!($tuple))? ),* ) )?
                        $( { $( $field: from.field(stringify!($field))? ),* } )?, )*
                    tag => return Err(from.unknown(stringify!($ty), tag)),
                })
            }
        }
    };
}

fields!(Compiled {
    program, steps, schedule, workspace, external, tensors, inputs, outputs, results, splits, aliases, fingerprint, sku
});
fields!(Tensor { shape, constant, space, in_workspace, origin, within });
fields!(Origin { name, source, names });
variants!(Constant { 0 => Literal(literal), 1 => Device, 2 => Replica });
fields!(Step { action, reads, writes, definitions, assembling, recomputed });
fields!(Stack { tensor, complete, suffix });
variants!(Action {
    0 => Define(node),
    1 => Launch(kernel),
    2 => Copy,
    3 => Zero,
    4 => Exchange(exchange, shapes),
    5 => Loop { until, own, steps, stacks },
    6 => Transfer { channel, to_host },
    7 => Barrier,
    8 => Peer(exchange, shapes),
    9 => Land { sources, shapes },
    10 => CustomCall(call),
});
variants!(Until { 0 => Count(count), 1 => Zero(flag), 2 => Choice, 3 => Select(selector), 4 => Arm });

/// A kernel's code object is the number of its place among those written before kernels.
impl Serial for Arc<Code> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        let nth = out.codes.get(&Arc::as_ptr(self)).copied();
        nth.ok_or_else(|| Error::internal(format!("the code {} was not written before its launch", self.symbol)))?.put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let nth: usize = from.field(what)?;
        let code = from.codes.get(nth).map(Self::clone);
        code.ok_or_else(|| Error::invalid(format!("the serialized executable launches code {nth}, which it lacks")))
    }
}

/// A kernel that steps launch is the number of its place among those written before them.
impl Serial for Arc<Kernel> {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        let nth = out.kernels.get(&Arc::as_ptr(self)).copied();
        nth.ok_or_else(|| Error::internal(format!("the kernel {} was not written before its launch", self.name)))?.put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let nth: usize = from.field(what)?;
        let kernel = from.kernels.get(nth).map(Self::clone);
        kernel.ok_or_else(|| Error::invalid(format!("the serialized executable launches kernel {nth}, which it lacks")))
    }
}

fields!(KernelCost { hardware_flops, model_flops, bounded, exact_group, unknown_work, folded_provenance });
fields!(Kernel {
    name, launches, scratch, products, turns, cost, updates, optional_updates, fill_inputs, estimated_seconds,
});
fields!(Launch { code, args, rets, scalars, operands, results, scratch, zeroed_scratch });
fields!(Code { symbol, target, ptx, abi, turns, repeatable });
fields!(BufferContract { dtype, rank, dims });
fields!(ScratchZeroRegion { scratch_index, offset_bytes, size_bytes });

impl Serial for TargetSm {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.as_u16().put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let code: u16 = from.field(what)?;
        Self::from_u16(code).ok_or_else(|| Error::invalid(format!("the serialized executable has no target {code}")))
    }
}

impl Serial for BufferDType {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        (*self as u8).put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let tag: u8 = from.field(what)?;
        Self::from_u8(tag).ok_or_else(|| from.unknown(what, tag))
    }
}

/// An ABI as `rime-ptx` writes ABIs down for kernels that are loaded from a bundle.
impl Serial for FormalKernelAbi {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        encode_formal_abi(self).map_err(|why| Error::internal(format!("a kernel's ABI cannot be written: {why}")))?.put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let bytes: Vec<u8> = from.field(what)?;
        decode_formal_abi(&bytes).map_err(|why| Error::invalid(format!("the serialized executable's {what}: {why}")))
    }
}

fields!(DeviceTarget {
    sm_major,
    sm_minor,
    arch_suffix,
    sm_count,
    clock_mhz,
    smem_per_block_optin,
    l2_bytes,
    driver_ptx_major,
    driver_ptx_minor,
});
variants!(ArchSuffix { 0 => Base, 1 => Accelerated });

use crate::cluster::{Answer, Location, Node as Process, Question};
use crate::exchange::Message;
fields!(Location { process, ordinal, partition });
fields!(Process { process, partition, count, model, device, memory, device_memory, links, build, host, namespace, addresses });
fields!(Question { session, owners, ticket, rank, message });
fields!(Answer { ticket, values, error, lost });
variants!(Message {
    0 => Gather { group, result, mine },
    1 => Leave { failed },
    2 => Cancel,
    3 => Lost(process),
    4 => Goodbye,
});

macro_rules! packets {
    ($($ty:ty),*) => {$(
        impl $ty {
            pub(crate) fn encode(&self) -> Result<Vec<u8>, Error> {
                let mut out = Writer::default();
                self.put(&mut out)?;
                Ok(out.bytes)
            }

            pub(crate) fn decode(bytes: &[u8]) -> Result<Self, Error> {
                let mut from = Reader { bytes, at: 0, codes: Vec::new(), kernels: Vec::new() };
                let packet = from.field(stringify!($ty))?;
                if from.at != bytes.len() {
                    return Err(Error::invalid("trailing bytes in a process message"));
                }
                Ok(packet)
            }
        }
    )*};
}

packets!(Process, Question, Answer);

fields!(Exchange { kind, groups });
variants!(Kind {
    0 => AllReduce(by),
    1 => AllGather { dim },
    2 => ReduceScatter { by, dim },
    3 => AllToAll { split, concat },
    4 => Permute(pairs),
    5 => RaggedAllToAll,
});
fields!(Split { counts, places, shares });
fields!(Sharding { devices, dims, replicated, unreduced });
fields!(Dim { axes, open, priority });
fields!(Axis { stride, size });

variants!(Schedule { 0 => Host(plan), 1 => Device { classes, placements } });
fields!(Placement { local, exchanged, borrowed });
fields!(Plan { waits, offsets, bytes, bound });
fields!(Bound { tensors, bytes });

fields!(Program { name, values, functions, main, bodies, replicas, partitions, origins, no_fusion, links });
fields!(Shape { element, dims });
fields!(Function { name, body, params, results, spaces });
fields!(Param { alias, donor, sharding, space });
variants!(Space { 0 => Device, 1 => PinnedHost });
fields!(Body { args, nodes, results });
fields!(Node { op, operands, results, captures });
fields!(Literal { bytes, splat });
variants!(Op {
    0 => Constant(literal),
    1 => Iota { dim },
    2 => Unary(unary),
    3 => Binary(binary),
    4 => Compare(compare),
    5 => Order(compare),
    6 => Select,
    7 => Clamp,
    8 => Fma,
    9 => Convert,
    10 => Bitcast,
    11 => Broadcast { dims },
    12 => Reshape,
    13 => Transpose { dims },
    14 => Slice { start, stride },
    15 => Concatenate { dim },
    16 => Pad { low, interior },
    17 => Reverse { dims },
    18 => DynamicSlice,
    19 => DynamicUpdateSlice,
    20 => Gather(gather),
    21 => Scatter(scatter),
    22 => Sort { dim, body },
    23 => Merge { body, pass },
    24 => Dot(dot),
    25 => Reduce { dims, body },
    26 => While { condition, body },
    27 => Case { bodies },
    28 => Call { function },
    29 => Composite(composite),
    30 => Same,
    31 => Constrain(sharding),
    32 => Manual { body, inputs, outputs, manual },
    33 => Exchange(exchange),
    34 => PartitionId,
    35 => Unknown(name),
    36 => Place(space),
    37 => After,
    38 => Send { channel },
    39 => Recv { channel },
    40 => Barrier,
    41 => Grouped(kind),
    42 => BitcastBytes,
    43 => CustomCall(call),
    44 => ReplicaId,
    45 => PropagationBarrier { forward, backward },
});
fields!(CustomCall { target, api_version, has_side_effect, config, operand_tokens, result_tokens, aliases });
variants!(CustomConfig { 0 => Opaque(bytes), 1 => Attrs(attrs) });
variants!(FfiAttr {
    0 => Scalar { element, bytes },
    1 => Array { element, count, bytes },
    2 => String(text),
    3 => Dict(entries),
});
variants!(Grouped { 0 => Forward, 1 => Input, 2 => Weight });
fields!(Gather { from, starts });
fields!(Scatter { unique, to, starts, by });
fields!(Along { start, at, size });
fields!(Dot { batch, contract, accumulator, tf32 });
fields!(Composite { name, version, attrs, function });
variants!(Setting { 0 => Bool(value), 1 => Integer(value), 2 => Float(value), 3 => Text(value), 4 => Integers(values) });
fields!(Pass { from, to, keep });
variants!(Unary {
    0 => Abs,
    1 => Cbrt,
    2 => Ceil,
    3 => Cosine,
    4 => Exp,
    5 => Exp2,
    6 => ExpMinusOne,
    7 => Floor,
    8 => Imag,
    9 => IsFinite,
    10 => LeadingZeros,
    11 => Log,
    12 => Log2,
    13 => LogPlusOne,
    14 => Logistic,
    15 => Negate,
    16 => Not,
    17 => Popcnt,
    18 => Real,
    19 => RoundAwayFromZero,
    20 => RoundEven,
    21 => Rsqrt,
    22 => Sign,
    23 => Sine,
    24 => Sqrt,
    25 => Tan,
    26 => Tanh,
});
variants!(Binary {
    0 => Add,
    1 => And,
    2 => Atan2,
    3 => Complex,
    4 => Divide,
    5 => Maximum,
    6 => Minimum,
    7 => Multiply,
    8 => Or,
    9 => Power,
    10 => Remainder,
    11 => ShiftLeft,
    12 => ShiftRightArithmetic,
    13 => ShiftRightLogical,
    14 => Subtract,
    15 => Xor,
});
variants!(Compare { 0 => Eq, 1 => Ne, 2 => Ge, 3 => Gt, 4 => Le, 5 => Lt });

/// An element type as PJRT numbers it.
impl Serial for Element {
    fn put(&self, out: &mut Writer) -> Result<(), Error> {
        self.code().put(out)
    }

    fn take(from: &mut Reader<'_>, what: &str) -> Result<Self, Error> {
        let code: i32 = from.field(what)?;
        Self::from_code(code).ok_or_else(|| Error::invalid(format!("the serialized executable has no type {code}")))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod probe {
    use super::*;
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::fmt::Write as _;

    /// What step `s` is, in a word or two.
    fn label(s: &Step) -> String {
        let mut text: String = match &s.action {
            Action::Launch(k) => format!("launch {}", k.name),
            Action::Copy => "copy".into(),
            Action::Zero => "zero".into(),
            Action::Exchange(x, _) => format!("exchange {:?}", x.kind),
            Action::Peer(x, _) => format!("peer {:?}", x.kind),
            Action::Land { .. } => "land".into(),
            Action::Transfer { .. } => "transfer".into(),
            Action::CustomCall(call) => format!("customcall {}", call.target),
            Action::Barrier => "barrier".into(),
            Action::Define(_) => "define".into(),
            Action::Loop { until, .. } => format!("loop {until:?}"),
        };
        if s.recomputed {
            text.push_str(" (remat)");
        }
        text
    }

    /// Whether step `s`, a loop with all its steps, touches tensor root `t`: (reads, writes).
    fn touches(c: &Compiled, s: &Step, t: usize) -> (bool, bool) {
        let root = |x: &usize| Tensor::root(&c.tensors, *x) == t;
        (s.reads.iter().any(root), s.writes.iter().any(root))
    }

    #[derive(Default)]
    struct Tally {
        /// By (frame, what comes next): count, GiB.
        zeros: BTreeMap<String, (f64, f64)>,
        copies: BTreeMap<String, (f64, f64)>,
        /// Launch sizes by kernel name: count, bytes read+written.
        launches: BTreeMap<String, (f64, f64, Vec<f64>)>,
    }

    fn walk(c: &Compiled, steps: &[Step], inside: &str, t: &mut Tally, out: &mut String) {
        let bytes = |i: usize| c.tensors[i].shape.bytes() as f64;
        for (i, s) in steps.iter().enumerate() {
            match &s.action {
                Action::Zero | Action::Copy => {
                    let target = Tensor::root(&c.tensors, s.writes[0]);
                    let next = steps[i + 1..].iter().find(|later| {
                        let (r, w) = touches(c, later, target);
                        r || w
                    });
                    let how = match next {
                        None => "nothing after in frame".to_owned(),
                        Some(later) => {
                            let (r, w) = touches(c, later, target);
                            format!("{} {}", if r { "read-by" } else if w { "overwritten-by" } else { "?" }, label(later))
                        }
                    };
                    let place = if c.outputs.contains(&target) {
                        "result"
                    } else if c.inputs.contains(&target) {
                        "argument"
                    } else if c.tensors[target].in_workspace {
                        "workspace"
                    } else {
                        "outside"
                    };
                    let gib = bytes(s.writes[0]) / 1073741824.0;
                    let kind = if matches!(s.action, Action::Zero) { &mut t.zeros } else { &mut t.copies };
                    let e = kind.entry(format!("{inside} [{place}] {how}")).or_default();
                    e.0 += 1.0;
                    e.1 += gib;
                    if gib > 0.25 {
                        let origin = c.tensors[target].origin.as_ref().and_then(|o| o.name.clone()).unwrap_or_default();
                        let _ = writeln!(out, "  BIG {} {inside} {:.3} GiB [{place}] {how} origin={origin}", label(s), gib);
                    }
                }
                Action::Launch(k) => {
                    let moved: f64 = s.reads.iter().chain(&s.writes).map(|x| bytes(*x)).sum();
                    let e = t.launches.entry(format!("{inside} {}", k.name)).or_default();
                    e.0 += k.launches.len() as f64;
                    e.1 += moved;
                    e.2.push(moved);
                }
                Action::Loop { until, steps: body, .. } => {
                    let tag = match until {
                        Until::Count(n) => format!("count{n}"),
                        Until::Zero(_) => "WHILE".into(),
                        Until::Choice => "choice".into(),
                        Until::Select(_) => "select".into(),
                        Until::Arm => "arm".into(),
                    };
                    walk(c, body, &format!("{inside}/{tag}"), t, out);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn probe_glue() {
        let bytes = std::fs::read(std::env::var("PROBE_AOT").unwrap()).unwrap();
        let needle = [&(DOMAIN.len() as u64).to_le_bytes()[..], DOMAIN.as_bytes()].concat();
        let mut at = 0;
        let mut nth = 0;
        while let Some(i) = bytes[at..].windows(needle.len()).position(|w| w == needle) {
            let start = at + i;
            at = start + needle.len();
            let Ok((c, _, _)) = whole(&bytes[start..]) else { nth += 1; continue };
            if c.steps.len() < 1000 { nth += 1; continue; }
            println!("PROGRAM #{nth}: steps {} tensors {}", c.steps.len(), c.tensors.len());
            let (mut t, mut out) = (Tally::default(), String::new());
            walk(&c, &c.steps, "top", &mut t, &mut out);
            let mut zeros: Vec<_> = t.zeros.into_iter().collect();
            zeros.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            println!("ZEROS by frame, place and what comes next (n, GiB):");
            for (k, (n, g)) in zeros.iter().take(40) { println!("  {n:5} {g:9.3} {k}"); }
            let mut copies: Vec<_> = t.copies.into_iter().collect();
            copies.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            println!("COPIES (n, GiB):");
            for (k, (n, g)) in copies.iter().take(40) { println!("  {n:5} {g:9.3} {k}"); }
            println!("LAUNCHES by kernel (launches, GiB moved, median MiB, count under 1 MiB):");
            let mut l: Vec<_> = t.launches.into_iter().collect();
            l.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (k, (n, moved, mut each)) in l.into_iter().take(40) {
                each.sort_by(f64::total_cmp);
                let med = each[each.len() / 2] / 1048576.0;
                let small = each.iter().filter(|b| **b < 1048576.0).count();
                println!("  {n:6} {:9.3} {med:10.3} {small:5} {k}", moved / 1073741824.0);
            }
            println!("BIG ZEROS AND COPIES:\n{}", out.lines().take(40).collect::<Vec<_>>().join("\n"));
            // The heaviest `loops` launches at the top: bytes, what they read and write, and who reads what they write.
            let mut heavy: Vec<(f64, usize)> = c.steps.iter().enumerate().filter_map(|(i, s)| match &s.action {
                Action::Launch(k) if k.name == "loops" => Some((s.reads.iter().chain(&s.writes).map(|t| c.tensors[*t].shape.bytes() as f64).sum(), i)),
                _ => None,
            }).collect();
            heavy.sort_by(|a, b| b.0.total_cmp(&a.0));
            let show = |ts: &[usize]| ts.iter().map(|t| {
                let root = Tensor::root(&c.tensors, *t);
                let sh = &c.tensors[*t].shape;
                let origin = c.tensors[root].origin.as_ref().and_then(|o| o.name.clone()).unwrap_or_default();
                let origin: String = origin.chars().rev().take(40).collect::<String>().chars().rev().collect();
                format!("t{root}:{:?}{:?}<{origin}>", sh.element, sh.dims)
            }).collect::<Vec<_>>().join(" ");
            println!("HEAVIEST TOP LOOPS:");
            for (bytes, i) in heavy.iter().take(40) {
                let s = &c.steps[*i];
                let before = c.steps[..*i].iter().rev().find(|p| p.writes.iter().any(|w| s.reads.contains(w))).map(label).unwrap_or_default();
                let after = c.steps[*i + 1..].iter().find(|n| n.reads.iter().any(|r| s.writes.contains(r))).map(label).unwrap_or_default();
                println!("  {:7.3} GiB #{i} after[{before}] then[{after}] R[{}] W[{}]", bytes / 1073741824.0, show(&s.reads), show(&s.writes));
            }
            // Which heavy `loops` kernels sharing inputs are independent (no RAW path either way), and how many
            // fences lie between them: the bytes horizontal fusion could save.
            let n = c.steps.len();
            let words = n.div_ceil(64);
            let mut reach = vec![0u64; n * words];
            let mut last_writer: HashMap<usize, usize> = HashMap::new();
            for (j, s) in c.steps.iter().enumerate() {
                for r in &s.reads {
                    if let Some(&i) = last_writer.get(&Tensor::root(&c.tensors, *r)) {
                        reach[j * words + i / 64] |= 1 << (i % 64);
                        for w in 0..words {
                            let bits = reach[i * words + w];
                            reach[j * words + w] |= bits;
                        }
                    }
                }
                for w in &s.writes {
                    last_writer.insert(Tensor::root(&c.tensors, *w), j);
                }
            }
            let depends = |j: usize, i: usize| reach[j * words + i / 64] >> (i % 64) & 1 == 1;
            let fence = |s: &Step| matches!(s.action, Action::Barrier | Action::Exchange(..) | Action::Peer(..) | Action::Loop { .. } | Action::CustomCall(_) | Action::Transfer { .. });
            let mut fences_before = vec![0usize; n + 1];
            for (k, s) in c.steps.iter().enumerate() {
                fences_before[k + 1] = fences_before[k] + usize::from(fence(s));
            }
            let roots = |s: &Step| s.reads.iter().map(|r| Tensor::root(&c.tensors, *r)).collect::<HashSet<_>>();
            let pool: Vec<usize> = heavy.iter().take(400).map(|h| h.1).collect();
            let (mut same_region, mut across, mut dependent) = (0.0f64, 0.0f64, 0.0f64);
            let mut shown = 0;
            for (x, &a) in pool.iter().enumerate() {
                let ra = roots(&c.steps[a]);
                for &b in &pool[x + 1..] {
                    let (i, j) = (a.min(b), a.max(b));
                    let shared: f64 = roots(&c.steps[b]).intersection(&ra).map(|t| c.tensors[*t].shape.bytes() as f64).sum();
                    if shared < 268435456.0 {
                        continue;
                    }
                    if depends(j, i) {
                        dependent += shared;
                    } else if fences_before[j] == fences_before[i + 1] {
                        same_region += shared;
                    } else {
                        across += shared;
                    }
                    if shown < 30 && !depends(j, i) {
                        shown += 1;
                        println!("  INDEPENDENT #{i} #{j} share {:.2} GiB, {} fences between", shared / 1073741824.0, fences_before[j] - fences_before[i + 1]);
                    }
                }
            }
            println!("shared-input bytes among heavy loops pairs: dependent {:.1} GiB, independent same region {:.1} GiB, independent across fences {:.1} GiB",
                dependent / 1073741824.0, same_region / 1073741824.0, across / 1073741824.0);
            for (a, b) in [(6352usize, 6506usize), (6506, 6528), (6352, 6528)] {
                println!("  #{a} -> #{b}: depends {}", depends(b, a));
            }
            let total: f64 = heavy.iter().map(|h| h.0).sum();
            let top40: f64 = heavy.iter().take(40).map(|h| h.0).sum();
            println!("top loops total {:.1} GiB, heaviest 40 {:.1} GiB", total / 1073741824.0, top40 / 1073741824.0);
            nth += 1;
        }
    }
}
