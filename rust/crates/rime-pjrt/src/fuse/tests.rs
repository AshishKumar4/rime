//! Programs compiled for a device compute what their operations are defined as, by the code that a device would run.

use std::collections::BTreeMap;
use std::rc::Rc;

use rime_ptx::codegen::inst::{PtxStmt, parse_ptx_body};
use rime_ptx::codegen::numbers::{self, Argument, TensorMap};
use rime_ptx::codegen::semantics::Swizzle;
use rime_ptx::codegen::tma::{KernelParamBinding, TmaSwizzle, TmaTiledSpec};
use rime_xla::wire::{ArchSuffix, DeviceTarget};

use super::*;

use crate::Error;
use crate::client::Transfers;
use crate::compile::{Action, Compiled, Step, Target, Until, compile};
use crate::eval;
use crate::exchange::{Exchange, Kind, Peers, Room, together};
use crate::kernel::{Code, Launch};
use crate::number::Number;
use crate::options::Options;
use crate::program::{Along, Body, Function, Param, Space};
use crate::sharding::{Axis, Dim, Sharding};

pub(crate) const B200: DeviceTarget = DeviceTarget {
    sm_major: 10,
    sm_minor: 0,
    arch_suffix: ArchSuffix::Accelerated,
    // Few, so that folds of some thousand elements are split.
    sm_count: 1,
    clock_mhz: 0,
    smem_per_block_optin: 227 * 1024,
    // What its driver says.
    l2_bytes: 132_644_864,
    driver_ptx_major: 9,
    driver_ptx_minor: 0,
};

// --- running a compiled program -----------------------------------------------------------------

/// The entry of `code` as a device gets it: the names of its parameters in their order, the shared memory it names, and
/// its statements.
fn entry(code: &Code) -> (Vec<&str>, Option<&str>, Vec<PtxStmt>) {
    let lines = || code.ptx.lines().map(str::trim);
    let header = format!(".visible .entry {}(", code.symbol);
    let params = lines().skip_while(|line| *line != header).skip(1).take_while(|line| !line.starts_with(')'));
    // `.param .u64 name,` and `.param .align 64 .b8 name[128],`.
    fn name(line: &str) -> &str {
        let last = line.trim_end_matches(',').rsplit(' ').next().unwrap_or(line);
        last.split_once('[').map_or(last, |(name, _)| name)
    }
    let params = params.map(name).collect();
    let shared = lines().find_map(|line| line.strip_prefix(".extern .shared "));
    let shared = shared.and_then(|rest| rest.split_once('[')?.0.split_whitespace().last());
    let body = lines().skip_while(|line| *line != "{").skip(1).take_while(|line| *line != "}");
    let body: Vec<&str> = body.filter(|line| !line.starts_with('.')).collect();
    (params, shared, parse_ptx_body(&body).unwrap_or_else(|why| refused(&code.symbol, why)))
}

fn launch_kernel(
    kernel: &crate::kernel::Kernel,
    reads: &[usize],
    writes: &[usize],
    memory: &mut [Vec<u8>],
) -> HashMap<usize, u64> {
    for (nth, from) in reads.iter().enumerate() {
        let to = writes.iter().position(|to| to == from);
        assert!(to.is_none_or(|to| kernel.allows_alias(to, nth)), "a kernel writes what it reads");
    }
    assert!(kernel.updates.iter().all(|(to, from)| writes[*to] == reads[*from]));
    let (results, scratch) = writes.split_at(writes.len() - kernel.scratch.len());
    let at = |of: &[usize], nths: &[u32]| nths.iter().map(|nth| of[*nth as usize]).collect::<Vec<usize>>();
    let mut read_bytes: HashMap<usize, u64> = HashMap::new();
    for each in &kernel.launches {
        let own: Vec<(usize, usize)> = each.scratch.iter().map(|(nth, first)| (scratch[*nth as usize], *first as usize)).collect();
        for zero in &each.zeroed_scratch {
            let (first, bytes) = (zero.offset_bytes as usize, zero.size_bytes as usize);
            memory[scratch[zero.scratch_index as usize]][first..][..bytes].fill(0);
        }
        for (tensor, bytes) in launch_reads(each, &at(reads, &each.operands), &at(results, &each.results), &own, memory) {
            *read_bytes.entry(tensor).or_insert(0) += bytes;
        }
    }
    read_bytes
}

/// What `kernel` leaves in what it `writes` and in its `scratch` (each a tensor and the byte its parameter starts at), of
/// `memory`, each tensor at some address of its own: its PTX run as its ABI derives the launch from the tensors it was
/// compiled for (`eval_launch`), tensor maps among its parameters, returning executed read bytes per tensor.
fn launch_reads(
    kernel: &Launch,
    reads: &[usize],
    writes: &[usize],
    scratch: &[(usize, usize)],
    memory: &mut [Vec<u8>],
) -> HashMap<usize, u64> {
    let mut tensors: Vec<usize> = reads.iter().chain(writes).chain(scratch.iter().map(|(tensor, _)| tensor)).copied().collect();
    tensors.sort_unstable();
    tensors.dedup();
    let buffer = |tensor: &usize| tensors.binary_search(tensor).expect("one of them");
    let code = &kernel.code;
    let scalars = kernel.free_scalar_bindings().unwrap_or_else(|why| refused(&code.symbol, why.to_string()));
    let abi = &code.abi;
    let certified = (abi.eval_launch(code.target, &kernel.args, &kernel.rets, &scalars, None))
        .unwrap_or_else(|why| refused(&code.symbol, format!("{why:?}")));
    let (params, shared, body) = entry(code);
    assert_eq!(params.len(), abi.param_roles.len(), "{}: its parameters", code.symbol);
    // Tensor map preserving full rank (up to 4D, e.g. BSHD `[D, H, S, B]`), box extents, strides, dtype, and direction.
    let map = |tensor: &usize, spec: &TmaTiledSpec, writable: bool| {
        let rank = spec.rank as usize;
        assert!((1..=4).contains(&rank), "{}: TMA rank {rank} exceeds interpreter limit", code.symbol);
        let mut global_dims = [1u32; 4];
        let mut box_dims = [1u32; 4];
        let mut strides_bytes = [0u64; 3];
        for d in 0..rank {
            global_dims[d] = spec.global_dim[d] as u32;
            box_dims[d] = spec.box_dim[d];
        }
        let n = rank.saturating_sub(1);
        strides_bytes[..n].copy_from_slice(&spec.global_stride_bytes[..n]);
        let swizzle = match spec.swizzle {
            TmaSwizzle::None => Swizzle::None,
            TmaSwizzle::B32 => Swizzle::B32,
            TmaSwizzle::B64 => Swizzle::B64,
            TmaSwizzle::B128 => Swizzle::B128,
            other => refused(&code.symbol, format!("{other:?} is not modelled")),
        };
        let element_bytes = spec.data_type.element_bytes().unwrap_or_else(|| refused(&code.symbol, "packed elements".into()));
        Argument::Map(TensorMap {
            buffer: buffer(tensor),
            rank: spec.rank as u8,
            global_dims,
            box_dims,
            strides_bytes,
            element_bytes: element_bytes as u32,
            data_type: spec.data_type,
            writable,
            swizzle,
        })
    };
    let arguments: Vec<(&str, Argument)> = params.iter().zip(certified.bindings()).map(|(param, binding)| {
        let argument = match binding {
            KernelParamBinding::DeviceArg(nth) => Argument::Buffer { buffer: buffer(&reads[*nth as usize]), first: 0 },
            KernelParamBinding::DeviceRet(nth) => Argument::Buffer { buffer: buffer(&writes[*nth as usize]), first: 0 },
            KernelParamBinding::TmaInput { arg_index, spec } => map(&reads[*arg_index as usize], spec, false),
            KernelParamBinding::TmaOutput { ret_index, spec } => map(&writes[*ret_index as usize], spec, true),
            KernelParamBinding::ScalarU32(bits) | KernelParamBinding::ScalarF32Bits(bits) => Argument::Word((*bits).into()),
            KernelParamBinding::ScalarU64(bits) | KernelParamBinding::ScalarF64Bits(bits) => Argument::Word(*bits),
            KernelParamBinding::Scratch(nth) => {
                let (tensor, first) = scratch[*nth as usize];
                Argument::Buffer { buffer: buffer(&tensor), first }
            }
        };
        (*param, argument)
    }).collect();
    let (grid, block, cluster) = (certified.grid(), abi.required_block, abi.required_cluster);
    let shape = numbers::Shape { grid, block, cluster, shared_bytes: abi.smem_bytes, turns: code.turns };
    let buffers = tensors.iter().map(|tensor| memory[*tensor].clone()).collect();
    let after = numbers::run(&body, shared, shape, &arguments, buffers);
    let after = after.unwrap_or_else(|why| refused(&code.symbol, why));
    for (tensor, bytes) in tensors.iter().zip(after.buffers) {
        let written = writes.contains(tensor) || scratch.iter().any(|(own, _)| own == tensor);
        assert!(written || memory[*tensor] == bytes, "{} writes what it reads", code.symbol);
        memory[*tensor] = bytes;
    }
    tensors
        .iter()
        .enumerate()
        .map(|(buf_idx, &tensor)| (tensor, after.buffer_read_bytes.get(&buf_idx).copied().unwrap_or(0)))
        .collect()
}

/// A kernel that cannot be launched here, and why.
fn refused(kernel: &str, why: String) -> ! {
    panic!("{kernel}: {why}")
}

/// What a device gets of `mine` by an exchange of rows of elements.
fn exchange(what: &Exchange, element: Element, mine: &[u8], size: usize, peer: &dyn Peers) -> Result<Vec<u8>, Error> {
    let group = what.group(peer.own());
    // One alone does without a network, as on a device.
    if group.len() == 1 && what.givers(group) != [None] {
        return Ok(mine.to_vec());
    }
    let place = group.iter().position(|device| *device == peer.own()).expect("a group of its own");
    let all = peer.gather(group, mine.to_vec())?;
    let part = |whole: &[u8]| whole[place * whole.len() / group.len()..][..whole.len() / group.len()].to_vec();
    let reduced = |by: Binary| {
        let mut sum = all[0].to_vec();
        for one in &all[1..] {
            for (sum, one) in sum.chunks_exact_mut(element.bytes()).zip(one.chunks_exact(element.bytes())) {
                eval::binary(by, element, Number::read(element, sum), Number::read(element, one)).write(element, sum);
            }
        }
        sum
    };
    let found = match &what.kind {
        Kind::AllReduce(by) => reduced(*by),
        Kind::AllGather { .. } => all.iter().flat_map(|bytes| bytes.to_vec()).collect(),
        Kind::ReduceScatter { by, .. } => part(&reduced(*by)),
        Kind::AllToAll { .. } => all.iter().flat_map(|bytes| part(bytes)).collect(),
        Kind::Permute(_) => what.givers(group)[place].map_or_else(|| vec![0; size], |giver| all[giver].to_vec()),
        Kind::RaggedAllToAll => unreachable!("a ragged all-to-all is not of each operand by itself"),
    };
    assert_eq!(found.len(), size, "{what:?}");
    Ok(found)
}

/// Has each of `tensors` that is a view hold the bytes of what it is of, from where it starts there, as they are now: a
/// view is that memory.
fn viewed(compiled: &Compiled, tensors: &[usize], memory: &mut [Vec<u8>]) {
    for tensor in tensors {
        if let Some((of, from)) = compiled.tensors[*tensor].within {
            let from = usize::try_from(from).expect("a byte of memory");
            memory[*tensor] = memory[of][from..from + compiled.tensors[*tensor].shape.bytes()].to_vec();
        }
    }
}

fn steps(
    compiled: &Compiled,
    steps_: &[Step],
    memory: &mut [Vec<u8>],
    peer: &dyn Peers,
    transfers: Option<&dyn Transfers>,
) -> Result<(), Error> {
    let program = &compiled.program;
    for Step { action, reads, writes, .. } in steps_ {
        viewed(compiled, reads, memory);
        let ins: Vec<Vec<u8>> = reads.iter().map(|tensor| memory[*tensor].clone()).collect();
        match action {
            Action::Define(node) => {
                let results = eval::node(program, node, ins.into_iter().map(Rc::new).collect(), peer, transfers)?;
                writes.iter().zip(results).for_each(|(to, bytes)| memory[*to].clone_from(&bytes));
            }
            Action::Copy => {
                assert_eq!(memory[writes[0]].len(), ins[0].len());
                memory[writes[0]].clone_from(&ins[0]);
            }
            Action::Zero => memory[writes[0]].fill(0),
            Action::Land { sources, shapes } => {
                let of: Vec<_> = shapes.iter().collect();
                let bytes = of[0].bytes();
                let per = of[2].count() / *sources as usize;
                let mut result = ins[1].clone();
                for source in 0..*sources as usize {
                    let rows = &ins[0][source * bytes..][..bytes];
                    let updates = source * per..(source + 1) * per;
                    eval::land_rows(&of, [rows, &ins[2], &ins[3], &ins[4]], updates, &mut result);
                }
                memory[writes[0]] = result;
            }
            Action::Barrier => continue,
            &Action::Transfer { channel, to_host } => {
                let sizes = writes.iter().map(|id| compiled.tensors[*id].shape.bytes());
                let ins: Vec<_> = ins.into_iter().map(Rc::new).collect();
                let results = eval::transfer(transfers, channel, to_host, &ins, sizes)?;
                writes.iter().zip(results).for_each(|(to, bytes)| memory[*to].clone_from(&bytes));
            }
            Action::CustomCall(call) => {
                let operands: Vec<_> = reads.iter().map(|&id| compiled.tensors[id].shape.clone()).collect();
                let results_shapes: Vec<_> = writes.iter().map(|&id| compiled.tensors[id].shape.clone()).collect();
                let instance = crate::ffi::instantiate(call, &operands, &results_shapes, false)?;
                let slices: Vec<&[u8]> = ins.iter().map(Vec::as_slice).collect();
                let results = instance.execute_host(peer.own() as i32, 0, &slices, &call.aliases, None)?;
                writes.iter().zip(results).for_each(|(to, bytes)| memory[*to] = bytes);
            }
            Action::Exchange(what, shapes) | Action::Peer(what, shapes) => {
                let given = |tensor: &usize| compiled.inputs.contains(tensor) || compiled.outputs.contains(tensor);
                assert!(!writes.iter().any(given), "a captured receive buffer must be fixed");
                if matches!(action, Action::Exchange(..)) && what.kind != Kind::RaggedAllToAll {
                    assert!(!reads.iter().any(given), "NCCL captured a variable binding");
                }
                if what.kind == Kind::RaggedAllToAll {
                    let of: Vec<&Shape> = shapes.iter().collect();
                    let ins: Vec<&[u8]> = ins.iter().map(|bytes| &bytes[..]).collect();
                    memory[writes[0]] = eval::ragged(what.group(peer.own()), peer, &of, &ins, None)?;
                    continue;
                }
                for ((shape, mine), to) in shapes.iter().zip(&ins).zip(writes) {
                    memory[*to] = exchange(what, shape.element, mine, memory[*to].len(), peer)?;
                }
            }
            Action::Launch(kernel) => {
                let _ = launch_kernel(kernel, reads, writes, memory);
            }
            Action::Loop { until: Until::Select(sel), steps: arms, .. } => {
                let bytes: [u8; 4] = memory[*sel][..4].try_into().expect("u32 selector");
                let raw = u32::from_le_bytes(bytes) as usize;
                let idx = if arms.len() == 2 { usize::from(raw == 0) } else { raw };
                assert!(idx < arms.len(), "selector {raw} mapped to {idx} out of range for {} arms", arms.len());
                steps(compiled, std::slice::from_ref(&arms[idx]), memory, peer, transfers)?;
                continue;
            }
            Action::Loop { until, own, steps: turn, .. } => {
                let mut taken = 0;
                loop {
                    let goes_on = match until {
                        Until::Count(count) => taken < *count,
                        Until::Zero(flag) => memory[*flag].iter().any(|byte| *byte != 0),
                        Until::Choice | Until::Arm => taken == 0,
                        Until::Select(_) => unreachable!(),
                    };
                    if !goes_on {
                        break;
                    }
                    own.iter().for_each(|tensor| memory[*tensor].fill(0xa5));
                    steps(compiled, turn, memory, peer, transfers)?;
                    taken += 1;
                }
                // The steps inside have committed their writes, including any overlapping views.
                continue;
            }
        }
        // This oracle holds a separate Vec for each view. Write its changes back to the
        // backing tensor so reads of the whole or another view see exactly the same bytes.
        for &tensor in writes {
            if let Some((root, at)) = compiled.tensors[tensor].within {
                let at = at as usize;
                let [src, dst] = memory.get_disjoint_mut([tensor, root]).unwrap();
                dst[at..at + src.len()].copy_from_slice(src);
            }
        }
    }
    Ok(())
}

/// The bytes of some tensors on each device.
pub(crate) type Held = Vec<Vec<Vec<u8>>>;

/// The results of each device for the arguments of each.
pub(crate) fn run(compiled: &Compiled, inputs: &Held) -> Held {
    run_with(compiled, inputs, None).expect("results")
}

pub(crate) fn run_with_dynamic_extents(
    compiled: &Compiled,
    inputs: &Held,
    extents: &[u32],
    transfers: Option<&dyn Transfers>,
) -> Result<Held, Error> {
    Room::run(inputs.iter().collect(), |peer, inputs| {
        let mut memory = Vec::with_capacity(compiled.tensors.len());
        for tensor in &compiled.tensors {
            let bytes = match &tensor.constant {
                Some(crate::frames::Constant::DynamicDim(slot)) => {
                    extents.get(*slot).copied().unwrap_or(0).to_le_bytes().to_vec()
                }
                Some(crate::frames::Constant::StageTiles(stage)) => {
                    compiled.stage_tiles[*stage].eval(extents).to_le_bytes().to_vec()
                }
                _ => tensor
                    .content(peer.own(), compiled.program.partitions)?
                    .unwrap_or_else(|| vec![0xa5; tensor.shape.bytes()]),
            };
            memory.push(bytes);
        }
        compiled.inputs.iter().zip(inputs).for_each(|(tensor, bytes)| memory[*tensor].clone_from(bytes));
        steps(compiled, &compiled.steps, &mut memory, &peer, transfers)?;
        viewed(compiled, &compiled.outputs, &mut memory);
        Ok(compiled.outputs.iter().map(|tensor| memory[*tensor].clone()).collect())
    })
}

pub(crate) fn run_with(compiled: &Compiled, inputs: &Held, transfers: Option<&dyn Transfers>) -> Result<Held, Error> {
    run_with_dynamic_extents(compiled, inputs, &[], transfers)
}

/// Reading a layer's weights consumes a message. Even the plan with the
/// tightest memory budget must use that same message on the return path.
#[test]
fn rematerialization_never_consumes_the_next_message() {
    use std::sync::Mutex;

    struct Inbox(Mutex<Vec<i64>>);

    impl Transfers for Inbox {
        fn send(&self, _: i64, _: &[u8]) -> Result<(), Error> {
            unreachable!()
        }

        fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), Error> {
            let mut delivered = self.0.lock().unwrap();
            if delivered.contains(&channel) {
                return Err(Error::internal("the next step's weights were requested early"));
            }
            delivered.push(channel);
            for (i, value) in into.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                value.copy_from_slice(&f32::from(i / 8 == i % 8).to_le_bytes());
            }
            Ok(())
        }
    }

    let mut maker = Maker::new(1);
    let rows = (Element::F32, &[128, 8][..]);
    let mut x = maker.param(rows.0, rows.1);
    let token = Shape::token();
    let mut weights = Vec::new();
    for channel in 0..8 {
        let start = maker.op(0, Op::After, &[], (token.element, &token.dims));
        let w = maker.value(Element::F32, &[8, 8]);
        let over = maker.like(start);
        maker.node(0, Op::Recv { channel }, &[start], vec![w, over]);
        weights.push(w);
    }
    for &weight in weights.iter().chain(weights.iter().rev()) {
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        x = maker.op(0, Op::Dot(dot), &[x, weight], rows);
    }
    let target = Target { device: Some(B200), devices: vec![0], memory: Some(0), ..Target::default() };
    let compiled = crate::compile::least(maker.returns(&[x]), &Options::default(), &target).unwrap();
    let plan = crate::plan::of(&compiled);
    for step in &plan.steps {
        for &id in step.data_reads.iter().chain(&step.fills) {
            assert!(compiled.tensors[id].shape.bytes() > 0);
        }
    }
    let inbox = Inbox(Mutex::new(Vec::new()));
    let values: Vec<u8> = (0..128 * 8).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let given = vec![vec![values]];
    assert_eq!(run_with(&compiled, &given, Some(&inbox)).unwrap(), given);
    assert_eq!(inbox.0.into_inner().unwrap().len(), weights.len());
}

/// `program` for a device, and the results of each there and by definition, for arguments that `random` makes.
fn both(program: &Program, random: &mut Random) -> (Compiled, Held, Held) {
    both_on(program, random, B200)
}

/// As [`both`], for `device`.
fn both_on(program: &Program, random: &mut Random, device: DeviceTarget) -> (Compiled, Held, Held) {
    both_as(program, random, device, false)
}

/// As [`both_on`], where runs are to agree to the bit if `deterministic`.
fn both_as(program: &Program, random: &mut Random, device: DeviceTarget, deterministic: bool) -> (Compiled, Held, Held) {
    compare_runs(program, device, deterministic, |device| {
        let given = |_| device.inputs.iter().map(|tensor| random.tensor(&device.tensors[*tensor].shape)).collect();
        (0..program.devices()).map(given).collect()
    })
}

fn compare_runs(
    program: &Program,
    device: DeviceTarget,
    deterministic: bool,
    given: impl FnOnce(&Compiled) -> Held,
) -> (Compiled, Held, Held) {
    let options = Options {
        replicas: program.replicas,
        partitions: program.partitions,
        deterministic,
        ..Options::default()
    };
    let devices: Vec<i64> = (0..i64::from(program.devices())).collect();
    let on = Target { device: Some(device), devices, ..Target::default() };
    let device = compile(program.clone(), &options, &on).unwrap_or_else(|why| panic!("{why}\n{program:#?}"));
    let defined = compile(program.clone(), &options, &Target::default()).expect("a program");
    let inputs = given(&device);
    let (found, want) = (run(&device, &inputs), run(&defined, &inputs));
    assert_eq!((&device.results, &device.splits), (&defined.results, &defined.splits));
    (device, found, want)
}

// --- making programs ----------------------------------------------------------------------------

pub(crate) struct Random(pub(crate) u64);

impl Random {
    /// A number below `limit`.
    pub(crate) fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % limit
    }

    pub(crate) fn one<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }

    pub(crate) fn tensor(&mut self, shape: &Shape) -> Vec<u8> {
        let mut bytes = vec![0; shape.bytes()];
        for bytes in bytes.chunks_exact_mut(shape.element.bytes()) {
            let val = self.below(17) as i64 - 8;
            let val = if shape.element.is_integer() { Number::Int(val) } else { Number::Float(val as f64 / 4.0) };
            val.write(shape.element, bytes);
        }
        bytes
    }
}

pub(crate) struct Maker {
    pub(crate) program: Program,
    pub(crate) random: Random,
    /// The groups that devices may exchange tensors in where operations are added now, each a part of one of these:
    /// those of another group may not be there. None where a program is for one device.
    scope: Vec<Vec<u32>>,
}

/// Some ways to part four devices into groups.
const GROUPS: [&[&[u32]]; 4] = [&[&[0, 1], &[2, 3]], &[&[2, 0], &[1, 3]], &[&[3, 0, 2, 1]], &[&[0], &[1], &[2], &[3]]];

/// Whether all of `group` are in one of `scope`.
fn is_inside(group: &[u32], scope: &[Vec<u32>]) -> bool {
    scope.iter().any(|scope| group.iter().all(|device| scope.contains(device)))
}

/// The axes of the four devices of programs that have several, two by two.
const X: Axis = Axis { stride: 2, size: 2 };
const Y: Axis = Axis { stride: 1, size: 2 };

/// A sharding over them of a tensor that has dimension `dim` of `rank` split over `axes`.
fn split_along(rank: usize, dim: usize, axes: &[Axis]) -> Sharding {
    let mut dims = vec![Dim::default(); rank];
    if let Some(dim) = dims.get_mut(dim) {
        dim.axes = axes.to_vec();
    }
    Sharding { devices: vec![0, 1, 3, 2], dims, ..Sharding::default() }
}

impl Maker {
    pub(crate) fn new(seed: u64) -> Self {
        let main = Function { name: "main".into(), body: 0, params: Vec::new(), results: Vec::new(), spaces: Vec::new() };
        let program = Program {
            name: "made".into(),
            values: Vec::new(),
            functions: vec![main],
            main: 0,
            bodies: vec![Body::default()],
            replicas: 1,
            partitions: 1,
            origins: BTreeMap::new(),
            no_fusion: BTreeSet::new(),
            links: Vec::new(),
            dynamic_inputs: Vec::new(),
            output_dims: Vec::new(),
            hidden_dim_outputs: 0,
            dynamic_dim0: BTreeMap::new(),
        };
        Self { program, random: Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1), scope: Vec::new() }
    }

    pub(crate) fn value(&mut self, element: Element, dims: &[u64]) -> Value {
        self.program.values.push(Shape { element, dims: dims.to_vec() });
        self.program.values.len() - 1
    }

    pub(crate) fn param(&mut self, element: Element, dims: &[u64]) -> Value {
        let value = self.value(element, dims);
        self.program.bodies[0].args.push(value);
        self.program.functions[0].params.push(Param::default());
        value
    }

    pub(crate) fn body(&mut self, args: &[Value]) -> usize {
        let args = args.iter().map(|arg| self.like(*arg)).collect();
        self.program.bodies.push(Body { args, ..Body::default() });
        self.program.bodies.len() - 1
    }

    pub(crate) fn like(&mut self, value: Value) -> Value {
        let Shape { element, dims } = self.shape(value);
        self.value(element, &dims)
    }

    pub(crate) fn shape(&self, value: Value) -> Shape {
        self.program.values[value].clone()
    }

    pub(crate) fn op(&mut self, body: usize, op: Op, operands: &[Value], (element, dims): (Element, &[u64])) -> Value {
        let result = self.value(element, dims);
        self.node(body, op, operands, vec![result]);
        result
    }

    pub(crate) fn node(&mut self, body: usize, op: Op, operands: &[Value], results: Vec<Value>) {
        let node = Node { op, operands: operands.to_vec(), results, captures: Vec::new() };
        self.program.bodies[body].nodes.push(node);
    }

    pub(crate) fn splat(&mut self, body: usize, element: Element, dims: &[u64], val: i64) -> Value {
        let mut bytes = vec![0; element.bytes()];
        Number::Int(val).write(element, &mut bytes);
        self.op(body, Op::Constant(Literal { bytes, splat: true }), &[], (element, dims))
    }

    pub(crate) fn returns(&mut self, results: &[Value]) -> Program {
        self.program.bodies[0].results = results.to_vec();
        self.program.functions[0].results = vec![None; results.len()];
        self.program.functions[0].spaces = vec![Space::Device; results.len()];
        self.program.clone().checked().expect("a program that fits together")
    }

    /// A body that combines two scalars by `op`.
    fn combine(&mut self, element: Element, op: Binary) -> usize {
        let scalar = self.value(element, &[]);
        let body = self.body(&[scalar, scalar]);
        let args = self.program.bodies[body].args.clone();
        let result = self.op(body, Op::Binary(op), &args, (element, &[]));
        self.program.bodies[body].results = vec![result];
        body
    }

    pub(crate) fn reduce(&mut self, body: usize, of: Value, dims: &[usize], op: Binary, init: i64) -> Value {
        let shape = self.shape(of);
        let combine = self.combine(shape.element, op);
        let init = self.splat(body, shape.element, &[], init);
        let kept: Vec<u64> = (0..shape.dims.len()).filter(|dim| !dims.contains(dim)).map(|dim| shape.dims[dim]).collect();
        let op = Op::Reduce { dims: dims.to_vec(), body: combine };
        self.op(body, op, &[of, init], (shape.element, &kept))
    }

    /// An integer scalar.
    fn index(&mut self, body: usize, pool: &[Value]) -> Value {
        let known = |value: &&Value| self.program.values[**value] == Shape { element: Element::S32, dims: Vec::new() };
        let known: Vec<Value> = pool.iter().filter(known).copied().collect();
        if known.is_empty() || self.random.below(4) == 0 {
            let val = self.random.below(7) as i64 - 1;
            return self.splat(body, Element::S32, &[], val);
        }
        self.random.one(&known)
    }

    /// Another of `pool` of the shape of `value`, or itself.
    fn another(&mut self, pool: &[Value], value: Value) -> Value {
        let alike: Vec<Value> =
            pool.iter().filter(|other| self.program.values[**other] == self.program.values[value]).copied().collect();
        if alike.is_empty() { value } else { self.random.one(&alike) }
    }

    /// Groups in which devices can meet here.
    fn groups(&mut self) -> Vec<Vec<u32>> {
        let fits = |groups: &&[&[u32]]| groups.iter().all(|group| is_inside(group, &self.scope));
        let groups: Vec<&[&[u32]]> = GROUPS.into_iter().filter(fits).collect();
        self.random.one(&groups).iter().map(|group| group.to_vec()).collect()
    }

    /// An integer by which operations go one way or another: any where devices do not wait for each other, and else one
    /// that is the same for all of a group of `scope`.
    fn way(&mut self, body: usize, pool: &[Value], scope: &[Vec<u32>]) -> Value {
        if scope.is_empty() {
            return self.index(body, pool);
        }
        if self.random.below(3) == 0 {
            // What they agree on when it runs.
            let own = self.index(body, pool);
            let what = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: scope.to_vec() };
            return self.op(body, Op::Exchange(what), &[own], (Element::S32, &[]));
        }
        let ways: Vec<i32> = scope.iter().map(|_| self.random.below(5) as i32 - 1).collect();
        let group = |device: u32| scope.iter().position(|group| group.contains(&device)).expect("a group");
        let bytes = (0..4).flat_map(|device| ways[group(device)].to_le_bytes()).collect();
        let table = self.op(body, Op::Constant(Literal { bytes, splat: false }), &[], (Element::S32, &[4]));
        let device = self.op(body, Op::PartitionId, &[], (Element::U32, &[]));
        let own = self.op(body, Op::DynamicSlice, &[table, device], (Element::S32, &[1]));
        self.op(body, Op::Reshape, &[own], (Element::S32, &[]))
    }

    /// Adds an exchange of one of `pool` between devices.
    fn exchange(&mut self, body: usize, pool: &mut Vec<Value>) {
        let a = self.random.one(pool);
        let Shape { element, mut dims } = self.shape(a);
        let groups = self.groups();
        let count = groups[0].len() as u64;
        let by = if element == Element::Pred {
            self.random.one(&[Binary::And, Binary::Or, Binary::Add])
        } else if element == Element::F32 {
            self.random.one(&[Binary::Maximum, Binary::Minimum])
        } else {
            self.random.one(&[Binary::Add, Binary::Multiply, Binary::Maximum, Binary::Minimum])
        };
        let dim = self.random.below(dims.len().max(1));
        let split = dims.iter().position(|size| size.is_multiple_of(count));
        let (kind, groups) = match (self.random.below(5), split) {
            (0, _) if !dims.is_empty() => {
                dims[dim] *= count;
                (Kind::AllGather { dim }, groups)
            }
            (1, Some(dim)) => {
                dims[dim] /= count;
                (Kind::ReduceScatter { by, dim }, groups)
            }
            (2, Some(split)) => {
                dims[split] /= count;
                dims[dim] *= count;
                (Kind::AllToAll { split, concat: dim }, groups)
            }
            (3, _) => {
                let pairs: [&[(u32, u32)]; 5] =
                    [&[(0, 1), (1, 2), (2, 3), (3, 0)], &[(3, 1), (2, 2)], &[(0, 1), (3, 2)], &[(2, 0), (0, 2)], &[]];
                let fits = |pairs: &&[(u32, u32)]| pairs.iter().all(|(from, to)| is_inside(&[*from, *to], &self.scope));
                let pairs: Vec<&[(u32, u32)]> = pairs.into_iter().filter(fits).collect();
                let pairs = self.random.one(&pairs).to_vec();
                let joined: Vec<[u32; 2]> = pairs.iter().map(|(from, to)| [*from, *to]).collect();
                (Kind::Permute(pairs), together(4, joined.iter().map(|pair| &pair[..])))
            }
            _ => {
                let b = self.random.one(pool);
                let same = self.shape(b).element == element;
                let operands = if same { vec![a, b] } else { vec![a, a] };
                let results: Vec<Value> = operands.iter().map(|value| self.like(*value)).collect();
                let op = Op::Exchange(Exchange { kind: Kind::AllReduce(by), groups });
                self.node(body, op, &operands, results.clone());
                pool.extend(results);
                return;
            }
        };
        let found = self.op(body, Op::Exchange(Exchange { kind, groups }), &[a], (element, &dims));
        if self.shape(found).count() <= 600 {
            pool.push(found);
        }
    }

    /// Adds an operation on some of `pool` to `body`, and its result to `pool`. `depth` bodies may still be nested.
    pub(crate) fn add(&mut self, body: usize, pool: &mut Vec<Value>, depth: usize) {
        if !self.scope.is_empty() && self.random.below(4) == 0 {
            return self.exchange(body, pool);
        }
        let a = self.random.one(pool);
        let Shape { element, dims } = self.shape(a);
        let (rank, number) = (dims.len(), element != Element::Pred);
        let calculates = element.is_integer();
        let dim = self.random.below(rank.max(1));
        let own = (element, &dims[..]);
        let found = match self.random.below(30) {
            0 if number => {
                let op = self.random.one(&[Unary::Negate, Unary::Abs]);
                let op = if element == Element::U8 { Unary::Not } else { op };
                self.op(body, Op::Unary(op), &[a], own)
            }
            1..=4 => {
                let b = self.another(pool, a);
                let op = if calculates {
                    self.random.one(&[Binary::Add, Binary::Subtract, Binary::Multiply, Binary::Maximum, Binary::Xor])
                } else if number {
                    self.random.one(&[Binary::Maximum, Binary::Minimum])
                } else {
                    self.random.one(&[Binary::And, Binary::Or, Binary::Xor])
                };
                self.op(body, Op::Binary(op), &[a, b], own)
            }
            5 | 6 => {
                let (b, c) = (self.another(pool, a), self.another(pool, a));
                let op = self.random.one(&[Compare::Lt, Compare::Eq, Compare::Ge]);
                let pred = self.op(body, Op::Compare(op), &[a, b], (Element::Pred, &dims));
                pool.push(pred);
                self.op(body, Op::Select, &[pred, c, b], own)
            }
            7 | 8 if rank < 4 => {
                // One more dimension, and the others as they are, or more of those of 1.
                let mut to = dims.clone();
                to.iter_mut().filter(|size| **size == 1).for_each(|size| *size = 1 + self.random.below(3) as u64);
                to.insert(dim, 1 + self.random.below(4) as u64);
                let dims = (0..=rank).filter(|other| *other != dim).collect();
                self.op(body, Op::Broadcast { dims }, &[a], (element, &to))
            }
            9 | 10 => {
                let count: u64 = dims.iter().product();
                let by = [2, 3, 4, 5, 1][self.random.below(5)];
                let by = if count.is_multiple_of(by) { by } else { 1 };
                let to = [vec![count], vec![by, count / by], vec![count / by, 1, by]][self.random.below(3)].clone();
                self.op(body, Op::Reshape, &[a], (element, &to))
            }
            11 if rank > 1 => {
                let mut order: Vec<usize> = (0..rank).collect();
                order.rotate_left(1 + self.random.below(rank - 1));
                order.swap(0, dim);
                let to: Vec<u64> = order.iter().map(|dim| dims[*dim]).collect();
                self.op(body, Op::Transpose { dims: order }, &[a], (element, &to))
            }
            12 if rank > 0 => {
                let (mut start, mut stride, mut to) = (vec![0; rank], vec![1; rank], dims.clone());
                start[dim] = self.random.below(dims[dim] as usize) as u64;
                stride[dim] = 1 + self.random.below(3) as u64;
                to[dim] = (dims[dim] - start[dim]).div_ceil(stride[dim]);
                self.op(body, Op::Slice { start, stride }, &[a], (element, &to))
            }
            13 | 14 if rank > 0 => {
                let (b, mut to) = (self.another(pool, a), dims.clone());
                to[dim] *= 3;
                self.op(body, Op::Concatenate { dim }, &[a, b, a], (element, &to))
            }
            15 | 16 if rank > 0 => {
                let (mut low, mut interior, mut to) = (vec![0; rank], vec![0; rank], dims.clone());
                low[dim] = self.random.below(4) as i64 - 1;
                interior[dim] = self.random.below(3) as u64;
                let whole = dims[dim] as i64 + (dims[dim] as i64 - 1) * interior[dim] as i64 + low[dim];
                to[dim] = (whole + self.random.below(4) as i64 - 1).max(1) as u64;
                let with = self.splat(body, element, &[], 1);
                self.op(body, Op::Pad { low, interior }, &[a, with], (element, &to))
            }
            17 if rank > 0 => self.op(body, Op::Reverse { dims: vec![dim] }, &[a], own),
            18 | 19 if rank > 0 => {
                let mut size = dims.clone();
                size[dim] = 1 + self.random.below(dims[dim] as usize) as u64;
                let mut starts: Vec<Value> = (0..rank).map(|_| self.index(body, pool)).collect();
                let part = self.op(body, Op::DynamicSlice, &[&[a], &starts[..]].concat(), (element, &size));
                pool.push(part);
                let from = self.another(pool, part);
                starts[dim] = self.index(body, pool);
                self.op(body, Op::DynamicUpdateSlice, &[&[a, from], &starts[..]].concat(), own)
            }
            20 if rank > 0 && number => {
                let some: Vec<usize> = (0..rank).filter(|other| *other == dim || self.random.below(2) == 0).collect();
                let (op, init) = if calculates { (Binary::Add, 0) } else { (Binary::Maximum, -100) };
                self.reduce(body, a, &some, op, init)
            }
            21 if rank > 0 && calculates => {
                let b = self.another(pool, a);
                let batch = if rank > 1 && self.random.below(2) == 0 { vec![(0, 0)] } else { Vec::new() };
                let dot = Dot { batch, contract: vec![(rank - 1, rank - 1)], ..Dot::default() };
                let (rows, columns) = dot.free(rank, rank);
                let to: Vec<u64> = dot.batch.iter().map(|(dim, _)| dim).chain(&rows).chain(&columns).map(|dim| dims[*dim]).collect();
                self.op(body, Op::Dot(dot), &[a, b], (element, &to))
            }
            22 => {
                let to = self.random.one(&[Element::S32, Element::U8, Element::F32, Element::Pred, Element::S64]);
                self.op(body, Op::Convert, &[a], (to, &dims))
            }
            23 | 29 if depth > 0 => return self.nest(body, pool, depth - 1),
            24 | 25 if rank > 0 => self.gather(body, pool, a, dim),
            26 | 27 if rank > 0 => self.scatter(body, pool, a, dim),
            28 if rank > 0 => self.sort(body, pool, a, dim),
            _ if rank > 0 && number => self.op(body, Op::Iota { dim }, &[], own),
            _ => self.splat(body, element, &dims, 1),
        };
        if self.shape(found).count() <= 600 {
            pool.push(found);
        }
    }

    /// Puts slices into `a` where some integers of `pool` say, inside of it or not: as many of them as a gather of the same
    /// places finds, which is what goes there but for what is added to it.
    fn scatter(&mut self, body: usize, pool: &[Value], a: Value, first: usize) -> Value {
        let Shape { element, dims } = self.shape(a);
        let slices = self.gather(body, pool, a, first);
        let node = self.program.bodies[body].nodes.last().expect("a gather");
        let (Op::Gather(Gather { from, starts }), places) = (node.op.clone(), node.operands[1]) else {
            unreachable!("a gather is last");
        };
        let one = self.splat(body, element, &self.shape(slices).dims, 1);
        let more = if element == Element::Pred { Op::Binary(Binary::Xor) } else { Op::Binary(Binary::Add) };
        let updates = self.like(slices);
        self.node(body, more, &[slices, one], vec![updates]);
        // Some starts are below zero, or too large.
        let Shape { element: of, dims: own } = self.shape(places);
        let by = self.random.below(3) as i64;
        let by = self.splat(body, of, &own, by);
        let moved = self.op(body, Op::Binary(Binary::Subtract), &[places, by], (of, &own));
        let by = match element {
            Element::Pred => self.random.one(&[None, Some(Binary::Or), Some(Binary::And), Some(Binary::Xor)]),
            Element::F32 => self.random.one(&[None, Some(Binary::Add), Some(Binary::Maximum), Some(Binary::Minimum)]),
            _ => self.random.one(&[None, Some(Binary::Add), Some(Binary::Maximum), Some(Binary::Minimum), Some(Binary::Xor)]),
        };
        self.op(body, Op::Scatter(Scatter { unique: false, to: from, starts, by }), &[a, moved, updates], (element, &dims))
    }

    /// Sorts `a` along `dim`, with where each of its elements was, and takes some from the start of either.
    fn sort(&mut self, body: usize, pool: &mut Vec<Value>, a: Value, dim: usize) -> Value {
        let Shape { element, dims } = self.shape(a);
        let places = self.op(body, Op::Iota { dim }, &[], (Element::S32, &dims));
        let less = self.body(&[]);
        let args = [element, element, Element::S32, Element::S32].map(|element| self.value(element, &[]));
        let op = self.random.one(&[Compare::Lt, Compare::Gt]);
        let op = if element == Element::F32 && self.random.below(2) == 0 { Op::Order(op) } else { Op::Compare(op) };
        let before = self.op(less, op, &args[..2], (Element::Pred, &[]));
        (self.program.bodies[less].args, self.program.bodies[less].results) = (args.to_vec(), vec![before]);
        let sorted = [a, places].map(|value| self.like(value));
        self.node(body, Op::Sort { dim, body: less }, &[a, places], sorted.to_vec());
        let mut first = dims.clone();
        first[dim] = 1 + self.random.below(dims[dim] as usize) as u64;
        if self.random.below(4) == 0 {
            pool.push(sorted[1]);
        }
        let cut = || Op::Slice { start: vec![0; dims.len()], stride: vec![1; dims.len()] };
        pool.push(self.op(body, cut(), &[sorted[1]], (Element::S32, &first)));
        self.op(body, cut(), &[sorted[0]], (element, &first))
    }

    /// Adds slices of `a` that start where some integers of `pool` say, along `first` and dimensions after it.
    fn gather(&mut self, body: usize, pool: &[Value], a: Value, first: usize) -> Value {
        let Shape { element, dims } = self.shape(a);
        let integers = pool.iter().copied().filter(|value| {
            let of = &self.program.values[*value];
            of.element.is_integer() && of.count() <= 60
        });
        let integers: Vec<Value> = integers.collect();
        let places = match integers[..] {
            [] => self.splat(body, Element::S32, &[2, 1], 1),
            _ => self.random.one(&integers),
        };
        let own = self.shape(places).dims;
        // The dimension along which the numbers of a start lie, if there is one.
        let along = own.iter().position(|size| *size <= dims.len() as u64).filter(|_| self.random.below(4) > 0);
        let numbers = along.map_or(1, |dim| own[dim] as usize);
        let mut to = Vec::new();
        let mut starts = Vec::new();
        for (dim, size) in own.iter().enumerate() {
            starts.push((along != Some(dim)).then_some(to.len()));
            to.extend((along != Some(dim)).then_some(*size));
        }
        let outer = to.clone();
        let mut from = Vec::new();
        for (dim, size) in dims.iter().enumerate() {
            let start = Some((dim + dims.len() - first) % dims.len()).filter(|nth| *nth < numbers);
            // Each start may have an element of its own along this one.
            if let (None, Some(at)) = (start, outer.iter().position(|other| other == size)) {
                from.push(Along { start, at: Some(at), size: 1 });
                continue;
            }
            let size = if start.is_some() { 1 + self.random.below(*size as usize) as u64 } else { *size };
            let at = (size > 1 || self.random.below(2) == 0).then_some(to.len());
            to.extend(at.map(|_| size));
            from.push(Along { start, at, size });
        }
        // The result's dimensions in any order.
        let (count, by) = (to.len(), self.random.below(to.len().max(1)));
        to.rotate_right(by);
        starts.iter_mut().flatten().for_each(|dim| *dim = (*dim + by) % count);
        from.iter_mut().filter_map(|along| along.at.as_mut()).for_each(|dim| *dim = (*dim + by) % count);
        self.op(body, Op::Gather(Gather { from, starts }), &[a, places], (element, &to))
    }

    /// Adds a loop or a branch.
    fn nest(&mut self, body: usize, pool: &mut Vec<Value>, depth: usize) {
        // Devices that exchange tensors in it have to go the same way, and others may go another.
        let around = self.scope.clone();
        let scope = if around.is_empty() { Vec::new() } else { self.groups() };
        let state: Vec<Value> = (0..1 + self.random.below(3)).map(|_| self.random.one(pool)).collect();
        if self.random.below(3) == 0 {
            let index = self.way(body, pool, &scope);
            self.scope = scope;
            let bodies: Vec<usize> = (0..1 + self.random.below(3)).map(|_| {
                let branch = self.body(&[]);
                self.fill(branch, pool.clone(), &state, depth);
                branch
            }).collect();
            self.scope = around;
            let results: Vec<Value> = state.iter().map(|value| self.like(*value)).collect();
            self.node(body, Op::Case { bodies }, &[index], results.clone());
            pool.extend(results);
            return;
        }
        let zero = self.splat(body, Element::S32, &[], 0);
        let state = [&[zero], &state[..]].concat();
        let (condition, turn) = (self.body(&state), self.body(&state));
        // A limit that is known, or is not.
        let turns = self.random.one(&[0, 1, 3]);
        let limit = self.splat(condition, Element::S32, &[], turns);
        let limit = match self.random.below(3) {
            0 => {
                let index = self.way(body, pool, &scope);
                self.op(condition, Op::Binary(Binary::Minimum), &[limit, index], (Element::S32, &[]))
            }
            _ => limit,
        };
        let counter = self.program.bodies[condition].args[0];
        let pred = self.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
        self.program.bodies[condition].results = vec![pred];

        let args = self.program.bodies[turn].args.clone();
        let mut inside = pool.clone();
        inside.extend(&args);
        self.scope = scope;
        self.fill(turn, inside, &state[1..], depth);
        self.scope = around;
        let one = self.splat(turn, Element::S32, &[], 1);
        let next = self.op(turn, Op::Binary(Binary::Add), &[args[0], one], (Element::S32, &[]));
        self.program.bodies[turn].results.insert(0, next);
        let results: Vec<Value> = state.iter().map(|value| self.like(*value)).collect();
        self.node(body, Op::While { condition, body: turn }, &state, results.clone());
        pool.extend(results);
    }

    /// Fills `body` with operations on `pool`, and has it return values like `results`.
    fn fill(&mut self, body: usize, mut pool: Vec<Value>, results: &[Value], depth: usize) {
        for _ in 0..1 + self.random.below(6) {
            self.add(body, &mut pool, depth);
        }
        let last = |value: &Value| {
            let alike = pool.iter().rev().filter(|other| self.program.values[**other] == self.program.values[*value]);
            alike.copied().collect::<Vec<_>>()
        };
        let alike: Vec<Vec<Value>> = results.iter().map(last).collect();
        self.program.bodies[body].results =
            alike.iter().map(|alike| alike[self.random.below(alike.len().min(3))]).collect();
    }
}

#[test]
fn programs_compute_the_same_on_a_device_as_by_definition() {
    for seed in 1..=400 {
        let mut maker = Maker::new(seed);
        let mut pool = Vec::new();
        for _ in 0..3 {
            let rank = maker.random.below(4);
            let dims: Vec<u64> = (0..rank).map(|_| [1, 2, 3, 4, 5, 8, 17][maker.random.below(7)]).collect();
            let element = maker.random.one(&[Element::S32, Element::S32, Element::U8, Element::F32]);
            pool.push(maker.param(element, &dims));
        }
        for _ in 0..4 + seed as usize % 20 {
            maker.add(0, &mut pool, 2);
        }
        let count = 1 + maker.random.below(4);
        let mut results: Vec<Value> = (0..count).map(|_| maker.random.one(&pool)).collect();
        results.extend(pool.last());
        // Whichever results can take an argument's memory may.
        for param in 0..3 {
            let bytes = maker.shape(pool[param]).bytes();
            let free = (0..results.len()).find(|nth| {
                let taken = maker.program.functions[0].params.iter().any(|param| param.alias == Some(*nth));
                !taken && maker.shape(results[*nth]).bytes() == bytes
            });
            maker.program.functions[0].params[param].alias = free;
        }
        let program = maker.returns(&results);
        let (device, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want, "seed {seed}: {program:#?}\n{:#?}", device.steps);
    }
}

/// Each device does its own part of a random program between arguments and results that are split in any way.
#[test]
fn programs_compute_the_same_on_several_devices_as_by_definition() {
    let (mut exchanges, mut looped) = (0, 0);
    for seed in 1..=600 {
        let mut maker = Maker::new(seed);
        maker.program.partitions = 4;
        // How a tensor of the local extents `dims` is split, and its own.
        let split = |maker: &mut Maker, dims: &[u64]| {
            let axes: [&[Axis]; 4] = [&[X], &[Y], &[X, Y], &[Y, X]];
            let mut whole = dims.to_vec();
            if dims.is_empty() || maker.random.below(3) == 0 {
                return (split_along(dims.len(), 0, &[]), whole);
            }
            let (dim, axes) = (maker.random.below(dims.len()), maker.random.one(&axes));
            whole[dim] <<= axes.len();
            (split_along(dims.len(), dim, axes), whole)
        };
        let (mut params, mut inputs, mut local) = (Vec::new(), Vec::new(), Vec::new());
        for nth in 0..3 {
            let rank = maker.random.below(4);
            let dims: Vec<u64> = (0..rank).map(|_| [1, 2, 3, 4, 8, 17][maker.random.below(6)]).collect();
            let element = maker.random.one(&[Element::S32, Element::U8, Element::F32]);
            let (sharding, whole) = split(&mut maker, &dims);
            params.push(maker.param(element, &whole));
            local.push(maker.value(element, &dims));
            // It is said of the argument too, or only of that; or each device has all of it, and takes its part.
            maker.program.functions[0].params[nth].sharding = match maker.random.below(3) {
                0 => Some(sharding.clone()),
                1 => Some(split_along(rank, 0, &[])),
                _ => None,
            };
            inputs.push(sharding);
        }
        let body = maker.body(&local);
        maker.scope = vec![vec![0, 1, 2, 3]];
        let mut pool = maker.program.bodies[body].args.clone();
        let device = maker.op(body, Op::PartitionId, &[], (Element::U32, &[]));
        pool.push(maker.op(body, Op::Convert, &[device], (Element::S32, &[])));
        for _ in 0..4 + seed as usize % 16 {
            maker.add(body, &mut pool, 2);
        }
        let mut results: Vec<Value> = (0..3).map(|_| maker.random.one(&pool)).collect();
        results.extend(pool.last());
        maker.program.bodies[body].results.clone_from(&results);
        let (mut outputs, mut wholes) = (Vec::new(), Vec::new());
        for result in results {
            let shape = maker.shape(result);
            let (sharding, whole) = split(&mut maker, &shape.dims);
            outputs.push(sharding);
            wholes.push(maker.value(shape.element, &whole));
        }
        maker.node(0, Op::Manual { body, inputs, outputs, manual: vec![X, Y] }, &params, wholes.clone());
        for param in 0..3 {
            let bytes = maker.shape(params[param]).bytes();
            let free = wholes.iter().enumerate().find(|(nth, value)| {
                let taken = maker.program.functions[0].params.iter().any(|param| param.alias == Some(*nth));
                !taken && maker.shape(**value).bytes() == bytes
            });
            maker.program.functions[0].params[param].alias = free.map(|(nth, _)| nth);
        }
        let program = maker.returns(&wholes);
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want, "seed {seed}: {program:#?}\n{:#?}", compiled.steps);
        let is_exchange = |step: &Step| matches!(step.action, Action::Exchange(..));
        let outside = compiled.steps.iter().filter(|step| is_exchange(step)).count();
        exchanges += outside;
        looped += count(&compiled.steps, &is_exchange) - outside;
    }
    // They are no test if nothing they compute is of use.
    assert!(exchanges > 600 && looped > 40, "{exchanges} {looped}");
}

/// Every pair of floats of a type is in the order of their bits: those with a sign from the last down, then the others from
/// zero up. One type has no sign.
#[test]
fn small_floats_have_their_places() {
    use Element::{F4E2M1FN, F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E8M0FNU};
    for element in [F4E2M1FN, F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E8M0FNU] {
        let bytes: Vec<u8> = (0..=u8::MAX).take(1 << element.width()).collect();
        let count = bytes.len() as u64;
        let mut maker = Maker::new(1);
        let all = maker.op(0, Op::Constant(Literal { bytes: bytes.clone(), splat: false }), &[], (element, &[count]));
        let [a, b] = [0, 1].map(|dim| maker.op(0, Op::Broadcast { dims: vec![dim] }, &[all], (element, &[count, count])));
        let before = maker.op(0, Op::Order(Compare::Lt), &[a, b], (Element::Pred, &[count, count]));
        let program = maker.returns(&[before]);
        let (_, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{element}");
        let signed = if element == F8E8M0FNU { bytes.len() } else { bytes.len() / 2 };
        let order: Vec<u8> = bytes[signed..].iter().rev().chain(&bytes[..signed]).copied().collect();
        let place = |bits: usize| order.iter().position(|other| usize::from(*other) == bits);
        for (nth, before) in want[0][0].iter().enumerate() {
            let (a, b) = (nth / bytes.len(), nth % bytes.len());
            assert_eq!(*before != 0, place(a) < place(b), "{element} {a:#x} {b:#x}");
        }
    }
}

/// Small floats convert to and from others as the reference has them: each of a type to floats of 32 bits, to integers, to
/// the other type and back, and floats of 32 and 64 bits and integers that round to one, are halfway between two, are too
/// large or too small for any, or are no number. One of 64 bits that is a little past halfway is not rounded twice.
/// (Floats of 16 bits are left out: a device makes every one of those that is no number alike, as the reference does
/// not.)
#[test]
fn small_floats_convert_as_their_bits_say() {
    let floats = [
        0.0, -0.0, 1.0, -3.3, 0.1, 448.0, 463.9, 464.0, 480.0, 1e9, 57344.0, 61439.0, 61440.0, 2f64.powi(-9),
        2f64.powi(-10), 1.5 * 2f64.powi(-10), 2f64.powi(-16), 2f64.powi(-17), 2f64.powi(-6), 1e-8, 1e-40,
        1.0625, 1.0625 + 2f64.powi(-40), f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN,
    ];
    let integers = [0, 1, -7, 17, 448, 449, 100_000, i64::from(i32::MIN), i64::from(i32::MAX), i64::MAX];
    for (small, other) in [(Element::F8E4M3FN, Element::F8E5M2), (Element::F8E5M2, Element::F8E4M3FN)] {
        let mut maker = Maker::new(1);
        let all = maker.op(0, Op::Iota { dim: 0 }, &[], (Element::U8, &[256]));
        let all = maker.op(0, Op::Bitcast, &[all], (small, &[256]));
        let mut found = [Element::F32, Element::S32, other]
            .map(|element| maker.op(0, Op::Convert, &[all], (element, &[256])))
            .to_vec();
        found.push(maker.op(0, Op::Convert, &[found[0]], (small, &[256])));
        for element in [Element::F32, Element::F64] {
            let mut bytes = vec![0; element.bytes() * floats.len()];
            for (val, bytes) in floats.iter().zip(bytes.chunks_exact_mut(element.bytes())) {
                Number::Float(*val).write(element, bytes);
            }
            let count = floats.len() as u64;
            let given = maker.op(0, Op::Constant(Literal { bytes, splat: false }), &[], (element, &[count]));
            found.push(maker.op(0, Op::Convert, &[given], (small, &[count])));
        }
        for element in [Element::S32, Element::S64] {
            let mut bytes = vec![0; element.bytes() * integers.len()];
            for (val, bytes) in integers.iter().zip(bytes.chunks_exact_mut(element.bytes())) {
                Number::Int(*val).write(element, bytes);
            }
            let count = integers.len() as u64;
            let given = maker.op(0, Op::Constant(Literal { bytes, splat: false }), &[], (element, &[count]));
            found.push(maker.op(0, Op::Convert, &[given], (small, &[count])));
        }
        let program = maker.returns(&found);
        let (_, found, want) = both(&program, &mut maker.random);
        for (nth, (found, want)) in found[0].iter().zip(&want[0]).enumerate() {
            let size = program.values[program.bodies[0].results[nth]].element.bytes();
            let apart: Vec<_> = (found.chunks(size).zip(want.chunks(size)).enumerate())
                .filter(|(_, (found, want))| found != want)
                .take(8)
                .collect();
            assert!(apart.is_empty(), "{small}, result {nth}: (element, (found, wanted)) {apart:x?}");
        }
    }
}

/// Unpack every pair, perform arithmetic, and repack in the order used by block-scaled weights.
/// The second input includes ties whose neighbours have different spacing, and a value just past a tie.
#[test]
fn fp4_pairs_convert_in_both_directions() {
    let module = r#"
        "builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<256xui8>, tensor<8xf64>) ->
            (tensor<512xbf16>, tensor<256xui8>, tensor<8xf4E2M1FN>)}> ({
            ^bb0(%packed: tensor<256xui8>, %x: tensor<8xf64>):
            %pairs = "stablehlo.bitcast_convert"(%packed) : (tensor<256xui8>) -> tensor<256x2xf4E2M1FN>
            %flat = "stablehlo.reshape"(%pairs) : (tensor<256x2xf4E2M1FN>) -> tensor<512xf4E2M1FN>
            %wide = "stablehlo.convert"(%flat) : (tensor<512xf4E2M1FN>) -> tensor<512xbf16>
            %back = "stablehlo.convert"(%wide) : (tensor<512xbf16>) -> tensor<512xf4E2M1FN>
            %neg = "stablehlo.negate"(%back) : (tensor<512xf4E2M1FN>) -> tensor<512xf4E2M1FN>
            %two = "stablehlo.reshape"(%neg) : (tensor<512xf4E2M1FN>) -> tensor<256x2xf4E2M1FN>
            %bytes = "stablehlo.bitcast_convert"(%two) : (tensor<256x2xf4E2M1FN>) -> tensor<256xui8>
            %rounded = "stablehlo.convert"(%x) : (tensor<8xf64>) -> tensor<8xf4E2M1FN>
            "func.return"(%wide, %bytes, %rounded) : (tensor<512xbf16>, tensor<256xui8>, tensor<8xf4E2M1FN>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
    let program = Program::read(module.as_bytes()).expect("a program");
    let bytes: Vec<u8> = (0..=255).collect();
    let magnitudes = [0f32, 0.5, 1., 1.5, 2., 3., 4., 6.];
    let wide: Vec<u8> = bytes.iter().flat_map(|&pair| [pair & 15, pair >> 4]).flat_map(|code| {
        let x = magnitudes[usize::from(code & 7)];
        let x = if code & 8 == 0 { x } else { -x };
        ((x.to_bits() >> 16) as u16).to_le_bytes()
    }).collect();
    let values = [0.25f64, 0.75, 1.25, 1.25 + 2f64.powi(-40), -1.75, 3.5, 5., -9.];
    let inputs = vec![vec![bytes.clone(), values.into_iter().flat_map(f64::to_le_bytes).collect()]];
    let expected = vec![wide, bytes.iter().map(|byte| byte ^ 0x88).collect(), vec![0, 2, 2, 3, 12, 6, 6, 15]];
    let h100 = DeviceTarget { sm_major: 9, ..B200 };
    for device in [h100, B200] {
        let (_, actual, defined) = compare_runs(&program, device, true, |_| inputs.clone());
        assert_eq!(defined[0], expected);
        assert_eq!(actual, defined, "{device:?}");
    }
}

/// The bytes of floats below zero, taken for integers, are in the memory of the floats and in another order.
#[test]
fn what_devices_reduce_is_of_the_type_that_they_reduce_it_as() {
    let mut maker = Maker::new(1);
    maker.program.partitions = 4;
    let (param, whole) = (maker.param(Element::F32, &[8]), maker.value(Element::S32, &[8]));
    let own = maker.value(Element::F32, &[2]);
    let body = maker.body(&[own]);
    let own = maker.program.bodies[body].args[0];
    let bits = maker.op(body, Op::Bitcast, &[own], (Element::S32, &[2]));
    let all = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: vec![vec![0, 1, 2, 3]] };
    let most = maker.op(body, Op::Exchange(all), &[bits], (Element::S32, &[2]));
    maker.program.bodies[body].results = vec![most];
    let split = vec![split_along(1, 0, &[X, Y])];
    maker.node(0, Op::Manual { body, inputs: split.clone(), outputs: split, manual: vec![X, Y] }, &[param], vec![whole]);
    let program = maker.returns(&[whole]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want, "{:#?}", compiled.steps);
}

/// Small sums are sent together, whatever is computed of them in between; one that needs another's result is not, nor
/// what is combined in another way or is too large to be worth it.
#[test]
fn small_exchanges_that_do_not_need_each_other_are_one() {
    for (size, calls) in [(4, 3), (4 << 20, 4)] {
        let mut maker = Maker::new(1);
        maker.program.partitions = 4;
        let of = (Element::S32, &[size][..]);
        let (param, whole) = (maker.param(Element::S32, &[4 * size]), [0; 4].map(|_| maker.value(Element::S32, &[4 * size])));
        let own = maker.value(Element::S32, &[size]);
        let body = maker.body(&[own]);
        let x = maker.program.bodies[body].args[0];
        let all = |by| Op::Exchange(Exchange { kind: Kind::AllReduce(by), groups: vec![vec![0, 1, 2, 3]] });
        let sum = maker.op(body, all(Binary::Add), &[x], of);
        let twice = maker.op(body, Op::Binary(Binary::Add), &[sum, sum], of);
        let most = maker.op(body, all(Binary::Maximum), &[x], of);
        let square = maker.op(body, Op::Binary(Binary::Multiply), &[x, x], of);
        let squares = maker.op(body, all(Binary::Add), &[square], of);
        let needs = maker.op(body, Op::Binary(Binary::Xor), &[twice, x], of);
        let last = maker.op(body, all(Binary::Add), &[needs], of);
        maker.program.bodies[body].results = vec![twice, most, squares, last];
        let split = |count| vec![split_along(1, 0, &[X, Y]); count];
        maker.node(0, Op::Manual { body, inputs: split(1), outputs: split(4), manual: vec![X, Y] }, &[param], whole.to_vec());
        let mut program = maker.returns(&whole);
        program.functions[0].results = split(4).into_iter().map(Some).collect();
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{:#?}", compiled.steps);
        assert_eq!(count(&compiled.steps, &|step| matches!(step.action, Action::Exchange(..))), calls);
    }
}

/// How often a loop turns, by the number that a device has in its row.
#[derive(Clone, Copy, Debug)]
enum Limit {
    /// Once more than its number.
    Own,
    /// As often as the one of the row that turns most.
    Agreed,
    /// Twice, but for a step that is one more than its number.
    Step,
    /// Once, which takes floats to work out.
    Float,
    /// Once, by a sum of numbers that differ.
    Sum,
}

/// Two devices of each row meet once in a loop, in its first turn.
fn meeting(limit_by: Limit) -> Program {
    let mut maker = Maker::new(1);
    maker.program.partitions = 4;
    let scalar = (Element::S32, &[][..]);
    let pairs = |by| Op::Exchange(Exchange { kind: Kind::AllReduce(by), groups: vec![vec![0, 1], vec![2, 3]] });
    let param = maker.param(Element::S32, &[]);
    let body = maker.body(&[param]);
    let first = maker.program.bodies[body].args[0];
    let device = maker.op(body, Op::PartitionId, &[], (Element::U32, &[]));
    let device = maker.op(body, Op::Convert, &[device], scalar);
    let [none, one, two] = [0, 1, 2].map(|val| maker.splat(body, Element::S32, &[], val));
    let row = maker.op(body, Op::Binary(Binary::And), &[device, one], scalar);
    let next = maker.op(body, Op::Binary(Binary::Add), &[row, one], scalar);
    let (limit, step) = match limit_by {
        Limit::Own => (next, one),
        Limit::Agreed => (maker.op(body, pairs(Binary::Maximum), &[next], scalar), one),
        Limit::Step => (two, next),
        Limit::Float => {
            let floats = (Element::F32, &[][..]);
            let (row, none) = (maker.op(body, Op::Convert, &[row], floats), maker.splat(body, Element::F32, &[], 0));
            let none = maker.op(body, Op::Binary(Binary::Multiply), &[row, none], floats);
            let none = maker.op(body, Op::Convert, &[none], scalar);
            (maker.op(body, Op::Binary(Binary::Add), &[none, one], scalar), one)
        }
        Limit::Sum => {
            let rows = maker.op(body, Op::Broadcast { dims: Vec::new() }, &[row], (Element::S32, &[2]));
            let signs = [1i32, -1].iter().flat_map(|sign| sign.to_le_bytes()).collect();
            let signs = Op::Constant(Literal { bytes: signs, splat: false });
            let signs = maker.op(body, signs, &[], (Element::S32, &[2]));
            let apart = maker.op(body, Op::Binary(Binary::Multiply), &[rows, signs], (Element::S32, &[2]));
            (maker.reduce(body, apart, &[0], Binary::Add, 1), one)
        }
    };
    let state = [none, first];
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let at = maker.program.bodies[condition].args[0];
    let more = maker.op(condition, Op::Compare(Compare::Lt), &[at, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![more];
    let [at, val] = [0, 1].map(|nth| maker.program.bodies[turn].args[nth]);
    let is_first = maker.op(turn, Op::Compare(Compare::Eq), &[at, none], (Element::Pred, &[]));
    let (alone, together) = (maker.body(&[]), maker.body(&[]));
    let next = maker.op(alone, Op::Binary(Binary::Add), &[val, one], scalar);
    maker.program.bodies[alone].results = vec![next];
    let sum = maker.op(together, pairs(Binary::Add), &[val], scalar);
    maker.program.bodies[together].results = vec![sum];
    let val = maker.op(turn, Op::Case { bodies: vec![alone, together] }, &[is_first], scalar);
    let at = maker.op(turn, Op::Binary(Binary::Add), &[at, step], scalar);
    maker.program.bodies[turn].results = vec![at, val];
    let ended = [0, 1].map(|_| maker.value(Element::S32, &[]));
    maker.node(body, Op::While { condition, body: turn }, &state, ended.to_vec());
    let own = maker.op(body, Op::Reshape, &[ended[1]], (Element::S32, &[1]));
    maker.program.bodies[body].results = vec![own];
    let whole = maker.value(Element::S32, &[4]);
    let (inputs, outputs) = (vec![split_along(0, 0, &[])], vec![split_along(1, 0, &[X, Y])]);
    maker.node(0, Op::Manual { body, inputs, outputs, manual: vec![X, Y] }, &[param], vec![whole]);
    let mut program = maker.returns(&[whole]);
    program.functions[0].results = vec![Some(split_along(1, 0, &[X, Y]))];
    program
}

/// That each device comes to an exchange as often as those it meets there is no sign that they go the same way.
#[test]
fn conditions_that_may_differ_between_devices_that_meet_are_refused() {
    let options = Options { partitions: 4, ..Options::default() };
    let on = Target { device: Some(B200), devices: (0..4).collect(), ..Target::default() };
    let inputs = vec![vec![21i32.to_le_bytes().to_vec()]; 4];
    let val = |held: Held| held.iter().map(|own| i32::from_le_bytes(own[0][..].try_into().expect("a word"))).collect::<Vec<_>>();
    for (limit, want) in [
        (Limit::Own, [42, 43, 42, 43]),
        (Limit::Agreed, [43, 43, 43, 43]),
        (Limit::Step, [43, 42, 43, 42]),
        (Limit::Float, [42, 42, 42, 42]),
        (Limit::Sum, [42, 42, 42, 42]),
    ] {
        let program = meeting(limit);
        let defined = compile(program.clone(), &options, &Target::default()).expect("a program");
        assert_eq!(val(run(&defined, &inputs)), want);
        match compile(program, &options, &on) {
            Ok(compiled) if matches!(limit, Limit::Agreed) => assert_eq!(val(run(&compiled, &inputs)), want),
            Err(why) if !matches!(limit, Limit::Agreed) => assert_eq!(why.code, crate::Code::Unimplemented),
            other => panic!("{limit:?}: {:?}", other.err()),
        }
    }
}

/// More tensors than a kernel can have are joined by several.
#[test]
fn any_number_of_tensors_is_concatenated() {
    let mut maker = Maker::new(1);
    let params: Vec<Value> = (0..300).map(|_| maker.param(Element::S32, &[2])).collect();
    for count in [254, 255, 300] {
        let all = maker.op(0, Op::Concatenate { dim: 0 }, &params[..count], (Element::S32, &[2 * count as u64]));
        let program = maker.returns(&[all]);
        let (_, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{count}");
    }
}

/// Devices that a program has wait for each other in vain are told so, and those that wait for nobody are not held up.
#[test]
fn devices_do_not_wait_for_what_never_comes() {
    let all = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: vec![vec![0, 1], vec![2, 3]] };
    // Device 0 comes to an exchange that device 1 does not come to.
    let left_out = |peer: &dyn Peers| match peer.own() {
        0 | 2 | 3 => peer.gather(all.group(peer.own()), vec![1]).map(drop),
        _ => Ok(()),
    };
    // Each waits for the next.
    let around = |peer: &dyn Peers| peer.gather(&[peer.own(), (peer.own() + 1) % 4], vec![1]).map(drop);
    // One fails, and says why.
    let fails = |peer: &dyn Peers| match peer.own() {
        3 => Err(Error::exhausted("no memory")),
        _ => peer.gather(all.group(peer.own()), vec![1]).map(drop),
    };
    for (each, code) in [
        (&left_out as &(dyn Fn(&dyn Peers) -> Result<(), Error> + Sync), crate::Code::InvalidArgument),
        (&around, crate::Code::InvalidArgument),
        (&fails, crate::Code::ResourceExhausted),
    ] {
        let ended = Room::run(vec![(); 4], |peer, ()| each(&peer));
        assert_eq!(ended.expect_err("an error").code, code);
    }
}

fn near(found: &Held, want: &Held, compiled: &Compiled) {
    let (found, want) = (&found[0], &want[0]);
    for ((found, want), shape) in found.iter().zip(want).zip(&compiled.results) {
        let numbers = |bytes: &[u8]| -> Vec<f64> {
            bytes.chunks_exact(shape.element.bytes()).map(|bytes| Number::read(shape.element, bytes).float()).collect()
        };
        for (found, want) in numbers(found).into_iter().zip(numbers(want)) {
            assert!(found == want || (found - want).abs() <= 1e-5 * want.abs().max(1.0), "{found} for {want}");
        }
    }
}

#[test]
fn exported_programs_compute_the_same_on_a_device() {
    for name in ["add_one", "consts", "loop", "loss_grad", "mlp", "rnd", "shapes"] {
        let mut program = Program::read(&crate::fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc"))).expect(name);
        // Products of floats of 32 bits as the definition computes them, which TF32 is not near enough to.
        for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
            if let Op::Dot(dot) = &mut node.op {
                dot.tf32 = false;
            }
        }
        let (compiled, found, want) = both(&program, &mut Random(7));
        near(&found, &want, &compiled);
    }
}

/// A fold whose body calls functions, as JAX writes `jnp.where`, computes on a device as by its definition: the largest
/// of each row, and of several at once its largest, its sum scaled to that, and the first column it is in.
#[test]
fn folds_whose_bodies_call_functions_compute_on_a_device() {
    let (x, f, i) = ("tensor<32x16xf32>", "tensor<f32>", "tensor<i32>");
    let (rows, row) = ("(tensor<32xf32>, tensor<32xf32>, tensor<32xi32>)", "tensor<32xf32>");
    let module = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\",
             function_type = ({x}) -> ({row}, tensor<32xf32>, tensor<32xf32>, tensor<32xi32>)}}> ({{
             ^bb0(%x: {x}):
             %low = \"stablehlo.constant\"() <{{value = dense<0xFF800000> : {f}}}> : () -> {f}
             %zero = \"stablehlo.constant\"() <{{value = dense<0.0> : {f}}}> : () -> {f}
             %first = \"stablehlo.constant\"() <{{value = dense<0> : {i}}}> : () -> {i}
             %ones = \"stablehlo.constant\"() <{{value = dense<1.0> : {x}}}> : () -> {x}
             %columns = \"stablehlo.iota\"() <{{iota_dimension = 1 : i64}}> : () -> tensor<32x16xi32>
             %most = \"stablehlo.reduce\"(%x, %low) <{{dimensions = array<i64: 1>}}> ({{
               ^bb0(%a: {f}, %b: {f}):
               %above = \"stablehlo.compare\"(%a, %b) <{{comparison_direction = #stablehlo<comparison_direction GT>}}>
                 : ({f}, {f}) -> tensor<i1>
               %kept = \"func.call\"(%above, %a, %b) <{{callee = @_where}}> : (tensor<i1>, {f}, {f}) -> {f}
               \"stablehlo.return\"(%kept) : ({f}) -> ()
             }}) : ({x}, {f}) -> {row}
             %r:3 = \"stablehlo.reduce\"(%x, %ones, %columns, %low, %zero, %first) <{{dimensions = array<i64: 1>}}> ({{
               ^bb0(%am: {f}, %as: {f}, %ai: {i}, %bm: {f}, %bs: {f}, %bi: {i}):
               %m = \"stablehlo.maximum\"(%am, %bm) : ({f}, {f}) -> {f}
               %da = \"stablehlo.subtract\"(%am, %m) : ({f}, {f}) -> {f}
               %db = \"stablehlo.subtract\"(%bm, %m) : ({f}, {f}) -> {f}
               %ea = \"stablehlo.exponential\"(%da) : ({f}) -> {f}
               %eb = \"stablehlo.exponential\"(%db) : ({f}) -> {f}
               %sa = \"stablehlo.multiply\"(%as, %ea) : ({f}, {f}) -> {f}
               %sb = \"stablehlo.multiply\"(%bs, %eb) : ({f}, {f}) -> {f}
               %s = \"stablehlo.add\"(%sa, %sb) : ({f}, {f}) -> {f}
               %c = \"func.call\"(%am, %bm, %ai, %bi) <{{callee = @pick}}> : ({f}, {f}, {i}, {i}) -> {i}
               \"stablehlo.return\"(%m, %s, %c) : ({f}, {f}, {i}) -> ()
             }}) : ({x}, {x}, tensor<32x16xi32>, {f}, {f}, {i}) -> {rows}
             \"func.return\"(%most, %r#0, %r#1, %r#2) : ({row}, tensor<32xf32>, tensor<32xf32>, tensor<32xi32>) -> ()
           }}) : () -> ()
           \"func.func\"() <{{sym_name = \"_where\", sym_visibility = \"private\",
             function_type = (tensor<i1>, {f}, {f}) -> {f}}}> ({{
             ^bb0(%p: tensor<i1>, %a: {f}, %b: {f}):
             %s = \"stablehlo.select\"(%p, %a, %b) : (tensor<i1>, {f}, {f}) -> {f}
             \"func.return\"(%s) : ({f}) -> ()
           }}) : () -> ()
           \"func.func\"() <{{sym_name = \"pick\", sym_visibility = \"private\",
             function_type = ({f}, {f}, {i}, {i}) -> {i}}}> ({{
             ^bb0(%am: {f}, %bm: {f}, %ai: {i}, %bi: {i}):
             %above = \"stablehlo.compare\"(%am, %bm) <{{comparison_direction = #stablehlo<comparison_direction GT>}}>
               : ({f}, {f}) -> tensor<i1>
             %level = \"stablehlo.compare\"(%am, %bm) <{{comparison_direction = #stablehlo<comparison_direction EQ>}}>
               : ({f}, {f}) -> tensor<i1>
             %lower = \"stablehlo.minimum\"(%ai, %bi) : ({i}, {i}) -> {i}
             %tied = \"func.call\"(%level, %lower, %bi) <{{callee = @_where_i}}> : (tensor<i1>, {i}, {i}) -> {i}
             %c = \"stablehlo.select\"(%above, %ai, %tied) : (tensor<i1>, {i}, {i}) -> {i}
             \"func.return\"(%c) : ({i}) -> ()
           }}) : () -> ()
           \"func.func\"() <{{sym_name = \"_where_i\", sym_visibility = \"private\",
             function_type = (tensor<i1>, {i}, {i}) -> {i}}}> ({{
             ^bb0(%p: tensor<i1>, %a: {i}, %b: {i}):
             %s = \"stablehlo.select\"(%p, %a, %b) : (tensor<i1>, {i}, {i}) -> {i}
             \"func.return\"(%s) : ({i}) -> ()
           }}) : () -> ()
         }}) : () -> ()"
    );
    let program = Program::read(module.as_bytes()).expect("a program");
    let (compiled, found, want) = both(&program, &mut Random(3));
    near(&found, &want, &compiled);
}

/// What a scan offloads for the way back is in the host's memory, which the device's leaves out: the program computes on a
/// device what it computes there where it is kept on the device, with fewer of the device's bytes.
#[test]
fn what_a_program_offloads_is_in_the_hosts_memory() {
    let mut program = Program::read(&crate::fixtures::read("offload.1.27.3.mixed.mlirbc")).expect("offload");
    // Products of floats of 32 bits as the definition computes them, which TF32 is not near enough to.
    for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
        if let Op::Dot(dot) = &mut node.op {
            dot.tf32 = false;
        }
    }
    let (offloaded, found, _) = both(&program, &mut Random(5));
    // What each of 4 turns keeps, 8×16 floats.
    let hosted = offloaded.tensors.iter().filter(|tensor| tensor.space == Space::PinnedHost);
    assert_eq!(hosted.map(|tensor| tensor.shape.dims.clone()).collect::<Vec<_>>(), [vec![4, 8, 16]]);
    for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
        if let Op::Place(_) = node.op {
            node.op = Op::Same;
        }
    }
    let (kept, on_device, _) = both(&program, &mut Random(5));
    near(&found, &on_device, &kept);
    assert!(offloaded.bytes() < kept.bytes(), "{} {}", offloaded.bytes(), kept.bytes());
    // Writing out a scan can turn the stores into a chain of updates or forward
    // each device slice directly to its producer, eliminating the `[4, 8, 16]`
    // device stack. The offloaded `[4, 8, 16]` pinned backing stays outside the
    // device workspace, while non-constant device temporaries stay inside it.
    for (compiled, on_host) in [(&offloaded, 1), (&kept, 0)] {
        let plan = crate::plan::of(compiled);
        let temps = plan.tensors.iter().enumerate().filter(|&(i, t)| {
            t.storage == i
                && t.used.is_some()
                && t.kind == "temporary"
                && t.bytes > 0
                && compiled.tensors[i].constant.is_none()
        });
        assert_eq!(
            temps
                .clone()
                .filter(|(_, t)| t.memory_space == Space::PinnedHost && t.shape == [4, 8, 16])
                .count(),
            on_host,
        );
        assert_eq!(temps.clone().filter(|(_, t)| t.memory_space == Space::PinnedHost).count(), on_host);
        if on_host == 0 {
            assert_eq!(temps.clone().filter(|(_, t)| t.shape == [4, 8, 16]).count(), 0);
        }
        assert!(temps.clone().any(|(_, t)| t.in_workspace && t.shape == [8, 16]));
        for (_, t) in temps {
            assert_eq!(t.in_workspace, t.memory_space == Space::Device);
        }
    }
}

/// What is offloaded to the host is placed on the device again before anything computes with it.
#[test]
fn nothing_computes_with_what_is_in_the_hosts_memory() {
    let mut maker = Maker::new(1);
    let x = maker.param(Element::F32, &[8, 16]);
    let away = maker.op(0, Op::Place(Space::PinnedHost), &[x], (Element::F32, &[8, 16]));
    let found = maker.op(0, Op::Unary(Unary::Tanh), &[away], (Element::F32, &[8, 16]));
    let program = maker.returns(&[found]);
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let refused = compile(program, &Options::default(), &on).expect_err("a refusal");
    assert_eq!(refused.code, crate::Code::Unimplemented, "{}", refused.message);
}

/// What nothing here computes is refused only where it would run: in the definition of a composite a kernel takes,
/// which never runs, it is no matter; where that composite is written out, as with no device, it is refused by name.
#[test]
fn what_nothing_computes_is_refused_only_where_it_runs() {
    let (a, b, c) = ("tensor<128x64xbf16>", "tensor<64x128xbf16>", "tensor<128x128xbf16>");
    let module = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({a}, {b}) -> {c}}}> ({{
             ^bb0(%x: {a}, %y: {b}):
             %r = \"stablehlo.composite\"(%x, %y) <{{composite_attributes = {{b_layout = \"kn\"}},
               decomposition = @product, name = \"rime.gemm\", version = 1 : i32}}> : ({a}, {b}) -> {c}
             \"func.return\"(%r) : ({c}) -> ()
           }}) : () -> ()
           \"func.func\"() <{{sym_name = \"product\", function_type = ({a}, {b}) -> {c}, sym_visibility = \"private\"}}> ({{
             ^bb0(%x: {a}, %y: {b}):
             %n = \"stablehlo.custom_call\"(%x) <{{call_target_name = \"nobody_knows\"}}> : ({a}) -> {a}
             %r = \"stablehlo.dot_general\"(%n, %y) <{{dot_dimension_numbers = #stablehlo.dot<
               lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}}> : ({a}, {b}) -> {c}
             \"func.return\"(%r) : ({c}) -> ()
           }}) : () -> ()
         }}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
    );
    let program = Program::read(module.as_bytes()).expect("a program");
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(program.clone(), &Options::default(), &on).expect("a program whose composite a kernel takes");
    assert!(compiled.steps.iter().any(|step| matches!(&step.action, Action::Launch(kernel) if kernel.name == "rime.gemm")));
    let refused = compile(program, &Options::default(), &Target::default()).expect_err("a refusal");
    assert_eq!(refused.code, crate::Code::Unimplemented, "{}", refused.message);
    assert!(refused.message.contains("stablehlo.custom_call to nobody_knows"), "{}", refused.message);
}

/// A page pool's rows written as a server's batched step writes keys, in the pool it takes over: under vmap the write is a
/// scatter over a batch of one, between transposes that only move that axis of size 1, which leave every element where
/// it was and so copy nothing.
#[test]
fn a_pool_written_between_transposes_of_an_axis_of_one_is_written_in_place() {
    let (pool, wide, upright) = ("tensor<2x33x16x32xf32>", "tensor<2x1x33x16x32xf32>", "tensor<1x2x33x16x32xf32>");
    let (places, rows) = ("tensor<1x3x1x2xi32>", "tensor<1x2x3x1x32xf32>");
    let module = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({pool}, {places}, {rows}) -> {pool},
                              arg_attrs = [{{tf.aliasing_output = 0 : i32}}, {{}}, {{}}]}}> ({{
             ^bb0(%pool: {pool}, %at: {places}, %rows: {rows}):
             %wide = \"stablehlo.reshape\"(%pool) : ({pool}) -> {wide}
             %upright = \"stablehlo.transpose\"(%wide) <{{permutation = array<i64: 1, 0, 2, 3, 4>}}> : ({wide}) -> {upright}
             %written = \"stablehlo.scatter\"(%upright, %at, %rows) <{{scatter_dimension_numbers = #stablehlo.scatter<
               update_window_dims = [1, 4], inserted_window_dims = [2, 3], input_batching_dims = [0],
               scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [2, 3], index_vector_dim = 3>}}> ({{
               ^bb0(%old: tensor<f32>, %new: tensor<f32>):
               \"stablehlo.return\"(%new) : (tensor<f32>) -> ()
             }}) : ({upright}, {places}, {rows}) -> {upright}
             %back = \"stablehlo.transpose\"(%written) <{{permutation = array<i64: 1, 0, 2, 3, 4>}}> : ({upright}) -> {wide}
             %result = \"stablehlo.reshape\"(%back) : ({wide}) -> {pool}
             \"func.return\"(%result) : ({pool}) -> ()
           }}) : () -> ()
         }}) : () -> ()"
    );
    let program = Program::read(module.as_bytes()).expect("a program");
    let (compiled, found, want) = both(&program, &mut Random(9));
    assert!(found == want);
    assert_eq!(compiled.aliases, [Some(0), None, None]);
    // Of the pool's bytes, none more than the rows and their places.
    assert!(compiled.workspace < 2 * 33 * 16 * 32 * 4, "{}", compiled.workspace);
}

/// What constants alone make is made before the program runs, and an operation alike to one before it is that one: a
/// program that computes the start of two updates twice, each of constants that add up, launches as many kernels as one
/// that computes it once of their sum, and both compute as by their definition.
#[test]
fn what_constants_make_and_what_is_computed_again_cost_no_launches() {
    let program = |once: bool| {
        let mut maker = Maker::new(1);
        let [x, y] = [0; 2].map(|_| maker.param(Element::F32, &[8, 16]));
        let (row, at) = (maker.param(Element::F32, &[1, 16]), maker.param(Element::S32, &[]));
        let scalar = (Element::S32, &[][..]);
        let start = |maker: &mut Maker| {
            let seven = if once {
                maker.splat(0, Element::S32, &[], 7)
            } else {
                let [three, four] = [3, 4].map(|val| maker.splat(0, Element::S32, &[], val));
                maker.op(0, Op::Binary(Binary::Add), &[three, four], scalar)
            };
            maker.op(0, Op::Binary(Binary::Add), &[at, seven], scalar)
        };
        let first = start(&mut maker);
        let second = if once { first } else { start(&mut maker) };
        let zero = maker.splat(0, Element::S32, &[], 0);
        let [a, b] = [(x, first), (y, second)]
            .map(|(into, at)| maker.op(0, Op::DynamicUpdateSlice, &[into, row, at, zero], (Element::F32, &[8, 16])));
        maker.returns(&[a, b])
    };
    let launches = |once: bool| {
        let (compiled, found, want) = both(&program(once), &mut Random(4));
        assert!(found == want);
        count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_)))
    };
    assert_eq!(launches(false), launches(true));
}

/// What a few instructions compute of a row's numbers, that two loops ask for at every element of theirs, is computed in
/// both: the program launches as many kernels as one handed it, and computes as by its definition.
#[test]
fn what_costs_a_few_instructions_is_computed_in_each_loop_that_asks_for_it() {
    let program = |given: bool| {
        let mut maker = Maker::new(1);
        let (x, s) = (maker.param(Element::F32, &[8, 16]), maker.param(Element::F32, &[8]));
        let scaled = if given {
            s
        } else {
            let two = maker.splat(0, Element::F32, &[8], 2);
            let doubled = maker.op(0, Op::Binary(Binary::Multiply), &[s, two], (Element::F32, &[8]));
            maker.op(0, Op::Binary(Binary::Add), &[doubled, s], (Element::F32, &[8]))
        };
        let wide = maker.op(0, Op::Broadcast { dims: vec![0] }, &[scaled], (Element::F32, &[8, 16]));
        let added = maker.op(0, Op::Binary(Binary::Add), &[x, wide], (Element::F32, &[8, 16]));
        let product = maker.op(0, Op::Binary(Binary::Multiply), &[x, wide], (Element::F32, &[8, 16]));
        let sums = maker.reduce(0, product, &[1], Binary::Add, 0);
        maker.returns(&[added, sums])
    };
    let launches = |given: bool| {
        let (compiled, found, want) = both(&program(given), &mut Random(6));
        near(&found, &want, &compiled);
        count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_)))
    };
    assert_eq!(launches(false), launches(true));
}

/// Loops that wait for nothing of each other are one kernel, launched once, whatever their shapes: a program with one
/// more such loop launches as many kernels as without it.
#[test]
fn loops_that_wait_for_nothing_of_each_other_are_launched_together() {
    let launches = |more: bool| {
        let mut maker = Maker::new(1);
        let (x, y) = (maker.param(Element::F32, &[8, 16]), maker.param(Element::F32, &[5]));
        let a = maker.op(0, Op::Unary(Unary::Tanh), &[x], (Element::F32, &[8, 16]));
        let sums = maker.reduce(0, a, &[1], Binary::Add, 0);
        let b = maker.op(0, Op::Unary(Unary::Exp), &[y], (Element::F32, &[5]));
        let program = if more { maker.returns(&[a, sums, b]) } else { maker.returns(&[a, sums]) };
        let (compiled, found, want) = both(&program, &mut Random(2));
        near(&found, &want, &compiled);
        count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_)))
    };
    assert_eq!(launches(true), launches(false));
}

/// What a program holds of memory is said step by step: the stack that a scan's turns write a row each of is its loop's,
/// what a tensor holds was made where the program's locations say, with the names `checkpoint_name` gave it, and each
/// tensor is used between its first and last step. The bytes an executable is serialized as say the same.
#[test]
fn a_plan_says_where_each_tensor_was_made_and_which_a_scan_stacks() {
    let (rows, row, int) = ("tensor<4x8xf32>", "tensor<1x8xf32>", "tensor<i32>");
    let module = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({rows}) -> {rows}}}> ({{
             ^bb0(%xs: {rows}):
             %kept = \"stablehlo.tanh\"(%xs) {{mhlo.frontend_attributes = {{checkpoint_name.0.kept = \"\"}}}}
               : ({rows}) -> {rows} loc(#loc1)
             %zero = \"stablehlo.constant\"() <{{value = dense<0.0> : {rows}}}> : () -> {rows}
             %first = \"stablehlo.constant\"() <{{value = dense<0> : {int}}}> : () -> {int}
             %r:2 = \"stablehlo.while\"(%first, %zero) ({{
               ^bb0(%i: {int}, %ys: {rows}):
               %four = \"stablehlo.constant\"() <{{value = dense<4> : {int}}}> : () -> {int}
               %go = \"stablehlo.compare\"(%i, %four) <{{comparison_direction = #stablehlo<comparison_direction LT>}}>
                 : ({int}, {int}) -> tensor<i1>
               \"stablehlo.return\"(%go) : (tensor<i1>) -> ()
             }}, {{
               ^bb0(%i: {int}, %ys: {rows}):
               %c0 = \"stablehlo.constant\"() <{{value = dense<0> : {int}}}> : () -> {int}
               %one = \"stablehlo.dynamic_slice\"(%kept, %i, %c0) <{{slice_sizes = array<i64: 1, 8>}}>
                 : ({rows}, {int}, {int}) -> {row}
               %sine = \"stablehlo.sine\"(%one) : ({row}) -> {row}
               %next = \"stablehlo.dynamic_update_slice\"(%ys, %sine, %i, %c0) : ({rows}, {row}, {int}, {int}) -> {rows}
               %step = \"stablehlo.constant\"() <{{value = dense<1> : {int}}}> : () -> {int}
               %j = \"stablehlo.add\"(%i, %step) : ({int}, {int}) -> {int}
               \"stablehlo.return\"(%j, %next) : ({int}, {rows}) -> ()
             }}) : ({int}, {rows}) -> ({int}, {rows})
             %out = \"stablehlo.negate\"(%r#1) : ({rows}) -> {rows} loc(#loc2)
             \"func.return\"(%out) : ({rows}) -> ()
           }}) : () -> ()
         }}) : () -> ()
         #loc1 = loc(\"jit(scan)/tanh\"(\"scan.py\":12:3))
         #loc2 = loc(callsite(\"jit(scan)/negate\" at \"scan.py\":20:1))"
    );
    let program = Program::read(module.as_bytes()).expect("a program");
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(program, &Options::default(), &on).expect("a program");
    let plan = crate::plan::of(&compiled);
    let named = |name: &str| {
        let found = plan.tensors.iter().find(|held| held.origin.name.as_deref() == Some(name));
        found.unwrap_or_else(|| panic!("{name} in {}", crate::plan::json(&plan)))
    };
    let kept = named("jit(scan)/tanh");
    let kept_where = (kept.origin.names.clone(), kept.origin.source.clone());
    assert_eq!(kept_where, (vec!["kept".to_owned()], Some(("scan.py".into(), 12))));
    let out = named("jit(scan)/negate");
    assert_eq!((out.kind, out.number), ("output", Some(0)));
    let [looped] = &plan.loops[..] else { panic!("one loop: {:?}", plan.loops) };
    assert_eq!((plan.steps[looped.start].kind, plan.steps[looped.end].kind), ("loop_start", "loop_end"));
    let [stack] = looped.stacked[..] else { panic!("one stack: {looped:?}") };
    let row = plan.steps[looped.start + 1..looped.end].iter().find(|step| step.writes.contains(&stack)).unwrap();
    assert!(row.fills.contains(&stack) && !row.data_reads.contains(&stack));
    assert!(plan.steps[looped.start].data_reads.is_empty());
    assert!(plan.steps[looped.end + 1..].iter().any(|step| step.data_reads.contains(&stack)));
    assert!(plan.tensors[stack].in_workspace && !out.in_workspace);
    let [span] = &looped.stack_lifetimes[..] else { panic!("one stack version") };
    assert_eq!(span.first, looped.start);
    assert!(span.last > looped.end);
    for (nth, held) in plan.tensors.iter().enumerate() {
        let Some((first, last)) = held.used else { continue };
        let uses = |step: &crate::plan::Said| step.reads.contains(&nth) || step.writes.contains(&nth);
        let touched = |i| uses(&plan.steps[i]) || plan.loops.iter().any(|l| {
            (i == l.start || i == l.end) && (uses(&plan.steps[l.start]) || uses(&plan.steps[l.end]))
        });
        assert!(touched(first) && touched(last) && first <= last, "{nth}: {held:?}");
        assert!(plan.steps.iter().enumerate().all(|(i, step)| !uses(step) || (first..=last).contains(&i)));
    }
    let bytes = crate::serial::write(&compiled, (&[], &[]), &[0], Some(&B200)).expect("its bytes");
    assert_eq!(crate::plan::of_serialized(&bytes).expect("typed plan"), plan);
    assert_eq!(
        crate::plan::decode_report(&crate::plan::encode_report(&plan)).expect("decoded report"),
        plan
    );
    assert_eq!(crate::plan::plan(&bytes).expect("a plan"), crate::plan::json(&plan));
    // IFRT's delimited metadata includes a computation name (field 7).
    // The payload starts exactly after it, even when its length needs
    // more than one byte and the embedded name contains zeroes.
    let mut wrapped = vec![0x85, 1, 8, 1, 58, 0x80, 1];
    wrapped.extend([0; 128]);
    wrapped.extend_from_slice(&bytes);
    assert_eq!(crate::plan::plan(&wrapped).unwrap(), crate::plan::json(&plan));
    wrapped[0] -= 1;
    assert!(crate::plan::plan(&wrapped).is_err());
}

/// Updates in place of tensors that neither of them reads are one kernel: a program that writes a row of two pools it
/// takes over launches as many kernels as one that writes a row of one.
#[test]
fn updates_of_what_the_other_does_not_read_are_launched_together() {
    let launches = |both_pools: Option<bool>| {
        let (pool, row, int) = ("tensor<8x16xf32>", "tensor<1x16xf32>", "tensor<i32>");
        let second = match both_pools {
            Some(true) => "%b2",
            Some(false) => "%b",
            // A loop that reads the pool before it is written, which the update then waits for.
            None => "%old",
        };
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({pool}, {pool}, {int}, {row}, {row}) -> ({pool}, {pool}),
                                  arg_attrs = [{{tf.aliasing_output = 0 : i32}}, {{tf.aliasing_output = 1 : i32}}, {{}}, {{}}, {{}}]}}> ({{
                 ^bb0(%a: {pool}, %b: {pool}, %i: {int}, %ra: {row}, %rb: {row}):
                 %z = \"stablehlo.constant\"() <{{value = dense<0> : {int}}}> : () -> {int}
                 %old = \"stablehlo.negate\"(%a) : ({pool}) -> {pool}
                 %a2 = \"stablehlo.dynamic_update_slice\"(%a, %ra, %i, %z) : ({pool}, {row}, {int}, {int}) -> {pool}
                 %b2 = \"stablehlo.dynamic_update_slice\"(%b, %rb, %i, %z) : ({pool}, {row}, {int}, {int}) -> {pool}
                 \"func.return\"(%a2, {second}) : ({pool}, {pool}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        let program = Program::read(module.as_bytes()).expect("a program");
        let (compiled, found, want) = both(&program, &mut Random(4));
        assert!(found == want);
        count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_)))
    };
    assert_eq!(launches(Some(true)), launches(Some(false)));
    launches(None);
}

/// Two tensors side by side, as rotary embeddings turn halves of a row, are computed where they are asked for: the
/// halves of a row swapped and what is made of them are one launch.
#[test]
fn two_tensors_side_by_side_are_put_together_where_they_are_read() {
    let mut maker = Maker::new(1);
    let x = maker.param(Element::F32, &[8, 32]);
    let half = |maker: &mut Maker, from: u64| {
        maker.op(0, Op::Slice { start: vec![0, from], stride: vec![1, 1] }, &[x], (Element::F32, &[8, 16]))
    };
    let (low, high) = (half(&mut maker, 0), half(&mut maker, 16));
    let turned = maker.op(0, Op::Concatenate { dim: 1 }, &[high, low], (Element::F32, &[8, 32]));
    let y = maker.op(0, Op::Unary(Unary::Tanh), &[turned], (Element::F32, &[8, 32]));
    let program = maker.returns(&[y]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_))), 1);
    near(&found, &want, &compiled);
}

/// A short prefix sum, as JAX's sums over a window of all before each are of turns that each add the turn before shifted,
/// is one launch: each turn is computed again wherever the next asks for it.
#[test]
fn a_short_prefix_sum_is_one_launch() {
    let mut maker = Maker::new(1);
    let x = maker.param(Element::S32, &[16]);
    let zero = maker.splat(0, Element::S32, &[], 0);
    let mut sums = x;
    for done in [1u64, 2, 4, 8] {
        let kept = maker.op(0, Op::Slice { start: vec![0], stride: vec![1] }, &[sums], (Element::S32, &[16 - done]));
        let shifted = Op::Pad { low: vec![done as i64], interior: vec![0] };
        let shifted = maker.op(0, shifted, &[kept, zero], (Element::S32, &[16]));
        sums = maker.op(0, Op::Binary(Binary::Add), &[sums, shifted], (Element::S32, &[16]));
    }
    let program = maker.returns(&[sums]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_))), 1);
    assert!(found == want);
}

/// How many steps `is` true of, in loops and out of them.
fn count(steps: &[Step], is: &dyn Fn(&Step) -> bool) -> usize {
    let inside = |step: &Step| if let Action::Loop { steps, .. } = &step.action { count(steps, is) } else { 0 };
    steps.iter().map(|step| usize::from(is(step)) + inside(step)).sum()
}

#[test]
fn operations_on_the_same_elements_are_one_kernel() {
    let mut maker = Maker::new(1);
    let (x, scale) = (maker.param(Element::F32, &[40, 7]), maker.param(Element::F32, &[7]));
    let of = (Element::F32, &[40, 7][..]);
    let mut value = x;
    for _ in 0..50 {
        let scale = maker.op(0, Op::Broadcast { dims: vec![1] }, &[scale], of);
        let product = maker.op(0, Op::Binary(Binary::Multiply), &[value, scale], of);
        value = maker.op(0, Op::Unary(Unary::Tanh), &[product], of);
    }
    let program = maker.returns(&[value]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(compiled.steps.len(), 1);
    near(&found, &want, &compiled);
}

/// Folds of a few thousand turns are shared by the threads of a warp, and longer ones are folded in pieces first.
#[test]
fn long_reductions_and_products_are_folded_in_pieces() {
    let mut maker = Maker::new(2);
    let x = maker.param(Element::S32, &[3, 70, 41]);
    let long = maker.param(Element::S32, &[90, 1000]);
    let y = maker.param(Element::Bf16, &[2, 40000]);
    let all = maker.reduce(0, long, &[0, 1], Binary::Add, 0);
    let some = maker.reduce(0, x, &[2, 1], Binary::Add, 0);
    let dot = Dot { batch: vec![(0, 0)], contract: vec![(1, 1)], ..Dot::default() };
    let dot = maker.op(0, Op::Dot(dot), &[y, y], (Element::Bf16, &[2]));
    let program = maker.returns(&[all, some, dot]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    // A kernel sums what another wrote of pieces of the same sum.
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    let pieces: BTreeSet<usize> = compiled.steps.iter().filter(launched).flat_map(|step| step.writes.clone()).collect();
    assert!(compiled.steps.iter().filter(launched).any(|step| step.reads.iter().any(|tensor| pieces.contains(tensor))));
    assert_eq!(found[0][..2], want[0][..2]);
    // The definition rounds every sum to 16 bits, so it is no measure of this.
    assert_eq!(found[0][2].len(), 4);
}

/// A long fold of a few rows, as a sampler's over a vocabulary, is folded first in a piece for each warp the device holds,
/// so that all of its threads read at once: pieces of a thousand turns a thread had most of the device wait.
#[test]
fn a_long_fold_of_few_rows_is_shared_by_all_the_threads_of_the_device() {
    let mut maker = Maker::new(2);
    let x = maker.param(Element::F32, &[4, 40000]);
    let sums = maker.reduce(0, x, &[1], Binary::Add, 0);
    let program = maker.returns(&[sums]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    let first = compiled.steps.iter().find(launched).expect("a launch");
    let pieces: usize = first.writes.iter().map(|tensor| compiled.tensors[*tensor].shape.count()).sum();
    let warps = B200.sm_count as usize * 2048 / 32;
    assert!(pieces >= warps, "{pieces} pieces, for {warps} warps");
    near(&found, &want, &compiled);

    // A 32K vocabulary reduction (`[16, 32768]`) on a 132-SM H100 must also split to saturate
    // idle SMs instead of leaving 16 warps on 2 SMs, while `[1, 4096]` stays one unsplit launch.
    let h100_target = Target::cuda_offline("h100:1", &[]).expect("h100:1");
    let h100 = h100_target.device.expect("h100 device");
    let mut m32k = Maker::new(3);
    let logits = m32k.param(Element::F32, &[16, 32768]);
    let maxes = m32k.reduce(0, logits, &[1], Binary::Maximum, i64::from(i32::MIN));
    let prog32k = m32k.returns(&[maxes]);
    let (c32k, f32k, w32k) = both_on(&prog32k, &mut m32k.random, h100);
    let first32k = c32k.steps.iter().find(launched).expect("32k split first launch");
    let pieces32k: usize = first32k.writes.iter().map(|tensor| c32k.tensors[*tensor].shape.count()).sum();
    assert!(pieces32k >= 16 * 128, "expected [16, 32768] H100 fold to split widely, got {pieces32k} partials");
    near(&f32k, &w32k, &c32k);

    let mut m4k = Maker::new(4);
    let row4k = m4k.param(Element::F32, &[1, 4096]);
    let sum4k = m4k.reduce(0, row4k, &[1], Binary::Add, 0);
    let prog4k = m4k.returns(&[sum4k]);
    let c4k = compile(prog4k, &Options::default(), &h100_target).expect("4k compile");
    assert_eq!(c4k.steps.iter().filter(launched).count(), 1, "[1, 4096] fold must stay 1 launch");
}

/// A norm of each head that the queries' heads and the keys' each scale by is folded in each of the two loops that ask
/// for its elements of their own: the norms and the heads scaled by them are one launch.
#[test]
fn a_norm_of_each_head_is_folded_in_each_loop_that_asks_for_its_heads() {
    let mut maker = Maker::new(5);
    let x = maker.param(Element::F32, &[16, 40, 128]);
    let squares = maker.op(0, Op::Binary(Binary::Multiply), &[x, x], (Element::F32, &[16, 40, 128]));
    let sums = maker.reduce(0, squares, &[2], Binary::Add, 0);
    let one = maker.splat(0, Element::F32, &[16, 40], 1);
    let norms = maker.op(0, Op::Binary(Binary::Add), &[sums, one], (Element::F32, &[16, 40]));
    let norms = maker.op(0, Op::Unary(Unary::Rsqrt), &[norms], (Element::F32, &[16, 40]));
    let heads = |maker: &mut Maker, first: u64, count: u64| {
        let slice = |maker: &mut Maker, of: Value, dims: &[u64]| {
            let start = [0, first, 0][..dims.len()].to_vec();
            maker.op(0, Op::Slice { start, stride: vec![1; dims.len()] }, &[of], (Element::F32, dims))
        };
        let x = slice(maker, x, &[16, count, 128]);
        let norms = slice(maker, norms, &[16, count]);
        let norms = maker.op(0, Op::Broadcast { dims: vec![0, 1] }, &[norms], (Element::F32, &[16, count, 128]));
        maker.op(0, Op::Binary(Binary::Multiply), &[x, norms], (Element::F32, &[16, count, 128]))
    };
    let (queries, keys) = (heads(&mut maker, 0, 32), heads(&mut maker, 32, 8));
    let program = maker.returns(&[queries, keys]);
    let (compiled, found, want) = both_on(&program, &mut maker.random, DeviceTarget { sm_count: 148, ..B200 });
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    near(&found, &want, &compiled);
}

/// Small loops that each need all of the one before them, as a sum, what is left of each element less it, and the sum of
/// those, are phases of one launch.
#[test]
fn a_chain_of_small_loops_is_one_launch() {
    let mut maker = Maker::new(7);
    let x = maker.param(Element::S32, &[16]);
    let sum = maker.reduce(0, x, &[0], Binary::Add, 0);
    let wide = maker.op(0, Op::Broadcast { dims: Vec::new() }, &[sum], (Element::S32, &[16]));
    let left = maker.op(0, Op::Binary(Binary::Subtract), &[x, wide], (Element::S32, &[16]));
    let again = maker.reduce(0, left, &[0], Binary::Maximum, i64::from(i32::MIN));
    let program = maker.returns(&[left, again]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    assert!(found == want);
}

/// Folds of few turns that the threads of a warp would share, each row's sum of a few hundred and each sum's place among
/// the others, are each folded by a thread alone where that makes them phases of one launch: the launch they save is
/// worth more than the turns that a warp would.
#[test]
fn short_folds_are_folded_alone_as_phases_of_one_launch() {
    let mut maker = Maker::new(13);
    let x = maker.param(Element::S32, &[64, 512]);
    let sums = maker.reduce(0, x, &[1], Binary::Add, 0);
    let mine = maker.op(0, Op::Broadcast { dims: vec![0] }, &[sums], (Element::S32, &[64, 64]));
    let other = maker.op(0, Op::Broadcast { dims: vec![1] }, &[sums], (Element::S32, &[64, 64]));
    let below = maker.op(0, Op::Compare(Compare::Lt), &[other, mine], (Element::Pred, &[64, 64]));
    let below = maker.op(0, Op::Convert, &[below], (Element::S32, &[64, 64]));
    let places = maker.reduce(0, below, &[1], Binary::Add, 0);
    let program = maker.returns(&[places]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    assert!(found == want);
}

/// Each row's sum, of a few rows, added to each of the row's elements: the warp that shares a row's fold goes over the
/// row after it several columns at a time, their loads first, and each element comes out as one at a time makes it,
/// rows of more columns than that and of fewer alike.
#[test]
fn a_rows_sum_is_added_to_each_of_its_elements_several_at_a_time() {
    for columns in [300, 129, 64] {
        let mut maker = Maker::new(19);
        let x = maker.param(Element::S32, &[4, columns]);
        let sums = maker.reduce(0, x, &[1], Binary::Add, 0);
        let each = maker.op(0, Op::Broadcast { dims: vec![0] }, &[sums], (Element::S32, &[4, columns]));
        let shifted = maker.op(0, Op::Binary(Binary::Add), &[x, each], (Element::S32, &[4, columns]));
        let program = maker.returns(&[shifted]);
        let (compiled, found, want) = both(&program, &mut maker.random);
        let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
        assert_eq!(compiled.steps.iter().filter(launched).count(), 1, "{columns} columns");
        assert!(found == want, "{columns} columns");
    }
}

/// A row against a matrix whose columns lie side by side, as a decoder's one row against its weights, is folded a
/// column a thread, threads side by side reading columns side by side, in pieces of the matrix's rows where those are
/// many; its sums are as one at a time makes them, of a short matrix and of one folded in pieces. So too where what is
/// made of the sums, as a residual added to them, is in the launch that folds them.
#[test]
fn a_row_against_columns_side_by_side_is_folded_a_column_a_thread() {
    for (depth, columns, added) in [(64, 512, false), (4096, 512, false), (64, 32, true), (4096, 32, true)] {
        let mut maker = Maker::new(23);
        let x = maker.param(Element::S32, &[1, depth]);
        let w = maker.param(Element::S32, &[depth, columns]);
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let mut y = maker.op(0, Op::Dot(dot), &[x, w], (Element::S32, &[1, columns]));
        if added {
            let residual = maker.param(Element::S32, &[1, columns]);
            y = maker.op(0, Op::Binary(Binary::Add), &[y, residual], (Element::S32, &[1, columns]));
        }
        let program = maker.returns(&[y]);
        let (_, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{depth} rows of {columns}");
    }
}

/// On a full processor array a vector of columns per thread could shrink a long partial sum to two blocks.
/// Both the streaming product and the sum of its parts have work for every SM.
#[test]
fn a_split_projection_keeps_the_device_busy_through_its_merge() {
    let device = DeviceTarget { sm_major: 9, sm_count: 132, ..B200 };
    let target = Target { device: Some(device), devices: vec![0], ..Target::default() };
    for (depth, columns) in [(4096, 4096), (4096, 6144), (4096, 8192), (12288, 4096)] {
        let mut maker = Maker::new(23);
        let x = maker.param(Element::Bf16, &[1, depth]);
        let w = maker.param(Element::Bf16, &[depth, columns]);
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let y = maker.op(0, Op::Dot(dot), &[x, w], (Element::Bf16, &[1, columns]));
        let compiled = compile(maker.returns(&[y]), &Options::default(), &target).unwrap();
        let launches: Vec<_> = compiled.steps.iter().filter_map(|step| match &step.action {
            Action::Launch(kernel) => Some(kernel.launches.iter()),
            _ => None,
        }).flatten().collect();
        assert!(!launches.is_empty());
        for launch in launches {
            let bound = launch.code.abi.eval_launch(launch.code.target, &launch.args, &launch.rets, &[], None).unwrap();
            let blocks = bound.grid().into_iter().product::<u32>();
            assert!(blocks >= device.sm_count, "{depth} x {columns}: {blocks} blocks for {:?}", launch.args);
        }
    }
}

/// A cold projection much larger than L2 must cover the pinned bandwidth-delay product.
/// The launched grid should remain within one split of the first whole wave count
/// meeting that bound. Rounding a split's depth may leave one shorter piece.
#[test]
fn streaming_columns_keep_a_full_window_in_flight() {
    use rime_facts::{bounds::SkuBounds, catalog::pinned_facts_for};
    for (major, minor, sku, k, n, batches) in [
        (9, 0, "h100", 4096, 24576, None),
        (9, 0, "h200", 4096, 24576, None),
        (9, 0, "h100", 4097, 24578, None),
        (9, 0, "h100", 1024, 65536, Some(1)),
        (9, 0, "h100", 4096, 24578, Some(2)),
        (10, 0, "b200", 4096, 24576, None),
        (10, 3, "b300", 4096, 24576, None),
    ] {
        let mut device = DeviceTarget { sm_major: major, sm_minor: minor, ..B200 };
        let sm = device.to_target_sm().unwrap();
        let part = pinned_facts_for(sku).unwrap();
        let caps = SkuBounds::from_facts(part).unwrap();
        device.sm_count = caps.sms;
        device.l2_bytes = part.l2_bytes.unwrap() as u64;
        let target = Target { device: Some(device), model: sku.into(), devices: vec![0], ..Target::default() };
        let mut maker = Maker::new(22);
        let steps = batches.unwrap_or(1) * n;
        let y = if let Some(b) = batches {
            let w = maker.param(Element::Bf16, &[b, k, n]);
            maker.reduce(0, w, &[1], Binary::Add, 0)
        } else {
            let w = maker.param(Element::Bf16, &[k, n]);
            let x = maker.param(Element::Bf16, &[1, k]);
            let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
            maker.op(0, Op::Dot(dot), &[x, w], (Element::Bf16, &[1, n]))
        };
        let plan = compile(maker.returns(&[y]), &Options::default(), &target).unwrap();
        let [product, merge] = &plan.steps[..] else { panic!("a split product") };
        let grid = |step: &Step| {
            let Action::Launch(kernel) = &step.action else { panic!("a kernel") };
            let launch = &kernel.launches[0];
            let abi = &launch.code.abi;
            let bound = abi.eval_launch(launch.code.target, &launch.args, &launch.rets, &[], None).unwrap();
            u64::from(bound.grid()[0]) * u64::from(abi.required_block[0])
        };
        let parallel = loops::LoopTarget::new(&device, Some(sku)).unwrap().parallelism();
        let selected = parallel.stream_grid(Buffer { ty: Ty::Bf16, count: k * steps }, n).unwrap();
        let partials = plan.tensors[product.writes[0]].shape.count() as u64;
        let active = partials / selected.lanes;
        assert_eq!(grid(product), active.next_multiple_of(BLOCK));
        let required = selected.threads;
        let rate = caps.dram.unwrap().capacity.rate;
        let covers = |threads: u64, bytes: u64| u128::from(threads) * u128::from(bytes) * rate.cycles
            >= u128::from(part.dram_latency.unwrap()) * rate.units;
        let flight = selected.lanes * 2 * selected.requests;
        assert!(covers(active, flight));
        assert!(required <= parallel.resident && !covers(required - BLOCK * u64::from(caps.sms), flight));
        assert!(!covers(parallel.resident, flight / 2));
        assert!((required..required + steps / selected.lanes).contains(&active), "{sm:?} {active} vs {required}");
        assert_eq!(grid(merge), steps.next_multiple_of(BLOCK));
    }
}

/// A folding grid of full vectors can occupy a smaller part of the same architecture while leaving
/// SMs idle on the larger one, whereas a non-folding loop always vectorizes regardless of processor
/// count. The emitted launch must agree with the thread count used by fusion on each.
#[test]
fn column_vectors_use_the_devices_own_processor_count() {
    let count = 1 << 20;
    let out = Buffer { ty: Ty::F32, count };
    let input = Buffer { ty: Ty::F32, count: 2 * count };
    let folding = Part {
        dims: vec![count],
        nodes: vec![
            loops::Node::Const(Ty::F32, 0),
            loops::Node::Held(0),
            loops::Node::Load { input: 0, at: Index::ravel(&[Index::dim(1), Index::dim(0)], &[2, count]) },
            loops::Node::Binary(loops::Binary::Add, 1, 2),
        ],
        fold: Some(loops::Fold::alone(vec![2], vec![0], vec![3])),
        stores: vec![Store::new(0, Index::dim(0), 1)],
    };
    let fold_op = Loops { inputs: vec![input], outputs: vec![out], parts: vec![folding], in_place: Vec::new(), scalars: Vec::new() };
    let grid_threads = |op: &Loops, sm_count| {
        let target = DeviceTarget { sm_major: 9, sm_count, ..B200 };
        let launch = loops::compile_loops(op, &target).unwrap();
        let abi = &launch.kernel.formal_abi;
        let device = launch.kernel.module.target_sm;
        let run = abi.eval_launch(device, &launch.args, &launch.rets, &[], None).unwrap();
        let threads = u64::from(run.grid()[0]) * u64::from(abi.required_block[0]);
        let parallel = Parallelism::of(&loops::facts(&target).unwrap()).unwrap();
        assert_eq!(threads, op.steps(parallel).unwrap());
        threads
    };
    assert!(grid_threads(&fold_op, 114) < grid_threads(&fold_op, 132));

    // A non-folding loop below `device.resident` (such as a 256-row decode layout loop of
    // 1,572,864 bf16 elements on a 132-SM H100) still walks in 16-byte vectors.
    let layout_count = 1_572_864;
    let layout_buf = Buffer { ty: Ty::Bf16, count: layout_count };
    let plain = Part {
        dims: vec![layout_count],
        nodes: vec![loops::Node::Load { input: 0, at: Index::dim(0) }, loops::Node::Unary(loops::Unary::Abs, 0)],
        fold: None,
        stores: vec![Store::new(0, Index::dim(0), 1)],
    };
    let plain_op = Loops { inputs: vec![layout_buf], outputs: vec![layout_buf], parts: vec![plain], in_place: Vec::new(), scalars: Vec::new() };
    assert_eq!(grid_threads(&plain_op, 114), layout_count / 8);
    assert_eq!(grid_threads(&plain_op, 132), layout_count / 8);
}

/// A product whose kernel's blocks leave most of a device's processors idle, as a router's of a few rows into a few
/// experts, is folded in loops over the device, which read it again from L2; one of many tiles is the kernel's, and so
/// is the router's on a device of one processor.
#[test]
fn a_product_of_a_few_blocks_is_folded_in_loops() {
    let on = |device: DeviceTarget, rows: u64, columns: u64, depth: u64| {
        let mut maker = Maker::new(3);
        let (x, w) = (maker.param(Element::Bf16, &[rows, depth]), maker.param(Element::Bf16, &[depth, columns]));
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let y = maker.op(0, Op::Dot(dot), &[x, w], (Element::Bf16, &[rows, columns]));
        maker.program.origins.insert(y, crate::program::Origin {
            name: Some("jit(step)/rematted_computation/router_dot".into()),
            ..Default::default()
        });
        let program = maker.returns(&[y]);
        let (compiled, found, want) = both_on(&program, &mut maker.random, device);
        near(&found, &want, &compiled);
        let cost = crate::plan::cost_analysis(&compiled);
        assert_eq!(cost.hardware_flops, 2.0 * (rows as f64) * (columns as f64) * (depth as f64));
        assert_eq!(
            cost.model_flops,
            Some(0.0),
            "remat dot must preserve provenance whether GEMM or Found::Loops inlines the composite definition"
        );
        let names = compiled.steps.iter().filter_map(|step| match &step.action {
            Action::Launch(kernel) => Some(kernel.name.clone()),
            _ => None,
        });
        names.collect::<BTreeSet<String>>()
    };
    let launched = |rows, columns, depth, processors| on(DeviceTarget { sm_count: processors, ..B200 }, rows, columns, depth);
    let loops = BTreeSet::from(["loops".to_owned()]);
    assert_eq!(launched(32, 16, 1024, 148), loops);
    assert!(!launched(32, 16, 1024, 1).contains("loops"));
    // No tile is of more than 256 rows, nor fits the re-reads of this many in L2.
    assert!(!launched(512, 256, 64, 1).contains("loops"));
    // An A10's and an L4's, of the L2 their drivers say, which rime-facts had no size for.
    for (sm_minor, processors, l2) in [(6, 72, 6 << 20), (9, 58, 48 << 20)] {
        let device = DeviceTarget { sm_major: 8, sm_minor, arch_suffix: ArchSuffix::Base, sm_count: processors, ..B200 };
        assert_eq!(on(DeviceTarget { smem_per_block_optin: 99 * 1024, l2_bytes: l2, ..device }, 32, 16, 1024), loops);
    }
    // `rime.gemm` composite with `explicit` absent or `false` folds identically to a plain dot,
    // while `explicit=true` pins the GEMM kernel instead of folding to loops.
    let b200_148 = DeviceTarget { sm_count: 148, ..B200 };
    for (explicit, expect_loops) in [(None, true), (Some(false), true), (Some(true), false)] {
        let mut maker = Maker::new(3);
        let (x, w) = (maker.param(Element::Bf16, &[32, 1024]), maker.param(Element::Bf16, &[1024, 16]));
        let mut comp = projection(&mut maker, x, w, 32, 16);
        if let Some(flag) = explicit {
            comp.attrs.push(("explicit".into(), crate::program::Setting::Bool(flag)));
        }
        let y = maker.op(0, Op::Composite(comp), &[x, w], (Element::Bf16, &[32, 16]));
        let program = maker.returns(&[y]);
        let (compiled, found, want) = both_on(&program, &mut maker.random, b200_148);
        near(&found, &want, &compiled);
        let expected = if expect_loops { vec!["loops"] } else { vec!["rime.gemm"] };
        assert_eq!(
            launch_names(&compiled),
            expected,
            "explicit={explicit:?} expected {expected:?}, got {:?}",
            launch_names(&compiled)
        );
    }
}

/// A small loops that updates in place what the program is given, at a place that the loops before it found, is a phase
/// after them, as an expert router's places of its rows are written where their counts say: the update is of a copy.
#[test]
fn a_chain_of_small_loops_that_updates_in_place_is_one_launch() {
    let mut maker = Maker::new(7);
    let (x, into) = (maker.param(Element::S32, &[16]), maker.param(Element::S32, &[16]));
    let sum = maker.reduce(0, x, &[0], Binary::Add, 0);
    let row = maker.op(0, Op::Reshape, &[sum], (Element::S32, &[1]));
    let updated = maker.op(0, Op::DynamicUpdateSlice, &[into, row, sum], (Element::S32, &[16]));
    let program = maker.returns(&[sum, updated]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    assert!(found == want);
}

/// Where small loops update in place a constant, as an expert router's places of its rows are written into zeros, the
/// constant is copied in a phase before theirs, of one launch with the loops before them, and not by a copy of its own.
#[test]
fn a_constant_that_small_loops_update_is_copied_in_a_phase_of_theirs() {
    let mut maker = Maker::new(7);
    let x = maker.param(Element::S32, &[16]);
    let zeros = maker.splat(0, Element::S32, &[16], 0);
    let sum = maker.reduce(0, x, &[0], Binary::Add, 0);
    let row = maker.op(0, Op::Reshape, &[sum], (Element::S32, &[1]));
    let updated = maker.op(0, Op::DynamicUpdateSlice, &[zeros, row, sum], (Element::S32, &[16]));
    let program = maker.returns(&[sum, updated]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    let copied = |step: &&Step| matches!(step.action, Action::Copy);
    assert_eq!((compiled.steps.iter().filter(launched).count(), compiled.steps.iter().filter(copied).count()), (1, 0));
    assert!(found == want);
}

/// A product folded in loops, as a router's of a few rows into a few experts is, is folded in the steps of what is made of
/// it, beside what else that launch makes: its scores and the rows the experts take are one launch.
#[test]
fn a_product_in_loops_is_folded_in_what_is_made_of_it() {
    let mut maker = Maker::new(5);
    let (x, w) = (maker.param(Element::F32, &[32, 1, 1024]), maker.param(Element::F32, &[1024, 16]));
    let dot = Dot { batch: Vec::new(), contract: vec![(2, 0)], ..Dot::default() };
    let product = maker.op(0, Op::Dot(dot), &[x, w], (Element::F32, &[32, 1, 16]));
    let half = maker.splat(0, Element::F32, &[32, 1, 16], 2);
    let scores = maker.op(0, Op::Binary(Binary::Divide), &[product, half], (Element::F32, &[32, 1, 16]));
    let scores = maker.op(0, Op::Reshape, &[scores], (Element::F32, &[32, 16]));
    let rows = maker.op(0, Op::Convert, &[x], (Element::Bf16, &[32, 1, 1024]));
    let program = maker.returns(&[scores, rows]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    near(&found, &want, &compiled);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
}

/// A short line, as an expert router's 64 choices are, is sorted in loops of an element a thread, which are phases of a
/// launch with the loops before and after them, and not a sort's launch of its own; alike elements keep their order.
#[test]
fn a_short_line_is_sorted_in_phases_beside_its_neighbors() {
    let mut maker = Maker::new(11);
    let chosen = maker.param(Element::S32, &[32, 2]);
    let flat = maker.op(0, Op::Reshape, &[chosen], (Element::S32, &[64]));
    let few = maker.splat(0, Element::S32, &[64], 15);
    let few = maker.op(0, Op::Binary(Binary::And), &[flat, few], (Element::S32, &[64]));
    let keys = maker.op(0, Op::Convert, &[few], (Element::U16, &[64]));
    let places = maker.op(0, Op::Iota { dim: 0 }, &[], (Element::S32, &[64]));
    let less = maker.body(&[]);
    let args = [Element::U16, Element::U16, Element::S32, Element::S32].map(|element| maker.value(element, &[]));
    let before = maker.op(less, Op::Compare(Compare::Lt), &args[..2], (Element::Pred, &[]));
    (maker.program.bodies[less].args, maker.program.bodies[less].results) = (args.to_vec(), vec![before]);
    let sorted = [keys, places].map(|value| maker.like(value));
    maker.node(0, Op::Sort { dim: 0, body: less }, &[keys, places], sorted.to_vec());
    let one = maker.splat(0, Element::S32, &[64], 1);
    let after = maker.op(0, Op::Binary(Binary::Add), &[sorted[1], one], (Element::S32, &[64]));
    let program = maker.returns(&[sorted[0], after]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = compiled.steps.iter().filter_map(|step| match &step.action {
        Action::Launch(kernel) => Some(kernel.name.as_str()),
        _ => None,
    });
    assert_eq!(launched.collect::<Vec<&str>>(), ["loops"]);
    assert!(found == want);
}

/// A fold whose one asker takes each of its elements once is folded in the asker's own steps, so that it and what is
/// made of it are one launch.
#[test]
fn what_is_made_of_a_fold_is_made_where_it_is_folded() {
    let mut maker = Maker::new(5);
    let x = maker.param(Element::F32, &[16, 300]);
    let sums = maker.reduce(0, x, &[1], Binary::Add, 0);
    let tanh = maker.op(0, Op::Unary(Unary::Tanh), &[sums], (Element::F32, &[16]));
    let wide = maker.op(0, Op::Broadcast { dims: vec![0] }, &[tanh], (Element::F32, &[16, 300]));
    let y = maker.op(0, Op::Binary(Binary::Multiply), &[x, wide], (Element::F32, &[16, 300]));
    let program = maker.returns(&[y]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    assert_eq!(compiled.workspace, 0, "dead intermediate fold output tanh must be elided");
    near(&found, &want, &compiled);
}

/// A row's norm, which each of its elements is divided by, is folded in the loop that divides them, and that loop's
/// threads go over the row again after it: the norm and the row it is of are one launch.
#[test]
fn a_rows_norm_and_what_is_divided_by_it_are_one_launch() {
    let mut maker = Maker::new(5);
    let (x, scale) = (maker.param(Element::F32, &[16, 300]), maker.param(Element::F32, &[300]));
    let of = (Element::F32, &[16, 300][..]);
    let squares = maker.op(0, Op::Binary(Binary::Multiply), &[x, x], of);
    let sums = maker.reduce(0, squares, &[1], Binary::Add, 0);
    let row = (Element::F32, &[16][..]);
    let count = maker.splat(0, Element::F32, &[16], 300);
    let mean = maker.op(0, Op::Binary(Binary::Divide), &[sums, count], row);
    let tiny = maker.splat(0, Element::F32, &[16], 1);
    let mean = maker.op(0, Op::Binary(Binary::Add), &[mean, tiny], row);
    let norm = maker.op(0, Op::Unary(Unary::Rsqrt), &[mean], row);
    let wide = maker.op(0, Op::Broadcast { dims: vec![0] }, &[norm], of);
    let scale = maker.op(0, Op::Broadcast { dims: vec![1] }, &[scale], of);
    let y = maker.op(0, Op::Binary(Binary::Multiply), &[x, wide], of);
    let y = maker.op(0, Op::Binary(Binary::Multiply), &[y, scale], of);
    let program = maker.returns(&[y]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    near(&found, &want, &compiled);
}

fn softmax_program(rows: u64, cols: u64, seed: u64) -> (Program, Random) {
    let mut maker = Maker::new(seed);
    let x = maker.param(Element::F32, &[rows, cols]);
    let of = (Element::F32, &[rows, cols][..]);
    let largest = maker.reduce(0, x, &[1], Binary::Maximum, -1_000_000);
    let largest = maker.op(0, Op::Broadcast { dims: vec![0] }, &[largest], of);
    let less = maker.op(0, Op::Binary(Binary::Subtract), &[x, largest], of);
    let exps = maker.op(0, Op::Unary(Unary::Exp), &[less], of);
    let sums = maker.reduce(0, exps, &[1], Binary::Add, 0);
    let sums = maker.op(0, Op::Broadcast { dims: vec![0] }, &[sums], of);
    let y = maker.op(0, Op::Binary(Binary::Divide), &[exps, sums], of);
    (maker.returns(&[y]), maker.random)
}

/// A softmax over rows: `max -> sum_exp -> div` chains into one multi-stage warp-shared launch
/// with zero intermediate workspace and one HBM pass over the input via `FoldCache`.
#[test]
fn a_softmax_is_two_launches() {
    let (program, mut random) = softmax_program(16, 300, 5);
    let (compiled, found, want) = both(&program, &mut random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    assert_eq!(compiled.workspace, 0);
    near(&found, &want, &compiled);
}

/// Two scans use the same allocation. A full second write starts a new
/// activation. A shorter scan retains the first scan's final row.
#[test]
fn a_stack_changes_owner_only_after_a_complete_overwrite() {
    use crate::program::Origin;
    for (last, width) in [(4, 64), (3, 64), (4, 0)] {
        let mut maker = Maker::new(19);
        let stack = (Element::S32, &[4, width][..]);
        let zero = maker.splat(0, Element::S32, &[], 0);
        let mut bank = maker.splat(0, stack.0, stack.1, 0);
        let mut sums = Vec::new();
        for (name, n) in [("first", 4), ("second", last)] {
            let state = [zero, bank];
            let (condition, turn) = (maker.body(&state), maker.body(&state));
            let at = maker.program.bodies[condition].args[0];
            let bound = maker.splat(condition, Element::S32, &[], n);
            let more = maker.op(condition, Op::Compare(Compare::Lt), &[at, bound], (Element::Pred, &[]));
            maker.program.bodies[condition].results = vec![more];
            let [at, into] = maker.program.bodies[turn].args[..] else { unreachable!() };
            let one = maker.splat(turn, Element::S32, &[], 1);
            let next = maker.op(turn, Op::Binary(Binary::Add), &[at, one], (Element::S32, &[]));
            let row = maker.op(turn, Op::Broadcast { dims: vec![] }, &[next], (Element::S32, &[1, width]));
            maker.program.origins.insert(row, Origin { names: vec![name.into()], ..Origin::default() });
            let filled = maker.op(turn, Op::DynamicUpdateSlice, &[into, row, at, zero], stack);
            maker.program.bodies[turn].results = vec![next, filled];
            bank = maker.like(bank);
            let final_count = maker.like(zero);
            maker.node(0, Op::While { condition, body: turn }, &state, vec![final_count, bank]);
            sums.push(maker.reduce(0, bank, &[0], Binary::Add, 0));
        }
        let program = maker.returns(&sums);
        let (compiled, got, want) = both(&program, &mut maker.random);
        assert_eq!(got, want);
        let plan = crate::plan::of(&compiled);
        let lifetimes: Vec<_> = plan.loops.iter().flat_map(|l| &l.stack_lifetimes).collect();
        if width == 0 {
            assert!(lifetimes.is_empty());
            continue;
        }
        let [a, b] = lifetimes[..] else { panic!("{lifetimes:?}") };
        assert_eq!(a.storage, b.storage);
        assert_eq!(a.origin.names, ["first"]);
        assert_eq!(b.complete, last == 4);
        if b.complete {
            assert!(a.last < b.first);
            assert_eq!(b.origin.names, ["second"]);
        } else {
            assert_eq!((a.first, a.last), (b.first, b.last));
        }
    }
}

/// The stack will be covered eventually, but each intermediate sum
/// still sees the initial contents of all the later rows.
#[test]
fn a_scan_that_observes_its_partial_result_keeps_the_seed() {
    let mut maker = Maker::new(21);
    let rows = [6, 32];
    let seed = maker.splat(0, Element::S32, &rows, 3);
    let zero = maker.splat(0, Element::S32, &[], 0);
    let state = [zero, seed, zero];
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let count = maker.program.bodies[condition].args[0];
    let limit = maker.splat(condition, Element::S32, &[], 6);
    let go = maker.op(condition, Op::Compare(Compare::Lt), &[count, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![go];
    let [at, stack, total] = maker.program.bodies[turn].args[..] else { unreachable!() };
    let part = maker.splat(turn, Element::S32, &[1, 32], 1);
    let after = maker.op(turn, Op::DynamicUpdateSlice, &[stack, part, at, zero], (Element::S32, &rows));
    let sum = maker.reduce(turn, after, &[0, 1], Binary::Add, 0);
    let added = maker.op(turn, Op::Binary(Binary::Add), &[total, sum], (Element::S32, &[]));
    let one = maker.splat(turn, Element::S32, &[], 1);
    let next = maker.op(turn, Op::Binary(Binary::Add), &[at, one], (Element::S32, &[]));
    maker.program.bodies[turn].results = vec![next, after, added];
    let outputs: Vec<_> = state.iter().map(|v| maker.like(*v)).collect();
    maker.node(0, Op::While { condition, body: turn }, &state, outputs.clone());
    let p = maker.returns(&outputs[2..]);
    let (_, actual, expected) = both(&p, &mut maker.random);
    assert_eq!(actual, expected);
    assert_eq!(actual[0][0], (32i32 * (21 + 3 * 15)).to_le_bytes());
}

/// What a scan does: every turn reads a part of one array and stores a part of another, neither of which is copied.
#[test]
fn a_loop_updates_its_state_where_it_is() {
    let mut maker = Maker::new(3);
    let (xs, rows) = (maker.param(Element::F32, &[30, 64]), 30);
    let zero = maker.splat(0, Element::S32, &[], 0);
    let stacked = maker.splat(0, Element::F32, &[rows, 64], 0);
    let sum = maker.splat(0, Element::F32, &[1, 64], 0);
    let state = [zero, sum, stacked, stacked];
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let counter = maker.program.bodies[condition].args[0];
    let limit = maker.splat(condition, Element::S32, &[], rows as i64);
    let pred = maker.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![pred];
    let [counter, sum, stacked, previous] = maker.program.bodies[turn].args[..] else { unreachable!("four states") };
    let start = maker.splat(turn, Element::S32, &[], 0);
    let row = maker.op(turn, Op::DynamicSlice, &[xs, counter, start], (Element::F32, &[1, 64]));
    let next = maker.op(turn, Op::Binary(Binary::Maximum), &[sum, row], (Element::F32, &[1, 64]));
    let stacked = maker.op(turn, Op::DynamicUpdateSlice, &[stacked, next, counter, start], (Element::F32, &[rows, 64]));
    // The first row of the second stack remains zero and must not
    // alias the first stack, whose first row the loop writes.
    let one = maker.splat(turn, Element::S32, &[], 1);
    let count_up = maker.op(turn, Op::Binary(Binary::Add), &[counter, one], (Element::S32, &[]));
    let previous = maker.op(turn, Op::DynamicUpdateSlice, &[previous, sum, count_up, start], (Element::F32, &[rows, 64]));
    maker.program.bodies[turn].results = vec![count_up, next, stacked, previous];
    let results: Vec<Value> = state.iter().map(|value| maker.like(*value)).collect();
    maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
    let program = maker.returns(&results[1..]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want);
    let first = compiled.steps.iter().position(|step| matches!(step.action,
        Action::Loop { until: Until::Count(30), .. })).expect("a loop of 30 turns");
    // Workspace starts poisoned. Only the shifted scan needs any
    // incoming bytes. Its uncovered row must remain zero.
    let before = &compiled.steps[..first];
    let initial = |id| before.iter().any(|step| step.writes.contains(&id));
    assert!(!initial(compiled.outputs[1]));
    assert!(initial(compiled.outputs[2]));
    let large = |step: &Step| step.writes.iter().any(|tensor| compiled.tensors[*tensor].shape.count() > 64);
    assert_eq!(count(&compiled.steps, &|step| matches!(step.action, Action::Copy) && large(step)), 0);

    // When only a reduction of the transformed stack escapes, the
    // pointwise transform needs no second stack, even across a cut.
    let scaled = maker.op(0, Op::Unary(Unary::Negate), &[results[2]], (Element::F32, &[rows, 64]));
    let cut = maker.like(scaled);
    maker.node(0, Op::Barrier, &[scaled], vec![cut]);
    let reduced = maker.reduce(0, cut, &[0], Binary::Minimum, 0);
    let program = maker.returns(&[results[1], results[3], reduced]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want);
    assert!(compiled.workspace < 2 * rows * 64 * 4, "{} bytes of workspace", compiled.workspace);
}

/// A layerwise optimizer slices away a singleton, works with a matrix and puts it back.
/// The slice normalizes negative indices with captured constants, the store with local ones.
#[test]
fn updating_the_layer_just_read_does_not_copy_the_other_layers() {
    for turns in [1, 4] {
        let mut maker = Maker::new(31);
        let ty = Element::S32;
        let bank = maker.param(ty, &[4, 8, 64]);
        maker.program.functions[0].params[0].alias = Some(0);
        let zero = maker.splat(0, ty, &[], 0);
        let size = maker.splat(0, ty, &[], 4);
        let state = [zero, bank];
        let (condition, body) = (maker.body(&state), maker.body(&state));
        let index = maker.program.bodies[condition].args[0];
        let limit = maker.splat(condition, ty, &[], turns);
        let more = maker.op(condition, Op::Compare(Compare::Lt), &[index, limit], (Element::Pred, &[]));
        maker.program.bodies[condition].results = vec![more];
        let [index, stack] = maker.program.bodies[body].args[..] else { unreachable!() };
        let normalized = |maker: &mut Maker, zero, size| {
            let negative = maker.op(body, Op::Compare(Compare::Lt), &[index, zero], (Element::Pred, &[]));
            let wrapped = maker.op(body, Op::Binary(Binary::Add), &[index, size], (ty, &[]));
            maker.op(body, Op::Select, &[negative, wrapped, index], (ty, &[]))
        };
        let from = normalized(&mut maker, zero, size);
        let local = maker.splat(body, ty, &[], 0);
        let rows = maker.splat(body, ty, &[], 4);
        let to = normalized(&mut maker, local, rows);
        let layer = maker.op(body, Op::DynamicSlice, &[stack, from, zero, zero], (ty, &[1, 8, 64]));
        let row = maker.op(body, Op::Reshape, &[layer], (ty, &[8, 64]));
        let row = maker.op(body, Op::Unary(Unary::Negate), &[row], (ty, &[8, 64]));
        let new = maker.op(body, Op::Reshape, &[row], (ty, &[1, 8, 64]));
        let stack = maker.op(body, Op::DynamicUpdateSlice, &[stack, new, to, local, local], (ty, &[4, 8, 64]));
        let one = maker.splat(body, ty, &[], 1);
        let next = maker.op(body, Op::Binary(Binary::Add), &[index, one], (ty, &[]));
        maker.program.bodies[body].results = vec![next, stack];
        let results = state.map(|id| maker.like(id));
        maker.node(0, Op::While { condition, body }, &state, results.to_vec());
        // The last step selects the new optimizer state when every update is committed.
        // The unused old arm must not keep the original bank live across the scan.
        let commit = maker.splat(0, Element::Pred, &[], 1);
        let gate = maker.param(Element::Pred, &[]);
        let proposed = maker.op(0, Op::Select, &[gate, results[1], results[1]], (ty, &[4, 8, 64]));
        let result = maker.op(0, Op::Select, &[commit, proposed, bank], (ty, &[4, 8, 64]));
        let whole = maker.op(0, Op::Reshape, &[result], (ty, &[1, 4, 8, 64]));
        let narrow = maker.op(0, Op::Convert, &[whole], (Element::S16, &[1, 4, 8, 64]));
        let program = maker.returns(&[whole, narrow]);
        let (plan, got, want) = both(&program, &mut maker.random);
        assert_eq!(got, want);
        assert_eq!(plan.outputs[0], plan.inputs[0]);
        let bank_copy = |step: &Step| matches!(step.action, Action::Copy)
            && plan.tensors[step.writes[0]].shape.count() >= 4 * 8 * 64;
        assert_eq!(count(&plan.steps, &bank_copy), 0);
        assert_eq!(plan.steps.iter().any(|step| matches!(step.action, Action::Loop { .. })), turns > 1);
    }
}

/// The rows of an argument that no result takes over, side by side and from a byte any tensor may start at, are read
/// where they are, a view of the argument: no launch copies them. From another byte they are copied.
#[test]
fn rows_side_by_side_of_an_argument_are_read_where_they_are() {
    let rows = |first: u64| {
        let mut maker = Maker::new(5);
        let all = maker.param(Element::F32, &[4096]);
        let slice = Op::Slice { start: vec![first], stride: vec![1] };
        let some = maker.op(0, slice, &[all], (Element::F32, &[1024]));
        let program = maker.returns(&[some]);
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want);
        let launched = count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_)));
        let views: Vec<(usize, u64)> = compiled.tensors.iter().filter_map(|tensor| tensor.within).collect();
        (launched, views, compiled.inputs[0])
    };
    let (launched, views, all) = rows(64);
    assert_eq!((launched, views), (0, vec![(all, 256)]));
    let (launched, views, _) = rows(10);
    assert_eq!((launched, views.len()), (1, 0));
}

/// A product whose depth is long against the few tiles of its result sums it in parts on a Blackwell device, each adding
/// its own into the result as it ends, in whatever order they end; where runs are to agree to the bit, in one part, which
/// adds nothing into memory. A product that asks for parts there is refused, as is a kernel whose sums have no order.
#[test]
fn a_long_product_sums_its_depth_in_one_part_where_runs_are_to_agree() {
    let on = Target { device: Some(DeviceTarget { sm_count: 148, ..B200 }), devices: vec![0], ..Target::default() };
    let mut maker = Maker::new(3);
    let (a, b) = (maker.param(Element::Bf16, &[128, 16384]), maker.param(Element::Bf16, &[16384, 128]));
    let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
    let product = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[128, 128]));
    let program = maker.returns(&[product]);
    let adds = |deterministic| {
        let options = Options { deterministic, ..Options::default() };
        let compiled = compile(program.clone(), &options, &on).expect("a program");
        let launched = compiled.steps.iter().filter_map(|step| match &step.action {
            Action::Launch(kernel) => Some(kernel.launches.iter()),
            _ => None,
        });
        let codes: Vec<_> = launched.flatten().collect();
        assert!(!codes.is_empty(), "deterministic {deterministic}: the product is launched");
        codes.iter().any(|launch| !launch.code.repeatable)
    };
    assert!(!adds(true));

    // `rime.gemm` with explicit `requested_splits = 4` under `deterministic = true` compiles and
    // executes via bit-exact ordered `[S, M, N]` partial planes (2 repeatable launches, zero
    // `Action::Zero` memset, exact ascending plane order `[2^24, 1, -2^24, 1] -> 1.0`), whereas
    // grouped kernels without ordered plane reduction (`rime.grouped_tgmm`) still refuse splits.
    let module_gemm = |attrs: &str| {
        let (a, b, c) = ("tensor<64x256xbf16>", "tensor<256x64xbf16>", "tensor<64x64xf32>");
        format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({a}, {b}) -> {c}}}> ({{
                 ^bb0(%x: {a}, %y: {b}):
                 %r = \"stablehlo.composite\"(%x, %y) <{{composite_attributes = {{{attrs}}},
                   decomposition = @product, name = \"rime.gemm\", version = 1 : i32}}> : ({a}, {b}) -> {c}
                 \"func.return\"(%r) : ({c}) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"product\", function_type = ({a}, {b}) -> {c}, sym_visibility = \"private\"}}> ({{
                 ^bb0(%x: {a}, %y: {b}):
                 %r = \"stablehlo.dot_general\"(%x, %y) <{{dot_dimension_numbers = #stablehlo.dot<
                   lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}}> : ({a}, {b}) -> {c}
                 \"func.return\"(%r) : ({c}) -> ()
               }}) : () -> ()
             }}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
        )
    };
    let det_opts = Options { deterministic: true, ..Options::default() };
    let det_prog = Program::read(
        module_gemm("b_layout = \"kn\", requested_splits = 4 : i64, requested_tile_m = 64 : i64, requested_tile_n = 64 : i64, requested_tile_k = 64 : i64").as_bytes(),
    )
    .expect("program");
    let det_split_gemm = compile(det_prog, &det_opts, &on)
        .expect("deterministic rime.gemm requested_splits=4 must compile via ordered SplitPair");
    let det_launches: Vec<_> = det_split_gemm
        .steps
        .iter()
        .filter_map(|step| match &step.action {
            Action::Launch(kernel) => Some(kernel.launches.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(det_launches.len(), 2, "ordered SplitPair emits sums + finish launches");
    assert!(det_launches.iter().all(|l| l.code.repeatable && l.zeroed_scratch.is_empty()));
    assert_eq!(count(&det_split_gemm.steps, &|s| matches!(s.action, Action::Zero)), 0);
    // Execute on cancellation-sensitive ascending planes `[2^24, 1, -2^24, 1]` across the 4 K-splits.
    let (m, n, k) = (64usize, 64usize, 256usize);
    let mut a_bytes = vec![0u8; m * k * 2];
    let mut b_bytes = vec![0u8; k * n * 2];
    let put_bf16 = |buf: &mut [u8], idx: usize, val: f64| {
        Number::Float(val).write(Element::Bf16, &mut buf[idx * 2..idx * 2 + 2]);
    };
    for r in 0..m {
        put_bf16(&mut a_bytes, r * k, 4096.0);
        put_bf16(&mut a_bytes, r * k + 64, 1.0);
        put_bf16(&mut a_bytes, r * k + 128, -4096.0);
        put_bf16(&mut a_bytes, r * k + 192, 1.0);
    }
    for c in 0..n {
        put_bf16(&mut b_bytes, c, 4096.0);
        put_bf16(&mut b_bytes, 64 * n + c, 1.0);
        put_bf16(&mut b_bytes, 128 * n + c, 4096.0);
        put_bf16(&mut b_bytes, 192 * n + c, 1.0);
    }
    let got = run(&det_split_gemm, &vec![vec![a_bytes, b_bytes]]);
    let want_bits = 1.0f32.to_le_bytes();
    assert_eq!(got[0][0].len(), m * n * 4);
    for (idx, chunk) in got[0][0].as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(*chunk, want_bits, "PJRT ordered split-K cancellation mismatch at {idx}");
    }

    let tgmm_module = "\"builtin.module\"() ({
       \"func.func\"() <{sym_name = \"main\", function_type = (tensor<4096x128xbf16>, tensor<4096x128xbf16>, tensor<2xi32>) -> tensor<1x128x128xf32>}> ({
         ^bb0(%dy: tensor<4096x128xbf16>, %x: tensor<4096x128xbf16>, %offs: tensor<2xi32>):
         %r = \"stablehlo.composite\"(%dy, %x, %offs) <{composite_attributes = {output_dtype = \"f32\", requested_splits = 4 : i64},
           decomposition = @tgmm, name = \"rime.grouped_tgmm\", version = 1 : i32}> : (tensor<4096x128xbf16>, tensor<4096x128xbf16>, tensor<2xi32>) -> tensor<1x128x128xf32>
         \"func.return\"(%r) : (tensor<1x128x128xf32>) -> ()
       }) : () -> ()
       \"func.func\"() <{sym_name = \"tgmm\", function_type = (tensor<4096x128xbf16>, tensor<4096x128xbf16>, tensor<2xi32>) -> tensor<1x128x128xf32>, sym_visibility = \"private\"}> ({
         ^bb0(%dy: tensor<4096x128xbf16>, %x: tensor<4096x128xbf16>, %offs: tensor<2xi32>):
         %z = \"stablehlo.constant\"() <{value = dense<0.0> : tensor<1x128x128xf32>}> : () -> tensor<1x128x128xf32>
         \"func.return\"(%z) : (tensor<1x128x128xf32>) -> ()
       }) : () -> ()
     }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()";
    let parts = compile(Program::read(tgmm_module.as_bytes()).expect("tgmm program"), &det_opts, &on)
        .expect_err("deterministic grouped_tgmm requested_splits=4 must refuse");
    assert_eq!(parts.code, crate::Code::InvalidArgument, "{}", parts.message);
    assert!(parts.message.contains("in 4 parts"), "{}", parts.message);

    // Non-bool `deterministic` on `rime.gemm` must be rejected even under global `deterministic=true`.
    let bad_det = compile(
        Program::read(module_gemm("b_layout = \"kn\", deterministic = 1 : i64").as_bytes())
            .expect("bad det program"),
        &det_opts,
        &on,
    )
    .expect_err("non-bool deterministic attr must fail instead of being overwritten");
    assert_eq!(bad_det.code, crate::Code::InvalidArgument, "{}", bad_det.message);
}

/// Updates of a scatter that go to one place, as an embedding's gradient's rows do, are added as their threads come to
/// them, each into memory; where runs are to agree to the bit, in the order they are given, each place written once: no
/// kernel adds into memory. So too where windows that start apart overlap, where the last update of a place takes it,
/// and where each batch's updates go into its own part of the operand, as a batch of caches' rows are written. What is
/// outside is left out, as it is otherwise. Updates that no order of combining them first can be found for are refused
/// there.
#[test]
fn a_scatters_updates_to_one_place_are_combined_in_one_order_where_runs_are_to_agree() {
    let adds_into_memory = |compiled: &Compiled| {
        let launched = compiled.steps.iter().filter_map(|step| match &step.action {
            Action::Launch(kernel) => Some(kernel.launches.iter().map(|launch| launch.code.ptx.as_str())),
            _ => None,
        });
        launched.flatten().any(|ptx| ptx.contains("red.global"))
    };
    // Rows of an [8, 4] table at six starts; windows of four of a [10] line at three; then the last of each taking it;
    // and three rows of each of two batches into its [4, 3] part of a [2, 4, 3] operand, added or the last taking it.
    let rows = [Along { start: Some(0), at: None, size: 1 }, Along { start: None, at: Some(1), size: 4 }];
    let line = [Along { start: Some(0), at: Some(1), size: 4 }];
    let batch = [
        Along { start: None, at: Some(0), size: 1 },
        Along { start: Some(0), at: None, size: 1 },
        Along { start: None, at: Some(2), size: 3 },
    ];
    let (one, batched) = ([Some(0), None], [Some(0), Some(1), None]);
    // The operand's extents, where each update goes, the starts' extents and the updates' dimensions they are along,
    // the updates' extents, and what they are combined by.
    type Case<'a> = (&'a [u64], &'a [Along], (&'a [u64], &'a [Option<usize>]), &'a [u64], Option<Binary>);
    let origin = [Along { start: None, at: Some(1), size: 4 }];
    let cases: [Case<'_>; 7] = [
        (&[8, 4], &rows, (&[6, 1], &one), &[6, 4], Some(Binary::Add)),
        (&[10], &line, (&[3, 1], &one), &[3, 4], Some(Binary::Add)),
        (&[10], &line, (&[3, 1], &one), &[3, 4], None),
        (&[2, 4, 3], &batch, (&[2, 3, 1], &batched), &[2, 3, 3], Some(Binary::Add)),
        (&[2, 4, 3], &batch, (&[2, 3, 1], &batched), &[2, 3, 3], None),
        (&[4], &origin, (&[3, 0], &one), &[3, 4], Some(Binary::Add)),
        (&[6], &origin, (&[3, 0], &one), &[3, 4], None),
    ];
    for (seed, (dims, to, (places, own), given, by)) in cases.into_iter().enumerate() {
        for deterministic in [false, true] {
            let mut maker = Maker::new(11 + seed as u64);
            let into = maker.param(Element::F32, dims);
            let starts = maker.param(Element::S32, places);
            let updates = maker.param(Element::F32, given);
            let scatter = Scatter { unique: false, to: to.to_vec(), starts: own.to_vec(), by };
            let found = maker.op(0, Op::Scatter(scatter), &[into, starts, updates], (Element::F32, dims));
            let program = maker.returns(&[found]);
            // Each batch writes row 1 twice, with different values in each batch. The other cases include an
            // out-of-bounds window or a window at the origin with no indices at all.
            let indices: &[i32] = match places {
                [2, 3, 1] => &[1, 2, 1, 1, 1, 3],
                [6, 1] => &[2, 2, -1, 8, 3, 2],
                [3, 1] => &[1, 3, 7],
                _ => &[],
            };
            let (compiled, found, want) = compare_runs(&program, B200, deterministic, |compiled| {
                let into = maker.random.tensor(&compiled.tensors[compiled.inputs[0]].shape);
                let starts = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
                let updates = (1..=given.iter().product::<u64>()).flat_map(|x| (x as f32).to_le_bytes()).collect();
                vec![vec![into, starts, updates]]
            });
            assert_eq!(found, want, "{dims:?} {by:?}, deterministic {deterministic}");
            if by.is_some() {
                assert_eq!(adds_into_memory(&compiled), !deterministic, "{dims:?}, deterministic {deterministic}");
            }
        }
    }
    // What each update takes away from what is there comes to another float in another order, and has no one order
    // that its updates could be combined in first.
    let mut maker = Maker::new(14);
    let (into, starts, updates) =
        (maker.param(Element::F32, &[8, 4]), maker.param(Element::S32, &[6, 1]), maker.param(Element::F32, &[6, 4]));
    let scatter = Scatter { unique: false, to: rows.to_vec(), starts: vec![Some(0), None], by: Some(Binary::Subtract) };
    let found = maker.op(0, Op::Scatter(scatter), &[into, starts, updates], (Element::F32, &[8, 4]));
    let program = maker.returns(&[found]);
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let options = Options { deterministic: true, ..Options::default() };
    let refused = compile(program, &options, &on).expect_err("a refusal");
    assert_eq!(refused.code, crate::Code::Unimplemented, "{}", refused.message);
}

/// Disjoint windows may subtract in place. An invalid index clamped onto a valid window
/// must not participate in the read or the subtraction. The last columns test the tail.
#[test]
fn a_unique_scatter_keeps_narrow_updates_and_skips_whole_invalid_windows() {
    for (name, element) in [("bf16", Element::Bf16), ("f32", Element::F32), ("i16", Element::S16)] {
        let table = format!("tensor<8x33x{name}>");
        let rows = format!("tensor<4x33x{name}>");
        let places = "tensor<4x1xi32>";
        let module = format!(r#""builtin.module"() ({{
          "func.func"() <{{sym_name = "main", function_type = ({table}, {places}, {rows}) -> {table},
                           arg_attrs = [{{tf.aliasing_output = 0 : i32}}, {{}}, {{}}]}}> ({{
            ^bb0(%base: {table}, %at: {places}, %updates: {rows}):
            %out = "stablehlo.scatter"(%base, %at, %updates) <{{unique_indices = true,
              scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1],
              inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}}> ({{
              ^bb0(%a: tensor<{name}>, %b: tensor<{name}>):
                %d = "stablehlo.subtract"(%a, %b) : (tensor<{name}>, tensor<{name}>) -> tensor<{name}>
                "stablehlo.return"(%d) : (tensor<{name}>) -> ()
            }}) : ({table}, {places}, {rows}) -> {table}
            "func.return"(%out) : ({table}) -> ()
          }}) : () -> ()
        }}) : () -> ()"#);
        let program = Program::read(module.as_bytes()).unwrap();
        let bytes = |size| (0..size).flat_map(|i| {
            let mut bytes = vec![0; element.bytes()];
            Number::Int(i % 13 - 6).write(element, &mut bytes);
            bytes
        }).collect::<Vec<_>>();
        let indices = [-1i32, 0, 7, 8].into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>();
        for deterministic in [false, true] {
            let (plan, got, want) = compare_runs(&program, B200, deterministic, |_| {
                vec![vec![bytes(8 * 33), indices.clone(), bytes(4 * 33)]]
            });
            assert_eq!(got, want);
            assert_eq!(plan.outputs[0], plan.inputs[0]);
            assert_eq!(plan.workspace, 0);
        }
    }
}

/// A training transaction can update a parameter and its moments together. The old values
/// are used in each other's arithmetic and have to be read before any of the stores.
#[test]
fn pointwise_updates_can_take_several_donations_in_one_launch() {
    let mut maker = Maker::new(61);
    let shape = (Element::S32, &[4096][..]);
    let [a, b, c] = [0, 1, 2].map(|i| {
        let input = maker.param(shape.0, shape.1);
        maker.program.functions[0].params[i].alias = Some(i);
        input
    });
    let updated = [(a, b), (b, c), (c, a)].map(|(x, y)| maker.op(0, Op::Binary(Binary::Subtract), &[x, y], shape));
    let program = maker.returns(&updated);
    let (plan, got, want) = both(&program, &mut maker.random);
    assert_eq!(got, want);
    assert_eq!(plan.inputs, plan.outputs);
    assert_eq!(plan.steps.len(), 1);
}

/// A foreign composite can use nested attributes without a representation in the kernel
/// ABI. Its decomposition reads a dimension of the original input as a constant.
#[test]
fn an_extent_in_a_foreign_composite_is_computed_before_a_shard_is_taken() {
    let module = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["x"=2]>, sym_name = "mesh"}> : () -> ()
      "func.func"() <{sym_name = "main", function_type = (tensor<8x4xf32>) -> tensor<i32>,
                       arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}]}> ({
        ^bb0(%x: tensor<8x4xf32>):
        %out = "stablehlo.composite"(%x) <{name = "other.rows", decomposition = @rows,
             composite_attributes = {precision_config = ["DEFAULT", "DEFAULT"]}}> : (tensor<8x4xf32>) -> tensor<i32>
        "func.return"(%out) : (tensor<i32>) -> ()
      }) : () -> ()
      "func.func"() <{sym_name = "rows", sym_visibility = "private", function_type = (tensor<8x4xf32>) -> tensor<i32>}> ({
        ^bb0(%x: tensor<8x4xf32>):
        %n = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<8x4xf32>) -> tensor<i32>
        "func.return"(%n) : (tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32} : () -> ()"#;
    let program = Program::read(module.as_bytes()).unwrap();
    let (plan, got, _) = both(&program, &mut Random(1));
    assert_eq!(plan.tensors[plan.inputs[0]].shape.dims, [4, 4]);
    assert_eq!(got, vec![vec![8i32.to_le_bytes().to_vec()]; 2]);
}

/// A scatter into an operand of no places along a dimension its updates each go to one place of, as a hybrid decoder's
/// cache of no tokens yet is written, puts every update outside: the result is the operand, with or without runs that
/// are to agree to the bit.
#[test]
fn a_scatter_into_an_operand_of_nothing_is_that_operand() {
    let (into, at, rows) = ("tensor<1x0x4xf32>", "tensor<1x2xi32>", "tensor<1x4xf32>");
    let module = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({into}, {at}, {rows}) -> ({into}, {rows})}}> ({{
             ^bb0(%into: {into}, %at: {at}, %rows: {rows}):
             %written = \"stablehlo.scatter\"(%into, %at, %rows) <{{scatter_dimension_numbers = #stablehlo.scatter<
               update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1],
               index_vector_dim = 1>}}> ({{
               ^bb0(%old: tensor<f32>, %new: tensor<f32>):
               %diff = \"stablehlo.subtract\"(%old, %new) : (tensor<f32>, tensor<f32>) -> tensor<f32>
               \"stablehlo.return\"(%diff) : (tensor<f32>) -> ()
             }}) : ({into}, {at}, {rows}) -> {into}
             %doubled = \"stablehlo.add\"(%rows, %rows) : ({rows}, {rows}) -> {rows}
             \"func.return\"(%written, %doubled) : ({into}, {rows}) -> ()
           }}) : () -> ()
         }}) : () -> ()"
    );
    let program = Program::read(module.as_bytes()).expect("a program");
    for deterministic in [false, true] {
        let (_, found, want) = both_as(&program, &mut Random(5), B200, deterministic);
        assert!(found == want, "deterministic {deterministic}");
    }
}

/// A stack that the caller lets go of, updated in place a layer at a time as a scanned decoder's cache is, is read a
/// layer at a time where it is by a product that takes the layer whole, between the layer's update and the next: each
/// layer a view of the stack, which each update makes where the argument is. Where a version of the stack is read after
/// the next is made, that version is read as it was.
#[test]
fn a_stack_updated_in_place_is_read_a_layer_at_a_time_where_it_is() {
    let mut maker = Maker::new(31);
    let (cache, mut row) = (maker.param(Element::Bf16, &[3, 64, 64]), maker.param(Element::Bf16, &[64, 64]));
    maker.program.functions[0].params[0].alias = Some(1);
    let zero = maker.splat(0, Element::S32, &[], 0);
    let mut stack = cache;
    for layer in 0..3 {
        let at = maker.splat(0, Element::S32, &[], layer as i64);
        let update = maker.op(0, Op::Reshape, &[row], (Element::Bf16, &[1, 64, 64]));
        stack = maker.op(0, Op::DynamicUpdateSlice, &[stack, update, at, zero, zero], (Element::Bf16, &[3, 64, 64]));
        let cut = Op::Slice { start: vec![layer, 0, 0], stride: vec![1, 1, 1] };
        let slice = maker.op(0, cut, &[stack], (Element::Bf16, &[1, 64, 64]));
        let slice = maker.op(0, Op::Reshape, &[slice], (Element::Bf16, &[64, 64]));
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        row = maker.op(0, Op::Dot(dot), &[row, slice], (Element::Bf16, &[64, 64]));
    }
    let program = maker.returns(&[row, stack]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    near(&found, &want, &compiled);
    let cache = compiled.inputs[0];
    let of_cache = compiled.tensors.iter().filter(|tensor| tensor.within.is_some_and(|(of, _)| of == cache));
    assert_eq!(of_cache.count(), 3, "a view of the cache for each layer");

    // The version before each update, read once all are made: the stack's result before them, or after.
    for first in [false, true] {
        let mut maker = Maker::new(37);
        let (cache, x) = (maker.param(Element::F32, &[3, 4, 64]), maker.param(Element::F32, &[1, 4, 64]));
        maker.program.functions[0].params[0].alias = Some(if first { 0 } else { 3 });
        let zero = maker.splat(0, Element::S32, &[], 0);
        let (mut stack, mut row, mut layers) = (cache, x, Vec::new());
        for layer in 0..3 {
            let at = maker.splat(0, Element::S32, &[], layer as i64);
            row = maker.op(0, Op::Binary(Binary::Add), &[row, x], (Element::F32, &[1, 4, 64]));
            let next = maker.op(0, Op::DynamicUpdateSlice, &[stack, row, at, zero, zero], (Element::F32, &[3, 4, 64]));
            let cut = Op::Slice { start: vec![layer, 0, 0], stride: vec![1, 1, 1] };
            layers.push(maker.op(0, cut, &[stack], (Element::F32, &[1, 4, 64])));
            stack = next;
        }
        let results = if first { [&[stack], &layers[..]].concat() } else { [&layers[..], &[stack]].concat() };
        let program = maker.returns(&results);
        let (_, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "the versions before the updates, the stack's result first {first}");
    }
}

/// A donated stack returned as the concatenation of its updated layers stays where it is.
/// A later loop carrying an overlapping slice must still see the old bytes, and putting layers
/// back in another order cannot overwrite one before it has been read.
#[test]
fn a_donated_stack_is_written_through_its_disjoint_slices() {
    for (donate, overlap, reverse, chain) in [
        (true, false, false, false),
        (false, false, false, false),
        (true, true, false, false),
        (true, false, true, false),
        (true, false, false, true),
    ] {
        let mut maker = Maker::new(91);
        let ty = Element::S32;
        let stack = maker.param(ty, &[3, 1024]);
        let mut update = maker.param(ty, &[1, 512]);
        maker.program.functions[0].params[0].alias = donate.then_some(0);
        let zero = maker.splat(0, ty, &[], 0);
        let mut parts = Vec::new();
        for layer in 0..3 {
            let cut = Op::Slice { start: vec![layer, 0], stride: vec![1, 1] };
            let old = maker.op(0, cut, &[stack], (ty, &[1, 1024]));
            let next = maker.op(0, Op::DynamicUpdateSlice, &[old, update, zero, zero], (ty, &[1, 1024]));
            parts.push(next);
            if layer == 0 && chain {
                let cut = Op::Slice { start: vec![0, 256], stride: vec![1, 1] };
                update = maker.op(0, cut, &[next], (ty, &[1, 512]));
            }
            if layer == 0 && overlap {
                let cut = Op::Slice { start: vec![0, 256], stride: vec![1, 1] };
                let saved = maker.op(0, cut.clone(), &[old], (ty, &[1, 512]));
                let current = maker.op(0, cut, &[next], (ty, &[1, 512]));
                let state = [zero, current, saved];
                let (condition, body) = (maker.body(&state), maker.body(&state));
                let i = maker.program.bodies[condition].args[0];
                let limit = maker.splat(condition, ty, &[], 2);
                let more = maker.op(condition, Op::Compare(Compare::Lt), &[i, limit], (Element::Pred, &[]));
                maker.program.bodies[condition].results = vec![more];
                let [i, new, prior] = maker.program.bodies[body].args[..] else { unreachable!() };
                let one = maker.splat(body, ty, &[], 1);
                let advance = maker.op(body, Op::Binary(Binary::Add), &[i, one], (ty, &[]));
                let sum = maker.op(body, Op::Binary(Binary::Add), &[new, prior], (ty, &[1, 512]));
                maker.program.bodies[body].results = vec![advance, sum, prior];
                let results = state.map(|value| maker.like(value));
                maker.node(0, Op::While { condition, body }, &state, results.to_vec());
                update = results[1];
            }
        }
        if reverse {
            parts.reverse();
        }
        let result = maker.op(0, Op::Concatenate { dim: 0 }, &parts, (ty, &[3, 1024]));
        let program = if chain {
            // The second update must wait for the first even through a view. A separate result
            // sharing the assembly kernel must keep its input and output ordinals after removal.
            let sibling = maker.op(0, Op::Binary(Binary::Add), &[parts[1], parts[2]], (ty, &[1, 1024]));
            maker.returns(&[result, update, sibling])
        } else {
            maker.returns(&[result])
        };
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want, "donated {donate}, overlap {overlap}, reversed {reverse}, chained {chain}");
        let inplace = compiled.steps.iter().flat_map(|step| &step.writes)
            .filter_map(|tensor| compiled.tensors[*tensor].within).count();
        if donate && !overlap && !reverse {
            assert_eq!(inplace, 3);
            assert_eq!(compiled.workspace, 0);
        } else {
            assert_eq!(inplace, 0);
        }
    }
}

/// Each turn of a scan reads a layer, updates it twice and puts it back. Starts past the
/// ends clamp to exactly the intervals that were read. A dynamic destination or an old
/// version returned to the caller cannot use the same storage this way.
#[test]
fn a_donated_stack_takes_its_layers_back_at_their_own_offsets() {
    for (dynamic, save) in [(false, false), (true, false), (false, true)] {
        let mut maker = Maker::new(76);
        let ty = Element::S32;
        let mut stack = maker.param(ty, &[3, 1, 1024]);
        let patch = maker.param(ty, &[1, 512]);
        let index = maker.param(ty, &[]);
        maker.program.functions[0].params[0].alias = Some(0);
        let zero = maker.splat(0, ty, &[], 0);
        let mut results = Vec::new();
        for (layer, start) in [-1, 1, 4].into_iter().enumerate() {
            let slice = Op::Slice { start: vec![layer as u64, 0, 0], stride: vec![1; 3] };
            let old = maker.op(0, slice, &[stack], (ty, &[1, 1, 1024]));
            let old = maker.op(0, Op::Reshape, &[old], (ty, &[1, 1024]));
            let first = maker.op(0, Op::DynamicUpdateSlice, &[old, patch, zero, index], (ty, &[1, 1024]));
            let next = maker.op(0, Op::DynamicUpdateSlice, &[first, patch, zero, zero], (ty, &[1, 1024]));
            if save && layer == 0 {
                results.push(first);
            }
            let updated = maker.op(0, Op::Reshape, &[next], (ty, &[1, 1, 1024]));
            let at = if dynamic { index } else { maker.splat(0, ty, &[], start) };
            stack = maker.op(0, Op::DynamicUpdateSlice, &[stack, updated, at, zero, zero], (ty, &[3, 1, 1024]));
        }
        results.insert(0, stack);
        let program = maker.returns(&results);
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want);
        let layers = compiled.steps.iter().flat_map(|step| &step.writes)
            .filter_map(|id| compiled.tensors[*id].within).count();
        if !dynamic && !save {
            assert_eq!(compiled.workspace, 0);
            assert_eq!(layers, 6);
        } else if dynamic {
            assert_eq!(layers, 0);
        } else {
            assert_eq!(layers, 4);
        }
    }

    // Direct overlap witness: a small reduction reading a slice of a donated buffer followed by a
    // small in-place update of that same donated buffer must stay separate works so donation
    // succeeds in place instead of merging overlapping inputs into one `Phases` kernel.
    let mut maker = Maker::new(20748);
    let ty = Element::S32;
    let buf = maker.param(ty, &[4, 256]);
    maker.program.functions[0].params[0].alias = Some(0);
    let zero = maker.splat(0, ty, &[], 0);
    let one = maker.splat(0, ty, &[], 1);
    let slice = maker.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[buf], (ty, &[1, 256]));
    let sum = maker.reduce(0, slice, &[1], Binary::Add, 0);
    let row = maker.op(0, Op::Broadcast { dims: vec![0] }, &[sum], (ty, &[1, 256]));
    let updated = maker.op(0, Op::DynamicUpdateSlice, &[buf, row, one, zero], (ty, &[4, 256]));
    let prog = maker.returns(&[updated]);
    let (compiled, found, want) = both(&prog, &mut maker.random);
    assert_eq!(found, want);
    assert!(
        compiled.workspace <= rime_graph::ALIGN,
        "donated 4096-byte buffer must update in place with only scalar reduction workspace, got {}",
        compiled.workspace
    );
    assert!(
        compiled.steps.iter().any(|step| step.writes.contains(&compiled.inputs[0])),
        "donated input must be updated in place"
    );
}

/// A loop can replace a layer with a fresh value or by copying a different carry into it.
/// In either case the following reader of the stack sees the bytes from the final turn.
#[test]
fn a_donated_stack_can_carry_layers_through_a_loop() {
    let mut maker = Maker::new(91);
    let ty = Element::S32;
    let stack = maker.param(ty, &[2, 1024]);
    maker.program.functions[0].params[0].alias = Some(0);
    let zero = maker.splat(0, ty, &[], 0);
    let mut layer = |row| {
        let slice = Op::Slice { start: vec![row, 0], stride: vec![1, 1] };
        maker.op(0, slice, &[stack], (ty, &[1, 1024]))
    };
    let state = [zero, layer(0), layer(1)];
    let (condition, body) = (maker.body(&state), maker.body(&state));
    let i = maker.program.bodies[condition].args[0];
    let limit = maker.splat(condition, ty, &[], 3);
    let more = maker.op(condition, Op::Compare(Compare::Lt), &[i, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![more];
    let [i, a, b] = maker.program.bodies[body].args[..] else { unreachable!() };
    let one = maker.splat(body, ty, &[], 1);
    let advance = maker.op(body, Op::Binary(Binary::Add), &[i, one], (ty, &[]));
    let sum = maker.op(body, Op::Binary(Binary::Add), &[a, b], (ty, &[1, 1024]));
    maker.program.bodies[body].results = vec![advance, b, sum];
    let results = state.map(|value| maker.like(value));
    maker.node(0, Op::While { condition, body }, &state, results.to_vec());
    let result = maker.op(0, Op::Concatenate { dim: 0 }, &results[1..], (ty, &[2, 1024]));
    let program = maker.returns(&[result]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want);
    let on_stack = |&id: &usize| compiled.tensors[id].within.is_some_and(|(root, _)| root == compiled.inputs[0]);
    assert!(compiled.steps.iter().any(|step| matches!(step.action, Action::Loop { .. })
        && step.writes.iter().filter(|id| on_stack(id)).count() == 2));
}

/// A scan whose products take each turn's layer of a stack among the program's arguments is written out turn by turn,
/// which then reads each layer where it is: so too where the stack is the argument without its leading dimension of one,
/// and the layer is a product's operand through a broadcast that only adds one, as JAX's scans over a model's layers
/// have them. One whose stack the program computes stays a loop, its turn one kernel, as does one whose layers start
/// where no tensor may, which no view could read. All compute what the loop does.
#[test]
fn a_scan_whose_products_take_layers_of_an_argument_is_written_out() {
    for stack in ["argument", "named otherwise", "computed", "of small layers", "interleaved"] {
        // A layer of 4x4 integers is 64 bytes.
        let n = match stack {
            "of small layers" => 4,
            // A row starts on a tensor boundary but the next row
            // belongs to a different layer.
            "interleaved" => rime_graph::ALIGN / 4,
            _ => 16,
        };
        let mut maker = Maker::new(9);
        let x = maker.param(Element::S32, &[4, n]);
        let layers = match stack {
            "argument" | "of small layers" => maker.param(Element::S32, &[3, n, n]),
            "interleaved" => maker.param(Element::S32, &[n, 3, n]),
            "named otherwise" => {
                let layers = maker.param(Element::S32, &[1, 3, n, n]);
                maker.op(0, Op::Reshape, &[layers], (Element::S32, &[3, n, n]))
            }
            _ => {
                let layers = maker.param(Element::S32, &[3, n, n]);
                maker.op(0, Op::Binary(Binary::Add), &[layers, layers], (Element::S32, &[3, n, n]))
            }
        };
        let zero = maker.splat(0, Element::S32, &[], 0);
        let state = [zero, x];
        let (condition, turn) = (maker.body(&state), maker.body(&state));
        let counter = maker.program.bodies[condition].args[0];
        let limit = maker.splat(condition, Element::S32, &[], 3);
        let pred = maker.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
        maker.program.bodies[condition].results = vec![pred];
        let [counter, rows] = maker.program.bodies[turn].args[..] else { unreachable!("it has two") };
        let start = maker.splat(turn, Element::S32, &[], 0);
        let layer = if stack == "interleaved" {
            maker.op(turn, Op::DynamicSlice, &[layers, start, counter, start], (Element::S32, &[n, 1, n]))
        } else {
            maker.op(turn, Op::DynamicSlice, &[layers, counter, start, start], (Element::S32, &[1, n, n]))
        };
        let layer = maker.op(turn, Op::Reshape, &[layer], (Element::S32, &[n, n]));
        let layer = if stack == "named otherwise" {
            let layer = maker.op(turn, Op::Broadcast { dims: vec![1, 2] }, &[layer], (Element::S32, &[1, n, n]));
            maker.op(turn, Op::Reshape, &[layer], (Element::S32, &[n, n]))
        } else {
            layer
        };
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let next = maker.op(turn, Op::Dot(dot), &[rows, layer], (Element::S32, &[4, n]));
        let one = maker.splat(turn, Element::S32, &[], 1);
        let count_up = maker.op(turn, Op::Binary(Binary::Add), &[counter, one], (Element::S32, &[]));
        maker.program.bodies[turn].results = vec![count_up, next];
        let results: Vec<Value> = state.iter().map(|value| maker.like(*value)).collect();
        maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
        let program = maker.returns(&results[1..]);
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want, "{stack}");
        let loops = count(&compiled.steps, &|step| matches!(step.action, Action::Loop { .. }));
        assert_eq!(loops, usize::from(matches!(stack, "computed" | "of small layers" | "interleaved")), "{stack}");
    }
}

/// A result that loops make, and another made of each of its elements where it is, are one launch, which stores both.
#[test]
fn a_result_and_what_is_made_of_it_are_one_launch() {
    let mut maker = Maker::new(17);
    let dims = [512u64, 384];
    let x = maker.param(Element::F32, &dims);
    let doubled = maker.op(0, Op::Binary(Binary::Add), &[x, x], (Element::F32, &dims));
    let one = float(&mut maker, 1.0, &dims);
    let after = maker.op(0, Op::Binary(Binary::Add), &[doubled, one], (Element::F32, &dims));
    let program = maker.returns(&[doubled, after]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    assert!(found == want);
}

/// A step of AdamW, as JAX writes one, of each weight's moments, the weight and a copy of it in 16 bits, is one launch:
/// the numbers of the step's count are made in each step again, and each result where it is made.
#[test]
fn a_step_of_adamw_is_one_launch() {
    let mut maker = Maker::new(19);
    let dims = [256u64, 512];
    let [weight, gradient, first, second] = [(); 4].map(|()| maker.param(Element::F32, &dims));
    let count = maker.param(Element::F32, &[]);
    let (b1, b2, lr, eps, decay) = (0.9, 0.95, 3e-4, 1e-8, 0.1);
    let wide = |maker: &mut Maker, value: Value| maker.op(0, Op::Broadcast { dims: Vec::new() }, &[value], (Element::F32, &dims));
    let binary = |maker: &mut Maker, op: Binary, a: Value, b: Value| {
        let of = maker.program.values[a].dims.clone();
        maker.op(0, Op::Binary(op), &[a, b], (Element::F32, &of))
    };
    // 1 - b ** count, of the step's count alone.
    let bias = |maker: &mut Maker, b: f64| {
        let (b, one) = (float(maker, b, &[]), float(maker, 1.0, &[]));
        let power = binary(maker, Binary::Power, b, count);
        binary(maker, Binary::Subtract, one, power)
    };
    let moment = |maker: &mut Maker, b: f64, old: Value, new: Value| {
        let (kept, taken) = (float(maker, b, &[]), float(maker, 1.0 - b, &[]));
        let (kept, taken) = (wide(maker, kept), wide(maker, taken));
        let old = binary(maker, Binary::Multiply, kept, old);
        let new = binary(maker, Binary::Multiply, taken, new);
        binary(maker, Binary::Add, old, new)
    };
    let squared = binary(&mut maker, Binary::Multiply, gradient, gradient);
    // A second moment is of squares, none below 0.
    let second = binary(&mut maker, Binary::Multiply, second, second);
    let first = moment(&mut maker, b1, first, gradient);
    let second = moment(&mut maker, b2, second, squared);
    let (bias1, bias2) = (bias(&mut maker, b1), bias(&mut maker, b2));
    let (bias1, bias2) = (wide(&mut maker, bias1), wide(&mut maker, bias2));
    let mean = binary(&mut maker, Binary::Divide, first, bias1);
    let deviation = binary(&mut maker, Binary::Divide, second, bias2);
    let deviation = maker.op(0, Op::Unary(Unary::Sqrt), &[deviation], (Element::F32, &dims));
    let eps = float(&mut maker, eps, &dims);
    let deviation = binary(&mut maker, Binary::Add, deviation, eps);
    let step = binary(&mut maker, Binary::Divide, mean, deviation);
    let decay = float(&mut maker, decay, &dims);
    let decayed = binary(&mut maker, Binary::Multiply, decay, weight);
    let step = binary(&mut maker, Binary::Add, step, decayed);
    let lr = float(&mut maker, lr, &dims);
    let step = binary(&mut maker, Binary::Multiply, lr, step);
    let weight = binary(&mut maker, Binary::Subtract, weight, step);
    let half = maker.op(0, Op::Convert, &[weight], (Element::Bf16, &dims));
    let program = maker.returns(&[weight, first, second, half]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    let launched = |step: &&Step| matches!(step.action, Action::Launch(_));
    assert_eq!(compiled.steps.iter().filter(launched).count(), 1);
    near(&found, &want, &compiled);
}

/// A splat of floats of 32 bits.
fn float(maker: &mut Maker, val: f64, dims: &[u64]) -> Value {
    let mut bytes = vec![0; Element::F32.bytes()];
    Number::Float(val).write(Element::F32, &mut bytes);
    maker.op(0, Op::Constant(Literal { bytes, splat: true }), &[], (Element::F32, dims))
}

/// An RMSNorm in plain operations, as JAX writes one, is one of Rime's composites on a device (`fusion`), which computes
/// what its definition does, to its result's rounding.
#[test]
fn what_rime_recognizes_runs_as_its_kernel() {
    let mut maker = Maker::new(9);
    let (rows, cols) = (64u64, 256u64);
    let (x, w) = (maker.param(Element::Bf16, &[rows, cols]), maker.param(Element::Bf16, &[cols]));
    let (wide, row) = ((Element::F32, &[rows, cols][..]), (Element::F32, &[rows][..]));
    let x32 = maker.op(0, Op::Convert, &[x], wide);
    let squares = maker.op(0, Op::Binary(Binary::Multiply), &[x32, x32], wide);
    let sums = maker.reduce(0, squares, &[1], Binary::Add, 0);
    let count_ = float(&mut maker, cols as f64, &[rows]);
    let means = maker.op(0, Op::Binary(Binary::Divide), &[sums, count_], row);
    let eps = float(&mut maker, 1e-6, &[rows]);
    let held = maker.op(0, Op::Binary(Binary::Add), &[means, eps], row);
    let inverse = maker.op(0, Op::Unary(Unary::Rsqrt), &[held], row);
    let spread = maker.op(0, Op::Broadcast { dims: vec![0] }, &[inverse], wide);
    let normed = maker.op(0, Op::Binary(Binary::Multiply), &[x32, spread], wide);
    let w32 = maker.op(0, Op::Convert, &[w], (Element::F32, &[cols]));
    let weights = maker.op(0, Op::Broadcast { dims: vec![1] }, &[w32], wide);
    let scaled = maker.op(0, Op::Binary(Binary::Multiply), &[normed, weights], wide);
    let out = maker.op(0, Op::Convert, &[scaled], (Element::Bf16, &[rows, cols]));
    let mut program = maker.returns(&[out]);
    let made: Vec<Value> = program.bodies[program.main().body].nodes.iter().flat_map(|node| node.results.clone()).collect();
    for value in made {
        let origin = crate::program::Origin { name: Some(format!("made {value}")), ..Default::default() };
        program.origins.insert(value, origin);
    }
    let (compiled, found, want) = both(&program, &mut maker.random);
    let is_norm = |step: &Step| matches!(&step.action, Action::Launch(kernel) if kernel.name == "rime.row_norm_fwd");
    assert_eq!(count(&compiled.steps, &is_norm), 1);
    // What recognition makes anew was made where what it stands for was.
    let plan = crate::plan::of(&compiled);
    for held in plan.tensors.iter().filter(|held| matches!(held.kind, "temporary" | "output")) {
        assert!(held.origin.name.is_some(), "{held:?} in {}", crate::plan::json(&plan));
    }
    // Its definition is a function of its own, which reads nothing but its arguments.
    compiled.program.clone().checked().expect("a program whose functions read only their own");
    let numbers = |bytes: &[u8]| -> Vec<f64> { bytes.as_chunks::<2>().0.iter().map(|two| Number::read(Element::Bf16, two).float()).collect() };
    for (found, want) in numbers(&found[0][0]).into_iter().zip(numbers(&want[0][0])) {
        // One rounding of BF16 apart at most, the kernel's sums in another order.
        assert!((found - want).abs() <= want.abs() / 128.0 + 1e-6, "{found} for {want}");
    }
}

/// A skipped expert and an unassigned token must never contribute to a
/// gradient. The three products share the same partition of the token rows.
#[test]
fn grouped_products_use_only_their_assigned_tokens() {
    use crate::program::Grouped;
    use rime_xla::schema::{COMPOSITE_GROUPED_GMM, COMPOSITE_GROUPED_TGMM};

    for (element, batches, k, n) in [(Element::Bf16, 1u64, 32u64, 64u64), (Element::F32, 2, 3, 5)] {
        let mut maker = Maker::new(1);
        let shape = |tail: &[u64]| if batches == 1 { tail.to_vec() } else { [&[batches][..], tail].concat() };
        let x = maker.param(element, &shape(&[8, k]));
        let y = maker.param(element, &shape(&[8, n]));
        let weights = maker.param(element, &shape(&[3, k, n]));
        let sizes = maker.param(Element::S32, &shape(&[3]));
        let mut outputs = Vec::new();
        for (kind, a, b, dims) in [
            (Grouped::Forward, x, weights, shape(&[8, n])),
            (Grouped::Input, y, weights, shape(&[8, k])),
            (Grouped::Weight, x, y, [&[3][..], &shape(&[k, n])].concat()),
        ] {
            let result = maker.value(Element::F32, &dims);
            let node = Node { op: Op::Grouped(kind), operands: vec![a, b, sizes], results: vec![result], captures: vec![] };
            let mut writer = crate::composed::Maker {
                values: &mut maker.program.values, bodies: &mut maker.program.bodies, nodes: Vec::new(),
            };
            writer.grouped(kind, &node, false);
            let nodes = writer.nodes;
            maker.program.bodies[0].nodes.extend(nodes);
            outputs.push(result);
        }
        let program = maker.returns(&outputs);
        let value = |i: usize, salt: usize| ((i * salt + i / 7) % 11) as f64 - 5.0;
        let values = |n: u64, salt: usize| -> Vec<u8> {
            let mut bytes = vec![0; element.bytes() * (batches * n) as usize];
            for (nth, output) in bytes.chunks_mut(element.bytes()).enumerate() {
                Number::Float(value(nth, salt)).write(element, output);
            }
            bytes
        };
        let lengths = [[2i32, 0, 5], [0, 4, 2]];
        let sizes = lengths[..batches as usize].iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let input = vec![vec![values(8 * k, 3), values(8 * n, 5), values(3 * k * n, 7), sizes]];
        // Unlike the fold-splitting tests, exercise the actual persistent
        // grouped grid, whose work distribution depends on the SM count.
        let on = Target { device: Some(DeviceTarget { sm_count: 148, ..B200 }), devices: vec![0], ..Target::default() };
        let compiled = compile(program, &Options::default(), &on).unwrap();
        if element == Element::Bf16 {
            let work: f64 = compiled.steps.iter().filter_map(|step| match &step.action {
                Action::Launch(k) if matches!(k.name.as_str(), COMPOSITE_GROUPED_GMM | COMPOSITE_GROUPED_TGMM) => Some(k.products),
                _ => None,
            }).sum();
            assert_eq!(work, (3 * 8 * k * n) as f64);
        }
        let (k, n) = (k as usize, n as usize);
        let result = run(&compiled, &input);
        let [mut y, mut dx, mut dw] = [8 * n, 8 * k, 3 * k * n].map(|len| vec![0.0; batches as usize * len]);
        for (batch, lengths) in lengths.iter().enumerate().take(batches as usize) {
            let mut at = 0;
            for (group, &len) in lengths.iter().enumerate() {
                for _ in 0..len {
                    let row = batch * 8 + at;
                    for i in 0..k {
                        for j in 0..n {
                            let x = value(row * k + i, 3);
                            let dy = value(row * n + j, 5);
                            let w = value(((batch * 3 + group) * k + i) * n + j, 7);
                            y[row * n + j] += x * w;
                            dx[row * k + i] += dy * w;
                            dw[((group * batches as usize + batch) * k + i) * n + j] += x * dy;
                        }
                    }
                    at += 1;
                }
            }
        }
        for (got, expected) in result[0].iter().zip([y, dx, dw]) {
            let actual = got.as_chunks::<4>().0.iter().map(|bytes| f64::from(f32::from_le_bytes(*bytes)));
            assert_eq!(actual.collect::<Vec<_>>(), expected);
        }
    }
}

/// A branch may return what is around it, which nothing in it reads, as `lax.cond` of an identity does: recognition
/// reads that as the branch's result too.
#[test]
fn a_branch_may_return_what_is_around_it() {
    let mut maker = Maker::new(4);
    let (which, x) = (maker.param(Element::S32, &[]), maker.param(Element::F32, &[8]));
    let (alone, more) = (maker.body(&[]), maker.body(&[]));
    maker.program.bodies[alone].results = vec![x];
    let one = maker.splat(more, Element::F32, &[8], 1);
    let sum = maker.op(more, Op::Binary(Binary::Add), &[x, one], (Element::F32, &[8]));
    maker.program.bodies[more].results = vec![sum];
    let chosen = maker.op(0, Op::Case { bodies: vec![alone, more] }, &[which], (Element::F32, &[8]));
    let mut program = maker.returns(&[chosen]);
    program.functions[0].params[1].alias = Some(0);
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(program, &Options::default(), &target).unwrap();
    assert_eq!(compiled.aliases[1], Some(0));
    let words = |extra: u32| (0..8).flat_map(|v| ((v + extra) as f32).to_le_bytes()).collect::<Vec<u8>>();
    for index in [-1i32, 0, 1, 9] {
        let given = vec![vec![index.to_le_bytes().to_vec(), words(0)]];
        assert_eq!(run(&compiled, &given)[0][0], words(u32::from(index != 0)));
    }
}

/// A final product consumes the first activation and the end of a
/// chain. Replaying the first product after that chain must free its
/// intervening storage and produce exactly the same values.
#[test]
fn a_saved_activation_is_recomputed_inside_the_memory_budget() {
    let mut maker = Maker::new(17);
    let shape = (Element::F32, &[128, 128][..]);
    let (x, w) = (maker.param(shape.0, shape.1), maker.param(shape.0, shape.1));
    let product = |maker: &mut Maker, a, b, label: &str| {
        let op = Op::Dot(Dot { batch: vec![], contract: vec![(1, 0)], tf32: true, ..Dot::default() });
        let v = maker.op(0, op, &[a, b], shape);
        maker.program.origins.insert(v, crate::program::Origin { name: Some(label.into()), ..Default::default() });
        v
    };
    let saved = product(&mut maker, x, w, "jit(step)/layer0/dot");
    let mut next = saved;
    for nth in 1..=3 { next = product(&mut maker, next, w, &format!("jit(step)/layer{nth}/dot")); }
    let result = product(&mut maker, next, saved, "jit(step)/final/dot");
    let program = maker.returns(&[result]);
    let on = |memory| Target { device: Some(B200), devices: vec![0], memory, ..Target::default() };
    let full = compile(program.clone(), &Options::default(), &on(None)).unwrap();
    let budget = full.bytes() - 1;
    let fitted = compile(program, &Options::default(), &on(Some(budget))).unwrap();
    assert!(fitted.bytes() <= budget);
    let one_prod = 2.0 * 128.0 * 128.0 * 128.0;
    let full_cost = crate::plan::cost_analysis(&full);
    let fitted_cost = crate::plan::cost_analysis(&fitted);
    assert_eq!(full_cost.hardware_flops, 5.0 * one_prod);
    assert_eq!(full_cost.model_flops, Some(5.0 * one_prod));
    assert_eq!(fitted_cost.hardware_flops, 6.0 * one_prod, "replayed activation adds 1 hardware product");
    assert_eq!(fitted_cost.model_flops, Some(5.0 * one_prod), "replayed activation must not inflate model_flops");
    let fitted_bytes = crate::serial::write(&fitted, (&[], &[]), &[0], Some(&B200)).unwrap();
    let (reloaded_fitted, _) = crate::serial::read(&fitted_bytes, Some(&B200)).unwrap();
    assert_eq!(crate::plan::cost_analysis(&reloaded_fitted), fitted_cost);
    let words = |f: fn(usize) -> f32| (0..128 * 128).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>();
    let inputs = vec![vec![words(|_| 1.0002441), words(|i| if i / 128 == i % 128 { 1. } else { 0. })]];
    let want = run(&full, &inputs);
    assert_eq!(run(&fitted, &inputs), want);
    // The small increment is below a TF32 ulp. Full FP32 arithmetic
    // would retain it through the identity products.
    assert_eq!(want[0][0], words(|_| 128.0));
    let precise = Op::Dot(Dot { batch: vec![], contract: vec![(1, 0)], ..Dot::default() });
    let copied = maker.op(0, precise, &[x, w], shape);
    let exact = compile(maker.returns(&[copied]), &Options::default(), &on(None)).unwrap();
    assert_eq!(run(&exact, &inputs)[0][0], inputs[0][0]);
}

/// Replay a product for the peeled final layer. The earlier layers
/// complete before replay, but the barrier observes no stack data.
#[test]
fn replay_can_wait_for_a_partially_assembled_stack() {
    let mut maker = Maker::new(109);
    let (d, wide) = (32, 128);
    let matrix = (Element::F32, &[d, d][..]);
    let large = (Element::F32, &[d, wide][..]);
    let stack = (Element::F32, &[4, d, d][..]);
    let (x, w) = (maker.param(Element::F32, matrix.1), maker.param(Element::F32, matrix.1));
    let expand = maker.param(Element::F32, &[d, wide]);
    let advance = maker.param(Element::F32, &[wide, wide]);
    let dot = Op::Dot(Dot { contract: vec![(1, 0)], tf32: true, ..Dot::default() });
    let saved = maker.op(0, dot.clone(), &[x, w], matrix);
    let wide_rows = maker.op(0, dot.clone(), &[saved, expand], large);
    let zero = maker.splat(0, Element::S32, &[], 0);
    let blank = maker.splat(0, stack.0, stack.1, 0);
    let state = [zero, wide_rows, blank];
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let at = maker.program.bodies[condition].args[0];
    let last = maker.splat(0, Element::S32, &[], 3);
    let go = maker.op(condition, Op::Compare(Compare::Lt), &[at, last], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![go];
    let [i, rows, into] = maker.program.bodies[turn].args[..] else { unreachable!() };
    let next = maker.op(turn, dot, &[rows, advance], large);
    let small = maker.op(turn, Op::Slice { start: vec![0; 2], stride: vec![1; 2] }, &[next], matrix);
    let part = (Element::F32, &[1, d, d][..]);
    let row = maker.op(turn, Op::Reshape, &[small], part);
    let stacked = maker.op(turn, Op::DynamicUpdateSlice, &[into, row, i, zero, zero], stack);
    let one = maker.splat(turn, Element::S32, &[], 1);
    let j = maker.op(turn, Op::Binary(Binary::Add), &[i, one], (Element::S32, &[]));
    maker.program.bodies[turn].results = vec![j, next, stacked];
    let results: Vec<_> = state.iter().map(|v| maker.like(*v)).collect();
    maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
    let tail = maker.op(0, Op::Reshape, &[saved], part);
    let complete = maker.op(0, Op::DynamicUpdateSlice, &[results[2], tail, last, zero, zero], stack);
    let sum = maker.reduce(0, complete, &[0], Binary::Add, 0);
    let program = maker.returns(&[sum]);
    let on = |memory| Target { device: Some(B200), devices: vec![0], memory, ..Target::default() };
    let options = Options { deterministic: true, ..Options::default() };
    let full = compile(program.clone(), &options, &on(None)).unwrap();
    let budget = full.bytes() - 1;
    let fitted = compile(program, &options, &on(Some(budget))).unwrap();
    let inputs = vec![full.inputs.iter().map(|&id| maker.random.tensor(&full.tensors[id].shape)).collect()];
    assert!(fitted.bytes() <= budget);
    assert_eq!(run(&fitted, &inputs), run(&full, &inputs));
}

/// Saving the larger activation is cheap to undo, but its first
/// consumer can run in parallel with the replay. Both copies then
/// coexist. Only replaying the smaller, more expensive one fits.
#[test]
fn replay_can_fit_when_replaying_more_does_not() {
    let mut maker = Maker::new(17);
    let ty = Element::Bf16;
    let d = 128;
    let matrix = |maker: &mut Maker, m, n| maker.param(ty, &[m, n]);
    let product = |maker: &mut Maker, a, b, rhs| {
        let dims = [maker.shape(a).dims[0], maker.shape(b).dims[1 - rhs]];
        let dot = Dot { batch: Vec::new(), contract: vec![(1, rhs)], ..Dot::default() };
        maker.op(0, Op::Dot(dot), &[a, b], (ty, &dims))
    };
    let layer = |maker: &mut Maker, a, n| {
        let k = maker.shape(a).dims[1];
        let w = matrix(maker, k, n);
        product(maker, a, w, 0)
    };
    let x = matrix(&mut maker, 9 * d / 2, 16);
    let cut = maker.like(x);
    maker.node(0, Op::Barrier, &[x], vec![cut]);
    let a = layer(&mut maker, cut, 2 * d);
    let first = layer(&mut maker, a, 16);
    let y = matrix(&mut maker, 2 * d, 8 * d);
    let b = layer(&mut maker, y, d);
    let c = layer(&mut maker, b, 2 * d);
    let middle = layer(&mut maker, c, 2 * d);
    let e = layer(&mut maker, middle, d);
    let second = product(&mut maker, b, e, 1);
    let last = product(&mut maker, a, second, 0);
    let program = maker.returns(&[first, second, last]);
    let on = |memory| Target { device: Some(B200), devices: vec![0], memory, ..Target::default() };
    let options = Options { deterministic: true, ..Options::default() };
    let full = compile(program.clone(), &options, &on(None)).unwrap();
    // The 9-block A stays live alongside C and D, 4 blocks each.
    let budget = full.bytes() - full.workspace + 17 * d * d * ty.bytes() as u64;
    assert!(full.bytes() > budget);
    let fitted = compile(program, &options, &on(Some(budget))).unwrap();
    assert!(fitted.bytes() <= budget);
}

#[test]
fn a_whole_slice_gather_ignores_its_indices_even_after_sharding() {
    let mut maker = Maker::new(8);
    let values = maker.param(Element::S32, &[1, 2]);
    let indices = maker.param(Element::S32, &[4]);
    let rows = Gather {
        from: vec![
            Along { start: Some(0), at: None, size: 1 },
            Along { start: None, at: Some(1), size: 2 },
        ],
        starts: vec![Some(0)],
    };
    let y = maker.op(0, Op::Gather(rows), &[values, indices], (Element::S32, &[4, 2]));
    let mut program = maker.returns(&[y]);
    program.partitions = 2;
    program.functions[0].results[0] = Some(Sharding {
        dims: vec![Dim { axes: vec![Axis { size: 2, stride: 1 }], ..Dim::default() }, Dim::default()],
        ..Sharding::default()
    });
    let (plan, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want);
    assert!(plan.steps.iter().all(|step| !step.reads.contains(&plan.inputs[1])));
}

/// A stage hands a parameter and a saved activation to the following
/// computation. The activation must actually be resident on the device
/// across the cut, even when the parameter came in as a pinned argument.
#[test]
fn a_pinned_argument_is_staged_before_the_barrier() {
    let mut maker = Maker::new(7);
    let shape = (Element::F32, &[1024][..]);
    let x = maker.param(shape.0, shape.1);
    maker.program.functions[0].params[0].space = Space::PinnedHost;
    let staged = maker.op(0, Op::Place(Space::Device), &[x], shape);
    let y = maker.op(0, Op::Unary(Unary::Negate), &[staged], shape);
    let (a, b) = (maker.like(staged), maker.like(y));
    maker.node(0, Op::Barrier, &[staged, y], vec![a, b]);
    let diff = maker.op(0, Op::Binary(Binary::Subtract), &[a, b], shape);
    let program = maker.returns(&[diff]);
    let (compiled, actual, want) = both(&program, &mut maker.random);
    assert_eq!(actual, want);
    // No input consumed by the arithmetic can be the host mapping. The
    // only reader of it transfers the bytes to a device tensor.
    let input = compiled.inputs[0];
    let readers: Vec<_> = compiled.steps.iter().filter(|step| step.reads.contains(&input)).collect();
    assert_eq!(readers.len(), 1);
    let staged = readers[0].writes[0];
    assert_eq!(compiled.tensors[staged].space, Space::Device);
    let exchanged = compiled.steps.iter().find(|step| matches!(step.action, Action::Barrier)).unwrap();
    assert!(exchanged.reads.contains(&staged));
    assert_eq!(exchanged.reads, exchanged.writes);
}

#[test]
fn repeated_split_products_reuse_dead_accumulators_while_the_next_product_runs() {
    use crate::program::Setting;

    let target = Target { device: Some(DeviceTarget { sm_count: 148, ..B200 }), devices: vec![0], ..Target::default() };
    let mut maker = Maker::new(84);
    let mut x = maker.param(Element::Bf16, &[128, 1024]);
    let w = maker.param(Element::Bf16, &[1024, 1024]);
    let mut product = projection(&mut maker, x, w, 128, 1024);
    product.attrs.push(("requested_splits".into(), Setting::Integer(2)));
    for _ in 0..8 {
        x = maker.op(0, Op::Composite(product.clone()), &[x, w], (Element::Bf16, &[128, 1024]));
    }
    let compiled = compile(maker.returns(&[x]), &Options::default(), &target).unwrap();
    let mut clears = Vec::new();
    for step in &compiled.steps {
        if let Action::Launch(kernel) = &step.action {
            for (i, &id) in step.writes.iter().enumerate() {
                let bytes = compiled.tensors[id].shape.bytes();
                if kernel.cleared_bytes(i, step.writes.len(), bytes) > 0 { clears.push((id, bytes)); }
            }
        }
    }
    assert_eq!(clears.len(), 8);
    // A clear cannot get ahead of the preceding layer if it would
    // overwrite that layer's own accumulation.
    assert!(clears.windows(2).all(|pair| pair[0].0 != pair[1].0));
    assert!(compiled.workspace < clears.iter().map(|&(_, size)| size as u64).sum());
}

fn projection(maker: &mut Maker, y: Value, w: Value, rows: u64, out_cols: u64) -> crate::program::Composite {
    use crate::program::{Composite, Dot, Setting};
    let gemm_body = maker.body(&[y, w]);
    let [ga, gb] = maker.program.bodies[gemm_body].args[..] else { unreachable!() };
    let dot_op = Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() });
    let gout32 = maker.op(gemm_body, dot_op, &[ga, gb], (Element::F32, &[rows, out_cols]));
    let gout = maker.op(gemm_body, Op::Convert, &[gout32], (Element::Bf16, &[rows, out_cols]));
    maker.program.bodies[gemm_body].results = vec![gout];
    let gemm_fn = maker.program.functions.len();
    maker.program.functions.push(Function {
        name: "rime.gemm".into(),
        body: gemm_body,
        params: vec![Param::default(); 2],
        results: vec![None],
        spaces: vec![Space::Device],
    });
    Composite {
        name: "rime.gemm".into(),
        version: 1,
        attrs: vec![("b_layout".into(), Setting::Text("kn".into()))],
        function: gemm_fn,
    }
}

/// Appends a portable `rime.row_norm_fwd(x, sc) -> (y, msq)` fallback function to `maker`
/// and returns its `Composite` descriptor.
fn row_norm_fwd_composite(
    maker: &mut Maker,
    (rows, cols): (u64, u64),
    x: Value,
    sc: Value,
    training: bool,
) -> crate::program::Composite {
    use crate::program::{Composite, Setting};

    let (wide, row) = ((Element::F32, &[rows, cols][..]), (Element::F32, &[rows][..]));
    let float_in = |maker: &mut Maker, body: usize, val: f64, dims: &[u64]| -> Value {
        let mut bytes = vec![0; Element::F32.bytes()];
        Number::Float(val).write(Element::F32, &mut bytes);
        maker.op(body, Op::Constant(Literal { bytes, splat: true }), &[], (Element::F32, dims))
    };

    let fwd_body = maker.body(&[x, sc]);
    let [fx, fsc] = maker.program.bodies[fwd_body].args[..] else { unreachable!() };
    let fx32 = maker.op(fwd_body, Op::Convert, &[fx], wide);
    let fsq = maker.op(fwd_body, Op::Binary(Binary::Multiply), &[fx32, fx32], wide);
    let fsum = maker.reduce(fwd_body, fsq, &[1], Binary::Add, 0);
    let fcols = float_in(maker, fwd_body, cols as f64, &[rows]);
    let fmean = maker.op(fwd_body, Op::Binary(Binary::Divide), &[fsum, fcols], row);
    let feps = float_in(maker, fwd_body, 1e-6, &[rows]);
    let fmsq = maker.op(fwd_body, Op::Binary(Binary::Add), &[fmean, feps], row);
    let finv = maker.op(fwd_body, Op::Unary(Unary::Rsqrt), &[fmsq], row);
    let finv_b = maker.op(fwd_body, Op::Broadcast { dims: vec![0] }, &[finv], wide);
    let fnorm = maker.op(fwd_body, Op::Binary(Binary::Multiply), &[fx32, finv_b], wide);
    let (fnorm, fsc32) = if training {
        (fnorm, maker.op(fwd_body, Op::Convert, &[fsc], (Element::F32, &[cols])))
    } else {
        let rounded = maker.op(fwd_body, Op::Convert, &[fnorm], (Element::Bf16, &[rows, cols]));
        (maker.op(fwd_body, Op::Convert, &[rounded], wide), fsc)
    };
    let fsc_b = maker.op(fwd_body, Op::Broadcast { dims: vec![1] }, &[fsc32], wide);
    let fy32 = maker.op(fwd_body, Op::Binary(Binary::Multiply), &[fnorm, fsc_b], wide);
    let fy = maker.op(fwd_body, Op::Convert, &[fy32], (Element::Bf16, &[rows, cols]));
    maker.program.bodies[fwd_body].results = vec![fy, fmsq];
    let fwd_fn = maker.program.functions.len();
    maker.program.functions.push(Function {
        name: "rime.row_norm_fwd".into(),
        body: fwd_body,
        params: vec![Param::default(); 2],
        results: vec![None; 2],
        spaces: vec![Space::Device; 2],
    });
    let fwd_attrs = vec![
        ("kind".into(), Setting::Text("rmsnorm".into())),
        ("after_cast".into(), Setting::Bool(!training)),
        ("eps".into(), Setting::Float(1e-6)),
    ];
    Composite { name: "rime.row_norm_fwd".into(), version: 1, attrs: fwd_attrs, function: fwd_fn }
}

fn weighted_projection(rows: u64, cols: u64, out_cols: u64, training: bool) -> Program {
    let mut maker = Maker::new(19634);
    let x = maker.param(Element::Bf16, &[rows, cols]);
    let scale = if training { Element::Bf16 } else { Element::F32 };
    let sc = maker.param(scale, &[cols]);
    let w = maker.param(Element::Bf16, &[cols, out_cols]);

    let fwd_comp = row_norm_fwd_composite(&mut maker, (rows, cols), x, sc, training);
    let y = maker.value(Element::Bf16, &[rows, cols]);
    let msq = maker.value(Element::F32, &[rows]);
    maker.node(0, Op::Composite(fwd_comp), &[x, sc], vec![y, msq]);

    // Fallback body for `rime.gemm(y, w, b_layout="kn") -> out`.
    let view = maker.op(0, Op::Reshape, &[y], (Element::Bf16, &[2, rows / 2, cols]));
    let named = maker.op(0, Op::Convert, &[view], (Element::Bf16, &[2, rows / 2, cols]));
    let y = maker.op(0, Op::Reshape, &[named], (Element::Bf16, &[rows, cols]));
    let product = projection(&mut maker, y, w, rows, out_cols);
    let gemm_out = maker.op(0, Op::Composite(product), &[y, w], (Element::Bf16, &[rows, out_cols]));

    if !training {
        return maker.returns(&[gemm_out, msq]);
    }
    let dy = maker.param(Element::Bf16, &[rows, cols]);
    let (dx, dw) = push_row_norm_bwd(&mut maker, (rows, cols), (x, dy, msq, sc));
    maker.returns(&[gemm_out, dx, dw])
}

/// Appends a `rime.row_norm_bwd(x, dy, msq, sc) -> (dx, dw[1, cols])` composite and its Host
/// fallback body to `maker`, returning `(dx, dw)`.
fn push_row_norm_bwd(
    maker: &mut Maker,
    (rows, cols): (u64, u64),
    (x, dy, msq, sc): (Value, Value, Value, Value),
) -> (Value, Value) {
    use crate::program::{Composite, Setting};
    let wide = (Element::F32, &[rows, cols][..]);
    let row = (Element::F32, &[rows][..]);
    let bwd_body = maker.body(&[x, dy, msq, sc]);
    let [bx, bdy, bmsq, bsc] = maker.program.bodies[bwd_body].args[..] else { unreachable!() };
    let bx32 = maker.op(bwd_body, Op::Convert, &[bx], wide);
    let bdy32 = maker.op(bwd_body, Op::Convert, &[bdy], wide);
    let bsc32 = maker.op(bwd_body, Op::Convert, &[bsc], (Element::F32, &[cols]));
    let bsc_b = maker.op(bwd_body, Op::Broadcast { dims: vec![1] }, &[bsc32], wide);
    let binv = maker.op(bwd_body, Op::Unary(Unary::Rsqrt), &[bmsq], row);
    let binv_b = maker.op(bwd_body, Op::Broadcast { dims: vec![0] }, &[binv], wide);
    let bdy_w = maker.op(bwd_body, Op::Binary(Binary::Multiply), &[bdy32, bsc_b], wide);
    let bprod = maker.op(bwd_body, Op::Binary(Binary::Multiply), &[bdy_w, bx32], wide);
    let bdot = maker.reduce(bwd_body, bprod, &[1], Binary::Add, 0);
    let bcols = maker.op(
        bwd_body,
        Op::Constant(Literal { bytes: (cols as f32).to_le_bytes().to_vec(), splat: true }),
        &[],
        row,
    );
    let bdot_m = maker.op(bwd_body, Op::Binary(Binary::Divide), &[bdot, bcols], row);
    let bcoeff = maker.op(bwd_body, Op::Binary(Binary::Divide), &[bdot_m, bmsq], row);
    let bcoeff_b = maker.op(bwd_body, Op::Broadcast { dims: vec![0] }, &[bcoeff], wide);
    let bcorr = maker.op(bwd_body, Op::Binary(Binary::Multiply), &[bx32, bcoeff_b], wide);
    let bdiff = maker.op(bwd_body, Op::Binary(Binary::Subtract), &[bdy_w, bcorr], wide);
    let bdx32 = maker.op(bwd_body, Op::Binary(Binary::Multiply), &[bdiff, binv_b], wide);
    let bdx = maker.op(bwd_body, Op::Convert, &[bdx32], (Element::Bf16, &[rows, cols]));
    let bnx = maker.op(bwd_body, Op::Binary(Binary::Multiply), &[bx32, binv_b], wide);
    let bdw_el = maker.op(bwd_body, Op::Binary(Binary::Multiply), &[bdy32, bnx], wide);
    let bdw_1d = maker.reduce(bwd_body, bdw_el, &[0], Binary::Add, 0);
    let bdw = maker.op(bwd_body, Op::Reshape, &[bdw_1d], (Element::F32, &[1, cols]));
    maker.program.bodies[bwd_body].results = vec![bdx, bdw];
    let bwd_fn = maker.program.functions.len();
    maker.program.functions.push(Function {
        name: "rime.row_norm_bwd".into(),
        body: bwd_body,
        params: vec![Param::default(); 4],
        results: vec![None; 2],
        spaces: vec![Space::Device; 2],
    });
    let dx = maker.value(Element::Bf16, &[rows, cols]);
    let dw = maker.value(Element::F32, &[1, cols]);
    let bwd_attrs = vec![
        ("kind".into(), Setting::Text("rmsnorm".into())),
        ("eps".into(), Setting::Float(1e-6)),
    ];
    maker.node(
        0,
        Op::Composite(Composite { name: "rime.row_norm_bwd".into(), version: 1, attrs: bwd_attrs, function: bwd_fn }),
        &[x, dy, msq, sc],
        vec![dx, dw],
    );
    (dx, dw)
}

/// A projection reads the activation, statistic and scale directly. The
/// normalized matrix (including any checkpoint views) needs no allocation.
#[test]
fn a_split_norm_binds_the_saved_statistic_without_a_matrix() {
    let (rows, cols) = (18944, 1024);
    let program = weighted_projection(rows, cols, 128, false);
    let device = DeviceTarget { sm_minor: 3, sm_count: 148, ..B200 };
    let target = Target { device: Some(device), devices: vec![0], ..Target::default() };
    let compiled = compile(program, &Options::default(), &target).unwrap();
    compiled.program.clone().checked().unwrap();
    let norm = compiled.steps.iter().find(|step| matches!(&step.action, Action::Launch(k) if k.name == "rime.row_norm_fwd")).unwrap();
    let product = compiled.steps.iter().find(|step| matches!(&step.action, Action::Launch(k) if k.name == "rime.gemm")).unwrap();
    assert!(norm.writes.iter().all(|&t| compiled.tensors[t].shape.bytes() <= rows as usize * 4));
    for t in compiled.inputs.iter().chain(&compiled.outputs[1..]) {
        assert!(product.reads.contains(t));
    }
    assert!(!compiled.tensors.iter().any(|t| t.in_workspace && t.shape.dims == [rows, cols]));

    // A 6-N-tile projection replays the staged norm six times to save 1 MB
    // without removing a launch, so the cost gate keeps the materialized norm.
    let wide = compile(weighted_projection(rows, cols, 1536, false), &Options::default(), &target).unwrap();
    assert!(wide.tensors.iter().any(|t| t.in_workspace && t.shape.dims == [rows, cols]));

    // Execute both portable definitions, including the saved msq and
    // the rounding before multiplication by a nonuniform fp32 scale.
    let original = weighted_projection(128, 128, 128, false);
    let mut projected = crate::flat::flat(&original).unwrap();
    crate::fusion::recognize(&mut projected, &device, false).unwrap();
    let ops = &projected.body_of(projected.main).nodes;
    assert!(ops.iter().any(|node| node.operands.len() == 4 && matches!(&node.op, Op::Composite(c) if c.name == "rime.gemm")));
    let host = |program| compile(program, &Options::default(), &Target::default()).unwrap();
    let (before, after) = (host(original), host(projected.checked().unwrap()));
    let mut random = Maker::new(19634).random;
    let inputs = vec![before.inputs.iter().map(|&i| random.tensor(&before.tensors[i].shape)).collect()];
    assert_eq!(run(&after, &inputs), run(&before, &inputs));
}

#[test]
fn weighted_row_norm_train_stays_sound_through_pjrt_recognition() {
    let program = weighted_projection(64, 128, 128, true);
    let (compiled, found, want) = both(&program, &mut Maker::new(19634).random);
    compiled.program.clone().checked().expect("recognized PJRT training program must stay well-typed and closed");
    let read_bf16 = |bytes: &[u8]| -> Vec<f64> {
        bytes.as_chunks::<2>().0.iter().map(|two| Number::read(Element::Bf16, two).float()).collect()
    };
    let read_f32 = |bytes: &[u8]| -> Vec<f64> {
        bytes.as_chunks::<4>().0.iter().map(|four| Number::read(Element::F32, four).float()).collect()
    };
    for (out_idx, is_f32) in [(0usize, false), (1, false), (2, true)] {
        let got = if is_f32 { read_f32(&found[0][out_idx]) } else { read_bf16(&found[0][out_idx]) };
        let exp = if is_f32 { read_f32(&want[0][out_idx]) } else { read_bf16(&want[0][out_idx]) };
        for (i, (g, e)) in got.into_iter().zip(exp).enumerate() {
            let tol = if is_f32 { 5e-2 * e.abs().max(1.0) } else { 2e-2 * e.abs().max(1.0) };
            assert!((g - e).abs() <= tol, "output {out_idx}[{i}]: got {g} want {e}");
        }
    }
}

#[test]
fn pjrt_fusion_adapter_preserves_gather_and_reverse_for_severed_side_cost_gate() {
    let device = DeviceTarget { sm_minor: 3, sm_count: 148, ..B200 };
    for (kind, expect_hooked) in [("gather", false), ("reverse", false), ("param", true)] {
        let mut m = Maker::new(41);
        let a = m.param(Element::Bf16, &[128, 32]);
        let b = m.param(Element::Bf16, &[32, 256]);
        let dot_op = Op::Dot(Dot { contract: vec![(1, 0)], ..Dot::default() });
        let dot = m.op(0, dot_op, &[a, b], (Element::F32, &[128, 256]));
        let make_side = |m: &mut Maker| match kind {
            "gather" => {
                let tbl = m.param(Element::F32, &[4, 256]);
                let idx = m.param(Element::S32, &[128]);
                let g = Gather {
                    from: vec![
                        Along { start: Some(0), at: None, size: 1 },
                        Along { start: None, at: Some(1), size: 256 },
                    ],
                    starts: vec![Some(0)],
                };
                m.op(0, Op::Gather(g), &[tbl, idx], (Element::F32, &[128, 256]))
            }
            "reverse" => {
                let src = m.param(Element::F32, &[128, 256]);
                m.op(0, Op::Reverse { dims: vec![0] }, &[src], (Element::F32, &[128, 256]))
            }
            "param" => m.param(Element::F32, &[128, 256]),
            _ => unreachable!(),
        };
        let s0 = make_side(&mut m);
        let s1 = make_side(&mut m);
        let add0 = m.op(0, Op::Binary(Binary::Add), &[dot, s0], (Element::F32, &[128, 256]));
        let add1 = m.op(0, Op::Binary(Binary::Add), &[add0, s1], (Element::F32, &[128, 256]));
        let out = m.op(0, Op::Convert, &[add1], (Element::Bf16, &[128, 256]));
        let mut prog = m.returns(&[out]);
        crate::fusion::recognize(&mut prog, &device, false).unwrap();
        let gemm = prog
            .body_of(prog.main)
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::Composite(c) if c.name == "rime.gemm" => Some(c),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected recognized rime.gemm for kind={kind}"));
        let has_hook = gemm.attrs.iter().any(|(k, _)| k == "hook");
        assert_eq!(
            has_hook, expect_hooked,
            "PJRT fusion adapter hook gate mismatch for kind={kind}: {:?}",
            gemm.attrs
        );
    }
}

/// A dead F32 accumulator may alias the sum. A BF16 product is
/// rounded before adding a residual, even when the sum cancels.
#[test]
fn fused_inplace_accumulate_aliases_dead_accumulator_in_compiled_pjrt_placement() {
    for escape_acc in [false, true] {
        let mut maker = Maker::new(91);
        let shape = (Element::Bf16, &[128, 128][..]);
        let acc_shape = (Element::F32, &[128, 128][..]);
        let a = maker.param(shape.0, shape.1);
        let b1 = maker.param(shape.0, shape.1);
        let b2 = maker.param(shape.0, shape.1);
        let dot_op = Op::Dot(Dot { contract: vec![(1, 1)], ..Dot::default() });
        let acc = maker.op(0, dot_op.clone(), &[a, b1], acc_shape);
        let prod = maker.op(0, dot_op, &[a, b2], acc_shape);
        let sum = maker.op(0, Op::Binary(Binary::Add), &[acc, prod], acc_shape);
        let program = if escape_acc {
            maker.returns(&[sum, acc])
        } else {
            maker.returns(&[sum])
        };
        let (compiled, found, expected) = both_on(&program, &mut maker.random, B200);
        assert_eq!(found, expected);
        let aliases = compiled.steps.iter().filter(|step| matches!(
            &step.action, Action::Launch(kernel)
                if kernel.name == "rime.gemm" && kernel.allows_alias(0, 2) && step.writes[0] == step.reads[2]
        ));
        assert_eq!(aliases.count(), usize::from(!escape_acc));
    }

    // The sum of products is 1 + 1/256, halfway between adjacent
    // BF16 values. Rounding to even before subtracting one gives zero.
    // Exercise:
    // (0) B200 (`TmaOutput(0)` dense) undonated parameter -> separate buffers, zero copies;
    // (1) A100 (`DeviceRet(0)` dense with `optional_updates = [(0, 2)]`) undonated parameter ->
    //     separate buffers, empty required `updates`, zero copies;
    // (2) A100 donated parameter -> in-place storage reuse (`writes[0] == reads[2]`), zero copies;
    // (3) A100 dead intermediate -> in-place storage reuse (`writes[0] == reads[2]`), zero copies,
    //     and `optional_updates` survives executable serialization round-trip.
    let row = |first, second| {
        let mut bytes = vec![0; 2 * 128];
        Number::Float(first).write(Element::Bf16, &mut bytes[..2]);
        Number::Float(second).write(Element::Bf16, &mut bytes[2..4]);
        bytes.repeat(128)
    };
    let mut minus_one = [0; 2];
    Number::Float(-1.0).write(Element::Bf16, &mut minus_one);
    let b200_target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let a100 = DeviceTarget {
        sm_major: 8,
        sm_minor: 0,
        arch_suffix: ArchSuffix::Base,
        smem_per_block_optin: 163 * 1024,
        ..B200
    };
    let a100_target = Target { device: Some(a100), devices: vec![0], ..Target::default() };
    let shape = (Element::Bf16, &[128, 128][..]);
    let dot_op = Op::Dot(Dot { contract: vec![(1, 1)], ..Dot::default() });
    let is_copy = |step: &crate::compile::Step| {
        matches!(step.action, Action::Copy)
            || matches!(&step.action, Action::Launch(k) if k.name == "loops")
    };

    for (tag, target, donated, expect_optional) in [
        ("b200_tma_undonated", &b200_target, false, false),
        ("a100_raw_undonated", &a100_target, false, true),
        ("a100_raw_donated", &a100_target, true, true),
    ] {
        let mut maker = Maker::new(92);
        let a = maker.param(shape.0, shape.1);
        let b = maker.param(shape.0, shape.1);
        let res = maker.param(shape.0, shape.1);
        if donated {
            maker.program.functions[0].params[2].alias = Some(0);
        }
        let prod = maker.op(0, dot_op.clone(), &[a, b], shape);
        let sum = maker.op(0, Op::Binary(Binary::Add), &[prod, res], shape);
        let program = maker.returns(&[sum]);
        let compiled = compile(program, &Options::default(), target).unwrap();
        let inputs = vec![vec![row(1.0, 1.0 / 256.0), row(1.0, 1.0), minus_one.repeat(128 * 128)]];
        let out = run(&compiled, &inputs);
        assert!(out[0][0].as_chunks::<2>().0.iter().all(|v| Number::read(Element::Bf16, v).float() == 0.0), "{tag}");
        assert!(compiled.steps.iter().all(|step| !is_copy(step)), "{tag}: unexpected copy step");
        assert!(compiled.steps.iter().all(|step| !matches!(
            &step.action, Action::Launch(kernel) if kernel.name == "rime.gemm" && !kernel.updates.is_empty()
        )), "{tag}");
        let gemm = compiled
            .steps
            .iter()
            .find(|step| matches!(&step.action, Action::Launch(k) if k.name == "rime.gemm"))
            .expect("fused rime.gemm launch");
        let Action::Launch(ref k) = gemm.action else { unreachable!() };
        assert_eq!(k.optional_updates == [(0, 2)], expect_optional, "{tag}: {:?}", k.optional_updates);
        assert_eq!(gemm.writes[0] == gemm.reads[2], donated, "{tag}");
    }

    // Dead intermediate BF16 residual (`res = dot(a, b0); sum = dot(a, b1) + res`).
    let mut maker = Maker::new(93);
    let a = maker.param(shape.0, shape.1);
    let b0 = maker.param(shape.0, shape.1);
    let b1 = maker.param(shape.0, shape.1);
    let res = maker.op(0, dot_op.clone(), &[a, b0], shape);
    let prod = maker.op(0, dot_op, &[a, b1], shape);
    let sum = maker.op(0, Op::Binary(Binary::Add), &[prod, res], shape);
    let program = maker.returns(&[sum]);
    let compiled = compile(program, &Options::default(), &a100_target).unwrap();
    let inputs = vec![vec![row(1.0, 1.0 / 256.0), row(-1.0, 0.0), row(1.0, 1.0)]];
    let out = run(&compiled, &inputs);
    assert!(out[0][0].as_chunks::<2>().0.iter().all(|v| Number::read(Element::Bf16, v).float() == 0.0));
    assert!(compiled.steps.iter().all(|step| !is_copy(step)), "dead intermediate must insert zero copies");
    let inplace = compiled.steps.iter().filter(|step| matches!(
        &step.action, Action::Launch(k) if k.name == "rime.gemm" && k.optional_updates == [(0, 2)] && k.updates.is_empty() && step.writes[0] == step.reads[2]
    ));
    assert_eq!(inplace.count(), 1, "dead intermediate BF16 residual must alias in place");
    // Round-trip `optional_updates` across executable serialization (`serial::FORMAT`).
    let bytes = crate::serial::write(&compiled, (b"", b""), &[0], a100_target.device.as_ref()).unwrap();
    let (reloaded, _) = crate::serial::read(&bytes, a100_target.device.as_ref()).unwrap();
    assert_eq!(run(&reloaded, &inputs), out);
    assert!(reloaded.steps.iter().any(|step| matches!(
        &step.action, Action::Launch(k) if k.name == "rime.gemm" && k.optional_updates == [(0, 2)] && k.updates.is_empty()
    )));
}

/// Compensated TwoSum `stablehlo.reduce` with `stablehlo.optimization_barrier` compiles to GPU
/// loops without folding `(a + b) - a` away, preserving the rounding error term on both host and
/// emulated GPU execution.
#[test]
fn compensated_reduce_with_optimization_barrier_preserves_error_term() {
    let mlir = r#"
"builtin.module"() <{sym_name = "jit_twosum"}> ({
  "func.func"() <{function_type = (tensor<2xf32>, tensor<2xf32>, tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>), sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<f32>, %arg3: tensor<f32>):
    %0:2 = "stablehlo.reduce"(%arg0, %arg1, %arg2, %arg3) <{dimensions = array<i64: 0>}> ({
    ^bb0(%arg4: tensor<f32>, %arg5: tensor<f32>, %arg6: tensor<f32>, %arg7: tensor<f32>):
      %1:2 = "stablehlo.optimization_barrier"(%arg4, %arg6) : (tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
      %2 = "stablehlo.add"(%1#0, %1#1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %3 = "stablehlo.subtract"(%2, %1#0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %4 = "stablehlo.subtract"(%2, %3) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %5 = "stablehlo.subtract"(%1#0, %4) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %6 = "stablehlo.subtract"(%1#1, %3) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %7 = "stablehlo.add"(%5, %6) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %8 = "stablehlo.add"(%arg5, %arg7) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %9 = "stablehlo.add"(%8, %7) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%2, %9) : (tensor<f32>, tensor<f32>) -> ()
    }) : (tensor<2xf32>, tensor<2xf32>, tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
    "func.return"(%0#0, %0#1) : (tensor<f32>, tensor<f32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let program = Program::read(mlir.as_bytes()).expect("reduce with optimization_barrier must parse");
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(program.clone(), &Options::default(), &target).expect("GPU loops compile");
    let host = compile(program, &Options::default(), &Target::default()).expect("host compile");
    let f32s = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // 2^24 + 0.25 rounds to 2^24 in fp32; TwoSum must recover exact error 0.25.
    let inputs = vec![vec![f32s(&[16_777_216.0, 0.25]), f32s(&[0.0, 0.0]), f32s(&[0.0]), f32s(&[0.0])]];
    let gpu_out = run(&compiled, &inputs);
    let host_out = run(&host, &inputs);
    assert_eq!(gpu_out, host_out);
    let sum = f32::from_le_bytes(gpu_out[0][0].as_slice().try_into().unwrap());
    let err = f32::from_le_bytes(gpu_out[0][1].as_slice().try_into().unwrap());
    assert_eq!(sum, 16_777_216.0);
    assert_eq!(err, 0.25, "TwoSum error must not fold away");
}

/// Cross-width `stablehlo.bitcast_convert` (`f32 <-> ui8[.., 4]`) aliases bytes without copying
/// on a single GPU and shards only leading dimensions across multiple devices.
#[test]
fn cross_width_bitcast_convert_runs_on_gpu_and_shards_leading_axes() {
    let mlir = r#"
"builtin.module"() <{sym_name = "jit_bitcast"}> ({
  "func.func"() <{function_type = (tensor<8xf32>, tensor<8x4xui8>) -> tensor<8xf32>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%x: tensor<8xf32>, %zero: tensor<8x4xui8>):
    %bytes = "stablehlo.bitcast_convert"(%x) : (tensor<8xf32>) -> tensor<8x4xui8>
    %mixed = "stablehlo.xor"(%bytes, %zero) : (tensor<8x4xui8>, tensor<8x4xui8>) -> tensor<8x4xui8>
    %back = "stablehlo.bitcast_convert"(%mixed) : (tensor<8x4xui8>) -> tensor<8xf32>
    "func.return"(%back) : (tensor<8xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let program = Program::read(mlir.as_bytes()).expect("cross-width bitcast_convert must parse");
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(program.clone(), &Options::default(), &target).expect("GPU compile");
    let host = compile(program, &Options::default(), &Target::default()).expect("host compile");
    let vals: Vec<f32> = vec![0.0, -1.5, 3.25, 1e-6, 42.0, f32::from_bits(0x3f80_0001), -0.0, 12345.5];
    let x_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inputs = vec![vec![x_bytes.clone(), vec![0u8; 32]]];
    assert_eq!(run(&compiled, &inputs), run(&host, &inputs));
    assert_eq!(run(&compiled, &inputs)[0][0], x_bytes);

    // Multi-device sharding: split leading dim across 2 devices, keeping the trailing 4-byte axis whole.
    let sharded_mlir = r#"
"builtin.module"() <{sym_name = "jit_bitcast_sharded"}> ({
  "sdy.mesh"() <{mesh = #sdy.mesh<["x"=2]>, sym_name = "mesh"}> {stablehlo.mesh = {axes = [{name = "x", size = 2 : i64}]}} : () -> ()
  "func.func"() <{arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}], function_type = (tensor<8xf32>) -> tensor<8x4xui8>, res_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}], sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%x: tensor<8xf32>):
    %bytes = "stablehlo.bitcast_convert"(%x) : (tensor<8xf32>) -> tensor<8x4xui8>
    "func.return"(%bytes) : (tensor<8x4xui8>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let sharded = Program::read(sharded_mlir.as_bytes()).expect("sharded cross-width bitcast must parse");
    let two_dev = Target { device: Some(B200), devices: vec![0, 1], ..Target::default() };
    let opts = Options { partitions: 2, ..Options::default() };
    let compiled = compile(sharded, &opts, &two_dev).expect("2-device cross-width bitcast compile");
    assert_eq!(compiled.results, [Shape { element: Element::U8, dims: vec![4, 4] }]);

    // Feeding a cross-width bitcast directly into a recognized `rime-fusion` prologue (`scale * x`
    // before a dot) must not treat `Op::BitcastBytes` as a 1:1 elementwise op in `rime-fusion`.
    let fused_mlir = r#"
"builtin.module"() <{sym_name = "jit_bitcast_fusion"}> ({
  "func.func"() <{function_type = (tensor<64x128xbf16>, tensor<128xf32>, tensor<128x4xui8>, tensor<128x128xbf16>) -> tensor<64x128xf32>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%x: tensor<64x128xbf16>, %sc_in: tensor<128xf32>, %zero: tensor<128x4xui8>, %w: tensor<128x128xbf16>):
    %sc_bytes = "stablehlo.bitcast_convert"(%sc_in) : (tensor<128xf32>) -> tensor<128x4xui8>
    %sc_same = "stablehlo.xor"(%sc_bytes, %zero) : (tensor<128x4xui8>, tensor<128x4xui8>) -> tensor<128x4xui8>
    %sc = "stablehlo.bitcast_convert"(%sc_same) : (tensor<128x4xui8>) -> tensor<128xf32>
    %sc_b = "stablehlo.broadcast_in_dim"(%sc) <{broadcast_dimensions = array<i64: 1>}> : (tensor<128xf32>) -> tensor<64x128xf32>
    %xf = "stablehlo.convert"(%x) : (tensor<64x128xbf16>) -> tensor<64x128xf32>
    %scaled = "stablehlo.multiply"(%xf, %sc_b) : (tensor<64x128xf32>, tensor<64x128xf32>) -> tensor<64x128xf32>
    %scaled_bf16 = "stablehlo.convert"(%scaled) : (tensor<64x128xf32>) -> tensor<64x128xbf16>
    %out = "stablehlo.dot_general"(%scaled_bf16, %w) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xf32>
    "func.return"(%out) : (tensor<64x128xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let fused_prog = Program::read(fused_mlir.as_bytes()).expect("bitcast-into-fusion parses");
    let h100_1sm = Target::cuda_offline("h100:1", &[("sm_count".into(), crate::Value::Integer(1))]).unwrap();
    let fused_gpu = compile(fused_prog.clone(), &Options::default(), &h100_1sm).expect("bitcast-fusion GPU compile");
    let fused_host = compile(fused_prog, &Options::default(), &Target::default()).expect("bitcast-fusion host compile");
    let mut fused_rng = Maker::new(207322).random;
    let sc_bytes: Vec<u8> = (0..128).flat_map(|i| (0.5f32 + (i as f32) * 0.01).to_le_bytes()).collect();
    let fused_in = vec![vec![
        fused_rng.tensor(&Shape { element: Element::Bf16, dims: vec![64, 128] }),
        sc_bytes,
        vec![0u8; 128 * 4],
        fused_rng.tensor(&Shape { element: Element::Bf16, dims: vec![128, 128] }),
    ]];
    let got_f = run(&fused_gpu, &fused_in);
    let want_f = run(&fused_host, &fused_in);
    let got_v: Vec<f32> = got_f[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let want_v: Vec<f32> = want_f[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    for (i, (g, e)) in got_v.into_iter().zip(want_v).enumerate() {
        assert!(g.is_finite() && e.is_finite(), "non-finite at {i}: got {g} want {e}");
        assert!((g - e).abs() <= 1e-2 * e.abs().max(1.0), "bitcast-fusion[{i}]: got {g} want {e}");
    }
}

/// Widened `dot(convert_f32(bf16), convert_f32(bf16)) -> f32` with `HIGHEST` precision lowers to
/// tensor-core `rime.gemm` instead of scalar `loops`, matching FP32 truth (also exercising
/// offline CUDA topology creation and parallel compilation).
#[test]
fn widened_bf16_dot_highest_lowers_to_tensor_core_gemm_on_offline_cuda_target() {
    let make_mlir = |m: usize, k: usize, n: usize| {
        format!(
            r#"
"builtin.module"() <{{sym_name = "jit_vocab_head"}}> ({{
  "func.func"() <{{function_type = (tensor<{m}x{k}xbf16>, tensor<{n}x{k}xbf16>, tensor<{k}x{n}xbf16>) -> (tensor<{m}x{n}xf32>, tensor<{m}x{n}xf32>), sym_name = "main", sym_visibility = "public"}}> ({{
  ^bb0(%x: tensor<{m}x{k}xbf16>, %w: tensor<{n}x{k}xbf16>, %w2: tensor<{k}x{n}xbf16>):
    %xf = "stablehlo.convert"(%x) : (tensor<{m}x{k}xbf16>) -> tensor<{m}x{k}xf32>
    %wf = "stablehlo.convert"(%w) : (tensor<{n}x{k}xbf16>) -> tensor<{n}x{k}xf32>
    %wt = "stablehlo.transpose"(%wf) <{{permutation = array<i64: 1, 0>}}> : (tensor<{n}x{k}xf32>) -> tensor<{k}x{n}xf32>
    %y1 = "stablehlo.dot_general"(%xf, %wt) <{{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}}> : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>
    %w2f = "stablehlo.convert"(%w2) : (tensor<{k}x{n}xbf16>) -> tensor<{k}x{n}xf32>
    %y2 = "stablehlo.dot_general"(%xf, %w2f) <{{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}}> : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>
    "func.return"(%y1, %y2) : (tensor<{m}x{n}xf32>, tensor<{m}x{n}xf32>) -> ()
  }}) : () -> ()
}}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()
"#
        )
    };
    let b300_8 = Target::cuda_offline("b300:8", &[]).expect("b300:8 offline target");
    assert_eq!(b300_8.devices.len(), 8);
    assert_eq!(b300_8.device.unwrap().sm_major, 10);
    assert_eq!(b300_8.device.unwrap().sm_minor, 3);
    let h100 = Target::cuda_offline("h100:1", &[]).expect("h100:1 offline target");
    assert_eq!(h100.device.unwrap().sm_major, 9);
    // Use a full-sized vocab-head-like projection on 132-SM H100 (above `folded()`'s L2 threshold)
    // to prove widened HIGHEST bf16 dots route to `rime.gemm` rather than scalar `loops`.
    let wide_mlir = make_mlir(256, 4096, 2048);
    let wide_program = Program::read(wide_mlir.as_bytes()).expect("wide widened dot must parse");
    let wide_compiled = compile(wide_program, &Options::default(), &h100).expect("offline H100 compile");
    let gemms = wide_compiled
        .steps
        .iter()
        .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm"))
        .count();
    let loops = wide_compiled
        .steps
        .iter()
        .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"))
        .count();
    assert_eq!(gemms, 2, "both widened bf16 dots must lower to rime.gemm");
    assert_eq!(loops, 0, "widened bf16 dots must not fall back to scalar loops");

    // Verify numerical parity against host FP32 reference on 1-SM H100 (so 64x128x128 also hits
    // `rime.gemm` and executes fast under `ptx_eval`) plus offline Executable serialization.
    let h100_1sm = Target::cuda_offline("h100:1", &[("sm_count".into(), crate::Value::Integer(1))])
        .expect("1-SM h100 target");
    let small_mlir = make_mlir(64, 128, 128);
    let program = Program::read(small_mlir.as_bytes()).expect("widened dot must parse");
    let mut random = Maker::new(20736).random;
    let (small_compiled, found, want) = both_on(&program, &mut random, h100_1sm.device.unwrap());
    assert_eq!(
        small_compiled
            .steps
            .iter()
            .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm"))
            .count(),
        2
    );
    for out_idx in 0..2 {
        let got: Vec<f32> = found[0][out_idx].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let exp: Vec<f32> = want[0][out_idx].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        for (i, (g, e)) in got.into_iter().zip(exp).enumerate() {
            assert!((g - e).abs() <= 1e-2 * e.abs().max(1.0), "out[{out_idx}][{i}]: got {g} want {e}");
        }
    }
    let offline = crate::client::Executable::compile_offline(&h100, wide_mlir.as_bytes(), &[]).expect("offline executable");
    assert!(offline.code_bytes() > 0);
    let serialized = offline.serialize().expect("offline executable serializes");
    assert!(!serialized.is_empty());

    // Offline-compiled artifact defaults to PTX 8.7 (CUDA 12.8 floor), so it loads onto both a
    // CUDA 12.8 (`8.7`) and newer (`9.1`) live device with non-zero clock, while refusing an older
    // driver PTX ISA (`8.6`) or mismatched SM count.
    assert_eq!((h100.device.unwrap().driver_ptx_major, h100.device.unwrap().driver_ptx_minor), (8, 7));
    let live_h100_128 = DeviceTarget {
        clock_mhz: 1980,
        driver_ptx_major: 8,
        driver_ptx_minor: 7,
        ..h100.device.unwrap()
    };
    assert!(crate::serial::read(&serialized, Some(&live_h100_128)).is_ok());
    let live_h100 = DeviceTarget {
        driver_ptx_major: 9,
        driver_ptx_minor: 1,
        ..live_h100_128
    };
    assert!(crate::serial::read(&serialized, Some(&live_h100)).is_ok());
    let older_driver = DeviceTarget {
        driver_ptx_major: 8,
        driver_ptx_minor: 6,
        ..live_h100
    };
    assert!(crate::serial::read(&serialized, Some(&older_driver)).is_err());
    let wrong_sms = DeviceTarget { sm_count: 114, ..live_h100 };
    assert!(crate::serial::read(&serialized, Some(&wrong_sms)).is_err());
    // Explicit `driver_ptx` option in offline topology controls the artifact's required ISA.
    let h100_91 = Target::cuda_offline("h100:1", &[("driver_ptx".into(), crate::Value::Text("9.1".into()))])
        .expect("explicit driver_ptx=9.1");
    assert_eq!((h100_91.device.unwrap().driver_ptx_major, h100_91.device.unwrap().driver_ptx_minor), (9, 1));
    let off_91 = crate::client::Executable::compile_offline(&h100_91, wide_mlir.as_bytes(), &[]).unwrap();
    let bytes_91 = off_91.serialize().unwrap();
    assert!(crate::serial::read(&bytes_91, Some(&h100.device.unwrap())).is_err());
    assert!(crate::serial::read(&bytes_91, Some(&live_h100)).is_ok());
}

/// Matrix-first `dot_general(w [K, N], x [M, K])` followed by `transpose([1, 0])` (as
/// `jnp.einsum("dv,bd->bv", w, x)` lowers) swaps operands and cancels the output transpose,
/// compiling to a single `rime.gemm` with zero transpose launches or extra workspace.
#[test]
fn matrix_first_dot_with_output_transpose_avoids_weight_transpose_and_workspace() {
    let make_mlir = |m: usize, k: usize, n: usize| {
        format!(
            r#"
"builtin.module"() <{{sym_name = "jit_matrix_first"}}> ({{
  "func.func"() <{{function_type = (tensor<{k}x{n}xbf16>, tensor<{m}x{k}xbf16>) -> tensor<{m}x{n}xf32>, sym_name = "main", sym_visibility = "public"}}> ({{
  ^bb0(%w: tensor<{k}x{n}xbf16>, %x: tensor<{m}x{k}xbf16>):
    %raw = "stablehlo.dot_general"(%w, %x) <{{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [1]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}}> : (tensor<{k}x{n}xbf16>, tensor<{m}x{k}xbf16>) -> tensor<{n}x{m}xf32>
    %out = "stablehlo.transpose"(%raw) <{{permutation = array<i64: 1, 0>}}> : (tensor<{n}x{m}xf32>) -> tensor<{m}x{n}xf32>
    "func.return"(%out) : (tensor<{m}x{n}xf32>) -> ()
  }}) : () -> ()
}}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()
"#
        )
    };
    let h100 = Target::cuda_offline("h100:1", &[]).expect("h100:1");
    // Wave-filling M=1024 keeps unsplit `rime.gemm` with zero weight-transpose or split-K scratch.
    let wide_program = Program::read(make_mlir(1024, 4096, 4096).as_bytes()).expect("matrix-first dot parses");
    let compiled = compile(wide_program, &Options::default(), &h100).expect("H100 compile");
    let gemms = compiled
        .steps
        .iter()
        .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm"))
        .count();
    let loops = compiled
        .steps
        .iter()
        .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"))
        .count();
    assert_eq!(gemms, 1, "matrix-first einsum must compile to one rime.gemm");
    assert_eq!(loops, 0, "matrix-first einsum must not emit weight or output transpose loops");
    assert_eq!(compiled.workspace, 0, "no weight-transpose workspace should be allocated");

    // Original underfilled M=256 shape must likewise emit zero transpose launches or transpose
    // workspace; only the selected split-K `rime.gemm` plan's own scratch is allowed.
    let underfilled_program = Program::read(make_mlir(256, 4096, 4096).as_bytes()).expect("M=256 dot parses");
    let underfilled = compile(underfilled_program, &Options::default(), &h100).expect("H100 M=256 compile");
    assert_eq!(underfilled.steps.len(), 1, "M=256 matrix-first einsum must compile to one step");
    let Action::Launch(k) = &underfilled.steps[0].action else {
        panic!("expected rime.gemm launch for M=256, got {:?}", underfilled.steps[0].action);
    };
    assert_eq!(k.name, "rime.gemm", "M=256 matrix-first einsum must not emit transpose loops");
    let split_scratch: u64 = k.scratch.iter().map(|&b| b.next_multiple_of(rime_graph::ALIGN)).sum();
    assert_eq!(
        underfilled.workspace,
        split_scratch,
        "M=256 matrix-first einsum workspace must hold only split-K scratch, not weight/output transpose"
    );

    let h100_1sm = Target::cuda_offline("h100:1", &[("sm_count".into(), crate::Value::Integer(1))])
        .expect("1-SM h100 target");
    let small_program = Program::read(make_mlir(64, 128, 256).as_bytes()).expect("small matrix-first dot parses");
    let mut random = Maker::new(20749).random;
    let (_, found, want) = both_on(&small_program, &mut random, h100_1sm.device.unwrap());
    let got: Vec<f32> = found[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let exp: Vec<f32> = want[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    for (i, (g, e)) in got.into_iter().zip(exp).enumerate() {
        assert!((g - e).abs() <= 1e-2 * e.abs().max(1.0), "out[{i}]: got {g} want {e}");
    }

    // Without a cancelling consumer transpose, a training-shaped product whose f32 output is far
    // larger than its bf16 weight (`out = 33.5 MB >> w = 512 KB`) must transpose the smaller
    // weight rather than allocating and transposing the larger output.
    let no_tx_mlir = r#"
"builtin.module"() <{sym_name = "jit_matrix_first_large_out"}> ({
  "func.func"() <{function_type = (tensor<128x2048xbf16>, tensor<4096x128xbf16>) -> tensor<2048x4096xf32>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%w: tensor<128x2048xbf16>, %x: tensor<4096x128xbf16>):
    %raw = "stablehlo.dot_general"(%w, %x) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [1]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<128x2048xbf16>, tensor<4096x128xbf16>) -> tensor<2048x4096xf32>
    "func.return"(%raw) : (tensor<2048x4096xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let no_tx_prog = Program::read(no_tx_mlir.as_bytes()).expect("large-out dot parses");
    let no_tx_compiled = compile(no_tx_prog, &Options::default(), &h100).expect("large-out H100 compile");
    assert!(
        no_tx_compiled.workspace <= 1024 * 1024,
        "expected weight transpose (<=1 MB workspace), not 33 MB output transpose: got {} B",
        no_tx_compiled.workspace
    );
}

/// Lossless `bf16 -> f32 -> bf16` cast round-trips on GEMM operands cancel in `simplify` so
/// `product_fusion` never wraps `A`/`B` in no-op software-staged prologues and both operands keep
/// hardware TMA descriptors on H100 and B300; lossy `f32 -> bf16 -> f32` round-trips are preserved.
#[test]
fn lossless_cast_roundtrip_on_gemm_operands_keeps_hardware_tma() {
    let head_mlir = r#"
"builtin.module"() <{sym_name = "jit_untied_head_cast_roundtrip"}> ({
  "func.func"() <{function_type = (tensor<256x4096xbf16>, tensor<4096x2048xbf16>) -> tensor<256x2048xf32>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%x: tensor<256x4096xbf16>, %w: tensor<4096x2048xbf16>):
    %xw = "stablehlo.convert"(%x) : (tensor<256x4096xbf16>) -> tensor<256x4096xf32>
    %ww = "stablehlo.convert"(%w) : (tensor<4096x2048xbf16>) -> tensor<4096x2048xf32>
    %xn = "stablehlo.convert"(%xw) : (tensor<256x4096xf32>) -> tensor<256x4096xbf16>
    %wn = "stablehlo.convert"(%ww) : (tensor<4096x2048xf32>) -> tensor<4096x2048xbf16>
    %y = "stablehlo.dot_general"(%xn, %wn) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<256x4096xbf16>, tensor<4096x2048xbf16>) -> tensor<256x2048xf32>
    "func.return"(%y) : (tensor<256x2048xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    for sku in ["h100:1", "b300:1"] {
        let target = Target::cuda_offline(sku, &[]).unwrap();
        let prog = Program::read(head_mlir.as_bytes()).unwrap();
        let compiled = compile(prog, &Options::default(), &target).unwrap();
        let gemm_steps: Vec<_> = compiled
            .steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) if k.name == "rime.gemm" => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(gemm_steps.len(), 1, "{sku}: expected exactly one rime.gemm step, got {}", gemm_steps.len());
        assert!(
            !compiled
                .steps
                .iter()
                .any(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops")),
            "{sku}: lossless cast round-trips must cancel without loop kernels"
        );
        let gemm_launches = &gemm_steps[0].launches;
        assert!(
            matches!(gemm_launches.len(), 1 | 2),
            "{sku}: expected 1 direct or 2 ordered split-K launches in the single rime.gemm step, got {}",
            gemm_launches.len()
        );
        let roles0 = &gemm_launches[0].code.abi.param_roles;
        assert!(
            roles0.contains(&rime_ptx::codegen::abi::FormalParamRole::TmaInput(0))
                && roles0.contains(&rime_ptx::codegen::abi::FormalParamRole::TmaInput(1)),
            "{sku}: both A and B must keep hardware TmaInput(0/1) roles (no software-staged no-op prologue), got {roles0:?}",
        );
        if gemm_launches.len() == 1 {
            assert_eq!(compiled.workspace, 0, "{sku}: no workspace expected for single-launch bare TMA GEMM");
        } else {
            let roles1 = &gemm_launches[1].code.abi.param_roles;
            assert!(
                roles0.contains(&rime_ptx::codegen::abi::FormalParamRole::Scratch(0))
                    && roles1.contains(&rime_ptx::codegen::abi::FormalParamRole::Scratch(0))
                    && roles1.contains(&rime_ptx::codegen::abi::FormalParamRole::DeviceRet(0)),
                "{sku}: ordered split-K pair must hand off Scratch(0) from sums to finish and write DeviceRet(0), got sums={roles0:?} finish={roles1:?}",
            );
            assert!(
                gemm_launches[0].zeroed_scratch.is_empty()
                    && gemm_launches[1].zeroed_scratch.is_empty(),
                "{sku}: ordered split-K pair must not zero scratch"
            );
        }
    }

    // Lossy round-trips (`f32 -> bf16 -> f32`, `bf16 -> f16 -> bf16`, `s8 -> u16 -> s8`) must NOT cancel.
    let lossy_mlir = r#"
"builtin.module"() <{sym_name = "jit_lossy_roundtrip"}> ({
  "func.func"() <{function_type = (tensor<4xf32>, tensor<2xbf16>, tensor<2xi8>) -> (tensor<4xf32>, tensor<2xbf16>, tensor<2xi8>), sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%x: tensor<4xf32>, %b: tensor<2xbf16>, %s: tensor<2xi8>):
    %b0 = "stablehlo.convert"(%x) : (tensor<4xf32>) -> tensor<4xbf16>
    %f0 = "stablehlo.convert"(%b0) : (tensor<4xbf16>) -> tensor<4xf32>
    %h0 = "stablehlo.convert"(%b) : (tensor<2xbf16>) -> tensor<2xf16>
    %b1 = "stablehlo.convert"(%h0) : (tensor<2xf16>) -> tensor<2xbf16>
    %u0 = "stablehlo.convert"(%s) : (tensor<2xi8>) -> tensor<2xui16>
    %s1 = "stablehlo.convert"(%u0) : (tensor<2xui16>) -> tensor<2xi8>
    "func.return"(%f0, %b1, %s1) : (tensor<4xf32>, tensor<2xbf16>, tensor<2xi8>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let lossy = Program::read(lossy_mlir.as_bytes()).unwrap();
    let compiled = compile(lossy, &Options::default(), &Target::default()).unwrap();
    let input_f: Vec<u8> = [1.0001f32, 1.0 + 1.0 / 256.0, std::f32::consts::PI, -0.33333334]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    // 1e10 fits in bf16 (~3.39e38) but overflows f16 (65504) to +inf, so bf16->f16->bf16 is lossy.
    let mut input_b = vec![0u8; 4];
    Number::Float(1e10).write(Element::Bf16, &mut input_b[0..2]);
    Number::Float(1.0).write(Element::Bf16, &mut input_b[2..4]);
    let input_s = vec![(-1i8) as u8, 7u8];
    let out = run(&compiled, &vec![vec![input_f, input_b.clone(), input_s]]);
    let got: Vec<f32> = out[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    assert_eq!(got[0], 1.0, "lossy f32->bf16->f32 must still round 1.0001 to 1.0");
    assert_ne!(got[2], std::f32::consts::PI, "lossy f32->bf16->f32 must still round pi");
    assert_ne!(&out[0][1][0..2], &input_b[0..2], "lossy bf16->f16->bf16 must still overflow 1e10");

    // Bit-observed IEEE NaN payload canonicalization: `BF16`, `F16`, and `F32` round trips whose
    // bits are inspected through `Bitcast` — directly or after payload-forwarding ops (`Sign`,
    // `Tanh`, identity `Convert`) — must NOT cancel, preserving quiet/canonical NaNs on both
    // Host (`number.rs`) and Device PTX (`semantics.rs:451-463`, `loops/math.rs:384-389,524-526`).
    {
        let mut maker = Maker::new(207374);
        let u_bf = maker.param(Element::U16, &[4]);
        let u_f16 = maker.param(Element::U16, &[4]);
        let u_f32 = maker.param(Element::U32, &[4]);

        let bf = maker.op(0, Op::Bitcast, &[u_bf], (Element::Bf16, &[4]));
        let bf_w = maker.op(0, Op::Convert, &[bf], (Element::F32, &[4]));
        let bf_n = maker.op(0, Op::Convert, &[bf_w], (Element::Bf16, &[4]));
        let out_bf = maker.op(0, Op::Bitcast, &[bf_n], (Element::U16, &[4]));

        let h = maker.op(0, Op::Bitcast, &[u_f16], (Element::F16, &[4]));
        let h_w = maker.op(0, Op::Convert, &[h], (Element::F32, &[4]));
        let h_n = maker.op(0, Op::Convert, &[h_w], (Element::F16, &[4]));
        let out_f16 = maker.op(0, Op::Bitcast, &[h_n], (Element::U16, &[4]));

        let f = maker.op(0, Op::Bitcast, &[u_f32], (Element::F32, &[4]));
        let f_w = maker.op(0, Op::Convert, &[f], (Element::F64, &[4]));
        let f_n = maker.op(0, Op::Convert, &[f_w], (Element::F32, &[4]));
        let out_f32 = maker.op(0, Op::Bitcast, &[f_n], (Element::U32, &[4]));

        // Separate F32 round trips feeding `Sign`, `Tanh`, and identity `Convert` -> `Bitcast`.
        let mut f32_after = |post: Op| {
            let p = maker.param(Element::U32, &[4]);
            let x = maker.op(0, Op::Bitcast, &[p], (Element::F32, &[4]));
            let wide = maker.op(0, Op::Convert, &[x], (Element::F64, &[4]));
            let back = maker.op(0, Op::Convert, &[wide], (Element::F32, &[4]));
            let done = maker.op(0, post, &[back], (Element::F32, &[4]));
            maker.op(0, Op::Bitcast, &[done], (Element::U32, &[4]))
        };
        let out_sign = f32_after(Op::Unary(Unary::Sign));
        let out_tanh = f32_after(Op::Unary(Unary::Tanh));
        let out_id = f32_after(Op::Convert);

        let prog = maker.returns(&[out_bf, out_f16, out_f32, out_sign, out_tanh, out_id]);
        let host_compiled = compile(prog.clone(), &Options::default(), &Target::default()).expect("host compile");
        let dev_target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let dev_compiled = compile(prog, &Options::default(), &dev_target).expect("device compile");
        let f32_nans: Vec<u8> = [0x7fc0_0001u32, 0xffc0_0001u32, 0x7f80_0001u32, 0xff80_0001u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let inputs = vec![vec![
            [0x7fc1u16, 0xffc1u16, 0x7f81u16, 0xff81u16].into_iter().flat_map(u16::to_le_bytes).collect(),
            [0x7e01u16, 0xfe01u16, 0x7c01u16, 0xfc01u16].into_iter().flat_map(u16::to_le_bytes).collect(),
            f32_nans.clone(),
            f32_nans.clone(),
            f32_nans.clone(),
            f32_nans,
        ]];
        let as_u16 = |bytes: &[u8]| bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect::<Vec<_>>();
        let as_u32 = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect::<Vec<_>>();

        let host_out = run(&host_compiled, &inputs);
        assert_eq!(as_u16(&host_out[0][0]), [0x7fc0, 0xffc0, 0x7fc0, 0xffc0]);
        assert_eq!(as_u16(&host_out[0][1]), [0x7e00, 0xfe00, 0x7e00, 0xfe00]);
        assert_eq!(as_u32(&host_out[0][2]), [0x7fc0_0000, 0xffc0_0000, 0x7fc0_0000, 0xffc0_0000]);
        assert_eq!(as_u32(&host_out[0][3]), [0x7fc0_0000, 0xffc0_0000, 0x7fc0_0000, 0xffc0_0000]);
        assert_eq!(as_u32(&host_out[0][5]), [0x7fc0_0000, 0xffc0_0000, 0x7fc0_0000, 0xffc0_0000]);

        // Exact PTX outputs: BF16/F16 canonicalize to 0x7fff; F32->F64->F32 preserves quiet
        // payloads and quiets signaling inputs (bit 22 set) for both signs.
        let dev_out = run(&dev_compiled, &inputs);
        assert_eq!(as_u16(&dev_out[0][0]), [0x7fff, 0x7fff, 0x7fff, 0x7fff], "PTX BF16 NaN");
        assert_eq!(as_u16(&dev_out[0][1]), [0x7fff, 0x7fff, 0x7fff, 0x7fff], "PTX F16 NaN");
        let want_ptx_f32 = [0x7fc0_0001u32, 0xffc0_0001, 0x7fc0_0001, 0xffc0_0001];
        assert_eq!(as_u32(&dev_out[0][2]), want_ptx_f32, "PTX direct F32->F64->F32");
        assert_eq!(as_u32(&dev_out[0][3]), want_ptx_f32, "PTX F32->F64->F32->Sign");
        assert_eq!(as_u32(&dev_out[0][4]), want_ptx_f32, "PTX F32->F64->F32->Tanh");
        assert_eq!(as_u32(&dev_out[0][5]), want_ptx_f32, "PTX F32->F64->F32->identity Convert");
    }
}

/// Unrolled multi-layer loops that slice per-layer weights and stamp the layer index into
/// output buffers must compile to a single parameterized loop kernel across all layers,
/// preserve exact GPU results, and deduplicate their `Arc<Code>` across AOT serialization.
#[test]
fn unrolled_layer_loops_share_one_parameterized_kernel_and_serialize_code_once() {
    let mlir = r#"
"builtin.module"() <{sym_name = "jit_unrolled_layer_loops"}> ({
  "func.func"() <{arg_attrs = [{}, {tf.aliasing_output = 0 : i32}, {tf.aliasing_output = 1 : i32}], function_type = (tensor<4x16xf32>, tensor<16xf32>, tensor<4x16xi32>) -> (tensor<16xf32>, tensor<4x16xi32>), sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%weights: tensor<4x16xf32>, %x0: tensor<16xf32>, %ids0: tensor<4x16xi32>):
    %z0 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %c1 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
    %c2 = "stablehlo.constant"() <{value = dense<2> : tensor<i32>}> : () -> tensor<i32>
    %c3 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>

    %w0 = "stablehlo.slice"(%weights) <{start_indices = array<i64: 0, 0>, limit_indices = array<i64: 1, 16>, strides = array<i64: 1, 1>}> : (tensor<4x16xf32>) -> tensor<1x16xf32>
    %w0r = "stablehlo.reshape"(%w0) : (tensor<1x16xf32>) -> tensor<16xf32>
    %x1 = "stablehlo.multiply"(%x0, %w0r) : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
    %x1b = "stablehlo.optimization_barrier"(%x1) : (tensor<16xf32>) -> tensor<16xf32>
    %i0 = "stablehlo.broadcast_in_dim"(%z0) <{broadcast_dimensions = array<i64>}> : (tensor<i32>) -> tensor<1x16xi32>
    %ids1 = "stablehlo.dynamic_update_slice"(%ids0, %i0, %z0, %z0) : (tensor<4x16xi32>, tensor<1x16xi32>, tensor<i32>, tensor<i32>) -> tensor<4x16xi32>
    %ids1b = "stablehlo.optimization_barrier"(%ids1) : (tensor<4x16xi32>) -> tensor<4x16xi32>

    %w1 = "stablehlo.slice"(%weights) <{start_indices = array<i64: 1, 0>, limit_indices = array<i64: 2, 16>, strides = array<i64: 1, 1>}> : (tensor<4x16xf32>) -> tensor<1x16xf32>
    %w1r = "stablehlo.reshape"(%w1) : (tensor<1x16xf32>) -> tensor<16xf32>
    %x2 = "stablehlo.multiply"(%x1b, %w1r) : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
    %x2b = "stablehlo.optimization_barrier"(%x2) : (tensor<16xf32>) -> tensor<16xf32>
    %i1 = "stablehlo.broadcast_in_dim"(%c1) <{broadcast_dimensions = array<i64>}> : (tensor<i32>) -> tensor<1x16xi32>
    %ids2 = "stablehlo.dynamic_update_slice"(%ids1b, %i1, %c1, %z0) : (tensor<4x16xi32>, tensor<1x16xi32>, tensor<i32>, tensor<i32>) -> tensor<4x16xi32>
    %ids2b = "stablehlo.optimization_barrier"(%ids2) : (tensor<4x16xi32>) -> tensor<4x16xi32>

    %w2 = "stablehlo.slice"(%weights) <{start_indices = array<i64: 2, 0>, limit_indices = array<i64: 3, 16>, strides = array<i64: 1, 1>}> : (tensor<4x16xf32>) -> tensor<1x16xf32>
    %w2r = "stablehlo.reshape"(%w2) : (tensor<1x16xf32>) -> tensor<16xf32>
    %x3 = "stablehlo.multiply"(%x2b, %w2r) : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
    %x3b = "stablehlo.optimization_barrier"(%x3) : (tensor<16xf32>) -> tensor<16xf32>
    %i2 = "stablehlo.broadcast_in_dim"(%c2) <{broadcast_dimensions = array<i64>}> : (tensor<i32>) -> tensor<1x16xi32>
    %ids3 = "stablehlo.dynamic_update_slice"(%ids2b, %i2, %c2, %z0) : (tensor<4x16xi32>, tensor<1x16xi32>, tensor<i32>, tensor<i32>) -> tensor<4x16xi32>
    %ids3b = "stablehlo.optimization_barrier"(%ids3) : (tensor<4x16xi32>) -> tensor<4x16xi32>

    %w3 = "stablehlo.slice"(%weights) <{start_indices = array<i64: 3, 0>, limit_indices = array<i64: 4, 16>, strides = array<i64: 1, 1>}> : (tensor<4x16xf32>) -> tensor<1x16xf32>
    %w3r = "stablehlo.reshape"(%w3) : (tensor<1x16xf32>) -> tensor<16xf32>
    %x4 = "stablehlo.multiply"(%x3b, %w3r) : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
    %i3 = "stablehlo.broadcast_in_dim"(%c3) <{broadcast_dimensions = array<i64>}> : (tensor<i32>) -> tensor<1x16xi32>
    %ids4 = "stablehlo.dynamic_update_slice"(%ids3b, %i3, %c3, %z0) : (tensor<4x16xi32>, tensor<1x16xi32>, tensor<i32>, tensor<i32>) -> tensor<4x16xi32>
    "func.return"(%x4, %ids4) : (tensor<16xf32>, tensor<4x16xi32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let prog = Program::read(mlir.as_bytes()).expect("program parses");
    let mut rng = Maker::new(20727).random;
    let (compiled, found, want) = both_on(&prog, &mut rng, B200);
    assert_eq!(found, want);

    let loop_launches: Vec<&crate::kernel::Launch> = compiled
        .steps
        .iter()
        .filter_map(|s| match &s.action {
            Action::Launch(k) if k.name == "loops" => Some(&k.launches[0]),
            _ => None,
        })
        .collect();
    assert!(loop_launches.len() >= 4, "expected at least 4 per-layer loop launches, got {}", loop_launches.len());
    let distinct_symbols: std::collections::HashSet<&str> =
        loop_launches.iter().map(|l| l.code.symbol.as_str()).collect();
    assert!(
        distinct_symbols.len() <= 3 && distinct_symbols.len() < loop_launches.len(),
        "4 unrolled layers must collapse into parameterized loop kernels, got {} distinct symbols across {} launches: {:?}",
        distinct_symbols.len(),
        loop_launches.len(),
        distinct_symbols
    );
    assert!(
        loop_launches.iter().any(|l| !l.scalars.is_empty()),
        "expected hoisted runtime scalar arguments on parameterized loop launches"
    );
    // Serialized round-trip must preserve shared `Arc<Code>` identity and scalar bindings.
    let bytes = crate::serial::write(&compiled, (mlir.as_bytes(), &[]), &[0], Some(&B200)).unwrap();
    let (reloaded, _) = crate::serial::read(&bytes, Some(&B200)).unwrap();
    let reloaded_ptrs: std::collections::HashSet<*const crate::kernel::Code> = reloaded
        .steps
        .iter()
        .filter_map(|s| match &s.action {
            Action::Launch(k) if k.name == "loops" => Some(std::sync::Arc::as_ptr(&k.launches[0].code)),
            _ => None,
        })
        .collect();
    assert_eq!(reloaded_ptrs.len(), distinct_symbols.len(), "deserialized Arc<Code> must stay deduplicated");
}

/// Raw JAX StableHLO exports before CHLO legalization carry `chlo.square`; lowering it to
/// `Op::Binary(Binary::Multiply)` lets offline `steps` and `PJRT_Compile` run them directly,
/// including inside scalar reduction bodies.
#[test]
fn chlo_square_lowers_to_multiply_and_runs_on_gpu() {
    let mlir = r#"
"builtin.module"() <{sym_name = "jit_chlo_square"}> ({
  "func.func"() <{function_type = (tensor<8xf32>) -> (tensor<8xf32>, tensor<f32>), sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%x: tensor<8xf32>):
    %sq = "chlo.square"(%x) : (tensor<8xf32>) -> tensor<8xf32>
    %z = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %sum = "stablehlo.reduce"(%sq, %z) <{dimensions = array<i64: 0>}> ({
    ^bb0(%acc: tensor<f32>, %val: tensor<f32>):
      %next = "stablehlo.add"(%acc, %val) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%next) : (tensor<f32>) -> ()
    }) : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    "func.return"(%sq, %sum) : (tensor<8xf32>, tensor<f32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
    let prog = Program::read(mlir.as_bytes()).expect("chlo.square must parse");
    assert!(prog.unknown().is_empty());
    let mut rng = Maker::new(207320).random;
    let (_, found, want) = both_on(&prog, &mut rng, B200);
    assert_eq!(found, want);
}

/// Offline CUDA topologies for H100, B200, and B300 match live driver-reported hardware facts
/// (including B300's 132,644,864 B L2 and newer driver PTX ISA 9.5 loading offline PTX 8.8), and
/// `compatible_target` accepts non-breaking `l2_bytes` / `clock_mhz` / newer `driver_ptx`
/// differences across both `serial::read` and `Client::load_executable`.
#[test]
fn offline_cuda_targets_match_driver_reported_h100_b200_b300_devices() {
    let mlir = include_str!("../../tests/fixtures/add_one.generic.mlir").as_bytes();
    for (sku, sm_major, sm_minor, sm_count, clock_mhz, l2_bytes, live_ptx) in [
        ("h100:1", 9, 0, 132, 1980, 52_428_800, (9, 1)),
        ("b200:1", 10, 0, 148, 1965, 132_644_864, (9, 4)),
        ("b300:1", 10, 3, 148, 2032, 132_644_864, (9, 5)),
    ] {
        let live = DeviceTarget {
            sm_major,
            sm_minor,
            sm_count,
            clock_mhz,
            l2_bytes,
            driver_ptx_major: live_ptx.0,
            driver_ptx_minor: live_ptx.1,
            ..B200
        };
        let offline = Target::cuda_offline(sku, &[]).expect("offline target");
        let off_dev = offline.device.expect("offline device");
        assert_eq!(off_dev.l2_bytes, l2_bytes, "{sku} catalog l2_bytes must match silicon");
        let exec = crate::client::Executable::compile_offline(&offline, mlir, &[]).expect("offline compile");
        let bytes = exec.serialize().expect("serialize");
        crate::serial::read(&bytes, Some(&live))
            .unwrap_or_else(|e| panic!("{sku} offline target {off_dev:?} failed live load: {e}"));
        assert!(crate::serial::compatible_target(Some(&off_dev), Some(&live)));
    }

    // Older AOT B300 executable compiled with documented 132,120,576 B L2 and PTX 8.8 loads
    // cleanly onto live B300 silicon (132,644,864 B L2, PTX 9.5), while older PTX 8.7 or smaller
    // opt-in SMEM is refused.
    let b300_old_l2 = Target::cuda_offline(
        "b300:1",
        &[
            ("l2_bytes".into(), crate::Value::Integer(132_120_576)),
            ("driver_ptx".into(), crate::Value::Text("8.8".into())),
        ],
    )
    .expect("offline b300 with old L2");
    let exec_old_l2 = crate::client::Executable::compile_offline(&b300_old_l2, mlir, &[]).expect("compile");
    let bytes_old_l2 = exec_old_l2.serialize().expect("serialize");
    let live_b300 = DeviceTarget {
        sm_major: 10,
        sm_minor: 3,
        sm_count: 148,
        clock_mhz: 2032,
        l2_bytes: 132_644_864,
        driver_ptx_major: 9,
        driver_ptx_minor: 5,
        ..B200
    };
    assert!(crate::serial::read(&bytes_old_l2, Some(&live_b300)).is_ok());
    assert!(crate::serial::compatible_target(b300_old_l2.device.as_ref(), Some(&live_b300)));
    let older_b300_driver = DeviceTarget { driver_ptx_major: 8, driver_ptx_minor: 7, ..live_b300 };
    assert!(crate::serial::read(&bytes_old_l2, Some(&older_b300_driver)).is_err());
    let smaller_smem = DeviceTarget { smem_per_block_optin: live_b300.smem_per_block_optin - 1, ..live_b300 };
    assert!(crate::serial::read(&bytes_old_l2, Some(&smaller_smem)).is_err());
}

/// When a large training step (>255 total buffer slots across parameter banks) updates donated Adam
/// `m`/`v` moments before late `bf16` compute-weight casts absorb the `p` update, co-packing and
/// alias-aware ordering must preserve every requested input/output alias without losing `m`/`v`
/// donation to horizontal `MOST_BUFFERS` saturation.
#[test]
fn donated_adam_moments_survive_late_bf16_casts_past_255_slots() {
    // 45 banks × (p, m, v, g) = 180 inputs + 45 × (p, m, v, p_bf16) = 180 outputs (360 slots > 255).
    const BANKS: usize = 45;
    let dims = &[512u64];
    let mut maker = Maker::new(207321);
    let pred = maker.param(Element::Pred, &[]);
    let mut ps = Vec::with_capacity(BANKS);
    let mut ms = Vec::with_capacity(BANKS);
    let mut vs = Vec::with_capacity(BANKS);
    let mut gs = Vec::with_capacity(BANKS);
    for _ in 0..BANKS {
        ps.push(maker.param(Element::F32, dims));
        ms.push(maker.param(Element::F32, dims));
        vs.push(maker.param(Element::F32, dims));
        gs.push(maker.param(Element::F32, dims));
    }
    let b1 = maker.splat(0, Element::F32, dims, 2);
    let b2 = maker.splat(0, Element::F32, dims, 2);
    let lr = maker.splat(0, Element::F32, dims, 1);
    let eps = maker.splat(0, Element::F32, dims, 1);
    let mut p_sels = Vec::with_capacity(BANKS);
    let mut m_sels = Vec::with_capacity(BANKS);
    let mut v_sels = Vec::with_capacity(BANKS);
    let mut p_bf16s = Vec::with_capacity(BANKS);
    // Emit all m_new / v_new first, then p_select, then m_select / v_select, then late bf16 casts
    // (mirroring the trainer's exact IR order where `stores_where_asked` pulls `p_select` late).
    let mut m_news = Vec::with_capacity(BANKS);
    let mut v_news = Vec::with_capacity(BANKS);
    for i in 0..BANKS {
        let bm = maker.op(0, Op::Binary(Binary::Multiply), &[b1, ms[i]], (Element::F32, dims));
        let m_new = maker.op(0, Op::Binary(Binary::Add), &[bm, gs[i]], (Element::F32, dims));
        let g2 = maker.op(0, Op::Binary(Binary::Multiply), &[gs[i], gs[i]], (Element::F32, dims));
        let abs_v = maker.op(0, Op::Unary(Unary::Abs), &[vs[i]], (Element::F32, dims));
        let bv = maker.op(0, Op::Binary(Binary::Multiply), &[b2, abs_v], (Element::F32, dims));
        let v_new = maker.op(0, Op::Binary(Binary::Add), &[bv, g2], (Element::F32, dims));
        m_news.push(m_new);
        v_news.push(v_new);
    }
    for i in 0..BANKS {
        let sq = maker.op(0, Op::Unary(Unary::Sqrt), &[v_news[i]], (Element::F32, dims));
        let den = maker.op(0, Op::Binary(Binary::Add), &[sq, eps], (Element::F32, dims));
        let step = maker.op(0, Op::Binary(Binary::Divide), &[m_news[i], den], (Element::F32, dims));
        let scaled = maker.op(0, Op::Binary(Binary::Multiply), &[lr, step], (Element::F32, dims));
        let p_new = maker.op(0, Op::Binary(Binary::Subtract), &[ps[i], scaled], (Element::F32, dims));
        p_sels.push(maker.op(0, Op::Select, &[pred, p_new, ps[i]], (Element::F32, dims)));
    }
    for i in 0..BANKS {
        m_sels.push(maker.op(0, Op::Select, &[pred, m_news[i], ms[i]], (Element::F32, dims)));
        v_sels.push(maker.op(0, Op::Select, &[pred, v_news[i], vs[i]], (Element::F32, dims)));
    }
    for &p_sel in &p_sels {
        p_bf16s.push(maker.op(0, Op::Convert, &[p_sel], (Element::Bf16, dims)));
    }
    let mut results = Vec::with_capacity(BANKS * 4);
    for i in 0..BANKS {
        let p_out = results.len();
        results.push(p_sels[i]);
        let m_out = results.len();
        results.push(m_sels[i]);
        let v_out = results.len();
        results.push(v_sels[i]);
        results.push(p_bf16s[i]);
        // Params start at index 1 (after `pred`), 4 per bank: (p, m, v, g).
        let base = 1 + 4 * i;
        maker.program.functions[0].params[base].alias = Some(p_out);
        maker.program.functions[0].params[base + 1].alias = Some(m_out);
        maker.program.functions[0].params[base + 2].alias = Some(v_out);
    }
    let prog = maker.returns(&results);
    let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
    assert_eq!(found, want);
    for i in 0..BANKS {
        let base = 1 + 4 * i;
        assert_eq!(compiled.aliases[base], Some(4 * i), "bank {i} p lost alias");
        assert_eq!(compiled.aliases[base + 1], Some(4 * i + 1), "bank {i} m lost alias");
        assert_eq!(compiled.aliases[base + 2], Some(4 * i + 2), "bank {i} v lost alias");
    }
}

/// Co-packing an earlier alias writer (`X = x + y[0, :]`) forward into a later reader of `x`
/// (`R = x * Y[0, :]`) must not cross an intervening kernel (`Y = dot(a, b)`) that aliases `y`:
/// delaying the `y[0, :]` view read past `Y` would permanently destroy `Y`'s much larger donation
/// because `Y -> R` is a true data dependency.
#[test]
fn copack_does_not_delay_view_read_past_intervening_donated_gemm() {
    const N: u64 = 128;
    let mut maker = Maker::new(207322);
    let x = maker.param(Element::Bf16, &[N]);
    let y = maker.param(Element::Bf16, &[N, N]);
    let a = maker.param(Element::Bf16, &[N, N]);
    let b = maker.param(Element::Bf16, &[N, N]);
    let y_row_2d = maker.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[y], (Element::Bf16, &[1, N]));
    let y_row = maker.op(0, Op::Reshape, &[y_row_2d], (Element::Bf16, &[N]));
    let x_out = maker.op(0, Op::Binary(Binary::Add), &[x, y_row], (Element::Bf16, &[N]));
    let dot = crate::program::Dot {
        batch: Vec::new(),
        contract: vec![(1, 0)],
        accumulator: Some(Element::F32),
        tf32: false,
    };
    let y_out = maker.op(0, Op::Dot(dot), &[a, b], (Element::Bf16, &[N, N]));
    let y_out_row_2d =
        maker.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[y_out], (Element::Bf16, &[1, N]));
    let y_out_row = maker.op(0, Op::Reshape, &[y_out_row_2d], (Element::Bf16, &[N]));
    let r_out = maker.op(0, Op::Binary(Binary::Multiply), &[x, y_out_row], (Element::Bf16, &[N]));
    maker.program.functions[0].params[0].alias = Some(0); // x -> x_out
    maker.program.functions[0].params[1].alias = Some(1); // y -> y_out (GEMM)
    let prog = maker.returns(&[x_out, y_out, r_out]);
    let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
    assert_eq!(found, want);
    assert_eq!(
        compiled.aliases[1],
        Some(1),
        "intervening donated GEMM output Y must keep its y alias (not lost to X->R co-packing)"
    );

    // Adjacent safe reader before an alias writer (`bf16(x)` returned before donated `x + 1`)
    // must still merge into one launch while keeping `x` aliased.
    let mut maker = Maker::new(207323);
    let x = maker.param(Element::F32, &[512]);
    let one = maker.splat(0, Element::F32, &[512], 1);
    let narrow = maker.op(0, Op::Convert, &[x], (Element::Bf16, &[512]));
    let bumped = maker.op(0, Op::Binary(Binary::Add), &[x, one], (Element::F32, &[512]));
    maker.program.functions[0].params[0].alias = Some(1);
    let prog = maker.returns(&[narrow, bumped]);
    let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
    assert_eq!(found, want);
    assert_eq!(compiled.aliases[0], Some(1), "adjacent reader + alias writer must preserve donation");
    let launches: usize = compiled.steps.iter().filter(|s| matches!(s.action, Action::Launch(_))).count();
    assert_eq!(launches, 1, "bf16(x) and donated x + 1 must stay fused into one launch");

    // Host transfers (`Doing::Transfer`) act as fences: `recv` donated to `x` followed by an
    // independent `send(x)` on another token branch must never reorder `recv` after `send`.
    let mut maker = Maker::new(207324);
    let x = maker.param(Element::F32, &[16]);
    let token = Shape::token();
    let tok = (token.element, token.dims.as_slice());
    let t_recv = maker.op(0, Op::After, &[], tok);
    let t_send = maker.op(0, Op::After, &[], tok);
    let received = maker.value(Element::F32, &[16]);
    let t_recv_out = maker.like(t_recv);
    maker.node(0, Op::Recv { channel: 1 }, &[t_recv], vec![received, t_recv_out]);
    let t_send_out = maker.op(0, Op::Send { channel: 2 }, &[x, t_send], tok);
    let done = maker.op(0, Op::After, &[t_recv_out, t_send_out], tok);
    maker.program.functions[0].params[0].alias = Some(0);
    let prog = maker.returns(&[received, done]);
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(prog, &Options::default(), &target).expect("compile host transfer program");
    let transfers: Vec<(i64, bool)> = compiled
        .steps
        .iter()
        .filter_map(|s| match s.action {
            Action::Transfer { channel, to_host } => Some((channel, to_host)),
            _ => None,
        })
        .collect();
    assert_eq!(
        transfers,
        vec![(1, false), (2, true)],
        "defer_alias_writers must not reorder recv (channel 1) after send (channel 2)"
    );
}

/// A counted reverse scan whose weight-bank slices pass through `Op::Barrier` must be written out
/// by `apart::write_out` so weight slices fold to zero-copy views, while shared zero-splat seeds
/// for full-coverage straight-line `DynamicUpdateSlice` chains are elided cleanly without breaking
/// horizontal `beside` fusion (and partial chains retain their zero fill).
#[test]
fn reverse_scan_through_barrier_writes_out_and_elides_full_dus_seeds() {
    const LAYERS: u64 = 4;
    const M: u64 = 64;
    const K: u64 = 64;
    const N: u64 = 64;
    let mut maker = Maker::new(207340);
    let weights = maker.param(Element::Bf16, &[LAYERS, K, N]);
    let act = maker.param(Element::Bf16, &[M, K]);
    let zero_i = maker.splat(0, Element::S32, &[], 0);
    let shared_zero = maker.splat(0, Element::Bf16, &[LAYERS, M, N], 0);
    // Build a 4-turn reverse `While` loop: `idx = 3 - i`, slices `weights[idx]`, passes the slice
    // through `Op::Barrier` into a GEMM, and writes two outputs into two banks sharing `shared_zero`.
    let state = [zero_i, act, shared_zero, shared_zero];
    let (cond, turn) = (maker.body(&state), maker.body(&state));
    let limit_c = maker.splat(cond, Element::S32, &[], LAYERS as i64);
    let keep_going = maker.op(cond, Op::Compare(Compare::Lt), &[maker.program.bodies[cond].args[0], limit_c], (Element::Pred, &[]));
    maker.program.bodies[cond].results = vec![keep_going];

    let [t_i, t_x, t_out0, t_out1] = maker.program.bodies[turn].args[..] else { unreachable!() };
    let last_i = maker.splat(turn, Element::S32, &[], (LAYERS - 1) as i64);
    let one_i = maker.splat(turn, Element::S32, &[], 1);
    let zero_t = maker.splat(turn, Element::S32, &[], 0);
    let rev = maker.op(turn, Op::Binary(Binary::Subtract), &[last_i, t_i], (Element::S32, &[]));
    let w_slice = maker.op(turn, Op::DynamicSlice, &[weights, rev, zero_t, zero_t], (Element::Bf16, &[1, K, N]));
    let w_2d = maker.op(turn, Op::Reshape, &[w_slice], (Element::Bf16, &[K, N]));
    // Multi-result `Op::Barrier` mimicking JAX remat's backward checkpoint barrier.
    let b_w = maker.value(Element::Bf16, &[K, N]);
    let b_x = maker.value(Element::Bf16, &[M, K]);
    maker.node(turn, Op::Barrier, &[w_2d, t_x], vec![b_w, b_x]);
    let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
    let y = maker.op(turn, Op::Dot(dot), &[b_x, b_w], (Element::Bf16, &[M, N]));
    let y_neg = maker.op(turn, Op::Unary(Unary::Negate), &[y], (Element::Bf16, &[M, N]));
    let y_3d = maker.op(turn, Op::Reshape, &[y], (Element::Bf16, &[1, M, N]));
    let y_neg_3d = maker.op(turn, Op::Reshape, &[y_neg], (Element::Bf16, &[1, M, N]));
    let next_out0 = maker.op(turn, Op::DynamicUpdateSlice, &[t_out0, y_3d, rev, zero_t, zero_t], (Element::Bf16, &[LAYERS, M, N]));
    let next_out1 = maker.op(turn, Op::DynamicUpdateSlice, &[t_out1, y_neg_3d, rev, zero_t, zero_t], (Element::Bf16, &[LAYERS, M, N]));
    let next_i = maker.op(turn, Op::Binary(Binary::Add), &[t_i, one_i], (Element::S32, &[]));
    maker.program.bodies[turn].results = vec![next_i, t_x, next_out0, next_out1];

    let r_i = maker.value(Element::S32, &[]);
    let r_x = maker.value(Element::Bf16, &[M, K]);
    let r_out0 = maker.value(Element::Bf16, &[LAYERS, M, N]);
    let r_out1 = maker.value(Element::Bf16, &[LAYERS, M, N]);
    maker.node(
        0,
        Op::While { condition: cond, body: turn },
        &state,
        vec![r_i, r_x, r_out0, r_out1],
    );
    maker.program.bodies[0].nodes.last_mut().expect("while node").captures.push(weights);
    let prog = maker.returns(&[r_out0, r_out1]);
    // Executes against `0xa5` poison-initialized workspace memory and compares bit-exact to Host.
    let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
    assert_eq!(found, want, "unrolled reverse scan diverged from reference");
    assert!(
        compiled.steps.iter().all(|s| !matches!(s.action, Action::Loop { .. })),
        "reverse scan through Op::Barrier must be written out by apart::write_out"
    );
    assert!(
        compiled.steps.iter().all(|s| !matches!(s.action, Action::Copy | Action::Zero)),
        "full-coverage straight-line DUS chains must elide both seed copies and zero fills: {:?}",
        compiled.steps.iter().map(|s| &s.action).collect::<Vec<_>>()
    );
    let assembled: usize = compiled.steps.iter().map(|s| s.assembling.len()).sum();
    assert_eq!(assembled, 2, "both full-coverage banks must record straight-line assembly");
    // Serialization roundtrip preserves `Step.assembling` (FORMAT 18).
    let raw = crate::serial::write(&compiled, (&[], &[]), &[0], Some(&B200)).expect("serialize");
    let roundtrip = crate::serial::read(&raw, Some(&B200)).expect("deserialize").0;
    assert_eq!(
        compiled.steps.iter().map(|s| &s.assembling).collect::<Vec<_>>(),
        roundtrip.steps.iter().map(|s| &s.assembling).collect::<Vec<_>>()
    );

    // Partial straight-line DUS chain (only 2 of 4 rows written) must keep its zero fill so
    // unwritten rows stay exact `0.0` rather than reading `0xa5` poison memory.
    let mut partial = Maker::new(207341);
    let row = partial.param(Element::F32, &[1, 16]);
    let z0 = partial.splat(0, Element::F32, &[4, 16], 0);
    let c0 = partial.splat(0, Element::S32, &[], 0);
    let c1 = partial.splat(0, Element::S32, &[], 1);
    let u0 = partial.op(0, Op::DynamicUpdateSlice, &[z0, row, c0, c0], (Element::F32, &[4, 16]));
    let u1 = partial.op(0, Op::DynamicUpdateSlice, &[u0, row, c1, c0], (Element::F32, &[4, 16]));
    let p_prog = partial.returns(&[u1]);
    let (p_compiled, p_found, p_want) = both_on(&p_prog, &mut partial.random, B200);
    assert_eq!(p_found, p_want, "partial DUS chain must preserve zero-initialized unwritten rows");
    assert!(
        p_compiled.steps.iter().all(|s| s.assembling.is_empty()),
        "partial DUS chain must not elide its zero seed"
    );

    // A copied non-zero seed behind `Op::Barrier` (`barrier(x, y) -> (x', y')` followed by
    // full-coverage DUS on `x'`) must preserve the barrier ordering edge from `y`'s producer to
    // the DUS launch in `compiled.schedule` (`Placement.local.waits`). Use `COLS = 16384` so the
    // two DUS launches exceed `BLOCK` and stay distinct (`dus_ops.len() == 2`), ensuring
    // `Assembly::begin(d0)` / `finish(d1)` actually runs and would fail if `Action::Copy` were elided.
    const BARRIER_COLS: u64 = 16_384;
    let mut bmaker = Maker::new(207342);
    let x = bmaker.param(Element::F32, &[2, BARRIER_COLS]);
    let a = bmaker.param(Element::F32, &[BARRIER_COLS]);
    let row0 = bmaker.param(Element::F32, &[1, BARRIER_COLS]);
    let row1 = bmaker.param(Element::F32, &[1, BARRIER_COLS]);
    let y = bmaker.op(0, Op::Unary(Unary::Exp), &[a], (Element::F32, &[BARRIER_COLS]));
    let x_b = bmaker.value(Element::F32, &[2, BARRIER_COLS]);
    let y_b = bmaker.value(Element::F32, &[BARRIER_COLS]);
    bmaker.node(0, Op::Barrier, &[x, y], vec![x_b, y_b]);
    let i0 = bmaker.splat(0, Element::S32, &[], 0);
    let i1 = bmaker.splat(0, Element::S32, &[], 1);
    let d0 = bmaker.op(0, Op::DynamicUpdateSlice, &[x_b, row0, i0, i0], (Element::F32, &[2, BARRIER_COLS]));
    let d1 = bmaker.op(0, Op::DynamicUpdateSlice, &[d0, row1, i1, i0], (Element::F32, &[2, BARRIER_COLS]));
    let b_prog = bmaker.returns(&[d1, y_b]);
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let b_compiled = compile(b_prog, &Options::default(), &target).expect("compile barriered DUS");
    let root_plan = &b_compiled.schedule.for_rank(0).expect("rank 0 placement").last().expect("outer frame").local;
    let y_tensor = b_compiled.outputs[1];
    let bank_tensor = b_compiled.outputs[0];
    let mut op_idx = 0usize;
    let mut y_op = None;
    let mut dus_ops = Vec::new();
    for step in &b_compiled.steps {
        let count = match &step.action {
            Action::Launch(k) => k.launches.len(),
            Action::Copy | Action::Zero | Action::Barrier => 1,
            _ => 0,
        };
        if matches!(step.action, Action::Launch(_)) {
            if step.writes.contains(&y_tensor) {
                y_op = Some(op_idx);
            }
            if step.writes.contains(&bank_tensor) {
                dus_ops.push(op_idx);
            }
        }
        op_idx += count;
    }
    assert_eq!(dus_ops.len(), 2, "two >BLOCK DUS launches must remain distinct to exercise Assembly::begin/finish");
    assert!(
        b_compiled.steps.iter().all(|s| s.assembling.is_empty()),
        "copied barriered seed must not be elided into assembling"
    );
    let y_op = y_op.expect("y producer launch");
    let first_dus_op = dus_ops[0];
    let mut seen = HashSet::new();
    let mut stack = vec![first_dus_op];
    while let Some(cur) = stack.pop() {
        for &prev in &root_plan.waits[cur] {
            if seen.insert(prev) {
                stack.push(prev);
            }
        }
    }
    assert!(
        seen.contains(&y_op),
        "DUS launch (op {first_dus_op}) must transitively wait on barriered y producer (op {y_op}); waits={:?}",
        root_plan.waits
    );

    // Small `[2, 16]` zero-seeded full-coverage DUS chain fused by `phase_after` must carry its
    // `fresh` start/end across both static completion (`d0 -> d1`) and a subsequent dynamic-index
    // cache-row replacement (`d2` at runtime `idx`), eliding the private zero fill while matching
    // Host bit-exact for both `idx = 0` and `idx = 1` (row 20845).
    let mut small = Maker::new(207343);
    let sr0 = small.param(Element::F32, &[1, 16]);
    let sr1 = small.param(Element::F32, &[1, 16]);
    let srepl = small.param(Element::F32, &[1, 16]);
    let sidx = small.param(Element::S32, &[]);
    let sz = small.splat(0, Element::F32, &[2, 16], 0);
    let si0 = small.splat(0, Element::S32, &[], 0);
    let si1 = small.splat(0, Element::S32, &[], 1);
    let sd0 = small.op(0, Op::DynamicUpdateSlice, &[sz, sr0, si0, si0], (Element::F32, &[2, 16]));
    let sd1 = small.op(0, Op::DynamicUpdateSlice, &[sd0, sr1, si1, si0], (Element::F32, &[2, 16]));
    let sd2 = small.op(0, Op::DynamicUpdateSlice, &[sd1, srepl, sidx, si0], (Element::F32, &[2, 16]));
    let s_prog = small.returns(&[sd2]);
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let s_compiled = compile(s_prog.clone(), &Options::default(), &target).expect("compile small dynamic-tail DUS");
    assert!(
        s_compiled.steps.iter().all(|s| !matches!(s.action, Action::Copy | Action::Zero)),
        "phase-fused full-coverage DUS + dynamic replacement must elide its zero seed: {:?}",
        s_compiled.steps.iter().map(|s| &s.action).collect::<Vec<_>>()
    );
    assert_eq!(s_compiled.steps.iter().map(|s| s.assembling.len()).sum::<usize>(), 1);
    let s_host = compile(s_prog, &Options::default(), &Target::default()).expect("host small dynamic-tail DUS");
    let r0_bytes = small.random.tensor(&s_compiled.tensors[s_compiled.inputs[0]].shape);
    let r1_bytes = small.random.tensor(&s_compiled.tensors[s_compiled.inputs[1]].shape);
    let repl_bytes = small.random.tensor(&s_compiled.tensors[s_compiled.inputs[2]].shape);
    for idx in [0i32, 1i32] {
        let given = vec![vec![r0_bytes.clone(), r1_bytes.clone(), repl_bytes.clone(), idx.to_le_bytes().to_vec()]];
        assert_eq!(
            run(&s_compiled, &given),
            run(&s_host, &given),
            "phase-fused DUS + dynamic replacement diverged at runtime idx={idx}"
        );
    }
}

fn launch_names(compiled: &Compiled) -> Vec<&str> {
    compiled
        .steps
        .iter()
        .flat_map(|s| match &s.action {
            Action::Launch(k) => vec![k.name.as_str(); k.launches.len()],
            _ => Vec::new(),
        })
        .collect()
}

/// Unbatched `[K, M] × [K, N]` contractions (`A^T @ B`, such as weight-gradient dots) route
/// directly to 1-group `rime.grouped_tgmm` with zero operand transposes and zero transpose
/// workspace, while tiny L2-resident contractions keep folding into `rime_loops` and non-K-major
/// LHS contractions preserve a K-major RHS (`b_kn`) without transposing `b`.
#[test]
fn k_major_unbatched_dots_use_single_group_tgmm_or_keep_b_kn() {
    use rime_xla::schema::COMPOSITE_GROUPED_TGMM;
    use rime_xla::stage4_gemm::COMPOSITE_STAGE4_GEMM;

    // 1. Direct `[K, M] × [K, N]` (`64 × 128 × 128`) and multi-dim contracting `[2, 32, 128] × [2, 32, 64]`
    // execute bit-exact against `Op::Dot` through 1-group `rime.grouped_tgmm` with zero `loops` transposes.
    for (seed, a_dims, b_dims, out_dims, contract, deterministic) in [
        (207325, vec![64u64, 128], vec![64u64, 128], vec![128u64, 128], vec![(0, 0)], false),
        (207326, vec![2u64, 32, 128], vec![2u64, 32, 64], vec![128u64, 64], vec![(0, 0), (1, 1)], true),
    ] {
        let mut maker = Maker::new(seed);
        let a = maker.param(Element::Bf16, &a_dims);
        let b = maker.param(Element::Bf16, &b_dims);
        let dot = Dot { batch: Vec::new(), contract, accumulator: Some(Element::F32), tf32: false };
        let y = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &out_dims));
        let prog = maker.returns(&[y]);
        let (compiled, found, want) = both_as(&prog, &mut maker.random, B200, deterministic);
        assert_eq!(found, want, "seed {seed}: TGMM output diverged from Op::Dot");
        assert_eq!(launch_names(&compiled), vec![COMPOSITE_GROUPED_TGMM], "seed {seed}: expected single TGMM launch");
        assert_eq!(compiled.workspace, 0, "seed {seed}: expected zero transpose workspace");
    }

    // 2. Production vocab-head weight gradient `[2048, 248320] × [2048, 2560]` on real H100 and B300
    // targets compiles to 1 `rime.grouped_tgmm` launch with zero transpose launches or transpose workspace.
    for spec in ["h100:1", "b300:1"] {
        let mut maker = Maker::new(207327);
        let dlogits = maker.param(Element::Bf16, &[2048, 248320]);
        let hidden = maker.param(Element::Bf16, &[2048, 2560]);
        let dot = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let dw = maker.op(0, Op::Dot(dot), &[dlogits, hidden], (Element::F32, &[248320, 2560]));
        let prog = maker.returns(&[dw]);
        let target = Target::cuda_offline(spec, &[]).expect("offline target");
        let compiled = compile(prog, &Options::default(), &target).expect("compile vocab dW");
        assert_eq!(launch_names(&compiled), vec![COMPOSITE_GROUPED_TGMM], "{spec}: expected 1 TGMM launch");
        assert_eq!(compiled.workspace, 0, "{spec}: expected zero transpose workspace");
    }

    // 2b. Deep-K split-eligible `[8192, 128] × [8192, 128]` on real H100 contrasts auto split-K
    // (non-repeatable atomic splits) against `deterministic = true` (single repeatable launch).
    {
        let mut maker = Maker::new(207330);
        let a = maker.param(Element::Bf16, &[8192, 128]);
        let b = maker.param(Element::Bf16, &[8192, 128]);
        let dot = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let y = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[128, 128]));
        let prog = maker.returns(&[y]);
        let target = Target::cuda_offline("h100:1", &[]).expect("h100 target");
        let auto = compile(prog.clone(), &Options::default(), &target).expect("auto deep-K TGMM");
        let det = compile(prog, &Options { deterministic: true, ..Options::default() }, &target)
            .expect("deterministic deep-K TGMM");
        assert_eq!(launch_names(&auto), vec![COMPOSITE_GROUPED_TGMM]);
        assert_eq!(launch_names(&det), vec![COMPOSITE_GROUPED_TGMM]);
        fn kernel_of(c: &Compiled) -> &crate::kernel::Kernel {
            c.steps
                .iter()
                .find_map(|s| match &s.action {
                    Action::Launch(k) => Some(k.as_ref()),
                    _ => None,
                })
                .expect("tgmm kernel")
        }
        assert!(!kernel_of(&auto).repeatable(), "auto deep-K TGMM should split K on 132 SMs");
        assert!(kernel_of(&det).repeatable(), "deterministic deep-K TGMM must stay repeatable (splits=1)");
    }

    // 2c. Near-`u32::MAX` positive TGMM axes (`[3, u32::MAX]^T × [3, 2]` and `[2, 2]^T × [2, u32::MAX]`)
    // compile cleanly across Ampere, Hopper, and Blackwell, and semantically evaluating both the
    // emitted tile-grid setup and the last-tile vector-load bounds check (`gc = u32::MAX - 1`,
    // aligned for 4-byte `ld.global.u32` on row 2) proves neither `%r_tm`/`%r_tn`/`%r_total_tiles`
    // nor the vector tail bound wraps in `u32`.
    for (spec, k_dim, m_dim, n_dim) in [
        ("sm_80:1", 3u64, u64::from(u32::MAX), 2u64),
        ("h100:1", 3u64, u64::from(u32::MAX), 2u64),
        ("b300:1", 3u64, u64::from(u32::MAX), 2u64),
        ("h100:1", 2u64, 2u64, u64::from(u32::MAX)),
    ] {
        use rime_ptx::codegen::inst::{Imm, Operand, PtxInst, ScalarOp};
        let mut maker = Maker::new(207331);
        let a = maker.param(Element::Bf16, &[k_dim, m_dim]);
        let b = maker.param(Element::Bf16, &[k_dim, n_dim]);
        let dot = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let y = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[m_dim, n_dim]));
        let prog = maker.returns(&[y]);
        let mut target = Target::cuda_offline(spec, &[]).expect("offline target");
        target.memory = None;
        let compiled = compile(prog, &Options::default(), &target).expect("compile u32::MAX-width TGMM");
        assert_eq!(launch_names(&compiled), vec![COMPOSITE_GROUPED_TGMM], "{spec}: expected TGMM");
        let code = compiled
            .steps
            .iter()
            .find_map(|s| match &s.action {
                Action::Launch(k) => Some(&k.launches[0].code),
                _ => None,
            })
            .expect("tgmm code");
        let (_, _, stmts) = entry(code);
        let val = |op: &Operand, regs: &HashMap<String, u32>| -> Option<u32> {
            match op {
                Operand::Reg(r) => regs.get(r.as_str()).copied(),
                Operand::Imm(Imm::Dec(v)) => u32::try_from(*v).ok(),
                Operand::Imm(Imm::Hex(v)) => u32::try_from(*v).ok(),
                _ => None,
            }
        };
        let mut regs: HashMap<String, u32> = HashMap::from([
            ("%r_N".to_owned(), m_dim as u32),
            ("%r_K".to_owned(), n_dim as u32),
            ("%r_G".to_owned(), 1u32),
        ]);
        for stmt in &stmts {
            if let PtxStmt::Op { guard: None, inst: PtxInst::Scalar { op, dst, srcs } } = stmt
                && let [a, b] = srcs.as_slice()
                && let (Some(x), Some(y)) = (val(a, &regs), val(b, &regs))
            {
                let out = match op {
                    ScalarOp::AddU32 => x.wrapping_add(y),
                    ScalarOp::SubU32 => x.wrapping_sub(y),
                    ScalarOp::DivU32 => x / y,
                    ScalarOp::MulLoU32 => x.wrapping_mul(y),
                    _ => continue,
                };
                regs.insert(dst.as_str().to_owned(), out);
                if dst.as_str() == "%r_total_tiles" {
                    break;
                }
            }
        }
        assert!(regs.get("%r_tm").copied().unwrap_or(0) > 0, "{spec} ({m_dim}x{n_dim}): %r_tm wrapped");
        assert!(regs.get("%r_tn").copied().unwrap_or(0) > 0, "{spec} ({m_dim}x{n_dim}): %r_tn wrapped");
        assert!(
            regs.get("%r_total_tiles").copied().unwrap_or(0) > 0,
            "{spec} ({m_dim}x{n_dim}): %r_total_tiles wrapped"
        );
        // On SM80 transposed-stage TGMM, semantically execute the exact vector-guard block
        // directly preceding `ld.global.u32 %r_val` (before `L_LDSC_*` scalar fallback) with a
        // 4-byte-aligned address (`ptr & 3 == 0`, as on row 2 of `[3, u32::MAX]`):
        // `gc = u32::MAX - 1` must reject the 2-BF16 vector load while `gc = u32::MAX - 3` accepts.
        if spec == "sm_80:1" {
            use rime_ptx::codegen::inst::Space as PtxSpace;
            use rime_ptx::codegen::ir::PtxType;
            let vec_load = stmts
                .iter()
                .position(|s| {
                    matches!(
                        s,
                        PtxStmt::Op {
                            guard: None,
                            inst: PtxInst::Load { space: PtxSpace::Global, ty: PtxType::U32, dst, .. }
                        } if dst.first().map(|r| r.as_str()) == Some("%r_val")
                    )
                })
                .expect("SM80 TGMM must emit vectorized ld.global.u32 %r_val");
            let branch_idx = vec_load.checked_sub(1).expect("branch before vector load");
            let guard_pred = match &stmts[branch_idx] {
                PtxStmt::Op { guard: Some(g), inst: PtxInst::Bra { .. } } if g.negated => g.pred.as_str(),
                other => panic!("expected negated guard branch before ld.global.u32, got {other:?}"),
            };
            let block_start = stmts[..branch_idx]
                .iter()
                .rposition(|s| matches!(s, PtxStmt::Label(_)) || matches!(s, PtxStmt::Op { inst: PtxInst::Bra { .. }, .. }))
                .map_or(0, |i| i + 1);
            let guard_block = &stmts[block_start..branch_idx];
            let eval_vec_guard = |gc: u32, limit: u32| -> Option<bool> {
                let mut r: HashMap<String, u32> = HashMap::from([
                    ("%r_gc".to_owned(), gc),
                    ("%r_N".to_owned(), limit),
                    ("%rd_ep_ptr".to_owned(), 0x1000u32),
                ]);
                let mut p: HashMap<String, bool> = HashMap::new();
                for stmt in guard_block {
                    let PtxStmt::Op { guard: None, inst: PtxInst::Scalar { op, dst, srcs } } = stmt else {
                        continue;
                    };
                    match (op, srcs.as_slice()) {
                        (ScalarOp::AddU32, [a, b]) => {
                            if let (Some(x), Some(y)) = (val(a, &r), val(b, &r)) {
                                r.insert(dst.as_str().to_owned(), x.wrapping_add(y));
                            }
                        }
                        (ScalarOp::SubU32, [a, b]) => {
                            if let (Some(x), Some(y)) = (val(a, &r), val(b, &r)) {
                                r.insert(dst.as_str().to_owned(), x.wrapping_sub(y));
                            }
                        }
                        (ScalarOp::AndB32, [a, b]) => {
                            if let (Some(x), Some(y)) = (val(a, &r), val(b, &r)) {
                                r.insert(dst.as_str().to_owned(), x & y);
                            }
                        }
                        (ScalarOp::CvtU32U64, [a]) => {
                            if let Some(x) = val(a, &r) {
                                r.insert(dst.as_str().to_owned(), x);
                            }
                        }
                        (ScalarOp::SetpLtU32, [a, b]) => {
                            if let (Some(x), Some(y)) = (val(a, &r), val(b, &r)) {
                                p.insert(dst.as_str().to_owned(), x < y);
                            }
                        }
                        (ScalarOp::SetpLeU32, [a, b]) => {
                            if let (Some(x), Some(y)) = (val(a, &r), val(b, &r)) {
                                p.insert(dst.as_str().to_owned(), x <= y);
                            }
                        }
                        (ScalarOp::SetpEqU32, [a, b]) => {
                            if let (Some(x), Some(y)) = (val(a, &r), val(b, &r)) {
                                p.insert(dst.as_str().to_owned(), x == y);
                            }
                        }
                        (ScalarOp::AndPred, [Operand::Reg(a), Operand::Reg(b)]) => {
                            if let (Some(&x), Some(&y)) = (p.get(a.as_str()), p.get(b.as_str())) {
                                p.insert(dst.as_str().to_owned(), x && y);
                            }
                        }
                        _ => {}
                    }
                }
                p.get(guard_pred).copied()
            };
            assert_eq!(eval_vec_guard(u32::MAX - 1, u32::MAX), Some(false), "gc=u32::MAX-1 must reject 2-BF16 vector load");
            assert_eq!(eval_vec_guard(u32::MAX - 3, u32::MAX), Some(true), "gc=u32::MAX-3 must accept 2-BF16 vector load");
            assert_eq!(eval_vec_guard(10, 11), Some(false), "gc=10, N=11 must reject 2-BF16 vector load");
            assert_eq!(eval_vec_guard(10, 12), Some(true), "gc=10, N=12 must accept 2-BF16 vector load");
        }
    }

    // 3. Tiny L2-resident `[16, 16] × [16, 16]` on H100 must keep folding into `loops`, not launch TGMM.
    {
        let mut maker = Maker::new(207328);
        let a = maker.param(Element::Bf16, &[16, 16]);
        let b = maker.param(Element::Bf16, &[16, 16]);
        let dot = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let y = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[16, 16]));
        let prog = maker.returns(&[y]);
        let target = Target::cuda_offline("h100:1", &[]).expect("h100 target");
        let compiled = compile(prog, &Options::default(), &target).expect("compile tiny dot");
        assert_eq!(launch_names(&compiled), vec!["loops"], "tiny dot must remain folded in loops");
    }

    // 4. Non-K-major LHS `[4, 64, 32]` (contract dim 1) with K-major RHS `[64, 128]` (contract dim 0)
    // must transpose only LHS and keep RHS untransposed (`b_kn`) for `rime.gemm`.
    {
        let mut maker = Maker::new(207329);
        let a = maker.param(Element::Bf16, &[4, 64, 32]);
        let b = maker.param(Element::Bf16, &[64, 128]);
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        let y = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[4, 32, 128]));
        let prog = maker.returns(&[y]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "b_kn fallback diverged from Op::Dot");
        assert_eq!(launch_names(&compiled), vec!["loops", COMPOSITE_STAGE4_GEMM]);
        let b_tensor = compiled.inputs[1];
        let loop_step = compiled
            .steps
            .iter()
            .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"))
            .expect("lhs transpose loop");
        assert!(!loop_step.reads.contains(&b_tensor), "K-major RHS must not be transposed");
    }
}

/// Single-use `Convert(f32 -> bf16|f16)` on plain GEMM/GMM/TGMM products narrows directly into
/// the kernel epilogue when split-K partitioning is preserved (including explicit `epilogue="plain"`),
/// while auto-split wide kernels (`splits > 1`) retain `f32 + Convert` rather than serializing K.
#[test]
fn narrowed_composite_epilogue_and_split_guard() {
    use rime_xla::schema::COMPOSITE_GROUPED_TGMM;
    use rime_xla::stage4_gemm::COMPOSITE_STAGE4_GEMM;

    let h100 = Target::cuda_offline("h100:1", &[]).expect("h100 target");

    // 1. Wide-output `[2048, 4096]^T × [2048, 9216] -> f32 -> bf16` (`splits == 1` on H100)
    // narrows directly into 1 `rime.grouped_tgmm` launch with zero cast launch and zero workspace.
    {
        let mut maker = Maker::new(207350);
        let a = maker.param(Element::Bf16, &[2048, 4096]);
        let b = maker.param(Element::Bf16, &[2048, 9216]);
        let dot = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let wide = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[4096, 9216]));
        let narrow = maker.op(0, Op::Convert, &[wide], (Element::Bf16, &[4096, 9216]));
        let prog = maker.returns(&[narrow]);
        let compiled = compile(prog, &Options::default(), &h100).expect("narrowed TGMM");
        assert_eq!(launch_names(&compiled), vec![COMPOSITE_GROUPED_TGMM]);
        assert_eq!(compiled.workspace, 0);
    }

    // 2. Explicit `rime.gemm` composite with `epilogue = "plain"` and `output_dtype = "f32"`
    // (`splits == 1` on H100) narrows directly to `bf16`, verifying explicit `plain` is accepted.
    {
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = (tensor<2048x2048xbf16>, tensor<2048x2048xbf16>) -> tensor<2048x2048xbf16>}}> ({{
                 ^bb0(%a: tensor<2048x2048xbf16>, %b: tensor<2048x2048xbf16>):
                 %y = \"stablehlo.composite\"(%a, %b) <{{name = \"{COMPOSITE_STAGE4_GEMM}\", decomposition = @decomp, version = 1 : i32, composite_attributes = {{b_layout = \"kn\", epilogue = \"plain\", output_dtype = \"f32\"}}}}> : (tensor<2048x2048xbf16>, tensor<2048x2048xbf16>) -> tensor<2048x2048xf32>
                 %c = \"stablehlo.convert\"(%y) : (tensor<2048x2048xf32>) -> tensor<2048x2048xbf16>
                 \"func.return\"(%c) : (tensor<2048x2048xbf16>) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"decomp\", sym_visibility = \"private\", function_type = (tensor<2048x2048xbf16>, tensor<2048x2048xbf16>) -> tensor<2048x2048xf32>}}> ({{
                 ^bb0(%x: tensor<2048x2048xbf16>, %w: tensor<2048x2048xbf16>):
                 %d = \"stablehlo.dot_general\"(%x, %w) <{{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}}> : (tensor<2048x2048xbf16>, tensor<2048x2048xbf16>) -> tensor<2048x2048xf32>
                 \"func.return\"(%d) : (tensor<2048x2048xf32>) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        let prog = Program::read(module.as_bytes()).expect("read explicit plain composite");
        let compiled = compile(prog, &Options::default(), &h100).expect("compile explicit plain");
        assert_eq!(launch_names(&compiled), vec![COMPOSITE_STAGE4_GEMM]);
        assert_eq!(compiled.workspace, 0);
    }

    // 3. Split-eligible deep-K `[8192, 128]^T × [8192, 128] -> f32 -> bf16`: auto mode narrows
    // directly into native 2-launch BF16 TGMM Split-K (`Sums` + `Finish`, zero standalone `loops`
    // cast), while `deterministic = true` (`splits == 1`) narrows into 1 `bf16` TGMM launch.
    {
        let mut maker = Maker::new(207351);
        let a = maker.param(Element::Bf16, &[8192, 128]);
        let b = maker.param(Element::Bf16, &[8192, 128]);
        let dot = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let wide = maker.op(0, Op::Dot(dot), &[a, b], (Element::F32, &[128, 128]));
        let narrow = maker.op(0, Op::Convert, &[wide], (Element::Bf16, &[128, 128]));
        let prog = maker.returns(&[narrow]);
        let auto = compile(prog.clone(), &Options::default(), &h100).expect("auto deep-K");
        let det = compile(prog, &Options { deterministic: true, ..Options::default() }, &h100)
            .expect("det deep-K");
        assert_eq!(launch_names(&auto), vec![COMPOSITE_GROUPED_TGMM, COMPOSITE_GROUPED_TGMM]);
        assert_eq!(launch_names(&det), vec![COMPOSITE_GROUPED_TGMM]);
        assert_eq!(det.workspace, 0);
    }
}

/// Direct static `within` write views eliminate DUS and `Concatenate` copies across:
/// (1) mixed direct `rime.gemm` + retained DUS in reverse physical order across an `Op::Barrier`
/// (zero seed elided, barrier ordering preserved, exact under `0xa5` poison memory),
/// (2) forward saved activations read while the bank is still assembling (both DUS copies
/// eliminated while `Action::Zero` stays so the intervening slice read remains valid), and
/// (3) 3-way outer-dim `Concatenate` of `rime.gemm` outputs into an output buffer (`workspace == 0`,
/// zero `loops` or `Copy` steps).
#[test]
fn direct_write_views_eliminate_dus_and_concat_copies() {
    let gemm_dot = Dot {
        batch: Vec::new(),
        contract: vec![(1, 0)],
        accumulator: Some(Element::F32),
        tf32: false,
    };

    // 1. Mixed direct `rime.gemm` + retained DUS in reverse physical order across `Op::Barrier`:
    // `p1 = dot(a1, b1)` (`[64, 128] f32` = 32 KiB) writes directly into `within(bank, 32768)`,
    // `barrier(bank, y)`, then external `row0` writes `bank[0]` via retained DUS, then `out = bank + 1`.
    {
        let mut maker = Maker::new(207360);
        let a1 = maker.param(Element::Bf16, &[64, 64]);
        let b1 = maker.param(Element::Bf16, &[64, 128]);
        let row0 = maker.param(Element::F32, &[1, 64, 128]);
        let ya = maker.param(Element::F32, &[16_384]);
        let z = maker.splat(0, Element::F32, &[2, 64, 128], 0);
        let c0 = maker.splat(0, Element::S32, &[], 0);
        let c1 = maker.splat(0, Element::S32, &[], 1);
        let p1_2d = maker.op(0, Op::Dot(gemm_dot.clone()), &[a1, b1], (Element::F32, &[64, 128]));
        let p1 = maker.op(0, Op::Reshape, &[p1_2d], (Element::F32, &[1, 64, 128]));
        let d1 = maker.op(0, Op::DynamicUpdateSlice, &[z, p1, c1, c0, c0], (Element::F32, &[2, 64, 128]));
        let y = maker.op(0, Op::Unary(Unary::Exp), &[ya], (Element::F32, &[16_384]));
        let d1_b = maker.value(Element::F32, &[2, 64, 128]);
        let y_b = maker.value(Element::F32, &[16_384]);
        maker.node(0, Op::Barrier, &[d1, y], vec![d1_b, y_b]);
        let d0 = maker.op(0, Op::DynamicUpdateSlice, &[d1_b, row0, c0, c0, c0], (Element::F32, &[2, 64, 128]));
        let one = maker.splat(0, Element::F32, &[2, 64, 128], 1);
        let out = maker.op(0, Op::Binary(Binary::Add), &[d0, one], (Element::F32, &[2, 64, 128]));
        let prog = maker.returns(&[out, y_b]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        near(&found, &want, &compiled);
        assert!(
            compiled.steps.iter().all(|s| !matches!(s.action, Action::Zero | Action::Copy)),
            "zero seed must be elided on complete mixed direct + retained DUS chain: {:?}",
            compiled.steps.iter().map(|s| &s.action).collect::<Vec<_>>()
        );
        assert_eq!(compiled.steps.iter().map(|s| s.assembling.len()).sum::<usize>(), 1);
        let bank_root = compiled
            .tensors
            .iter()
            .find_map(|t| t.within.map(|(r, _)| r))
            .expect("p1 gemm must write directly into a `within` view of the bank");
        let root_plan = &compiled.schedule.for_rank(0).expect("rank 0").last().expect("outer").local;
        let y_tensor = compiled.outputs[1];
        let mut op_idx = 0usize;
        let mut y_op = None;
        let mut bank_ops = Vec::new();
        for step in &compiled.steps {
            let count = match &step.action {
                Action::Launch(k) => k.launches.len(),
                Action::Copy | Action::Zero | Action::Barrier => 1,
                _ => 0,
            };
            if matches!(step.action, Action::Launch(_)) {
                if step.writes.contains(&y_tensor) {
                    y_op = Some(op_idx);
                }
                if step.writes.iter().any(|&w| crate::compile::Tensor::root(&compiled.tensors, w) == bank_root) {
                    bank_ops.push(op_idx);
                }
            }
            op_idx += count;
        }
        assert_eq!(bank_ops.len(), 2, "expected 1 direct gemm view write + 1 retained DUS launch");
        let y_op = y_op.expect("y launch");
        let retained_dus_op = bank_ops[1];
        let mut seen = HashSet::new();
        let mut stack = vec![retained_dus_op];
        while let Some(cur) = stack.pop() {
            for &prev in &root_plan.waits[cur] {
                if seen.insert(prev) {
                    stack.push(prev);
                }
            }
        }
        assert!(seen.contains(&y_op), "retained DUS must still wait on barriered y producer");
    }

    // 2. Forward saved activation read while the bank is still assembling:
    // `h0 = dot(x, w0)` saved into `bank[0]`, `mid = bf16(transpose(h0))` (non-epilogue reader)
    // reads `bank[0]`, then `h1 = dot(mid, w1)` saved into `bank[1]`. Both DUS copies vanish while
    // `Action::Zero` stays so `mid` reading `within(bank, 0)` before `bank` finishes stays valid.
    {
        let mut maker = Maker::new(207361);
        let x = maker.param(Element::Bf16, &[64, 64]);
        let w0 = maker.param(Element::Bf16, &[64, 128]);
        let w1 = maker.param(Element::Bf16, &[64, 64]);
        let z = maker.splat(0, Element::F32, &[2, 64, 128], 0);
        let c0 = maker.splat(0, Element::S32, &[], 0);
        let c1 = maker.splat(0, Element::S32, &[], 1);
        let h0_2d = maker.op(0, Op::Dot(gemm_dot.clone()), &[x, w0], (Element::F32, &[64, 128]));
        let h0 = maker.op(0, Op::Reshape, &[h0_2d], (Element::F32, &[1, 64, 128]));
        let d0 = maker.op(0, Op::DynamicUpdateSlice, &[z, h0, c0, c0, c0], (Element::F32, &[2, 64, 128]));
        let h0_t = maker.op(0, Op::Transpose { dims: vec![1, 0] }, &[h0_2d], (Element::F32, &[128, 64]));
        let mid = maker.op(0, Op::Convert, &[h0_t], (Element::Bf16, &[128, 64]));
        let h1_2d = maker.op(0, Op::Dot(gemm_dot.clone()), &[mid, w1], (Element::F32, &[128, 64]));
        let h1 = maker.op(0, Op::Reshape, &[h1_2d], (Element::F32, &[1, 64, 128]));
        let d1 = maker.op(0, Op::DynamicUpdateSlice, &[d0, h1, c1, c0, c0], (Element::F32, &[2, 64, 128]));
        let one = maker.splat(0, Element::F32, &[2, 64, 128], 1);
        let out = maker.op(0, Op::Binary(Binary::Add), &[d1, one], (Element::F32, &[2, 64, 128]));
        let prog = maker.returns(&[out]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "read-while-assembling activation stack diverged");
        let views = compiled.tensors.iter().filter(|t| t.within.is_some()).count();
        assert_eq!(views, 2, "both h0 and h1 gemms must write directly into `within` views of the bank");
        assert!(
            compiled.steps.iter().any(|s| matches!(s.action, Action::Zero)),
            "Action::Zero must stay when an intervening reader reads an early slice; steps={:?}",
            compiled
                .steps
                .iter()
                .map(|s| (&s.reads, &s.writes, &s.assembling, match &s.action {
                    Action::Launch(k) => k.name.as_str(),
                    Action::Zero => "Zero",
                    Action::Copy => "Copy",
                    Action::Barrier => "Barrier",
                    _ => "Other",
                }))
                .collect::<Vec<_>>()
        );
    }

    // 2b. Updating a non-donated input bank (`return DUS(bank, reshape(dot(...)), row=1)`) must
    // NOT omit the DUS and drop its implicit `old -> dst` copy, preserving untouched row 0 exact.
    {
        let mut maker = Maker::new(207364);
        let bank = maker.param(Element::F32, &[2, 64, 128]);
        let a = maker.param(Element::Bf16, &[64, 64]);
        let b = maker.param(Element::Bf16, &[64, 128]);
        let c0 = maker.splat(0, Element::S32, &[], 0);
        let c1 = maker.splat(0, Element::S32, &[], 1);
        let p1_2d = maker.op(0, Op::Dot(gemm_dot.clone()), &[a, b], (Element::F32, &[64, 128]));
        let p1 = maker.op(0, Op::Reshape, &[p1_2d], (Element::F32, &[1, 64, 128]));
        let updated = maker.op(0, Op::DynamicUpdateSlice, &[bank, p1, c1, c0, c0], (Element::F32, &[2, 64, 128]));
        let prog = maker.returns(&[updated]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "non-donated input bank DUS must preserve untouched row 0");
        assert!(
            compiled.steps.iter().any(|s| matches!(s.action, Action::Copy)),
            "non-donated input bank DUS must keep its implicit old->dst copy"
        );
    }

    // 2c. Donated BF16 `[2, 64, 128]` bank whose row 0 is read via a lazy `views.within` slice
    // into `p = dot(reshape(bank[0]), W[128, 128])` and then written back via `DUS(bank, p, row0)`:
    // `direct_parts` must resolve the lazy view and refuse aliasing `p`'s output onto `bank[0]`.
    {
        let mut maker = Maker::new(207365);
        let bank = maker.param(Element::Bf16, &[2, 64, 128]);
        let w = maker.param(Element::Bf16, &[128, 128]);
        maker.program.functions[0].params[0].alias = Some(0);
        let c0 = maker.splat(0, Element::S32, &[], 0);
        let row0 = maker.op(
            0,
            Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] },
            &[bank],
            (Element::Bf16, &[1, 64, 128]),
        );
        let row0_2d = maker.op(0, Op::Reshape, &[row0], (Element::Bf16, &[64, 128]));
        let p_2d = maker.op(0, Op::Dot(gemm_dot.clone()), &[row0_2d, w], (Element::Bf16, &[64, 128]));
        let p = maker.op(0, Op::Reshape, &[p_2d], (Element::Bf16, &[1, 64, 128]));
        let updated = maker.op(0, Op::DynamicUpdateSlice, &[bank, p, c0, c0, c0], (Element::Bf16, &[2, 64, 128]));
        let prog = maker.returns(&[updated]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "donated lazy-view GEMM input must not alias its own output");
        assert_eq!(compiled.aliases[0], Some(0), "bank donation must still hold");
    }

    // 2d. Workspace `Concatenate` where one piece is an updating `DynamicUpdateSlice` on a
    // non-donated input bank (`p = DUS(bank, row, 0)`, `q = GEMM(...)`, `tmp = Concat(p, q)`
    // feeding a downstream GEMM): `p` emits an implicit `Step::copy` into its output slot, so
    // `direct_parts` must not redirect `p` into a view of `tmp` and delete `Concat` (which would
    // leave `tmp` uninitialized for `Placement::make`).
    {
        let mut maker = Maker::new(207366);
        let bank = maker.param(Element::Bf16, &[2, 64, 128]);
        let row = maker.param(Element::Bf16, &[1, 64, 128]);
        let a = maker.param(Element::Bf16, &[128, 128]);
        let b = maker.param(Element::Bf16, &[128, 128]);
        let w = maker.param(Element::Bf16, &[128, 64]);
        let c0 = maker.splat(0, Element::S32, &[], 0);
        let p = maker.op(0, Op::DynamicUpdateSlice, &[bank, row, c0, c0, c0], (Element::Bf16, &[2, 64, 128]));
        let q_2d = maker.op(0, Op::Dot(gemm_dot.clone()), &[a, b], (Element::Bf16, &[128, 128]));
        let q = maker.op(0, Op::Reshape, &[q_2d], (Element::Bf16, &[2, 64, 128]));
        let cat = maker.op(0, Op::Concatenate { dim: 0 }, &[p, q], (Element::Bf16, &[4, 64, 128]));
        let cat_2d = maker.op(0, Op::Reshape, &[cat], (Element::Bf16, &[256, 128]));
        let out = maker.op(0, Op::Dot(gemm_dot.clone()), &[cat_2d, w], (Element::Bf16, &[256, 64]));
        let prog = maker.returns(&[out]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "workspace concat with updating DUS producer diverged");
        assert!(
            compiled.steps.iter().any(|s| matches!(s.action, Action::Copy)),
            "updating DUS producer must retain its implicit non-donated bank copy"
        );
    }

    // 3. 3-way outer-dim `Concatenate` of independent `rime.gemm` outputs into an output buffer
    // writes directly into `within(output, off)` with zero workspace and zero copy/loops steps.
    {
        let mut maker = Maker::new(207362);
        let a = maker.param(Element::Bf16, &[64, 64]);
        let b = maker.param(Element::Bf16, &[64, 64]);
        let c = maker.param(Element::Bf16, &[64, 64]);
        let w = maker.param(Element::Bf16, &[64, 128]);
        let ea = maker.op(0, Op::Dot(gemm_dot.clone()), &[a, w], (Element::F32, &[64, 128]));
        let eb = maker.op(0, Op::Dot(gemm_dot.clone()), &[b, w], (Element::F32, &[64, 128]));
        let ec = maker.op(0, Op::Dot(gemm_dot), &[c, w], (Element::F32, &[64, 128]));
        let ea1 = maker.op(0, Op::Reshape, &[ea], (Element::F32, &[1, 64, 128]));
        let eb1 = maker.op(0, Op::Reshape, &[eb], (Element::F32, &[1, 64, 128]));
        let ec1 = maker.op(0, Op::Reshape, &[ec], (Element::F32, &[1, 64, 128]));
        let cat = maker.op(0, Op::Concatenate { dim: 0 }, &[ea1, eb1, ec1], (Element::F32, &[3, 64, 128]));
        let prog = maker.returns(&[cat]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "direct output concatenate diverged");
        assert_eq!(compiled.workspace, 0, "direct output concatenate must use zero workspace");
        assert!(
            compiled.steps.iter().all(|s| matches!(&s.action, Action::Launch(k) if k.name != "loops")),
            "direct output concatenate must leave zero copy/loops launches: {:?}",
            compiled.steps.iter().map(|s| &s.action).collect::<Vec<_>>()
        );
    }
}

/// A counted `While` loop building a stack via `DynamicUpdateSlice` whose parent unpacks every
/// turn statically (followed by Flax's `Slice -> Reshape -> Broadcast -> Concatenate -> Slice`
/// round-trip and zero-splat `Concatenate`s, as in `model.init`) unrolls and simplifies away
/// all intermediate stack and concat buffers, leaving zero `Action::Loop` and zero stack workspace.
#[test]
fn sliced_stack_while_and_concat_simplifications() {
    const TURNS: u64 = 4;
    const WIDTH: u64 = 256;
    let mut maker = Maker::new(207363);
    let x = maker.param(Element::F32, &[WIDTH]);
    let zero_i = maker.splat(0, Element::S32, &[], 0);
    let zero_stack = maker.splat(0, Element::F32, &[TURNS, WIDTH], 0);

    // Condition: i < TURNS.
    let cond = maker.body(&[zero_i, zero_stack]);
    let c_i = maker.program.bodies[cond].args[0];
    let c_lim = maker.splat(cond, Element::S32, &[], TURNS as i64);
    let c_lt = maker.op(cond, Op::Compare(Compare::Lt), &[c_i, c_lim], (Element::Pred, &[]));
    maker.program.bodies[cond].results = vec![c_lt];

    // Turn: row = x + float(i); stack = DUS(stack, broadcast(row, [1]), i, 0); i = i + 1.
    let turn = maker.body(&[zero_i, zero_stack]);
    let (t_i, t_stack) = (maker.program.bodies[turn].args[0], maker.program.bodies[turn].args[1]);
    let t_if = maker.op(turn, Op::Convert, &[t_i], (Element::F32, &[]));
    let t_ib = maker.op(turn, Op::Broadcast { dims: vec![] }, &[t_if], (Element::F32, &[WIDTH]));
    let t_row = maker.op(turn, Op::Binary(Binary::Add), &[x, t_ib], (Element::F32, &[WIDTH]));
    let t_row1 = maker.op(turn, Op::Broadcast { dims: vec![1] }, &[t_row], (Element::F32, &[1, WIDTH]));
    let t_zero = maker.splat(turn, Element::S32, &[], 0);
    let t_next_stack =
        maker.op(turn, Op::DynamicUpdateSlice, &[t_stack, t_row1, t_i, t_zero], (Element::F32, &[TURNS, WIDTH]));
    let t_one = maker.splat(turn, Element::S32, &[], 1);
    let t_next_i = maker.op(turn, Op::Binary(Binary::Add), &[t_i, t_one], (Element::S32, &[]));
    maker.program.bodies[turn].results = vec![t_next_i, t_next_stack];

    let r_i = maker.value(Element::S32, &[]);
    let r_stack = maker.value(Element::F32, &[TURNS, WIDTH]);
    maker.node(0, Op::While { condition: cond, body: turn }, &[zero_i, zero_stack], vec![r_i, r_stack]);
    maker.program.bodies[0].nodes.last_mut().expect("while").captures.push(x);

    // Unpack via Slice -> Reshape -> Broadcast -> Concatenate -> Slice -> Reshape (StackView round-trip).
    let mut bcast_parts = Vec::new();
    for k in 0..TURNS {
        let s = maker.op(0, Op::Slice { start: vec![k, 0], stride: vec![1, 1] }, &[r_stack], (Element::F32, &[1, WIDTH]));
        let r = maker.op(0, Op::Reshape, &[s], (Element::F32, &[WIDTH]));
        let b = maker.op(0, Op::Broadcast { dims: vec![1] }, &[r], (Element::F32, &[1, WIDTH]));
        bcast_parts.push(b);
    }
    let recat = maker.op(0, Op::Concatenate { dim: 0 }, &bcast_parts, (Element::F32, &[TURNS, WIDTH]));
    let mut outs = Vec::new();
    for k in 0..TURNS {
        let s = maker.op(0, Op::Slice { start: vec![k, 0], stride: vec![1, 1] }, &[recat], (Element::F32, &[1, WIDTH]));
        let r = maker.op(0, Op::Reshape, &[s], (Element::F32, &[WIDTH]));
        outs.push(r);
    }
    // Also test splat-zero Concatenate folding to `Action::Zero`.
    let z0 = maker.splat(0, Element::F32, &[1, WIDTH], 0);
    let z1 = maker.splat(0, Element::F32, &[1, WIDTH], 0);
    let zcat = maker.op(0, Op::Concatenate { dim: 0 }, &[z0, z1], (Element::F32, &[2, WIDTH]));
    outs.push(zcat);

    let prog = maker.returns(&outs);
    let mut simplified = prog.clone();
    crate::simplify::simplify(&mut simplified).expect("simplify");
    assert!(
        simplified.bodies[0].nodes.iter().all(|n| !matches!(n.op, Op::Concatenate { .. })),
        "both StackView re-concatenate and zero-splat concatenate must fold in simplify"
    );
    let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
    assert_eq!(found, want, "unrolled sliced-stack init diverged from Host reference");
    assert!(
        compiled.steps.iter().all(|s| !matches!(s.action, Action::Loop { .. } | Action::Copy)),
        "sliced-stack while + StackView round-trip must leave zero loops and zero copies: {:?}",
        compiled.steps.iter().map(|s| &s.action).collect::<Vec<_>>()
    );
    assert_eq!(compiled.workspace, 0, "sliced-stack init must allocate zero intermediate stack workspace");
}

/// Verifies per-call FLOP accounting (`plan::cost_analysis`) across dense GEMM, remat
/// (`rematted_computation`) vs stripped provenance, counted vs dynamic `While` loops, exact
/// 1-group vs bounded multi-group `Grouped`, tiny folded `Op::Dot` in `rime_loops`, and
/// serialization roundtrip.
#[test]
fn cost_analysis_reports_exact_remat_counted_bounded_folded_and_unsized_flops() {
    let dot_n = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
    let b200 = Target { device: Some(B200), devices: vec![0], ..Target::default() };

    // 1. Dense GEMM (original + rematted_computation) + tiny folded dot + serialization roundtrip.
    {
        let mut maker = Maker::new(208471);
        let a1 = maker.param(Element::Bf16, &[64, 128]);
        let a2 = maker.param(Element::Bf16, &[64, 128]);
        let w = maker.param(Element::Bf16, &[128, 128]);
        let ta = maker.param(Element::F32, &[4, 4]);
        let tb = maker.param(Element::F32, &[4, 4]);
        let fwd = maker.op(0, Op::Dot(dot_n.clone()), &[a1, w], (Element::F32, &[64, 128]));
        let remat = maker.op(0, Op::Dot(dot_n.clone()), &[a2, w], (Element::F32, &[64, 128]));
        let tiny = maker.op(0, Op::Dot(dot_n.clone()), &[ta, tb], (Element::F32, &[4, 4]));
        maker.program.origins.insert(fwd, crate::program::Origin {
            name: Some("jit(step)/forward/dot".into()),
            ..Default::default()
        });
        maker.program.origins.insert(remat, crate::program::Origin {
            name: Some("jit(step)/transpose/checkpoint/rematted_computation/forward/dot".into()),
            ..Default::default()
        });
        maker.program.origins.insert(tiny, crate::program::Origin {
            name: Some("jit(step)/forward/tiny_dot".into()),
            ..Default::default()
        });
        let prog = maker.returns(&[fwd, remat, tiny]);
        let compiled = compile(prog.clone(), &Options::default(), &b200).expect("compile gemm+remat+folded");
        let cost = crate::plan::cost_analysis(&compiled);
        let gemm_flops = 2.0 * 64.0 * 128.0 * 128.0;
        let tiny_flops = 2.0 * 4.0 * 4.0 * 4.0;
        assert_eq!(cost.hardware_flops, 2.0 * gemm_flops + tiny_flops);
        assert_eq!(cost.model_flops, Some(gemm_flops + tiny_flops));
        assert_eq!(cost.bounded_flops, 0.0);
        assert_eq!(cost.unsized_launches, 0.0);

        let bytes = crate::serial::write(&compiled, (&[], &[]), &[0], b200.device.as_ref()).expect("serialize");
        let (reloaded, _) = crate::serial::read(&bytes, b200.device.as_ref()).expect("deserialize");
        assert_eq!(crate::plan::cost_analysis(&reloaded), cost);

        // Stripping locations omits `model_flops` (never guesses) while keeping exact `hardware_flops`.
        let mut stripped = prog;
        stripped.origins.clear();
        let stripped_compiled = compile(stripped, &Options::default(), &b200).expect("compile stripped");
        let stripped_cost = crate::plan::cost_analysis(&stripped_compiled);
        assert_eq!(stripped_cost.hardware_flops, cost.hardware_flops);
        assert_eq!(stripped_cost.model_flops, None);
        assert_eq!(stripped_cost.bounded_flops, 0.0);
        assert_eq!(stripped_cost.unsized_launches, 0.0);
    }

    // 2. Counted `While` loop (`Until::Count(4)`) multiplies matmul FLOPs by 4, while a dynamic
    //    `Until::Zero` loop containing a matmul reports `unsized_launches == 1.0` instead of guessing.
    {
        let mut maker = Maker::new(208472);
        let x = maker.param(Element::Bf16, &[64, 128]);
        let w = maker.param(Element::Bf16, &[128, 128]);
        let zero = maker.splat(0, Element::S32, &[], 0);

        // Counted 4-turn loop.
        let c_cond = maker.body(&[zero, x]);
        let ci = maker.program.bodies[c_cond].args[0];
        let c4 = maker.splat(c_cond, Element::S32, &[], 4);
        let clt = maker.op(c_cond, Op::Compare(Compare::Lt), &[ci, c4], (Element::Pred, &[]));
        maker.program.bodies[c_cond].results = vec![clt];
        let c_body = maker.body(&[zero, x]);
        let (bi, bx) = (maker.program.bodies[c_body].args[0], maker.program.bodies[c_body].args[1]);
        let bprod = maker.op(c_body, Op::Dot(dot_n.clone()), &[bx, w], (Element::Bf16, &[64, 128]));
        maker.program.origins.insert(bprod, crate::program::Origin {
            name: Some("jit(step)/scan/dot".into()),
            ..Default::default()
        });
        let b1 = maker.splat(c_body, Element::S32, &[], 1);
        let bi_next = maker.op(c_body, Op::Binary(Binary::Add), &[bi, b1], (Element::S32, &[]));
        maker.program.bodies[c_body].results = vec![bi_next, bprod];
        let r_ci = maker.value(Element::S32, &[]);
        let r_cx = maker.value(Element::Bf16, &[64, 128]);
        maker.node(0, Op::While { condition: c_cond, body: c_body }, &[zero, x], vec![r_ci, r_cx]);
        maker.program.bodies[0].nodes.last_mut().unwrap().captures.push(w);

        let counted_compiled = compile(maker.returns(&[r_cx]), &Options::default(), &b200).expect("compile counted");
        let counted_cost = crate::plan::cost_analysis(&counted_compiled);
        assert_eq!(counted_cost.hardware_flops, 4.0 * 2.0 * 64.0 * 128.0 * 128.0);
        assert_eq!(counted_cost.model_flops, Some(counted_cost.hardware_flops));
        assert_eq!(counted_cost.bounded_flops, 0.0);
        assert_eq!(counted_cost.unsized_launches, 0.0);

        // Dynamic `Until::Zero` loop (bound is runtime parameter `lim`).
        let mut maker2 = Maker::new(208473);
        let x = maker2.param(Element::Bf16, &[64, 128]);
        let w = maker2.param(Element::Bf16, &[128, 128]);
        let lim = maker2.param(Element::S32, &[]);
        let zero = maker2.splat(0, Element::S32, &[], 0);
        let d_cond = maker2.body(&[zero, x]);
        let di = maker2.program.bodies[d_cond].args[0];
        let dlt = maker2.op(d_cond, Op::Compare(Compare::Lt), &[di, lim], (Element::Pred, &[]));
        maker2.program.bodies[d_cond].results = vec![dlt];
        let d_body = maker2.body(&[zero, x]);
        let (bi, bx) = (maker2.program.bodies[d_body].args[0], maker2.program.bodies[d_body].args[1]);
        let bprod = maker2.op(d_body, Op::Dot(dot_n), &[bx, w], (Element::Bf16, &[64, 128]));
        let b1 = maker2.splat(d_body, Element::S32, &[], 1);
        let bi_next = maker2.op(d_body, Op::Binary(Binary::Add), &[bi, b1], (Element::S32, &[]));
        maker2.program.bodies[d_body].results = vec![bi_next, bprod];
        let r_di = maker2.value(Element::S32, &[]);
        let r_dx = maker2.value(Element::Bf16, &[64, 128]);
        maker2.node(0, Op::While { condition: d_cond, body: d_body }, &[zero, x], vec![r_di, r_dx]);
        maker2.program.bodies[0].nodes.last_mut().unwrap().captures.extend([lim, w]);
        let dyn_compiled = compile(maker2.returns(&[r_dx]), &Options::default(), &b200).expect("compile dynamic");
        let dyn_cost = crate::plan::cost_analysis(&dyn_compiled);
        assert_eq!(dyn_cost.hardware_flops, 0.0);
        assert_eq!(dyn_cost.unsized_launches, 1.0);
    }

    // 3. Multi-group runtime-offset `Grouped::Forward` counts as `bounded_flops == hardware_flops`,
    //    whereas 1-group constant `[0, M]` `Grouped::Weight` is exact (`bounded_flops == 0.0`).
    {
        let mut maker = Maker::new(208474);
        let a = maker.param(Element::Bf16, &[64, 128]);
        let w = maker.param(Element::Bf16, &[2, 128, 128]);
        let offs = maker.param(Element::S32, &[3]);
        let gmm = maker.op(0, Op::Grouped(crate::program::Grouped::Forward), &[a, w, offs], (Element::Bf16, &[64, 128]));
        let b = maker.param(Element::Bf16, &[64, 128]);
        let mut exact_bytes = Vec::with_capacity(8);
        exact_bytes.extend_from_slice(&0i32.to_le_bytes());
        exact_bytes.extend_from_slice(&64i32.to_le_bytes());
        let exact_offs = maker.op(0, Op::Constant(Literal { bytes: exact_bytes, splat: false }), &[], (Element::S32, &[2]));
        let tgmm = maker.op(0, Op::Grouped(crate::program::Grouped::Weight), &[a, b, exact_offs], (Element::F32, &[1, 128, 128]));
        for v in [gmm, tgmm] {
            maker.program.origins.insert(v, crate::program::Origin {
                name: Some("jit(step)/moe".into()),
                ..Default::default()
            });
        }
        let compiled = compile(maker.returns(&[gmm, tgmm]), &Options::default(), &b200).expect("compile grouped");
        let cost = crate::plan::cost_analysis(&compiled);
        let one = 2.0 * 64.0 * 128.0 * 128.0;
        assert_eq!(cost.hardware_flops, 2.0 * one);
        assert_eq!(cost.model_flops, Some(2.0 * one));
        assert_eq!(cost.bounded_flops, one, "runtime-offset multi-group GMM is bounded; constant 1-group TGMM is exact");
        assert_eq!(cost.unsized_launches, 0.0);

        // `k_parts=2` 1-group `rime.grouped_gmm` puts `offsets` at operand 4 (`[a0, w0, a1, w1, offsets]`):
        // constant full `[0, 128]` is exact (`bounded_flops == 0.0`), while partial `[0, 96]` stays bounded.
        for (end_row, expect_bounded) in [(128i32, false), (96i32, true)] {
            let mut mkp = Maker::new(208488 + end_row as u64);
            let a0 = mkp.param(Element::Bf16, &[128, 128]);
            let w0 = mkp.param(Element::Bf16, &[1, 128, 128]);
            let a1 = mkp.param(Element::Bf16, &[128, 128]);
            let w1 = mkp.param(Element::Bf16, &[1, 128, 128]);
            let mut off_bytes = Vec::with_capacity(8);
            off_bytes.extend_from_slice(&0i32.to_le_bytes());
            off_bytes.extend_from_slice(&end_row.to_le_bytes());
            let kp_offs = mkp.op(
                0,
                Op::Constant(Literal { bytes: off_bytes, splat: false }),
                &[],
                (Element::S32, &[2]),
            );
            let body = mkp.body(&[a0, w0, a1, w1, kp_offs]);
            let (ba0, bw0, ba1, bw1, boff) = (
                mkp.program.bodies[body].args[0],
                mkp.program.bodies[body].args[1],
                mkp.program.bodies[body].args[2],
                mkp.program.bodies[body].args[3],
                mkp.program.bodies[body].args[4],
            );
            let g0 = mkp.op(body, Op::Grouped(crate::program::Grouped::Forward), &[ba0, bw0, boff], (Element::F32, &[128, 128]));
            let g1 = mkp.op(body, Op::Grouped(crate::program::Grouped::Forward), &[ba1, bw1, boff], (Element::F32, &[128, 128]));
            let gsum = mkp.op(body, Op::Binary(Binary::Add), &[g0, g1], (Element::F32, &[128, 128]));
            mkp.program.bodies[body].results = vec![gsum];
            let fidx = mkp.program.functions.len();
            mkp.program.functions.push(Function {
                name: format!("kp2_gmm_{end_row}"),
                body,
                params: vec![Param::default(); 5],
                results: vec![None],
                spaces: vec![Space::Device],
            });
            let out = mkp.value(Element::F32, &[128, 128]);
            mkp.node(
                0,
                Op::Composite(crate::program::Composite {
                    name: rime_xla::schema::COMPOSITE_GROUPED_GMM.into(),
                    version: 1,
                    attrs: vec![
                        ("k_parts".into(), crate::program::Setting::Integer(2)),
                        ("output_dtype".into(), crate::program::Setting::Text("f32".into())),
                    ],
                    function: fidx,
                }),
                &[a0, w0, a1, w1, kp_offs],
                vec![out],
            );
            let compiled_kp = compile(mkp.returns(&[out]), &Options::default(), &b200)
                .expect("compile k_parts=2 single-group GMM");
            let kp_cost = crate::plan::cost_analysis(&compiled_kp);
            let want_flops = 2.0 * 128.0 * 128.0 * 256.0;
            assert_eq!(kp_cost.hardware_flops, want_flops);
            assert_eq!(
                kp_cost.bounded_flops,
                if expect_bounded { want_flops } else { 0.0 },
                "k_parts=2 offsets=[0,{end_row}] bounded_flops mismatch",
            );
        }
    }

    // 4. Tiny `4×4` dot consumed ONLY by `tanh` folds directly into the consumer via `Pass::within`
    //    (bypassing `root`), yet must still report exact `2 * 4 * 4 * 4 = 128` FLOPs.
    {
        let mut maker = Maker::new(208475);
        let a = maker.param(Element::F32, &[4, 4]);
        let b = maker.param(Element::F32, &[4, 4]);
        let dot_n = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        let prod = maker.op(0, Op::Dot(dot_n), &[a, b], (Element::F32, &[4, 4]));
        let act = maker.op(0, Op::Unary(Unary::Tanh), &[prod], (Element::F32, &[4, 4]));
        maker.program.origins.insert(prod, crate::program::Origin {
            name: Some("jit(step)/forward/within_dot".into()),
            ..Default::default()
        });
        let compiled = compile(maker.returns(&[act]), &Options::default(), &b200).expect("compile within dot");
        let names = launch_names(&compiled);
        assert_eq!(names, vec!["loops"], "dot+tanh must fold into a single consumer loop via within");
        let cost = crate::plan::cost_analysis(&compiled);
        assert_eq!(cost.hardware_flops, 2.0 * 4.0 * 4.0 * 4.0);
        assert_eq!(cost.model_flops, Some(2.0 * 4.0 * 4.0 * 4.0));
        assert_eq!(cost.bounded_flops, 0.0);
        assert_eq!(cost.unsized_launches, 0.0);
    }

    // 5. Direct (rank-preserving) and reshaped narrowed `f32 -> bf16` products preserve the
    //    product's own remat provenance (even when the absorbed `Convert` is named as original
    //    or unnamed).
    {
        let mut maker = Maker::new(208476);
        let a1 = maker.param(Element::Bf16, &[64, 128]);
        let a2 = maker.param(Element::Bf16, &[64, 128]);
        let w = maker.param(Element::Bf16, &[128, 128]);
        let dot_n = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        let p_direct = maker.op(0, Op::Dot(dot_n.clone()), &[a1, w], (Element::F32, &[64, 128]));
        let c_direct = maker.op(0, Op::Convert, &[p_direct], (Element::Bf16, &[64, 128]));
        let p_reshaped = maker.op(0, Op::Dot(dot_n), &[a2, w], (Element::F32, &[64, 128]));
        let r_mid = maker.op(0, Op::Reshape, &[p_reshaped], (Element::F32, &[1, 64, 128]));
        let c_reshaped = maker.op(0, Op::Convert, &[r_mid], (Element::Bf16, &[1, 64, 128]));
        for p in [p_direct, p_reshaped] {
            maker.program.origins.insert(p, crate::program::Origin {
                name: Some("jit(step)/transpose/checkpoint/rematted_computation/dot".into()),
                ..Default::default()
            });
        }
        // Give the absorbed Convert a non-remat name to verify product provenance wins.
        maker.program.origins.insert(c_direct, crate::program::Origin {
            name: Some("jit(step)/convert_element_type".into()),
            ..Default::default()
        });
        let compiled = compile(maker.returns(&[c_direct, c_reshaped]), &Options::default(), &b200)
            .expect("compile narrowed remat products");
        let cost = crate::plan::cost_analysis(&compiled);
        let one = 2.0 * 64.0 * 128.0 * 128.0;
        assert_eq!(cost.hardware_flops, 2.0 * one);
        assert_eq!(cost.model_flops, Some(0.0), "both rank-preserving and reshaped narrowed remat dots must keep remat provenance");
    }

    // 6. Host `Action::Define` nested `Op::While` (counted & dynamic) and `Op::Case` (unequal arms)
    //    follow the same counted / dynamic / max-arm rules as Device `Action::Loop`.
    {
        let host = Target::default();
        let dot_n = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        let one = 2.0 * 8.0 * 16.0 * 16.0;

        // Host counted 3-turn While.
        let mut m1 = Maker::new(208477);
        let x = m1.param(Element::F32, &[8, 16]);
        let w = m1.param(Element::F32, &[16, 16]);
        let zero = m1.splat(0, Element::S32, &[], 0);
        let cond = m1.body(&[zero, x]);
        let ci = m1.program.bodies[cond].args[0];
        let c3 = m1.splat(cond, Element::S32, &[], 3);
        let lt = m1.op(cond, Op::Compare(Compare::Lt), &[ci, c3], (Element::Pred, &[]));
        m1.program.bodies[cond].results = vec![lt];
        let body = m1.body(&[zero, x]);
        let (bi, bx) = (m1.program.bodies[body].args[0], m1.program.bodies[body].args[1]);
        let prod = m1.op(body, Op::Dot(dot_n.clone()), &[bx, w], (Element::F32, &[8, 16]));
        m1.program.origins.insert(prod, crate::program::Origin {
            name: Some("jit(step)/host_scan/dot".into()),
            ..Default::default()
        });
        let b1 = m1.splat(body, Element::S32, &[], 1);
        let next_i = m1.op(body, Op::Binary(Binary::Add), &[bi, b1], (Element::S32, &[]));
        m1.program.bodies[body].results = vec![next_i, prod];
        let (ri, rx) = (m1.value(Element::S32, &[]), m1.value(Element::F32, &[8, 16]));
        m1.node(0, Op::While { condition: cond, body }, &[zero, x], vec![ri, rx]);
        m1.program.bodies[0].nodes.last_mut().unwrap().captures.push(w);
        let hc = compile(m1.returns(&[rx]), &Options::default(), &host).expect("host counted while");
        let hcost = crate::plan::cost_analysis(&hc);
        assert_eq!(hcost.hardware_flops, 3.0 * one);
        assert_eq!(hcost.model_flops, Some(3.0 * one));
        assert_eq!(hcost.bounded_flops, 0.0);
        assert_eq!(hcost.unsized_launches, 0.0);

        // Host dynamic While + unequal Case (arm 0 computes 1 dot, arm 1 returns x).
        let mut m2 = Maker::new(208478);
        let x = m2.param(Element::F32, &[8, 16]);
        let w = m2.param(Element::F32, &[16, 16]);
        let lim = m2.param(Element::S32, &[]);
        let idx = m2.param(Element::S32, &[]);
        let zero = m2.splat(0, Element::S32, &[], 0);
        let dcond = m2.body(&[zero, x]);
        let di = m2.program.bodies[dcond].args[0];
        let dlt = m2.op(dcond, Op::Compare(Compare::Lt), &[di, lim], (Element::Pred, &[]));
        m2.program.bodies[dcond].results = vec![dlt];
        let dbody = m2.body(&[zero, x]);
        let (bi, bx) = (m2.program.bodies[dbody].args[0], m2.program.bodies[dbody].args[1]);
        let dprod = m2.op(dbody, Op::Dot(dot_n.clone()), &[bx, w], (Element::F32, &[8, 16]));
        m2.program.origins.insert(dprod, crate::program::Origin {
            name: Some("jit(step)/host_dyn/dot".into()),
            ..Default::default()
        });
        let b1 = m2.splat(dbody, Element::S32, &[], 1);
        let bi_next = m2.op(dbody, Op::Binary(Binary::Add), &[bi, b1], (Element::S32, &[]));
        m2.program.bodies[dbody].results = vec![bi_next, dprod];
        let (rdi, rdx) = (m2.value(Element::S32, &[]), m2.value(Element::F32, &[8, 16]));
        m2.node(0, Op::While { condition: dcond, body: dbody }, &[zero, x], vec![rdi, rdx]);
        m2.program.bodies[0].nodes.last_mut().unwrap().captures.extend([lim, w]);

        let arm0 = m2.body(&[]);
        let cprod = m2.op(arm0, Op::Dot(dot_n), &[x, w], (Element::F32, &[8, 16]));
        m2.program.origins.insert(cprod, crate::program::Origin {
            name: Some("jit(step)/host_case/dot".into()),
            ..Default::default()
        });
        m2.program.bodies[arm0].results = vec![cprod];
        let arm1 = m2.body(&[]);
        m2.program.bodies[arm1].results = vec![x];
        let rcase = m2.value(Element::F32, &[8, 16]);
        m2.node(0, Op::Case { bodies: vec![arm0, arm1] }, &[idx], vec![rcase]);
        m2.program.bodies[0].nodes.last_mut().unwrap().captures.extend([x, w]);
        let hc2 = compile(m2.returns(&[rdx, rcase]), &Options::default(), &host).expect("host dyn+case");
        let hcost2 = crate::plan::cost_analysis(&hc2);
        assert_eq!(hcost2.hardware_flops, one);
        assert_eq!(hcost2.bounded_flops, one, "unequal Case arms must be bounded");
        assert_eq!(hcost2.model_flops, Some(one));
        assert_eq!(hcost2.unsized_launches, 1.0, "dynamic Host While must report unsized_launches == 1");

        // Host dynamic While with a dot-based convergence predicate (empty body work): evaluates
        // the predicate once before the loop (sized) plus unsized repeats per turn.
        let mut m3 = Maker::new(208482);
        let x = m3.param(Element::F32, &[8, 16]);
        let w = m3.param(Element::F32, &[16, 16]);
        let thresh = m3.param(Element::F32, &[]);
        let ccond = m3.body(&[x]);
        let cx = m3.program.bodies[ccond].args[0];
        let cdot = m3.op(ccond, Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false }), &[cx, w], (Element::F32, &[8, 16]));
        m3.program.origins.insert(cdot, crate::program::Origin {
            name: Some("jit(step)/host_conv_cond/dot".into()),
            ..Default::default()
        });
        let zero_f = m3.splat(ccond, Element::F32, &[], 0);
        let add_body = m3.body(&[zero_f, zero_f]);
        let (ra, rb) = (m3.program.bodies[add_body].args[0], m3.program.bodies[add_body].args[1]);
        let rsum = m3.op(add_body, Op::Binary(Binary::Add), &[ra, rb], (Element::F32, &[]));
        m3.program.bodies[add_body].results = vec![rsum];
        let norm = m3.op(ccond, Op::Reduce { dims: vec![0, 1], body: add_body }, &[cdot, zero_f], (Element::F32, &[]));
        let cont = m3.op(ccond, Op::Compare(Compare::Gt), &[norm, thresh], (Element::Pred, &[]));
        m3.program.bodies[ccond].results = vec![cont];
        let cbody = m3.body(&[x]);
        let bx = m3.program.bodies[cbody].args[0];
        let half = m3.splat(cbody, Element::F32, &[8, 16], 1);
        let bx_next = m3.op(cbody, Op::Binary(Binary::Subtract), &[bx, half], (Element::F32, &[8, 16]));
        m3.program.bodies[cbody].results = vec![bx_next];
        let rx = m3.value(Element::F32, &[8, 16]);
        m3.node(0, Op::While { condition: ccond, body: cbody }, &[x], vec![rx]);
        m3.program.bodies[0].nodes.last_mut().unwrap().captures.extend([w, thresh]);
        let hc3 = compile(m3.returns(&[rx]), &Options::default(), &host).expect("host conv while");
        let hcost3 = crate::plan::cost_analysis(&hc3);
        assert_eq!(hcost3.hardware_flops, one, "initial convergence predicate evaluation must be counted once");
        assert_eq!(hcost3.model_flops, Some(one));
        assert_eq!(hcost3.unsized_launches, 1.0, "per-turn convergence predicate repeats must be unsized");
    }

    // 7. Integer `S32` dot earns 0 FLOPs (Host and folded Device), K-major `Op::Dot` promoted to
    //    1-group TGMM preserves remat provenance via `composed.rs`, and dynamic While wrapping
    //    uniform-FLOP `Case(1 full dot vs 2 half-work dots)` is arm-order-invariant (`unsized == 2`).
    {
        let dot_n = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: None, tf32: false };
        let mut mi = Maker::new(208479);
        let ia = mi.param(Element::S32, &[4, 4]);
        let ib = mi.param(Element::S32, &[4, 4]);
        let ip = mi.op(0, Op::Dot(dot_n), &[ia, ib], (Element::S32, &[4, 4]));
        mi.program.origins.insert(ip, crate::program::Origin {
            name: Some("jit(step)/int_dot".into()),
            ..Default::default()
        });
        let iprog = mi.returns(&[ip]);
        for target in [Target::default(), b200.clone()] {
            let ic = compile(iprog.clone(), &Options::default(), &target).expect("compile int dot");
            let icost = crate::plan::cost_analysis(&ic);
            assert_eq!(icost.hardware_flops, 0.0, "integer dot must not count as FLOPs");
            assert_eq!(icost.model_flops, Some(0.0));
            assert_eq!(icost.unsized_launches, 0.0);
        }

        // Promoted K-major 1-group TGMM (`[64, 128]^T @ [64, 128]`) preserves remat provenance.
        let dot_k = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
        let mut mk = Maker::new(208480);
        let ka = mk.param(Element::Bf16, &[64, 128]);
        let kb = mk.param(Element::Bf16, &[64, 128]);
        let kp = mk.op(0, Op::Dot(dot_k), &[ka, kb], (Element::F32, &[128, 128]));
        mk.program.origins.insert(kp, crate::program::Origin {
            name: Some("jit(step)/checkpoint/rematted_computation/tgmm_dot".into()),
            ..Default::default()
        });
        let kc = compile(mk.returns(&[kp]), &Options::default(), &b200).expect("compile remat k-major dot");
        let kcost = crate::plan::cost_analysis(&kc);
        assert_eq!(kcost.hardware_flops, 2.0 * 64.0 * 128.0 * 128.0);
        assert_eq!(kcost.model_flops, Some(0.0), "composed 1-group TGMM must preserve remat origin");
        assert_eq!(kcost.bounded_flops, 0.0, "constant 1-group promoted TGMM is exact");

        // Dynamic While around uniform-FLOP Case(1 dot vs 2 half-work dots): arm-order-invariant.
        let dot_f = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        for swap_arms in [false, true] {
            let mut mc = Maker::new(208481);
            let x = mc.param(Element::F32, &[8, 16]);
            let w = mc.param(Element::F32, &[16, 16]);
            let w_half1 = mc.param(Element::F32, &[16, 8]);
            let w_half2 = mc.param(Element::F32, &[16, 8]);
            let lim = mc.param(Element::S32, &[]);
            let sel = mc.param(Element::S32, &[]);
            let zero = mc.splat(0, Element::S32, &[], 0);

            let dcond = mc.body(&[zero, x]);
            let di = mc.program.bodies[dcond].args[0];
            let dlt = mc.op(dcond, Op::Compare(Compare::Lt), &[di, lim], (Element::Pred, &[]));
            mc.program.bodies[dcond].results = vec![dlt];

            let dbody = mc.body(&[zero, x]);
            let (bi, bx) = (mc.program.bodies[dbody].args[0], mc.program.bodies[dbody].args[1]);
            let one_arm = mc.body(&[]);
            let full_p = mc.op(one_arm, Op::Dot(dot_f.clone()), &[bx, w], (Element::F32, &[8, 16]));
            mc.program.origins.insert(full_p, crate::program::Origin {
                name: Some("jit(step)/one_arm".into()),
                ..Default::default()
            });
            mc.program.bodies[one_arm].results = vec![full_p];

            let two_arm = mc.body(&[]);
            let h1 = mc.op(two_arm, Op::Dot(dot_f.clone()), &[bx, w_half1], (Element::F32, &[8, 8]));
            let h2 = mc.op(two_arm, Op::Dot(dot_f.clone()), &[bx, w_half2], (Element::F32, &[8, 8]));
            for v in [h1, h2] {
                mc.program.origins.insert(v, crate::program::Origin {
                    name: Some("jit(step)/two_arm".into()),
                    ..Default::default()
                });
            }
            let cat = mc.op(two_arm, Op::Concatenate { dim: 1 }, &[h1, h2], (Element::F32, &[8, 16]));
            mc.program.bodies[two_arm].results = vec![cat];

            let arms = if swap_arms { vec![two_arm, one_arm] } else { vec![one_arm, two_arm] };
            let rcase = mc.value(Element::F32, &[8, 16]);
            mc.node(dbody, Op::Case { bodies: arms }, &[sel], vec![rcase]);
            mc.program.bodies[dbody].nodes.last_mut().unwrap().captures.extend([bx, w, w_half1, w_half2]);
            let b1 = mc.splat(dbody, Element::S32, &[], 1);
            let bi_next = mc.op(dbody, Op::Binary(Binary::Add), &[bi, b1], (Element::S32, &[]));
            mc.program.bodies[dbody].results = vec![bi_next, rcase];

            let (ri, rx) = (mc.value(Element::S32, &[]), mc.value(Element::F32, &[8, 16]));
            mc.node(0, Op::While { condition: dcond, body: dbody }, &[zero, x], vec![ri, rx]);
            mc.program.bodies[0].nodes.last_mut().unwrap().captures.extend([lim, sel, w, w_half1, w_half2]);

            let cc = compile(mc.returns(&[rx]), &Options::default(), &Target::default()).expect("host while+case");
            let ccost = crate::plan::cost_analysis(&cc);
            assert_eq!(ccost.unsized_launches, 2.0, "swap_arms={swap_arms}: max work_launches must be arm-order-invariant");
        }
    }

    // 8. Complex `C64` dot charges 8 real FLOPs per MAC on both Host and Device (matching the
    //    4 real dots emitted by `composed::complex`) and preserves remat provenance across that split.
    {
        let dot_c = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: None, tf32: false };
        let expected_c64 = 8.0 * 8.0 * 16.0 * 16.0;
        for (is_remat, scope) in [
            (false, "jit(step)/complex_proj/dot"),
            (true, "jit(step)/rematted_computation/complex_proj/dot"),
        ] {
            let mut m = Maker::new(208483);
            let ca = m.param(Element::C64, &[8, 16]);
            let cb = m.param(Element::C64, &[16, 16]);
            let cp = m.op(0, Op::Dot(dot_c.clone()), &[ca, cb], (Element::C64, &[8, 16]));
            m.program.origins.insert(cp, crate::program::Origin {
                name: Some(scope.into()),
                ..Default::default()
            });
            let cprog = m.returns(&[cp]);
            let want_model = Some(if is_remat { 0.0 } else { expected_c64 });
            for target in [Target::default(), b200.clone()] {
                let cc = compile(cprog.clone(), &Options::default(), &target).expect("compile c64 dot");
                let cost = crate::plan::cost_analysis(&cc);
                assert_eq!(cost.hardware_flops, expected_c64, "is_remat={is_remat} complex MAC must charge 8 FLOPs");
                assert_eq!(cost.model_flops, want_model, "is_remat={is_remat} complex dot must preserve provenance");
                assert_eq!(cost.bounded_flops, 0.0);
                assert_eq!(cost.unsized_launches, 0.0);
            }
        }
    }

    // 9. User scopes containing `rematted_computation` as a substring (e.g. `non_rematted_computation`)
    //    must classify as Original, never Recomputed, on Host, Device GEMM (BF16), and folded Device dots.
    {
        let dot_f = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        let mut m = Maker::new(208484);
        let a = m.param(Element::Bf16, &[64, 128]);
        let w = m.param(Element::Bf16, &[128, 128]);
        let ta = m.param(Element::F32, &[4, 4]);
        let tw = m.param(Element::F32, &[4, 4]);
        let big = m.op(0, Op::Dot(dot_f.clone()), &[a, w], (Element::F32, &[64, 128]));
        let tiny = m.op(0, Op::Dot(dot_f), &[ta, tw], (Element::F32, &[4, 4]));
        let tiny_t = m.op(0, Op::Unary(Unary::Tanh), &[tiny], (Element::F32, &[4, 4]));
        for v in [big, tiny] {
            m.program.origins.insert(v, crate::program::Origin {
                name: Some("jit(step)/non_rematted_computation/dot".into()),
                ..Default::default()
            });
        }
        let prog = m.returns(&[big, tiny_t]);
        let want = 2.0 * (64.0 * 128.0 * 128.0 + 4.0 * 4.0 * 4.0);
        for target in [Target::default(), b200.clone()] {
            let compiled = compile(prog.clone(), &Options::default(), &target).expect("compile non_rematted scope");
            if target.device.is_some() {
                assert!(launch_names(&compiled).contains(&"rime.gemm"), "BF16 dot must hit GEMM path");
            }
            let cost = crate::plan::cost_analysis(&compiled);
            assert_eq!(cost.hardware_flops, want);
            assert_eq!(cost.model_flops, Some(want), "non_rematted_computation must not match rematted_computation");
        }
    }

    // 10. Multi-product recognized `rime.attention` (QK + PV) resolves ALL replaced products:
    //     named original QK + unnamed PV omits `model_flops` while preserving PV's `checkpoint_name`,
    //     uniform remat QK + PV gives `Some(0.0)`, and explicit `rime.attention` + absorbed
    //     `Convert(bf16)` preserves the producer composite's remat origin and checkpoint labels.
    {
        let dot_qk = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], accumulator: Some(Element::F32), tf32: false };
        let dot_pv = Dot { batch: vec![(0, 0)], contract: vec![(2, 1)], accumulator: Some(Element::F32), tf32: false };
        let build_attn = |qk_origin: Option<crate::program::Origin>, pv_origin: Option<crate::program::Origin>| {
            let mut m = Maker::new(208485);
            let q = m.param(Element::Bf16, &[2, 64, 64]);
            let k = m.param(Element::Bf16, &[2, 64, 64]);
            let v = m.param(Element::Bf16, &[2, 64, 64]);
            let qk = m.op(0, Op::Dot(dot_qk.clone()), &[q, k], (Element::F32, &[2, 64, 64]));
            let neg_inf_lit = Literal { bytes: f32::NEG_INFINITY.to_le_bytes().to_vec(), splat: true };
            let neg_inf = m.op(0, Op::Constant(neg_inf_lit), &[], (Element::F32, &[]));
            let max_body = m.body(&[neg_inf, neg_inf]);
            let (ma, mb) = (m.program.bodies[max_body].args[0], m.program.bodies[max_body].args[1]);
            let mmax = m.op(max_body, Op::Binary(Binary::Maximum), &[ma, mb], (Element::F32, &[]));
            m.program.bodies[max_body].results = vec![mmax];
            let row_max = m.op(0, Op::Reduce { dims: vec![2], body: max_body }, &[qk, neg_inf], (Element::F32, &[2, 64]));
            let row_max_b = m.op(0, Op::Broadcast { dims: vec![0, 1] }, &[row_max], (Element::F32, &[2, 64, 64]));
            let shifted = m.op(0, Op::Binary(Binary::Subtract), &[qk, row_max_b], (Element::F32, &[2, 64, 64]));
            let exps = m.op(0, Op::Unary(Unary::Exp), &[shifted], (Element::F32, &[2, 64, 64]));
            let zero_f = m.splat(0, Element::F32, &[], 0);
            let sum_body = m.body(&[zero_f, zero_f]);
            let (sa, sb) = (m.program.bodies[sum_body].args[0], m.program.bodies[sum_body].args[1]);
            let ssum = m.op(sum_body, Op::Binary(Binary::Add), &[sa, sb], (Element::F32, &[]));
            m.program.bodies[sum_body].results = vec![ssum];
            let row_sum = m.op(0, Op::Reduce { dims: vec![2], body: sum_body }, &[exps, zero_f], (Element::F32, &[2, 64]));
            let row_sum_b = m.op(0, Op::Broadcast { dims: vec![0, 1] }, &[row_sum], (Element::F32, &[2, 64, 64]));
            let probs_f = m.op(0, Op::Binary(Binary::Divide), &[exps, row_sum_b], (Element::F32, &[2, 64, 64]));
            let probs = m.op(0, Op::Convert, &[probs_f], (Element::Bf16, &[2, 64, 64]));
            let pv = m.op(0, Op::Dot(dot_pv.clone()), &[probs, v], (Element::F32, &[2, 64, 64]));
            if let Some(o) = qk_origin {
                m.program.origins.insert(qk, o);
            }
            if let Some(o) = pv_origin {
                m.program.origins.insert(pv, o);
            }
            (m.returns(&[pv]), pv)
        };

        // 10a. Named original QK + unnamed PV carrying checkpoint metadata -> model_flops omitted,
        //      PV's `checkpoint_name` preserved.
        let (prog_mixed, pv_val) = build_attn(
            Some(crate::program::Origin { name: Some("jit(step)/attn/qk".into()), ..Default::default() }),
            Some(crate::program::Origin { name: None, source: None, names: vec!["pv_ckpt".into()] }),
        );
        let c_mixed = compile(prog_mixed, &Options::default(), &b200).expect("compile mixed recognized attn");
        assert!(launch_names(&c_mixed).contains(&"rime.attention"), "attention pattern must be recognized");
        let cost_mixed = crate::plan::cost_analysis(&c_mixed);
        assert!(cost_mixed.hardware_flops > 0.0);
        assert_eq!(cost_mixed.model_flops, None, "named QK + unnamed PV must omit model_flops");
        assert!(
            c_mixed.program.origins.get(&pv_val).is_some_and(|o| o.names.iter().any(|n| n == "pv_ckpt")),
            "PV's checkpoint_name metadata must be preserved across attention recognition"
        );

        // 10b. Uniform remat QK + PV -> model_flops == Some(0.0).
        let remat_o = |tag: &str| crate::program::Origin {
            name: Some(format!("jit(step)/rematted_computation/attn/{tag}")),
            ..Default::default()
        };
        let (prog_remat, _) = build_attn(Some(remat_o("qk")), Some(remat_o("pv")));
        let c_remat = compile(prog_remat, &Options::default(), &b200).expect("compile remat recognized attn");
        assert!(launch_names(&c_remat).contains(&"rime.attention"));
        let cost_remat = crate::plan::cost_analysis(&c_remat);
        assert_eq!(cost_remat.hardware_flops, cost_mixed.hardware_flops);
        assert_eq!(cost_remat.model_flops, Some(0.0));

        // 10c. Explicit `rime.attention` (`rematted_computation`, `names: ["attn_out"]`) followed
        //      by `Convert(bf16)` (`jit(step)/cast`) -> boundary fusion absorbs the cast while
        //      preserving the attention composite's remat origin and checkpoint label.
        let mut me = Maker::new(208486);
        let q = me.param(Element::Bf16, &[2, 64, 64]);
        let k = me.param(Element::Bf16, &[2, 64, 64]);
        let v = me.param(Element::Bf16, &[2, 64, 64]);
        let def_body = me.body(&[q, k, v]);
        let def_o = me.splat(def_body, Element::F32, &[2, 64, 64], 0);
        let def_lse = me.splat(def_body, Element::F32, &[2, 64], 0);
        let def_max = me.splat(def_body, Element::F32, &[2, 64], 0);
        me.program.bodies[def_body].results = vec![def_o, def_lse, def_max];
        me.program.functions.push(Function {
            name: "rime.attention".into(),
            body: def_body,
            params: vec![Param::default(); 3],
            results: vec![None; 3],
            spaces: vec![Space::Device; 3],
        });
        let fn_idx = me.program.functions.len() - 1;
        let out_f32 = me.value(Element::F32, &[2, 64, 64]);
        let out_lse = me.value(Element::F32, &[2, 64]);
        let out_max = me.value(Element::F32, &[2, 64]);
        me.node(
            0,
            Op::Composite(crate::program::Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), crate::program::Setting::Text("forward".into())),
                    ("mask".into(), crate::program::Setting::Text("full".into())),
                    ("scale".into(), crate::program::Setting::Float(0.125)),
                    ("layout".into(), crate::program::Setting::Text("bhsd".into())),
                    ("heads".into(), crate::program::Setting::Integer(2)),
                ],
                function: fn_idx,
            }),
            &[q, k, v],
            vec![out_f32, out_lse, out_max],
        );
        me.program.origins.insert(out_f32, crate::program::Origin {
            name: Some("jit(step)/rematted_computation/explicit_attn".into()),
            source: None,
            names: vec!["attn_out".into()],
        });
        me.program.origins.insert(out_lse, crate::program::Origin {
            name: Some("jit(step)/rematted_computation/explicit_attn".into()),
            source: None,
            names: vec!["lse_tag".into()],
        });
        let out_bf16 = me.op(0, Op::Convert, &[out_f32], (Element::Bf16, &[2, 64, 64]));
        me.program.origins.insert(out_bf16, crate::program::Origin {
            name: Some("jit(step)/cast".into()),
            ..Default::default()
        });
        let c_exp = compile(me.returns(&[out_bf16, out_lse, out_max]), &Options::default(), &b200)
            .expect("compile explicit remat attn + absorbed cast");
        assert_eq!(launch_names(&c_exp), vec!["rime.attention"], "boundary fusion must absorb Convert(bf16)");
        let cost_exp = crate::plan::cost_analysis(&c_exp);
        assert!(cost_exp.hardware_flops > 0.0);
        assert_eq!(cost_exp.model_flops, Some(0.0), "absorbed cast must not drop explicit attention remat origin");
        let attn_step = c_exp
            .steps
            .iter()
            .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.attention"))
            .expect("compiled rime.attention launch");
        assert_eq!(attn_step.writes.len(), 3);
        let write_labels = |slot: usize| -> Vec<String> {
            let src = attn_step
                .definitions
                .iter()
                .find_map(|&(pos, v)| (pos == slot).then_some(v))
                .expect("launch write definition");
            c_exp.program.origins.get(&src).map(|o| o.names.clone()).unwrap_or_default()
        };
        assert_eq!(write_labels(0), vec!["attn_out".to_string()], "only O slot must inherit attn_out");
        assert_eq!(write_labels(1), vec!["lse_tag".to_string()], "lse slot must keep lse_tag without attn_out");
        assert!(write_labels(2).is_empty(), "max slot must not inherit attn_out, got {:?}", write_labels(2));
    }
}

/// 1. Reshaping a `[2048, 4096]` tensor through `[1, 2048, 32, 128]` into `[65536, 128]` (splitting
///    an outer dimension after `Index::joined`) must canonicalize to a zero-copy view with zero
///    `rime_loops` copy launches.
/// 2. An unbatched K-major `[2048, 16384]^T @ [2048, 2560]` dot (`dW_vocab` shape family, `splits=1`)
///    followed by `+ 0.0`, scalar `* inv_tokens`, and `f32 -> bf16` convert must fuse into one
///    single hooked `rime.grouped_tgmm` launch with zero standalone cast/scale loop and zero f32
///    intermediate workspace.
#[test]
fn canonical_reshape_views_and_tgmm_scale_cast_fusion() {
    let dot_k = Dot { batch: Vec::new(), contract: vec![(0, 0)], accumulator: Some(Element::F32), tf32: false };
    let dot_n = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };

    // 1. Zero-copy multi-step reshape `[64, 256] -> [1, 64, 4, 64] -> [256, 64]` between two GEMMs
    //    must emit zero `loops` copy launches and match Host bit-exact.
    {
        let mut maker = Maker::new(207370);
        let a = maker.param(Element::Bf16, &[64, 128]);
        let w1 = maker.param(Element::Bf16, &[128, 256]);
        let w2 = maker.param(Element::Bf16, &[64, 64]);
        let h = maker.op(0, Op::Dot(dot_n.clone()), &[a, w1], (Element::Bf16, &[64, 256]));
        let h1 = maker.op(0, Op::Reshape, &[h], (Element::Bf16, &[1, 64, 256]));
        let h2 = maker.op(0, Op::Reshape, &[h1], (Element::Bf16, &[1, 64, 4, 64]));
        let h3 = maker.op(0, Op::Reshape, &[h2], (Element::Bf16, &[256, 64]));
        let out = maker.op(0, Op::Dot(dot_n.clone()), &[h3, w2], (Element::Bf16, &[256, 64]));
        let prog = maker.returns(&[out]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "canonical reshape view diverged");
        let names = launch_names(&compiled);
        assert!(
            !names.contains(&"loops"),
            "pure `[64,256]->[1,64,4,64]->[256,64]` reshape must be a zero-copy view, got launches: {names:?}"
        );
    }

    // 2. Unbatched K-major `Op::Dot` + `add(0.0)` + `Broadcast -> Slice -> Reshape` round-trip
    //    (leaving a dead Broadcast that `simplify` DCE sweeps) + `mul(scalar)` + `bf16` cast fuses
    //    into one `rime.grouped_tgmm`, AND a companion `Op::Dot` + constant-seeded full-tensor
    //    `DUS` + `mul(scalar)` + `bf16` fuses into one `rime.gemm` with zero `loops` — zero
    //    workspace on wave-filling `M=1024, V=2048` and split-K-scratch-only on underfilled
    //    `M=256, V=16384`.
    {
        let h100 = Target { device: Some(DeviceTarget { sm_major: 9, sm_count: 132, ..B200 }), devices: vec![0], ..Target::default() };
        let compile_vocab_pair = |seed: u64, m: u64, vocab: u64| -> Compiled {
            let mut maker = Maker::new(seed);
            let dy = maker.param(Element::Bf16, &[m, vocab]);
            let h = maker.param(Element::Bf16, &[m, 2560]);
            let w = maker.param(Element::Bf16, &[vocab, 2560]);
            let inv = maker.param(Element::F32, &[]);
            let dw = maker.op(0, Op::Dot(dot_k.clone()), &[dy, h], (Element::F32, &[vocab, 2560]));
            let zero = maker.splat(0, Element::F32, &[vocab, 2560], 0);
            let dw0 = maker.op(0, Op::Binary(Binary::Add), &[zero, dw], (Element::F32, &[vocab, 2560]));
            let dw_b = maker.op(0, Op::Broadcast { dims: vec![1, 2] }, &[dw0], (Element::F32, &[1, vocab, 2560]));
            let dw_s = maker.op(0, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[dw_b], (Element::F32, &[1, vocab, 2560]));
            let dw_r = maker.op(0, Op::Reshape, &[dw_s], (Element::F32, &[vocab, 2560]));
            let inv_b = maker.op(0, Op::Broadcast { dims: vec![] }, &[inv], (Element::F32, &[vocab, 2560]));
            let scaled = maker.op(0, Op::Binary(Binary::Multiply), &[inv_b, dw_r], (Element::F32, &[vocab, 2560]));
            let narrow_dw = maker.op(0, Op::Convert, &[scaled], (Element::Bf16, &[vocab, 2560]));

            let dh = maker.op(0, Op::Dot(dot_n.clone()), &[dy, w], (Element::F32, &[m, 2560]));
            let zero_dh = maker.splat(0, Element::F32, &[m, 2560], 0);
            let z0 = maker.splat(0, Element::S32, &[], 0);
            let dh_dus = maker.op(0, Op::DynamicUpdateSlice, &[zero_dh, dh, z0, z0], (Element::F32, &[m, 2560]));
            let inv_dh = maker.op(0, Op::Broadcast { dims: vec![] }, &[inv], (Element::F32, &[m, 2560]));
            let scaled_dh = maker.op(0, Op::Binary(Binary::Multiply), &[inv_dh, dh_dus], (Element::F32, &[m, 2560]));
            let narrow_dh = maker.op(0, Op::Convert, &[scaled_dh], (Element::Bf16, &[m, 2560]));

            let prog = maker.returns(&[narrow_dw, narrow_dh]);
            compile(prog, &Options::default(), &h100).expect("compile vocab TGMM+GEMM scale+cast")
        };

        let wave_filled = compile_vocab_pair(207371, 1024, 2048);
        let mut wave_names = launch_names(&wave_filled);
        wave_names.sort_unstable();
        assert_eq!(
            wave_names,
            vec!["rime.gemm", "rime.grouped_tgmm"],
            "expected unsplit hooked rime.grouped_tgmm + rime.gemm with zero loops, got {wave_names:?}"
        );
        assert_eq!(wave_filled.workspace, 0, "wave-filling fused TGMM+GEMM scale+cast must allocate zero workspace");

        let large_vocab = compile_vocab_pair(207372, 256, 16384);
        let mut step_names: Vec<&str> = Vec::new();
        let mut max_step_scratch = 0u64;
        for step in &large_vocab.steps {
            let Action::Launch(k) = &step.action else {
                panic!("expected only fused launch steps on M=256 V=16384, got {:?}", step.action);
            };
            step_names.push(k.name.as_str());
            let step_scratch: u64 = k.scratch.iter().map(|&b| b.next_multiple_of(rime_graph::ALIGN)).sum();
            max_step_scratch = max_step_scratch.max(step_scratch);
        }
        step_names.sort_unstable();
        assert_eq!(
            step_names,
            vec!["rime.gemm", "rime.grouped_tgmm"],
            "M=256 V=16384 must fuse into one rime.grouped_tgmm and one rime.gemm with zero standalone loops, got {step_names:?}"
        );
        assert_eq!(
            large_vocab.workspace,
            max_step_scratch,
            "M=256 V=16384 workspace must hold only the selected split plan's scratch, no standalone f32 scale/cast buffer"
        );
    }

    // 3. `simplify` centralizes `checkpoint_name` label transfer across ALL `same`-forwarded paths
    //    (constant full-tensor DUS + identity Convert + full Slice + CSE), while refusing to fold
    //    a full-tensor DUS whose seed comes through a non-constant `Op::Barrier`.
    {
        let mut maker = Maker::new(207372);
        let x = maker.param(Element::F32, &[4, 8]);
        let y = maker.param(Element::F32, &[4, 8]);
        let zero = maker.splat(0, Element::F32, &[4, 8], 0);
        let z0 = maker.splat(0, Element::S32, &[], 0);
        let sum1 = maker.op(0, Op::Binary(Binary::Add), &[x, y], (Element::F32, &[4, 8]));
        let sum2 = maker.op(0, Op::Binary(Binary::Add), &[x, y], (Element::F32, &[4, 8]));
        let dus = maker.op(0, Op::DynamicUpdateSlice, &[zero, sum2, z0, z0], (Element::F32, &[4, 8]));
        let id_conv = maker.op(0, Op::Convert, &[dus], (Element::F32, &[4, 8]));
        let full_slice = maker.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[id_conv], (Element::F32, &[4, 8]));
        for (val, label) in [(sum2, "from_cse"), (dus, "from_dus"), (id_conv, "from_conv"), (full_slice, "from_slice")] {
            maker.program.origins.insert(val, crate::program::Origin { names: vec![label.into()], ..Default::default() });
        }
        // Non-constant barrier-seeded full-tensor DUS folds to `sum1` fenced behind an `Op::Barrier`
        // that retains its dependency on `bx` from the original multi-result barrier.
        let bx = maker.value(Element::F32, &[4, 8]);
        let by = maker.value(Element::F32, &[4, 8]);
        maker.node(0, Op::Barrier, &[x, y], vec![bx, by]);
        let barrier_dus = maker.op(0, Op::DynamicUpdateSlice, &[bx, sum1, z0, z0], (Element::F32, &[4, 8]));
        let mut prog = maker.returns(&[full_slice, barrier_dus, by]);
        crate::simplify::simplify(&mut prog).expect("simplify origins + barrier DUS");
        assert_eq!(prog.bodies[0].results[0], sum1, "CSE + DUS + Convert + Slice must collapse to sum1");
        let kept_names = &prog.origins.get(&sum1).expect("origin on canonical root").names;
        for label in ["from_cse", "from_dus", "from_conv", "from_slice"] {
            assert!(
                kept_names.iter().any(|n| n == label),
                "missing checkpoint label `{label}` on canonical root: {kept_names:?}"
            );
        }
        assert!(
            !prog.bodies[0].nodes.iter().any(|n| matches!(n.op, Op::DynamicUpdateSlice)),
            "barrier-seeded full-tensor DUS must fold away its DUS node"
        );
        let fenced_res = prog.bodies[0].results[1];
        assert_ne!(fenced_res, sum1, "folded barrier-seeded DUS must stay fenced behind bx");
        let fence = prog.bodies[0]
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Barrier) && n.results.first() == Some(&fenced_res))
            .expect("result 1 must come from a fencing Op::Barrier");
        assert_eq!(fence.operands.first(), Some(&sum1), "fence must forward sum1");
        assert!(fence.operands.contains(&bx), "fence must preserve dependency on original barrier result bx");
        assert!(
            prog.bodies[0]
                .nodes
                .iter()
                .any(|n| matches!(n.op, Op::Barrier) && n.results.contains(&bx) && n.results.contains(&by)),
            "original multi-result barrier producing (bx, by) must remain intact"
        );
    }

    // 4. Bounded host-vs-device numerical witnesses for (a) row-factorized `[1, 64, 128]` residual
    //    add onto `[64, 128]` `Op::Dot` and (b) hooked 1-group TGMM (`+ 0.0 -> * scalar -> bf16`).
    {
        let mut maker = Maker::new(207373);
        let a = maker.param(Element::Bf16, &[64, 128]);
        let b = maker.param(Element::Bf16, &[64, 128]);
        let w = maker.param(Element::Bf16, &[128, 128]);
        let res = maker.param(Element::Bf16, &[1, 64, 128]);
        let inv = maker.param(Element::F32, &[]);
        let dot_f = maker.op(0, Op::Dot(dot_n), &[a, w], (Element::F32, &[64, 128]));
        let dot_bf = maker.op(0, Op::Convert, &[dot_f], (Element::Bf16, &[64, 128]));
        let dot_3d = maker.op(0, Op::Reshape, &[dot_bf], (Element::Bf16, &[1, 64, 128]));
        let sum_3d = maker.op(0, Op::Binary(Binary::Add), &[res, dot_3d], (Element::Bf16, &[1, 64, 128]));

        let dw = maker.op(0, Op::Dot(dot_k), &[a, b], (Element::F32, &[128, 128]));
        let zero = maker.splat(0, Element::F32, &[128, 128], 0);
        let dw0 = maker.op(0, Op::Binary(Binary::Add), &[zero, dw], (Element::F32, &[128, 128]));
        let dw_b = maker.op(0, Op::Broadcast { dims: vec![1, 2] }, &[dw0], (Element::F32, &[1, 128, 128]));
        let dw_s = maker.op(0, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[dw_b], (Element::F32, &[1, 128, 128]));
        let dw_r = maker.op(0, Op::Reshape, &[dw_s], (Element::F32, &[128, 128]));
        let inv_b = maker.op(0, Op::Broadcast { dims: vec![] }, &[inv], (Element::F32, &[128, 128]));
        let scaled = maker.op(0, Op::Binary(Binary::Multiply), &[inv_b, dw_r], (Element::F32, &[128, 128]));
        let narrow_dw = maker.op(0, Op::Convert, &[scaled], (Element::Bf16, &[128, 128]));

        let prog = maker.returns(&[sum_3d, narrow_dw]);
        let (compiled, found, want) = both_on(&prog, &mut maker.random, B200);
        assert_eq!(found, want, "hooked TGMM + row-factorized residual diverged from Host");
        let mut names = launch_names(&compiled);
        names.sort_unstable();
        assert_eq!(
            names,
            vec!["rime.gemm", "rime.grouped_tgmm"],
            "both row-factorized residual and hooked TGMM must fuse with zero loops, got {names:?}"
        );
        assert_eq!(compiled.workspace, 0, "fused GEMM+TGMM numerical witness must use zero workspace");
    }
}

/// Verifies bit-exact `Gather` pullback over pointwise ops, `Broadcast` (including collapsed
/// singletons via shared `project_gather`), and splat constants — eliminating large materialized
/// intermediates such as softmax `exp` in `lce` backward while never crossing `Op::Barrier` or
/// dropping barrier-ordered `starts`.
#[test]
fn gather_pullback_eliminates_large_intermediate_and_preserves_barrier_and_broadcast() {
    let gather_row = Gather {
        from: vec![
            Along { start: None, at: Some(0), size: 1 },
            Along { start: Some(0), at: None, size: 1 },
        ],
        starts: vec![Some(0), Some(1), None],
    };

    // 1. `lce` backward pattern: `logits[16,128 bf16] -> Convert -> Divide(_, 1.0) ->
    //    Subtract(_, bcast(lse[16,1])) -> Exp`, consumed by BOTH `[16,128]` `Select` AND `[16,1]`
    //    `Gather(exp, idx)`. Pullback eliminates the `[16,128]` f32 materialization (0 workspace)
    //    and stays bit-exact against an unpulled Device baseline (barrier before Gather) and
    //    within 2 ULP of Host (`ex2.approx.f32`).
    {
        let build = |barrier_before_gather: bool| {
            let mut maker = Maker::new(207380);
            let logits = maker.param(Element::Bf16, &[16, 128]);
            let lse = maker.param(Element::F32, &[16, 1]);
            let idx = maker.param(Element::S32, &[16, 1, 1]);
            let mask = maker.param(Element::Pred, &[16, 128]);

            let f_logits = maker.op(0, Op::Convert, &[logits], (Element::F32, &[16, 128]));
            let one = maker.splat(0, Element::F32, &[16, 128], 1);
            let div = maker.op(0, Op::Binary(Binary::Divide), &[f_logits, one], (Element::F32, &[16, 128]));
            let lse_b = maker.op(0, Op::Broadcast { dims: vec![0, 1] }, &[lse], (Element::F32, &[16, 128]));
            let sub = maker.op(0, Op::Binary(Binary::Subtract), &[div, lse_b], (Element::F32, &[16, 128]));
            let exp = maker.op(0, Op::Unary(Unary::Exp), &[sub], (Element::F32, &[16, 128]));
            let exp_for_gather = if barrier_before_gather {
                let b = maker.value(Element::F32, &[16, 128]);
                maker.node(0, Op::Barrier, &[exp], vec![b]);
                b
            } else {
                exp
            };
            let picked = maker.op(0, Op::Gather(gather_row.clone()), &[exp_for_gather, idx], (Element::F32, &[16, 1]));
            let picked_b = maker.op(0, Op::Broadcast { dims: vec![0, 1] }, &[picked], (Element::F32, &[16, 128]));
            let out = maker.op(0, Op::Select, &[mask, picked_b, exp], (Element::F32, &[16, 128]));
            (maker.returns(&[out]), maker.random)
        };
        let (prog_fast, mut rng) = build(false);
        let (prog_base, _) = build(true);
        let dev_target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let fast = compile(prog_fast.clone(), &Options::default(), &dev_target).expect("compile pulled");
        let base = compile(prog_base, &Options::default(), &dev_target).expect("compile unpulled");
        let host = compile(prog_fast, &Options::default(), &Target::default()).expect("compile host");
        let inputs: Held = vec![fast.inputs.iter().map(|t| rng.tensor(&fast.tensors[*t].shape)).collect()];
        let fast_out = run(&fast, &inputs);
        let base_out = run(&base, &inputs);
        let host_out = run(&host, &inputs);
        assert_eq!(fast_out, base_out, "Gather pullback must be bit-identical to unpulled Device execution");
        let to_f32 = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>();
        for (a, b) in to_f32(&fast_out[0][0]).into_iter().zip(to_f32(&host_out[0][0])) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "Device vs Host exp mismatch: {a} vs {b}");
        }
        assert!(base.workspace >= 16 * 128 * 4, "unpulled baseline must materialize the 8 KiB exp buffer");
        assert!(
            fast.workspace <= 256 && fast.workspace * 16 <= base.workspace,
            "Gather pullback must eliminate the 8 KiB materialized exp workspace (leaving at most the 64 B aligned gathered [16,1] slice), got {} vs baseline {}",
            fast.workspace,
            base.workspace
        );
    }

    // 2. Barrier boundaries through both `flat` and `simplify`:
    //    (a) `Gather` after `Barrier` must not pull through `Exp` before `Barrier`;
    //    (b) `Gather` of a `Broadcast` whose `starts` comes from `Barrier` must keep `starts`;
    //    (c) chained shrinking `g1 = Gather(Convert(table), Barrier(i))` feeding `starts` of
    //        `g2 = Gather(Broadcast(row), g1)` must propagate `order_dependent` to `g1`'s pulled
    //        replacement so `g2` keeps `g1` and never dead-sweeps the barrier edge;
    //    (d) direct whole-slice projection `Gather(row[16,1], Barrier(i))` in `flat` must also
    //        retain `Barrier(i)` instead of dropping `starts`;
    //    (e) nested `Case` capturing outer `Barrier(i)` must retain both direct projection and
    //        broadcast pullback gathers inside the arm;
    //    (f) partial-window `Gather(Broadcast(row[16]) -> [128,16], Barrier(ids[8]), slice=[1,4])`
    //        must not pull through `Broadcast` onto `row[16]` where no dynamic `Along.start`
    //        survives (which would let `fuse.rs` drop the `Barrier(ids)` edge).
    {
        let mut maker = Maker::new(207381);
        let x = maker.param(Element::F32, &[16, 128]);
        let table = maker.param(Element::S16, &[16, 128]);
        let idx = maker.param(Element::S32, &[16, 1, 1]);
        let scalar = maker.param(Element::F32, &[16, 1]);
        let sel = maker.param(Element::S32, &[]);
        let row16 = maker.param(Element::F32, &[16]);
        let ids8 = maker.param(Element::S32, &[8]);
        let exp = maker.op(0, Op::Unary(Unary::Exp), &[x], (Element::F32, &[16, 128]));
        let exp_b = maker.value(Element::F32, &[16, 128]);
        let idx_b = maker.value(Element::S32, &[16, 1, 1]);
        let ids8_b = maker.value(Element::S32, &[8]);
        maker.node(0, Op::Barrier, &[exp, idx, ids8], vec![exp_b, idx_b, ids8_b]);

        let g_barrier_src = maker.op(0, Op::Gather(gather_row.clone()), &[exp_b, idx], (Element::F32, &[16, 1]));
        let sc_b = maker.op(0, Op::Broadcast { dims: vec![0, 1] }, &[scalar], (Element::F32, &[16, 128]));
        let g_barrier_idx = maker.op(0, Op::Gather(gather_row.clone()), &[sc_b, idx_b], (Element::F32, &[16, 1]));

        let table_i32 = maker.op(0, Op::Convert, &[table], (Element::S32, &[16, 128]));
        let g_chain_idx = maker.op(0, Op::Gather(gather_row.clone()), &[table_i32, idx_b], (Element::S32, &[16, 1]));
        let g_chain_idx_3d = maker.op(0, Op::Reshape, &[g_chain_idx], (Element::S32, &[16, 1, 1]));
        let g_chain_use = maker.op(0, Op::Gather(gather_row.clone()), &[sc_b, g_chain_idx_3d], (Element::F32, &[16, 1]));

        let g_direct_proj = maker.op(0, Op::Gather(gather_row.clone()), &[scalar, idx_b], (Element::F32, &[16, 1]));

        // Partial-window Gather over Broadcast: projecting out the indexed axis leaves no `start`.
        let row16_b = maker.op(0, Op::Broadcast { dims: vec![1] }, &[row16], (Element::F32, &[128, 16]));
        let partial_gather = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(1), size: 4 },
            ],
            starts: vec![Some(0)],
        };
        let g_partial_win = maker.op(0, Op::Gather(partial_gather), &[row16_b, ids8_b], (Element::F32, &[8, 4]));

        // Nested Case arm capturing outer `idx_b` from main's Barrier.
        let arm0 = maker.body(&[]);
        let arm_sc_b = maker.op(arm0, Op::Broadcast { dims: vec![0, 1] }, &[scalar], (Element::F32, &[16, 128]));
        let arm_g_bcast = maker.op(arm0, Op::Gather(gather_row.clone()), &[arm_sc_b, idx_b], (Element::F32, &[16, 1]));
        let arm_g_proj = maker.op(arm0, Op::Gather(gather_row), &[scalar, idx_b], (Element::F32, &[16, 1]));
        let arm_sum = maker.op(arm0, Op::Binary(Binary::Add), &[arm_g_bcast, arm_g_proj], (Element::F32, &[16, 1]));
        maker.program.bodies[arm0].results = vec![arm_sum];
        let arm1 = maker.body(&[]);
        maker.program.bodies[arm1].results = vec![scalar];
        let case_out = maker.value(Element::F32, &[16, 1]);
        maker.node(0, Op::Case { bodies: vec![arm0, arm1] }, &[sel], vec![case_out]);
        maker.program.bodies[0].nodes.last_mut().unwrap().captures.extend([scalar, idx_b]);

        let raw = maker.returns(&[g_barrier_src, g_barrier_idx, g_chain_use, g_direct_proj, case_out, g_partial_win]);
        let mut prog = crate::flat::flat(&raw).expect("flat barrier gather");
        crate::simplify::simplify(&mut prog).expect("simplify barrier gather");

        let body = &prog.bodies[prog.main().body];
        let barrier = body.nodes.iter().find(|n| matches!(n.op, Op::Barrier)).expect("barrier node");
        let (flat_exp_b, flat_idx_b, flat_ids8_b) = (barrier.results[0], barrier.results[1], barrier.results[2]);
        let gathers: Vec<&Node> = body.nodes.iter().filter(|n| matches!(n.op, Op::Gather(_))).collect();
        // 6 top-level gathers: (a) g_barrier_src, (b) g_barrier_idx, (c) pulled g_chain_idx on S16
        // table + g_chain_use reading its Reshape, (d) g_direct_proj kept by flat, and (f) g_partial_win.
        assert_eq!(gathers.len(), 6, "all 6 top-level barrier-preserving gathers must survive flat + simplify: {gathers:?}");
        assert!(
            gathers.iter().any(|g| g.operands[0] == flat_exp_b),
            "Gather must not cross Barrier onto pre-barrier Exp"
        );
        let idx_b_readers: Vec<&Node> = gathers.iter().copied().filter(|g| g.operands[1] == flat_idx_b).collect();
        assert_eq!(
            idx_b_readers.len(),
            3,
            "g_barrier_idx, pulled g_chain_idx (S16 table), and g_direct_proj must all still read flat_idx_b: {idx_b_readers:?}"
        );
        assert!(
            idx_b_readers.iter().any(|g| prog.values[g.operands[0]].element == Element::S16),
            "shrinking g_chain_idx should pull through Convert onto S16 table without being dead-swept"
        );
        assert!(
            gathers.iter().any(|g| g.results == [body.results[2]]),
            "g_chain_use must survive as Op::Gather preserving the pulled chain's ordering edge"
        );
        assert!(
            gathers.iter().any(|g| g.results == [body.results[3]] && g.operands[1] == flat_idx_b),
            "flat must not project away whole-slice Gather with barrier-ordered starts"
        );
        // Partial-window Gather must keep its dynamic `start` on the [128,16] broadcast so fuse.rs
        // continues to read `flat_ids8_b`.
        let partial_node = gathers
            .iter()
            .copied()
            .find(|g| g.results == [body.results[5]])
            .expect("partial-window gather must survive");
        assert_eq!(partial_node.operands[1], flat_ids8_b);
        assert_eq!(prog.values[partial_node.operands[0]].dims, vec![128, 16]);
        let Op::Gather(pg) = &partial_node.op else { unreachable!() };
        assert!(
            pg.from.iter().zip(&prog.values[partial_node.operands[0]].dims).any(|(p, &e)| p.start.is_some() && p.size < e),
            "partial-window gather must retain a dynamic start axis reading flat_ids8_b"
        );
        // Nested Case arm 0 must retain BOTH gathers capturing outer `flat_idx_b`.
        let case_node = body.nodes.iter().find(|n| matches!(n.op, Op::Case { .. })).expect("case node");
        let Op::Case { bodies } = &case_node.op else { unreachable!() };
        let arm_gathers: Vec<&Node> = prog.bodies[bodies[0]]
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Gather(_)) && n.operands[1] == flat_idx_b)
            .collect();
        assert_eq!(
            arm_gathers.len(),
            2,
            "nested Case capturing outer Barrier starts must retain both Gather nodes: {arm_gathers:?}"
        );
    }
}

/// Verifies exact compact `O(T*D + V)` rewriting of sparse `Add(x, Scatter_Add(0, idx, upd))`
/// across colliding adversarial floats (`x=1, upd=[+2^25,-2^25]`), untouched/touched `-0.0`,
/// negative & `>= V` out-of-bounds indices, `deterministic=false|true`, `Convert(bf16->f32)`
/// tied-embedding input, integer `S32`, and pre-unique float scatters.
#[test]
fn compact_zero_scatter_add_is_bit_exact_and_cuts_workspace() {
    let scatter_add = |unique: bool| {
        Op::Scatter(Scatter {
            unique,
            to: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(2), size: 16 },
            ],
            starts: vec![Some(0), Some(1), None],
            by: Some(Binary::Add),
        })
    };

    // 1. Adversarial float witness (`[128, 16] f32` table = 8192 B, `8` updates = 512 B):
    //    row 0: x=1.0, collisions [+2^25, -2^25] -> MUST give 1.0 (never 0.0 from reassociation);
    //    row 1: x=-0.0 untouched -> MUST give +0.0 (0x0000_0000);
    //    row 2: x=-0.0 touched by -0.0 -> MUST give +0.0 (0x0000_0000);
    //    row 3: x=0.5 touched by [1.0, 2.0, 3.0] -> 6.5;
    //    OOB indices -1 and 128 ignored.
    for (deterministic, s_on_left) in [(false, false), (true, false), (false, true)] {
        let mut maker = Maker::new(207382);
        let x = maker.param(Element::F32, &[128, 16]);
        let idx = maker.param(Element::S32, &[1, 8, 1]);
        let upd = maker.param(Element::F32, &[1, 8, 16]);
        let zero = maker.splat(0, Element::F32, &[128, 16], 0);
        let s = maker.op(0, scatter_add(false), &[zero, idx, upd], (Element::F32, &[128, 16]));
        let y = if s_on_left {
            maker.op(0, Op::Binary(Binary::Add), &[s, x], (Element::F32, &[128, 16]))
        } else {
            maker.op(0, Op::Binary(Binary::Add), &[x, s], (Element::F32, &[128, 16]))
        };
        let prog = maker.returns(&[y]);
        let mut x_vals = vec![0.25f32; 128 * 16];
        for c in 0..16 {
            x_vals[c] = 1.0;
            x_vals[16 + c] = -0.0;
            x_vals[32 + c] = -0.0;
            x_vals[48 + c] = 0.5;
        }
        let idx_vals: Vec<i32> = vec![0, 0, 2, -1, 128, 3, 3, 3];
        let mut upd_vals = vec![0.0f32; 8 * 16];
        for c in 0..16 {
            upd_vals[c] = 33_554_432.0; // +2^25
            upd_vals[16 + c] = -33_554_432.0; // -2^25
            upd_vals[32 + c] = -0.0;
            upd_vals[48 + c] = 999.0; // OOB -1
            upd_vals[64 + c] = 999.0; // OOB 128
            upd_vals[80 + c] = 1.0;
            upd_vals[96 + c] = 2.0;
            upd_vals[112 + c] = 3.0;
        }
        let inputs = vec![vec![
            x_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            upd_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ]];
        let opts = Options { deterministic, ..Options::default() };
        let host = compile(prog.clone(), &opts, &Target::default()).expect("host compile");
        let dev = compile(prog, &opts, &Target { device: Some(B200), devices: vec![0], ..Target::default() })
            .expect("device compile");
        let want = run(&host, &inputs);
        let found = run(&dev, &inputs);
        assert_eq!(
            found, want,
            "deterministic={deterministic} s_on_left={s_on_left}: compact scatter-add must match Host bit-for-bit"
        );
        let out_bits: Vec<u32> = found[0][0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(f32::from_bits(out_bits[0]), 1.0, "colliding [+2^25,-2^25] must not erase x=1.0");
        assert_eq!(out_bits[16], 0x0000_0000, "untouched -0.0 + +0.0 must preserve +0.0");
        assert_eq!(out_bits[32], 0x0000_0000, "touched -0.0 + (+0.0 + -0.0) must preserve +0.0");
        assert_eq!(f32::from_bits(out_bits[48]), 6.5, "3 colliding updates must sum accurately");
        // Workspace must stay far below the full [128,16] f32 table (8192 B): only compact
        // leader (512 B) + compact sums (512 B) + small indices are allocated.
        assert!(
            dev.workspace < 4096,
            "deterministic={deterministic}: compact scatter-add must not allocate the 8 KiB full zero buffer, got {}",
            dev.workspace
        );
    }

    // 2. Tied-embedding `Convert(bf16 -> f32)` + `Add` and integer `S32` in-place unique
    //    `Scatter(Add)`, with explicit colliding, in-bounds, and OOB indices.
    {
        let mut maker = Maker::new(207383);
        let x_bf = maker.param(Element::Bf16, &[128, 16]);
        let idx = maker.param(Element::S32, &[1, 8, 1]);
        let upd_bf = maker.param(Element::Bf16, &[1, 8, 16]);
        let x_f = maker.op(0, Op::Convert, &[x_bf], (Element::F32, &[128, 16]));
        let upd_f = maker.op(0, Op::Convert, &[upd_bf], (Element::F32, &[1, 8, 16]));
        let zero_f = maker.splat(0, Element::F32, &[128, 16], 0);
        let s_f = maker.op(0, scatter_add(false), &[zero_f, idx, upd_f], (Element::F32, &[128, 16]));
        let y_f = maker.op(0, Op::Binary(Binary::Add), &[x_f, s_f], (Element::F32, &[128, 16]));

        let x_i = maker.param(Element::S32, &[128, 16]);
        let upd_i = maker.param(Element::S32, &[1, 8, 16]);
        let zero_i = maker.splat(0, Element::S32, &[128, 16], 0);
        let s_i = maker.op(0, scatter_add(false), &[zero_i, idx, upd_i], (Element::S32, &[128, 16]));
        let y_i = maker.op(0, Op::Binary(Binary::Add), &[x_i, s_i], (Element::S32, &[128, 16]));

        let prog = maker.returns(&[y_f, y_i]);
        let mut x_bf_bytes = Vec::with_capacity(128 * 16 * 2);
        for i in 0..(128 * 16) {
            let v = ((i % 17) as f32 - 8.0) * 0.25;
            x_bf_bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let idx_vals: Vec<i32> = vec![5, 5, 19, -1, 128, 5, 42, 42];
        let mut upd_bf_bytes = Vec::with_capacity(8 * 16 * 2);
        for i in 0..(8 * 16) {
            let v = ((i % 11) as f32 - 5.0) * 0.5;
            upd_bf_bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let x_i_bytes: Vec<u8> = (0..128i32 * 16).flat_map(|v| (v * 3 - 500).to_le_bytes()).collect();
        let upd_i_bytes: Vec<u8> = (0..8i32 * 16).flat_map(|v| (v * 7 - 200).to_le_bytes()).collect();
        let inputs = vec![vec![
            x_bf_bytes,
            idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            upd_bf_bytes,
            x_i_bytes,
            upd_i_bytes,
        ]];
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host tied+s32");
        let compiled = compile(prog, &Options::default(), &Target { device: Some(B200), devices: vec![0], ..Target::default() })
            .expect("dev tied+s32");
        assert_eq!(
            run(&compiled, &inputs),
            run(&host, &inputs),
            "tied-embedding bf16->f32 and S32 compact scatter-add must match Host bit-for-bit"
        );
        assert!(
            compiled.workspace < 8192,
            "neither float nor S32 compact scatter-add may materialize the 8 KiB zero table, got {}",
            compiled.workspace
        );
    }

    // 3. Pre-unique (`unique = true`) float `Add(x, Scatter_Add(0, idx, upd))` skips leader/compact.
    {
        let mut maker = Maker::new(207384);
        let x = maker.param(Element::F32, &[128, 16]);
        let idx = maker.param(Element::S32, &[1, 4, 1]);
        let upd = maker.param(Element::F32, &[1, 4, 16]);
        let zero = maker.splat(0, Element::F32, &[128, 16], 0);
        let s = maker.op(0, scatter_add(true), &[zero, idx, upd], (Element::F32, &[128, 16]));
        let y = maker.op(0, Op::Binary(Binary::Add), &[x, s], (Element::F32, &[128, 16]));
        let prog = maker.returns(&[y]);
        let mut x_vals = vec![1.5f32; 128 * 16];
        x_vals[0] = -0.0;
        let idx_vals: Vec<i32> = vec![1, 5, 9, -2];
        let upd_vals = vec![2.0f32; 4 * 16];
        let inputs = vec![vec![
            x_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            upd_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ]];
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host unique");
        let dev = compile(prog, &Options::default(), &Target { device: Some(B200), devices: vec![0], ..Target::default() })
            .expect("dev unique");
        assert_eq!(run(&dev, &inputs), run(&host, &inputs), "unique float scatter-add must match Host bit-for-bit");
        assert!(dev.workspace < 1024, "unique float scatter-add must use minimal workspace, got {}", dev.workspace);
    }
}

/// Verifies that `fusion.rs` exposes `Op::Grouped(Grouped::Forward | Grouped::Input)` as
/// `rime.grouped_gmm` (unlocking split MoE `gate+up+SwiGLU`, in-place `dX_gate + dX_up`, and
/// `chlo.ragged_dot` padding-mask + narrow-cast epilogue fusion) and that `program.rs::composed()`
/// propagates remat provenance onto synthesized work ops (`chlo.ragged_dot`, `stablehlo.convolution`).
#[test]
fn moe_grouped_gmm_fusion_and_composed_origin_propagation() {
    let b200 = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let offsets_bytes: Vec<u8> = [0i32, 64, 128].into_iter().flat_map(i32::to_le_bytes).collect();
    // Fast `ex2.approx.ftz` + `rcp.approx.ftz` can cross a BF16 rounding midpoint on a handful
    // of elements out of 16,384; verify every output is finite and within 1 BF16 ULP of Host.
    let assert_bf16_1ulp = |found: &[u8], want: &[u8], tag: &str| {
        let mut ulp1_diffs = 0usize;
        for (&fb, &wb) in found.as_chunks::<2>().0.iter().zip(want.as_chunks::<2>().0) {
            let (f, w) = (u16::from_le_bytes(fb), u16::from_le_bytes(wb));
            if f != w {
                let (fv, wv) = (Number::read(Element::Bf16, &fb).float(), Number::read(Element::Bf16, &wb).float());
                assert!(
                    fv.is_finite()
                        && wv.is_finite()
                        && ((fv == 0.0 && wv == 0.0) || ((f & 0x8000) == (w & 0x8000) && f.abs_diff(w) <= 1)),
                    "{tag}: BF16 mismatch > 1 ULP: found={fv} ({f:#06x}) want={wv} ({w:#06x})"
                );
                ulp1_diffs += 1;
            }
        }
        assert!(ulp1_diffs <= 16, "{tag}: too many 1-ULP BF16 midpoint diffs: {ulp1_diffs}");
    };

    let raw_f32_swiglu_in = |m: &mut Maker, body: usize, gate: Value, up: Value, dims: &[u64]| {
        let sig = m.op(body, Op::Unary(Unary::Logistic), &[gate], (Element::F32, dims));
        let silu = m.op(body, Op::Binary(Binary::Multiply), &[gate, sig], (Element::F32, dims));
        let sw = m.op(body, Op::Binary(Binary::Multiply), &[silu, up], (Element::F32, dims));
        m.op(body, Op::Convert, &[sw], (Element::Bf16, dims))
    };
    let build_rms_composite = |m: &mut Maker, x: Value, nw: Value, rows: u64, cols: u64| {
        let def_body = m.body(&[x, nw]);
        let [dx, dnw] = m.program.bodies[def_body].args[..] else { unreachable!() };
        let xf = m.op(def_body, Op::Convert, &[dx], (Element::F32, &[rows, cols]));
        let x2 = m.op(def_body, Op::Binary(Binary::Multiply), &[xf, xf], (Element::F32, &[rows, cols]));
        let sum = m.reduce(def_body, x2, &[1], Binary::Add, 0);
        let inv_n = m.op(def_body, Op::Constant(Literal { bytes: (1.0f32 / cols as f32).to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[rows]));
        let eps = m.op(def_body, Op::Constant(Literal { bytes: 1e-6f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[rows]));
        let mean = m.op(def_body, Op::Binary(Binary::Multiply), &[sum, inv_n], (Element::F32, &[rows]));
        let msq_d = m.op(def_body, Op::Binary(Binary::Add), &[mean, eps], (Element::F32, &[rows]));
        let inv_d = m.op(def_body, Op::Unary(Unary::Rsqrt), &[msq_d], (Element::F32, &[rows]));
        let inv_b = m.op(def_body, Op::Broadcast { dims: vec![0] }, &[inv_d], (Element::F32, &[rows, cols]));
        let norm_f = m.op(def_body, Op::Binary(Binary::Multiply), &[xf, inv_b], (Element::F32, &[rows, cols]));
        let nwf = m.op(def_body, Op::Convert, &[dnw], (Element::F32, &[cols]));
        let nwb = m.op(def_body, Op::Broadcast { dims: vec![1] }, &[nwf], (Element::F32, &[rows, cols]));
        let scaled = m.op(def_body, Op::Binary(Binary::Multiply), &[norm_f, nwb], (Element::F32, &[rows, cols]));
        let y_d = m.op(def_body, Op::Convert, &[scaled], (Element::Bf16, &[rows, cols]));
        m.program.bodies[def_body].results = vec![y_d, msq_d];
        let fn_idx = m.program.functions.len();
        m.program.functions.push(Function {
            name: "rms_moe_def".into(), body: def_body,
            params: vec![Param::default(); 2], results: vec![None; 2], spaces: vec![Space::Device; 2],
        });
        let (y_norm, msq_out) = (m.value(Element::Bf16, &[rows, cols]), m.value(Element::F32, &[rows]));
        m.node(
            0,
            Op::Composite(crate::program::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), crate::program::Setting::Text("rmsnorm".into())),
                    ("has_weight".into(), crate::program::Setting::Bool(true)),
                    ("eps".into(), crate::program::Setting::Float(1e-6)),
                ],
                function: fn_idx,
            }),
            &[x, nw],
            vec![y_norm, msq_out],
        );
        (y_norm, msq_out)
    };

    // 1. MoE `Op::Grouped(Grouped::Forward)` (`b_layout="kn"`) split `gate + up + SwiGLU` ->
    //    ONE fused `b_parts=2, epilogue="swiglu"` `rime.grouped_gmm` launch with zero loops,
    //    preserving remat provenance (`model_flops == Some(0.0)`).
    {
        let mut m = Maker::new(207390);
        let x = m.param(Element::Bf16, &[128, 128]);
        let w_gate = m.param(Element::Bf16, &[2, 128, 128]);
        let w_up = m.param(Element::Bf16, &[2, 128, 128]);
        let offs = m.param(Element::S32, &[3]);
        let gate = m.op(0, Op::Grouped(crate::program::Grouped::Forward), &[x, w_gate, offs], (Element::F32, &[128, 128]));
        let up = m.op(0, Op::Grouped(crate::program::Grouped::Forward), &[x, w_up, offs], (Element::F32, &[128, 128]));
        for v in [gate, up] {
            m.program.origins.insert(v, crate::program::Origin {
                name: Some("jit(step)/rematted_computation/moe_wi".into()),
                ..Default::default()
            });
        }
        let out = raw_f32_swiglu_in(&mut m, 0, gate, up, &[128, 128]);

        let prog = m.returns(&[out]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host moe swiglu");
        let dev = compile(prog, &Options::default(), &b200).expect("dev moe swiglu");
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            offsets_bytes.clone(),
        ]];
        let found = run(&dev, &inputs);
        let want = run(&host, &inputs);
        assert_bf16_1ulp(&found[0][0], &want[0][0], "split MoE SwiGLU");
        assert_eq!(
            launch_names(&dev),
            vec!["rime.grouped_gmm"],
            "split MoE gate+up+SwiGLU must fuse into one rime.grouped_gmm launch, got {:?}",
            launch_names(&dev)
        );
        assert_eq!(dev.workspace, 0, "fused MoE SwiGLU must allocate zero intermediate workspace");
        let cost = crate::plan::cost_analysis(&dev);
        assert_eq!(cost.hardware_flops, 2.0 * 2.0 * 128.0 * 128.0 * 128.0);
        assert_eq!(cost.model_flops, Some(0.0));
    }

    // 1d. End-to-end witness for `rime.row_norm_fwd` split directly into fused SwiGLU:
    //     - cost-gated compile at `[16384, 1024]` (`n_half=64`, logical `N=128`) on H100 admits
    //       `[rime.row_norm_fwd, rime.grouped_gmm]` with `inv`-only workspace;
    //     - matched full-wave single-N-tile `[18944, 1024]` (`n_half=128`, logical `N=256`) on B300
    //       admits `[rime.row_norm_fwd, rime.gemm]` under default cost gating with `inv`-only workspace;
    //     - tiny `[128, 128]` B200 execution witness (`use_cost_gate=false` since 32 KiB sits in L2)
    //       verifies `[rime.row_norm_fwd, rime.grouped_gmm]`, `<= 1024 B` workspace, and 1-ULP
    //       BF16 match against Host.
    let full_b200_dev = DeviceTarget { sm_count: 148, ..B200 };
    let full_b200 = Target { device: Some(full_b200_dev), devices: vec![0], ..Target::default() };
    {
        let mut mc = Maker::new(207400);
        let (rows_c, cols_c, nh_c) = (16384u64, 1024u64, 64u64);
        let xc = mc.param(Element::Bf16, &[rows_c, cols_c]);
        let nwc = mc.param(Element::Bf16, &[cols_c]);
        let wgc = mc.param(Element::Bf16, &[2, cols_c, nh_c]);
        let wuc = mc.param(Element::Bf16, &[2, cols_c, nh_c]);
        let offsc = mc.param(Element::S32, &[3]);
        let (ync, msqc) = build_rms_composite(&mut mc, xc, nwc, rows_c, cols_c);
        let gc = mc.op(0, Op::Grouped(crate::program::Grouped::Forward), &[ync, wgc, offsc], (Element::F32, &[rows_c, nh_c]));
        let uc = mc.op(0, Op::Grouped(crate::program::Grouped::Forward), &[ync, wuc, offsc], (Element::F32, &[rows_c, nh_c]));
        let oc = raw_f32_swiglu_in(&mut mc, 0, gc, uc, &[rows_c, nh_c]);
        let h100_c = Target::cuda_offline("h100:1", &[]).expect("h100:1 offline target");
        let dev_c = compile(mc.returns(&[oc, msqc]), &Options::default(), &h100_c)
            .expect("dev cost-gated rms+moe swiglu");
        assert_eq!(
            launch_names(&dev_c),
            vec!["rime.row_norm_fwd", "rime.grouped_gmm"],
            "HBM-bound RMSNorm -> split MoE SwiGLU must fuse into [stats_only, rime.grouped_gmm], got {:?}",
            launch_names(&dev_c)
        );
        assert!(
            dev_c.workspace <= rows_c * 8,
            "cost-gated RMSNorm+MoE SwiGLU must avoid [16384,1024] intermediates, got {}",
            dev_c.workspace
        );

        let full_b300 = Target {
            device: Some(DeviceTarget { sm_minor: 3, sm_count: 148, ..B200 }),
            devices: vec![0],
            ..Target::default()
        };
        let mut mb = Maker::new(207402);
        let (rows_b, cols_b, nh_b) = (18944u64, 1024u64, 128u64);
        let xb = mb.param(Element::Bf16, &[rows_b, cols_b]);
        let nwb = mb.param(Element::F32, &[cols_b]);
        let wgb = mb.param(Element::Bf16, &[nh_b, cols_b]);
        let wub = mb.param(Element::Bf16, &[nh_b, cols_b]);
        let (ynb, msqb) = build_rms_composite(&mut mb, xb, nwb, rows_b, cols_b);
        let dot_nk = Dot { batch: Vec::new(), contract: vec![(1, 1)], ..Dot::default() };
        let gb = mb.op(0, Op::Dot(dot_nk.clone()), &[ynb, wgb], (Element::F32, &[rows_b, nh_b]));
        let ub = mb.op(0, Op::Dot(dot_nk), &[ynb, wub], (Element::F32, &[rows_b, nh_b]));
        let ob = raw_f32_swiglu_in(&mut mb, 0, gb, ub, &[rows_b, nh_b]);
        let dev_b = compile(mb.returns(&[ob, msqb]), &Options::default(), &full_b300)
            .expect("dev B300 cost-gated rms+dense swiglu");
        assert_eq!(
            launch_names(&dev_b),
            vec!["rime.row_norm_fwd", "rime.gemm"],
            "B300 default-cost RMSNorm -> SwiGLU must fuse into [stats_only, rime.gemm], got {:?}",
            launch_names(&dev_b)
        );
        assert!(
            dev_b.workspace <= rows_b * 8,
            "B300 default-cost RMSNorm -> SwiGLU must avoid [18944,1024] materialized norm, got {}",
            dev_b.workspace
        );

        let mut m = Maker::new(207401);
        let x = m.param(Element::Bf16, &[128, 128]);
        let nw = m.param(Element::Bf16, &[128]);
        let w_gate = m.param(Element::Bf16, &[2, 128, 128]);
        let w_up = m.param(Element::Bf16, &[2, 128, 128]);
        let offs = m.param(Element::S32, &[3]);
        let (y_norm, msq_out) = build_rms_composite(&mut m, x, nw, 128, 128);
        let gate = m.op(0, Op::Grouped(crate::program::Grouped::Forward), &[y_norm, w_gate, offs], (Element::F32, &[128, 128]));
        let up = m.op(0, Op::Grouped(crate::program::Grouped::Forward), &[y_norm, w_up, offs], (Element::F32, &[128, 128]));
        let out = raw_f32_swiglu_in(&mut m, 0, gate, up, &[128, 128]);

        let prog = m.returns(&[out, msq_out]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host rms+moe swiglu");
        let mut flat_prog = crate::flat::flat(&prog).expect("flat rms+moe swiglu");
        crate::fusion::recognize(&mut flat_prog, &full_b200_dev, false).expect("ungated rms+moe swiglu");
        let dev = compile(flat_prog.checked().unwrap(), &Options::default(), &full_b200).expect("dev rms+moe swiglu");
        assert_eq!(
            launch_names(&dev),
            vec!["rime.row_norm_fwd", "rime.grouped_gmm"],
            "RMSNorm -> split MoE SwiGLU must fuse into [stats_only, rime.grouped_gmm], got {:?}",
            launch_names(&dev)
        );
        assert!(dev.workspace <= 1024, "fused RMSNorm+MoE SwiGLU must avoid [128,128] intermediates, got {}", dev.workspace);
        assert_eq!(crate::plan::cost_analysis(&dev).hardware_flops, 2.0 * 2.0 * 128.0 * 128.0 * 128.0);
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
            offsets_bytes.clone(),
        ]];
        let found = run(&dev, &inputs);
        let want = run(&host, &inputs);
        assert_bf16_1ulp(&found[0][0], &want[0][0], "RMSNorm+MoE SwiGLU");
    }

    // 1e. End-to-end execution witness for Dew-style MoE `rime.row_norm_fwd` feeding BOTH a router
    //     `Op::Dot` AND a pre-existing `gather_mode="gathered_rows", b_parts=2, epilogue="swiglu",
    //     hook=...` `rime.grouped_gmm` over non-identity duplicate gather rows:
    //     - on H100 (`sm_90a`, no hardware `TMA gather4`), splits cleanly into
    //       `[rime.row_norm_fwd, rime.gemm, rime.grouped_gmm]` with minimal `inv`-only workspace;
    //     - on B200 (`sm_100a`), CM02 retains hardware `TMA gather4` on `rime.grouped_gmm` (verified
    //       on typed PTX statements) without materializing `[512, 256]` gathered rows;
    //     both match Host to 1 ULP BF16.
    {
        let mut m = Maker::new(207402);
        let x = m.param(Element::Bf16, &[256, 256]);
        let nw = m.param(Element::Bf16, &[256]);
        let w_router = m.param(Element::Bf16, &[256, 256]);
        let w_gate = m.param(Element::Bf16, &[2, 256, 256]);
        let w_up = m.param(Element::Bf16, &[2, 256, 256]);
        let offs = m.param(Element::S32, &[3]);
        let gather_idx = m.param(Element::S32, &[512]);
        let (y_norm, msq_out) = build_rms_composite(&mut m, x, nw, 256, 256);
        let router = m.op(
            0,
            Op::Dot(Dot { contract: vec![(1, 1)], ..Dot::default() }),
            &[y_norm, w_router],
            (Element::Bf16, &[256, 256]),
        );
        let gmm_body = m.body(&[y_norm, w_gate, w_up, offs, gather_idx]);
        let [da, dwg, dwu, doffs, dgath] = m.program.bodies[gmm_body].args[..] else { unreachable!() };
        let gathered = m.op(
            gmm_body,
            Op::Gather(Gather {
                from: vec![Along { start: Some(0), at: None, size: 1 }, Along { start: None, at: Some(1), size: 256 }],
                starts: vec![Some(0)],
            }),
            &[da, dgath],
            (Element::Bf16, &[512, 256]),
        );
        let dg = m.op(gmm_body, Op::Grouped(crate::program::Grouped::Forward), &[gathered, dwg, doffs], (Element::F32, &[512, 256]));
        let du = m.op(gmm_body, Op::Grouped(crate::program::Grouped::Forward), &[gathered, dwu, doffs], (Element::F32, &[512, 256]));
        let dout = raw_f32_swiglu_in(&mut m, gmm_body, dg, du, &[512, 256]);
        m.program.bodies[gmm_body].results = vec![dout];
        let gmm_fn = m.program.functions.len();
        m.program.functions.push(Function {
            name: "moe_gath_sw_def".into(), body: gmm_body,
            params: vec![Param::default(); 5], results: vec![None], spaces: vec![Space::Device],
        });
        let moe_out = m.value(Element::Bf16, &[512, 256]);
        m.node(
            0,
            Op::Composite(crate::program::Composite {
                name: "rime.grouped_gmm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), crate::program::Setting::Text("kn".into())),
                    ("b_parts".into(), crate::program::Setting::Integer(2)),
                    ("epilogue".into(), crate::program::Setting::Text("swiglu".into())),
                    ("hook".into(), crate::program::Setting::Text("h1 l2;lane 0;lane 1;sigmoid 0;mul 0 2;mul 3 1;o 4 bf16".into())),
                    ("gather_mode".into(), crate::program::Setting::Text("gathered_rows".into())),
                ],
                function: gmm_fn,
            }),
            &[y_norm, w_gate, w_up, offs, gather_idx],
            vec![moe_out],
        );

        let prog = m.returns(&[router, moe_out, msq_out]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host rms+gathered moe");
        let h100 = Target::cuda_offline("h100:1", &[]).expect("h100:1 offline target");
        let dev = compile(prog.clone(), &Options::default(), &h100).expect("h100 rms+gathered moe");
        assert_eq!(
            launch_names(&dev),
            vec!["rime.row_norm_fwd", "rime.gemm", "rime.grouped_gmm"],
            "H100 RMSNorm -> [router, gathered b_parts=2 SwiGLU grouped_gmm] must split cleanly, got {:?}",
            launch_names(&dev)
        );
        assert!(dev.workspace <= 1024, "fused RMSNorm + gathered MoE must avoid [256,256]/[512,256] intermediates, got {}", dev.workspace);
        // On B200, bare `gathered_rows` grouped_gmm emits hardware `TMA gather4`, so CM02 keeps
        // the hardware TMA gather4 path instead of downgrading 512 gathered rows to software
        // `StagedRows` for a 128 KiB L2 norm write.
        let dev_b200 = compile(prog, &Options::default(), &full_b200).expect("b200 rms+gathered moe");
        assert_eq!(
            launch_names(&dev_b200),
            vec!["rime.row_norm_fwd", "loops", "rime.grouped_gmm"],
            "B200 must retain hardware TMA gather4 on gathered MoE rather than splitting 128 KiB norm, got {:?}",
            launch_names(&dev_b200)
        );
        let gmm_b200 = dev_b200
            .steps
            .iter()
            .find_map(|s| match &s.action {
                Action::Launch(k) if k.name == "rime.grouped_gmm" => k.launches.first(),
                _ => None,
            })
            .expect("b200 grouped_gmm launch");
        let (_, _, gmm_stmts) = entry(&gmm_b200.code);
        assert!(
            gmm_stmts.iter().any(|s| matches!(
                s,
                PtxStmt::Op { inst: rime_ptx::codegen::inst::PtxInst::TmaLoad { gather4: true, .. }, .. }
            )),
            "B200 bare gathered_rows grouped_gmm must emit hardware TMA gather4"
        );
        assert!(
            dev_b200.workspace <= 256 * 256 * 2 + 1024,
            "B200 must materialize at most [256,256] y_norm (never [512,256] gathered rows), got {}",
            dev_b200.workspace
        );
        let offsets_512: Vec<u8> = [0i32, 256, 512].into_iter().flat_map(i32::to_le_bytes).collect();
        let gather_bytes: Vec<u8> = (0..512i32)
            .map(|r| (r * 7 + 3) % 256)
            .flat_map(i32::to_le_bytes)
            .collect();
        let scaled_weight = |m: &mut Maker, shape: &Shape| {
            let mut bytes = m.random.tensor(shape);
            for chunk in bytes.chunks_exact_mut(shape.element.bytes()) {
                let v = Number::read(shape.element, chunk).float() / 16.0;
                Number::Float(v).write(shape.element, chunk);
            }
            bytes
        };
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            scaled_weight(&mut m, &dev.tensors[dev.inputs[2]].shape),
            scaled_weight(&mut m, &dev.tensors[dev.inputs[3]].shape),
            scaled_weight(&mut m, &dev.tensors[dev.inputs[4]].shape),
            offsets_512,
            gather_bytes,
        ]];
        let want = run(&host, &inputs);
        let found = run(&dev, &inputs);
        assert_bf16_1ulp(&found[0][0], &want[0][0], "H100 RMSNorm+router");
        assert_bf16_1ulp(&found[0][1], &want[0][1], "H100 RMSNorm+gathered MoE SwiGLU");
        let found_b200 = run(&dev_b200, &inputs);
        assert_bf16_1ulp(&found_b200[0][0], &want[0][0], "B200 RMSNorm+router");
        assert_bf16_1ulp(&found_b200[0][1], &want[0][1], "B200 RMSNorm+gathered MoE SwiGLU");
    }

    let widened_swiglu = |m: &mut Maker, gate: Value, up: Value| {
        let gf = m.op(0, Op::Convert, &[gate], (Element::F32, &[128, 128]));
        let uf = m.op(0, Op::Convert, &[up], (Element::F32, &[128, 128]));
        let sig = m.op(0, Op::Unary(Unary::Logistic), &[gf], (Element::F32, &[128, 128]));
        let silu = m.op(0, Op::Binary(Binary::Multiply), &[gf, sig], (Element::F32, &[128, 128]));
        let sw = m.op(0, Op::Binary(Binary::Multiply), &[silu, uf], (Element::F32, &[128, 128]));
        m.op(0, Op::Convert, &[sw], (Element::Bf16, &[128, 128]))
    };

    // 1b. Exact rounding witness for widened BF16 raw SwiGLU (`gate=1.0`, `up=129/128`):
    //     F32 `silu(1.0) * (129/128)` rounds once to BF16 `189/256` (`0x3f3d`), whereas
    //     `round_pre_act=true` would round `silu(1.0)` first and produce `188/256` (`0x3f3c`).
    //     Both split (`b_parts=2`) and packed (`Slice` halves) raw SwiGLU must fuse into one
    //     hooked 2-lane `rime.gemm` launch and match Host bit-for-bit at `0x3f3d`.
    for packed in [false, true] {
        let mut m = Maker::new(207394);
        let x = m.param(Element::Bf16, &[128, 128]);
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let (gate, up, weights) = if packed {
            let wp = m.param(Element::Bf16, &[128, 256]);
            let dp = m.op(0, Op::Dot(dot), &[x, wp], (Element::Bf16, &[128, 256]));
            let g = m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[dp], (Element::Bf16, &[128, 128]));
            let u = m.op(0, Op::Slice { start: vec![0, 128], stride: vec![1, 1] }, &[dp], (Element::Bf16, &[128, 128]));
            let mut w_bytes = vec![0u8; 128 * 256 * 2];
            for c in 0..128 {
                w_bytes[c * 2..c * 2 + 2].copy_from_slice(&0x3f80u16.to_le_bytes()); // 1.0
                w_bytes[(128 + c) * 2..(128 + c) * 2 + 2].copy_from_slice(&0x3f81u16.to_le_bytes()); // 129/128
            }
            (g, u, vec![w_bytes])
        } else {
            let wg = m.param(Element::Bf16, &[128, 128]);
            let wu = m.param(Element::Bf16, &[128, 128]);
            let g = m.op(0, Op::Dot(dot.clone()), &[x, wg], (Element::Bf16, &[128, 128]));
            let u = m.op(0, Op::Dot(dot), &[x, wu], (Element::Bf16, &[128, 128]));
            let mut wg_bytes = vec![0u8; 128 * 128 * 2];
            let mut wu_bytes = vec![0u8; 128 * 128 * 2];
            for c in 0..128 {
                wg_bytes[c * 2..c * 2 + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
                wu_bytes[c * 2..c * 2 + 2].copy_from_slice(&0x3f81u16.to_le_bytes());
            }
            (g, u, vec![wg_bytes, wu_bytes])
        };
        let out = widened_swiglu(&mut m, gate, up);

        let prog = m.returns(&[out]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host bf16 raw swiglu");
        let dev = compile(prog, &Options::default(), &b200).expect("dev bf16 raw swiglu");
        let mut x_bytes = vec![0u8; 128 * 128 * 2];
        for r in 0..128 {
            x_bytes[r * 128 * 2..r * 128 * 2 + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
        }
        let mut args = vec![x_bytes];
        args.extend(weights);
        let inputs: Held = vec![args];
        let found = run(&dev, &inputs);
        let want = run(&host, &inputs);
        assert_eq!(found, want, "packed={packed}: widened BF16 raw SwiGLU must match Host bit-for-bit");
        assert!(
            found[0][0].as_chunks::<2>().0.iter().all(|&b| u16::from_le_bytes(b) == 0x3f3d),
            "packed={packed}: expected exact BF16 189/256 (0x3f3d), not 188/256 (0x3f3c)"
        );
        assert_eq!(launch_names(&dev), vec!["rime.gemm"], "packed={packed}: expected 1 hooked rime.gemm launch");
        assert_eq!(dev.workspace, 0, "packed={packed}: expected zero intermediate workspace");
    }

    // 1c. Standalone (no matmuls) BF16 raw SwiGLU rounding witnesses:
    //     - Widened F32 `silu(1.0) * (129/128) -> Bf16` must stay raw and round once to `0x3f3d` (`189/256`).
    //     - Native BF16 `(-1.25) * logistic(-1.25) * 1.0` rounds logistic to `228/1024`, tying `-285/1024`
    //       to `-142/512` (`0xbe8e`, not `-143/512` = `0xbe8f`), so it must also stay raw.
    for (native_bf16, g_bits, u_bits, want_bits) in [
        (false, 0x3f80u16, 0x3f81u16, 0x3f3du16),
        (true, 0xbfa0u16, 0x3f80u16, 0xbe8eu16),
    ] {
        let mut m = Maker::new(207395);
        let gate = m.param(Element::Bf16, &[128, 128]);
        let up = m.param(Element::Bf16, &[128, 128]);
        let out = if native_bf16 {
            let sig = m.op(0, Op::Unary(Unary::Logistic), &[gate], (Element::Bf16, &[128, 128]));
            let silu = m.op(0, Op::Binary(Binary::Multiply), &[gate, sig], (Element::Bf16, &[128, 128]));
            m.op(0, Op::Binary(Binary::Multiply), &[silu, up], (Element::Bf16, &[128, 128]))
        } else {
            widened_swiglu(&mut m, gate, up)
        };
        let prog = m.returns(&[out]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host standalone swiglu");
        let dev = compile(prog, &Options::default(), &b200).expect("dev standalone swiglu");
        assert!(
            !launch_names(&dev).contains(&"rime.swiglu"),
            "native_bf16={native_bf16}: standalone raw SwiGLU must not rewrite to rime.swiglu"
        );
        let fill = |bits: u16| -> Vec<u8> {
            (0..128 * 128).flat_map(|_| bits.to_le_bytes()).collect()
        };
        let inputs: Held = vec![vec![fill(g_bits), fill(u_bits)]];
        let found = run(&dev, &inputs);
        let want = run(&host, &inputs);
        assert_eq!(found, want, "native_bf16={native_bf16}: standalone raw SwiGLU must match Host bit-for-bit");
        assert!(
            found[0][0].as_chunks::<2>().0.iter().all(|&b| u16::from_le_bytes(b) == want_bits),
            "native_bf16={native_bf16}: expected exact BF16 {want_bits:#06x}"
        );
    }

    // 2. MoE `Op::Grouped(Grouped::Input)` (`b_layout="nk"`) `dX_gate + dX_up` -> native in-place
    //    `accumulate=true` with zero loops and zero intermediate workspace.
    {
        let mut m = Maker::new(207391);
        let dh_g = m.param(Element::Bf16, &[128, 128]);
        let dh_u = m.param(Element::Bf16, &[128, 128]);
        let w_g = m.param(Element::Bf16, &[2, 128, 128]);
        let w_u = m.param(Element::Bf16, &[2, 128, 128]);
        let offs = m.param(Element::S32, &[3]);
        let dx_g = m.op(0, Op::Grouped(crate::program::Grouped::Input), &[dh_g, w_g, offs], (Element::F32, &[128, 128]));
        let dx_u = m.op(0, Op::Grouped(crate::program::Grouped::Input), &[dh_u, w_u, offs], (Element::F32, &[128, 128]));
        let dx = m.op(0, Op::Binary(Binary::Add), &[dx_g, dx_u], (Element::F32, &[128, 128]));

        let prog = m.returns(&[dx]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host moe dx");
        let dev = compile(prog, &Options::default(), &b200).expect("dev moe dx");
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
            offsets_bytes,
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
        assert_eq!(
            launch_names(&dev),
            vec!["rime.grouped_gmm", "rime.grouped_gmm"],
            "MoE dX_gate + dX_up must fuse into in-place accumulate with zero loops, got {:?}",
            launch_names(&dev)
        );
        assert_eq!(dev.workspace, 0, "in-place MoE dX accumulation must use zero workspace");
    }

    // 3. Parsed StableHLO `chlo.ragged_dot` with partial dynamic `group_sizes = [48, 32]`:
    //    - single `chlo.ragged_dot` + `Convert(f32 -> bf16)` + `rematted_computation` + `checkpoint_name`:
    //      native tail zero-fill fuses `Convert` into `rime.grouped_gmm` with zero `[128,128]` workspace,
    //      zeroes rows 80..128, preserves `model_flops == Some(0.0)` and `moe_out` label;
    //    - split `chlo.ragged_dot` `gate + up + SwiGLU -> Convert(bf16)` fuses into ONE
    //      `b_parts=2, epilogue="swiglu"` `rime.grouped_gmm` launch with `< 256 B` workspace;
    //    - split `chlo.ragged_dot` backward `dX_gate + dX_up` fuses into in-place `accumulate=true`.
    {
        let ragged_op = |res: &str, a: &str, b: &str, rc: u8, suffix: &str| {
            format!(
                "{res} = \"stablehlo.composite\"({a}, {b}, %sizes) <{{\
                  composite_attributes = {{\
                    precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>],\
                    ragged_dot_dimension_numbers = [[], [], [1], [{rc}], [0], [0]]\
                  }},\
                  decomposition = @ragged_fallback, name = \"chlo.ragged_dot\", version = 1 : i32\
                }}>{suffix}"
            )
        };
        let ragged_module = |sig: &str, args: &str, body: &str| {
            format!(
                "\"builtin.module\"() ({{\
                  \"func.func\"() <{{sym_name = \"main\", function_type = {sig}}}> ({{\
                  ^bb0({args}):\n{body}\n}}) : () -> ()\n\
                  \"func.func\"() <{{sym_name = \"ragged_fallback\", sym_visibility = \"private\",\
                    function_type = (tensor<128x128xbf16>, tensor<2x128x128xbf16>, tensor<2xi32>) -> (tensor<128x128xf32>)}}> ({{\
                  ^bb0(%x: tensor<128x128xbf16>, %w: tensor<2x128x128xbf16>, %sizes: tensor<2xi32>):\n\
                    %z = \"stablehlo.constant\"() <{{value = dense<0.0> : tensor<128x128xf32>}}> : () -> tensor<128x128xf32>\n\
                    \"func.return\"(%z) : (tensor<128x128xf32>) -> ()\n\
                  }}) : () -> ()\n\
                }}) : () -> ()"
            )
        };
        let sizes_bytes: Vec<u8> = [48i32, 32].into_iter().flat_map(i32::to_le_bytes).collect();
        let mut rng = Random(207392);

        // 3a. Single `chlo.ragged_dot` + `Convert(f32 -> bf16)` + remat origin + `checkpoint_name`.
        let single_mlir = ragged_module(
            "(tensor<128x128xbf16>, tensor<2x128x128xbf16>, tensor<2xi32>) -> (tensor<128x128xbf16>)",
            "%x: tensor<128x128xbf16>, %w: tensor<2x128x128xbf16>, %sizes: tensor<2xi32>",
            &format!(
                "{}\n%out = \"stablehlo.convert\"(%y) : (tensor<128x128xf32>) -> tensor<128x128xbf16>\n\"func.return\"(%out) : (tensor<128x128xbf16>) -> ()",
                ragged_op(
                    "%y", "%x", "%w", 1,
                    " {mhlo.frontend_attributes = {checkpoint_name.0.moe_out = \"1\"}} : (tensor<128x128xbf16>, tensor<2x128x128xbf16>, tensor<2xi32>) -> tensor<128x128xf32> loc(\"jit(step)/rematted_computation/moe_proj\")"
                ),
            ),
        );
        let prog = Program::read(single_mlir.as_bytes()).expect("read chlo.ragged_dot");
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host ragged_dot");
        let dev = compile(prog, &Options::default(), &b200).expect("dev ragged_dot");
        let inputs: Held = vec![vec![
            rng.tensor(&dev.tensors[dev.inputs[0]].shape),
            rng.tensor(&dev.tensors[dev.inputs[1]].shape),
            sizes_bytes.clone(),
        ]];
        let found = run(&dev, &inputs);
        near(&found, &run(&host, &inputs), &dev);
        assert!(found[0][0][80 * 128 * 2..].iter().all(|&b| b == 0), "padded rows 80..128 must be exact zero");
        assert!(dev.workspace <= 256, "chlo.ragged_dot + Convert must fuse into rime.grouped_gmm without [128,128] workspace, got {}", dev.workspace);
        assert_eq!(launch_names(&dev).into_iter().filter(|&n| n == "rime.grouped_gmm").count(), 1);
        for (tag, c) in [("host", &host), ("dev", &dev)] {
            let cost = crate::plan::cost_analysis(c);
            assert_eq!(cost.hardware_flops, 2.0 * 128.0 * 128.0 * 128.0, "{tag}: ragged_dot hardware_flops");
            assert_eq!(cost.model_flops, Some(0.0), "{tag}: ragged_dot must propagate remat provenance");
        }
        let gmm_step = dev
            .steps
            .iter()
            .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.grouped_gmm"))
            .expect("fused rime.grouped_gmm launch");
        let out_val = gmm_step.definitions.iter().find_map(|&(pos, v)| (pos == 0).then_some(v)).expect("gmm output definition");
        assert!(
            dev.program.origins.get(&out_val).is_some_and(|o| o.names.iter().any(|n| n == "moe_out")),
            "checkpoint_name moe_out must survive on fused chlo.ragged_dot output"
        );

        // 3b. Split `chlo.ragged_dot` `gate + up + SwiGLU -> Convert(bf16)`.
        let plain_sig = " : (tensor<128x128xbf16>, tensor<2x128x128xbf16>, tensor<2xi32>) -> tensor<128x128xf32>";
        let fwd_mlir = ragged_module(
            "(tensor<128x128xbf16>, tensor<2x128x128xbf16>, tensor<2x128x128xbf16>, tensor<2xi32>) -> (tensor<128x128xbf16>)",
            "%x: tensor<128x128xbf16>, %wg: tensor<2x128x128xbf16>, %wu: tensor<2x128x128xbf16>, %sizes: tensor<2xi32>",
            &format!(
                "{}\n{}\n\
                %sig = \"stablehlo.logistic\"(%g) : (tensor<128x128xf32>) -> tensor<128x128xf32>\n\
                %silu = \"stablehlo.multiply\"(%g, %sig) : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>\n\
                %sw = \"stablehlo.multiply\"(%silu, %u) : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>\n\
                %out = \"stablehlo.convert\"(%sw) : (tensor<128x128xf32>) -> tensor<128x128xbf16>\n\
                \"func.return\"(%out) : (tensor<128x128xbf16>) -> ()",
                ragged_op("%g", "%x", "%wg", 1, plain_sig),
                ragged_op("%u", "%x", "%wu", 1, plain_sig),
            ),
        );
        let prog_fwd = Program::read(fwd_mlir.as_bytes()).expect("read split chlo.ragged_dot swiglu");
        let host_fwd = compile(prog_fwd.clone(), &Options::default(), &Target::default()).expect("host split ragged");
        let dev_fwd = compile(prog_fwd, &Options::default(), &b200).expect("dev split ragged");
        assert_eq!(launch_names(&dev_fwd).into_iter().filter(|&n| n == "rime.grouped_gmm").count(), 1);
        assert!(dev_fwd.workspace <= 256, "fused split chlo.ragged_dot SwiGLU workspace {}", dev_fwd.workspace);
        let fwd_inputs: Held = vec![vec![
            rng.tensor(&dev_fwd.tensors[dev_fwd.inputs[0]].shape),
            rng.tensor(&dev_fwd.tensors[dev_fwd.inputs[1]].shape),
            rng.tensor(&dev_fwd.tensors[dev_fwd.inputs[2]].shape),
            sizes_bytes.clone(),
        ]];
        let found_fwd = run(&dev_fwd, &fwd_inputs);
        assert!(found_fwd[0][0][80 * 128 * 2..].iter().all(|&b| b == 0), "split ragged SwiGLU padded rows 80..128 must be exact zero");
        assert_bf16_1ulp(&found_fwd[0][0], &run(&host_fwd, &fwd_inputs)[0][0], "split ragged SwiGLU");

        // 3c. Split `chlo.ragged_dot` backward `dX_gate + dX_up` -> in-place `accumulate=true`.
        let bwd_mlir = ragged_module(
            "(tensor<128x128xbf16>, tensor<128x128xbf16>, tensor<2x128x128xbf16>, tensor<2x128x128xbf16>, tensor<2xi32>) -> (tensor<128x128xf32>)",
            "%dg: tensor<128x128xbf16>, %du: tensor<128x128xbf16>, %wg: tensor<2x128x128xbf16>, %wu: tensor<2x128x128xbf16>, %sizes: tensor<2xi32>",
            &format!(
                "{}\n{}\n\
                %dx = \"stablehlo.add\"(%dxg, %dxu) : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>\n\
                \"func.return\"(%dx) : (tensor<128x128xf32>) -> ()",
                ragged_op("%dxg", "%dg", "%wg", 2, plain_sig),
                ragged_op("%dxu", "%du", "%wu", 2, plain_sig),
            ),
        );
        let prog_bwd = Program::read(bwd_mlir.as_bytes()).expect("read split chlo.ragged_dot bwd");
        let host_bwd = compile(prog_bwd.clone(), &Options::default(), &Target::default()).expect("host ragged bwd");
        let dev_bwd = compile(prog_bwd, &Options::default(), &b200).expect("dev ragged bwd");
        assert!(dev_bwd.workspace <= 256, "in-place chlo.ragged_dot dX_gate + dX_up workspace {}", dev_bwd.workspace);
        assert_eq!(launch_names(&dev_bwd).into_iter().filter(|&n| n == "rime.grouped_gmm").count(), 2);
        let bwd_inputs: Held = vec![vec![
            rng.tensor(&dev_bwd.tensors[dev_bwd.inputs[0]].shape),
            rng.tensor(&dev_bwd.tensors[dev_bwd.inputs[1]].shape),
            rng.tensor(&dev_bwd.tensors[dev_bwd.inputs[2]].shape),
            rng.tensor(&dev_bwd.tensors[dev_bwd.inputs[3]].shape),
            sizes_bytes,
        ]];
        let found_bwd = run(&dev_bwd, &bwd_inputs);
        near(&found_bwd, &run(&host_bwd, &bwd_inputs), &dev_bwd);
        assert!(found_bwd[0][0][80 * 128 * 4..].iter().all(|&b| b == 0), "ragged bwd padded rows 80..128 must be exact zero");
    }

    // 4. Parsed StableHLO `stablehlo.convolution` lowered to `Op::Dot` in `program.rs::composed()`
    //    retains `rematted_computation` provenance on both Host and Device.
    {
        let conv_mlir = r#"
        "builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<1x16x64xbf16>, tensor<3x64x64xbf16>) -> (tensor<1x14x64xbf16>)}> ({
          ^bb0(%x: tensor<1x16x64xbf16>, %k: tensor<3x64x64xbf16>):
            %y = "stablehlo.convolution"(%x, %k) <{
              batch_group_count = 1 : i64,
              feature_group_count = 1 : i64,
              input_batch_dimension = 0 : i64,
              input_feature_dimension = 2 : i64,
              input_spatial_dimensions = array<i64: 1>,
              kernel_input_feature_dimension = 1 : i64,
              kernel_output_feature_dimension = 2 : i64,
              kernel_spatial_dimensions = array<i64: 0>,
              output_batch_dimension = 0 : i64,
              output_feature_dimension = 2 : i64,
              output_spatial_dimensions = array<i64: 1>,
              precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>],
              window_strides = array<i64: 1>
            }> : (tensor<1x16x64xbf16>, tensor<3x64x64xbf16>) -> tensor<1x14x64xbf16> loc("jit(step)/rematted_computation/conv1d")
            "func.return"(%y) : (tensor<1x14x64xbf16>) -> ()
          }) : () -> ()
        }) : () -> ()
        "#;
        let prog = Program::read(conv_mlir.as_bytes()).expect("read stablehlo.convolution");
        for (tag, target) in [("host", Target::default()), ("dev", b200)] {
            let compiled = compile(prog.clone(), &Options::default(), &target).expect("compile conv1d");
            let cost = crate::plan::cost_analysis(&compiled);
            assert!(cost.hardware_flops > 0.0, "{tag}: conv1d must report positive hardware_flops");
            assert_eq!(cost.model_flops, Some(0.0), "{tag}: conv1d must propagate remat provenance");
        }
    }
}

/// Verifies Stage 6 loop fusion cuts HBM round-trips and launches on real multi-output elementwise
/// kernels:
/// 1. SwiGLU backward (`sig = Logistic(gate)` shared by `d_gate` and `d_up`) fuses into ONE launch
///    with ONE `Part` (`Part::together` sharing `d_out`/`gate`/`Logistic(gate)` once) and zero
///    intermediate workspace, matching Host numerically.
/// 2. A returned intermediate crossing a bijective `[2, 64, 128] -> [128, 128]` reshape fuses via
///    `stores_where_asked` into ONE launch with zero workspace, matching Host bit-for-bit.
/// 3. Unrelated same-grid updates sharing only a 1-element scalar (`lr`) remain separate parts,
///    and a transposed store stays separate from a contiguous linear-store part.
#[test]
fn shared_grid_loop_fusion_swiglu_bwd_and_reshaped_stores_where_asked() {
    let b200 = Target { device: Some(B200), devices: vec![0], ..Target::default() };

    // 1. SwiGLU backward (`d_gate`, `d_up` sharing `d_out`, `gate`, and `sig = Logistic(gate)`).
    {
        let mut m = Maker::new(207410);
        let d_out = m.param(Element::F32, &[128, 256]);
        let gate = m.param(Element::F32, &[128, 256]);
        let up = m.param(Element::F32, &[128, 256]);
        let one = m.op(0, Op::Constant(Literal { bytes: 1.0f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[128, 256]));
        let sig = m.op(0, Op::Unary(Unary::Logistic), &[gate], (Element::F32, &[128, 256]));
        let silu = m.op(0, Op::Binary(Binary::Multiply), &[gate, sig], (Element::F32, &[128, 256]));
        let one_m_sig = m.op(0, Op::Binary(Binary::Subtract), &[one, sig], (Element::F32, &[128, 256]));
        let g_oms = m.op(0, Op::Binary(Binary::Multiply), &[gate, one_m_sig], (Element::F32, &[128, 256]));
        let d_silu_f = m.op(0, Op::Binary(Binary::Add), &[one, g_oms], (Element::F32, &[128, 256]));
        let d_silu = m.op(0, Op::Binary(Binary::Multiply), &[sig, d_silu_f], (Element::F32, &[128, 256]));
        let d_out_up = m.op(0, Op::Binary(Binary::Multiply), &[d_out, up], (Element::F32, &[128, 256]));
        let d_gate = m.op(0, Op::Binary(Binary::Multiply), &[d_out_up, d_silu], (Element::F32, &[128, 256]));
        let d_up = m.op(0, Op::Binary(Binary::Multiply), &[d_out, silu], (Element::F32, &[128, 256]));

        let prog = m.returns(&[d_gate, d_up]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host swiglu bwd");
        let dev = compile(prog, &Options::default(), &b200).expect("dev swiglu bwd");
        assert_eq!(launch_names(&dev).len(), 1, "SwiGLU bwd must fuse into 1 loop launch, got {:?}", launch_names(&dev));
        assert_eq!(dev.workspace, 0, "SwiGLU bwd must not materialize sigmoid(gate) in workspace, got {}", dev.workspace);
        // Verify the actual PJRT-compiled kernel merged `d_gate` and `d_up` into ONE 32-block grid
        // (`128 * 256 / 4 / 256 == 32`, vs 64 for two disjoint parts).
        let sw_launch = dev
            .steps
            .iter()
            .find_map(|step| match &step.action {
                Action::Launch(k) => Some(&k.launches[0]),
                _ => None,
            })
            .expect("SwiGLU bwd launch");
        assert_eq!(
            sw_launch.code.abi.grid_rules[0],
            rime_ptx::codegen::abi::GridDimRule::Fixed(32),
            "merged SwiGLU bwd must halve grid from 64 to 32 blocks: {:?}",
            sw_launch.code.abi.grid_rules
        );
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);

        // Verify `Loops::beside` with realistic `unique: false` (`Open::put`) merges shared-load
        // same-grid parts into 1 part with 1 Logistic, while preserving scalar-only, transposed,
        // mixed-alignment vectorization (`[1024, 12]` F32+BF16 with broadcast bias), and
        // `Bitcast(Load)` pure-copy parts.
        let dims = vec![128, 256];
        let at = rime_xla::loops::Index::ravel(&[rime_xla::loops::Index::dim(0), rime_xla::loops::Index::dim(1)], &dims);
        let make_part = |store_at: rime_xla::loops::Index, in_idx: usize, extra_in: usize| rime_xla::loops::Part {
            dims: dims.clone(),
            nodes: vec![
                rime_xla::loops::Node::Load { input: in_idx, at: at.clone() },
                rime_xla::loops::Node::Unary(rime_xla::loops::Unary::Logistic, 0),
                rime_xla::loops::Node::Load { input: extra_in, at: rime_xla::loops::Index::default() },
                rime_xla::loops::Node::Binary(rime_xla::loops::Binary::Multiply, 1, 2),
            ],
            fold: None,
            stores: vec![rime_xla::loops::Store { output: 0, at: store_at, of: 3, when: None, by: None, unique: false }],
        };
        let buf_tensor = rime_xla::loops::Buffer { ty: rime_xla::loops::Ty::F32, count: 128 * 256 };
        let buf_scalar = rime_xla::loops::Buffer { ty: rime_xla::loops::Ty::F32, count: 1 };
        let la = rime_xla::loops::Loops {
            inputs: vec![buf_tensor, buf_scalar],
            outputs: vec![buf_tensor],
            parts: vec![make_part(at.clone(), 0, 1)],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        // Shared tensor input 0 -> collapses to 1 part, 1 Logistic node, 2 stores.
        let merged = la.clone().beside(la.clone(), &[0, 1]);
        assert_eq!(merged.parts.len(), 1, "shared tensor load must merge into 1 part");
        assert_eq!(merged.parts[0].stores.len(), 2);
        let sig_count = merged.parts[0]
            .nodes
            .iter()
            .filter(|n| matches!(n, rime_xla::loops::Node::Unary(rime_xla::loops::Unary::Logistic, _)))
            .count();
        assert_eq!(sig_count, 1, "Part::together must CSE shared Logistic(gate) to 1 op");

        // Shared ONLY scalar input 1 (disjoint tensor input 2) -> stays 2 parts (no register bloat).
        let scalar_only = la.clone().beside(la.clone(), &[2, 1]);
        assert_eq!(scalar_only.parts.len(), 2, "scalar-only sharing must keep separate parts");

        // Transposed store (`d1 * 128 + d0`) -> stays 2 parts (preserves 16B vectorization of linear part).
        let transposed_at = rime_xla::loops::Index::ravel(
            &[rime_xla::loops::Index::dim(1), rime_xla::loops::Index::dim(0)],
            &[256, 128],
        );
        let lb_tr = rime_xla::loops::Loops {
            inputs: vec![buf_tensor, buf_scalar],
            outputs: vec![buf_tensor],
            parts: vec![make_part(transposed_at, 0, 1)],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let keep_tr = la.clone().beside(lb_tr, &[0, 1]);
        assert_eq!(keep_tr.parts.len(), 2, "transposed store must not merge into linear vectorized part");

        // Same-width `Bitcast(Load)` pure copy part -> stays 2 parts (preserves `assembled`/`omit_assembled`).
        let lb_bc = rime_xla::loops::Loops {
            inputs: vec![buf_tensor],
            outputs: vec![rime_xla::loops::Buffer { ty: rime_xla::loops::Ty::U32, count: 128 * 256 }],
            parts: vec![rime_xla::loops::Part {
                dims: dims.clone(),
                nodes: vec![
                    rime_xla::loops::Node::Load { input: 0, at: at.clone() },
                    rime_xla::loops::Node::Bitcast(rime_xla::loops::Ty::U32, 0),
                ],
                fold: None,
                stores: vec![rime_xla::loops::Store { output: 0, at: at.clone(), of: 1, when: None, by: None, unique: false }],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let keep_bc = la.beside(lb_bc, &[0]);
        assert_eq!(keep_bc.parts.len(), 2, "Bitcast(Load) pure copy part must stay separate for assembly elision");

        // Alignment-sensitive mixed-width pairs:
        // - `[1024, 12]` F32 (`lanes = 4`, 16B `v4.b32`) + BF16 (`lanes = 4`, 8B `v2.b32`) NOW
        //   merge into 1 part without degrading F32 vectorization;
        // - `[1024, 6]` F32 (`lanes = 2`, 8B `v2.b32`) + U8 (`6 % 4 != 0`, cannot store even 4B
        //   `b32`) must stay separate so F32 does not drop to scalar.
        let make_pair = |cols: u64, out_ty: rime_xla::loops::Ty| {
            let mdims = vec![1024, cols];
            let mat = rime_xla::loops::Index::ravel(&[rime_xla::loops::Index::dim(0), rime_xla::loops::Index::dim(1)], &mdims);
            let bias_at = rime_xla::loops::Index::dim(1);
            let bx = rime_xla::loops::Buffer { ty: rime_xla::loops::Ty::F32, count: 1024 * cols };
            let bbias = rime_xla::loops::Buffer { ty: rime_xla::loops::Ty::F32, count: cols };
            let lf32 = rime_xla::loops::Loops {
                inputs: vec![bx, bbias],
                outputs: vec![bx],
                parts: vec![rime_xla::loops::Part {
                    dims: mdims.clone(),
                    nodes: vec![
                        rime_xla::loops::Node::Load { input: 0, at: mat.clone() },
                        rime_xla::loops::Node::Load { input: 1, at: bias_at.clone() },
                        rime_xla::loops::Node::Binary(rime_xla::loops::Binary::Add, 0, 1),
                    ],
                    fold: None,
                    stores: vec![rime_xla::loops::Store { output: 0, at: mat.clone(), of: 2, when: None, by: None, unique: false }],
                }],
                in_place: Vec::new(),
                scalars: Vec::new(),
            };
            let lother = rime_xla::loops::Loops {
                inputs: vec![bx, bbias],
                outputs: vec![rime_xla::loops::Buffer { ty: out_ty, count: 1024 * cols }],
                parts: vec![rime_xla::loops::Part {
                    dims: mdims,
                    nodes: vec![
                        rime_xla::loops::Node::Load { input: 0, at: mat.clone() },
                        rime_xla::loops::Node::Load { input: 1, at: bias_at },
                        rime_xla::loops::Node::Binary(rime_xla::loops::Binary::Subtract, 0, 1),
                        rime_xla::loops::Node::Convert(out_ty, 2),
                    ],
                    fold: None,
                    stores: vec![rime_xla::loops::Store { output: 0, at: mat, of: 3, when: None, by: None, unique: false }],
                }],
                in_place: Vec::new(),
                scalars: Vec::new(),
            };
            lf32.beside(lother, &[0, 1])
        };
        assert_eq!(make_pair(12, rime_xla::loops::Ty::Bf16).parts.len(), 1, "[1024,12] F32+BF16 both vectorize at lanes=4 (16B+8B) and merge");
        assert_eq!(make_pair(6, rime_xla::loops::Ty::U8).parts.len(), 2, "[1024,6] F32+U8 with broadcast bias must stay separate to keep F32 lanes=2");
    }

    // 1b. Broadcast SFU gates (`F32 Logistic` and `Bf16 Exp` on `[128, 32]` expanded to
    //     `[128, 32, 64]`) must NOT amplify 64x into consumer loops: keep `[128, 32]`
    //     materialized while still merging the two `[128, 32, 64]` outputs into one grid.
    //     Conversely, a matching 1:1 `[128, 256]` `Bf16 Exp` pair fuses into one launch with
    //     zero workspace.
    for (seed, elem, op, gate_blocks, consumer_blocks, elem_bytes) in [
        (207412u64, Element::F32, Unary::Logistic, 4u32, 256u32, 4u64),
        (207413u64, Element::Bf16, Unary::Exp, 2u32, 128u32, 2u64),
    ] {
        let mut m = Maker::new(seed);
        let x = m.param(elem, &[128, 32]);
        let a = m.param(elem, &[128, 32, 64]);
        let b = m.param(elem, &[128, 32, 64]);
        let g = m.op(0, Op::Unary(op), &[x], (elem, &[128, 32]));
        let gb = m.op(0, Op::Broadcast { dims: vec![0, 1] }, &[g], (elem, &[128, 32, 64]));
        let y0 = m.op(0, Op::Binary(Binary::Multiply), &[a, gb], (elem, &[128, 32, 64]));
        let y1 = m.op(0, Op::Binary(Binary::Multiply), &[b, gb], (elem, &[128, 32, 64]));
        let prog = m.returns(&[y0, y1]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host bcast gate");
        let dev = compile(prog, &Options::default(), &b200).expect("dev bcast gate");
        assert_eq!(launch_names(&dev).len(), 2, "{elem:?} {op:?}: broadcast must not amplify 64x: {:?}", launch_names(&dev));
        assert!(dev.workspace >= 128 * 32 * elem_bytes, "{elem:?} {op:?}: broadcast must stay materialized, got {}", dev.workspace);
        let grids: Vec<_> = dev
            .steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) => Some(k.launches[0].code.abi.grid_rules[0]),
                _ => None,
            })
            .collect();
        assert_eq!(
            grids,
            vec![
                rime_ptx::codegen::abi::GridDimRule::Fixed(gate_blocks),
                rime_ptx::codegen::abi::GridDimRule::Fixed(consumer_blocks),
            ],
            "{elem:?} {op:?}: expected [{gate_blocks}, {consumer_blocks}] grids, got {grids:?}"
        );
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
    }
    {
        let mut m = Maker::new(207414);
        let x = m.param(Element::Bf16, &[128, 256]);
        let a = m.param(Element::Bf16, &[128, 256]);
        let b = m.param(Element::Bf16, &[128, 256]);
        let g = m.op(0, Op::Unary(Unary::Exp), &[x], (Element::Bf16, &[128, 256]));
        let y0 = m.op(0, Op::Binary(Binary::Multiply), &[a, g], (Element::Bf16, &[128, 256]));
        let y1 = m.op(0, Op::Binary(Binary::Multiply), &[b, g], (Element::Bf16, &[128, 256]));
        let prog = m.returns(&[y0, y1]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host 1:1 bf16 exp");
        let dev = compile(prog, &Options::default(), &b200).expect("dev 1:1 bf16 exp");
        assert_eq!(launch_names(&dev).len(), 1, "1:1 BF16 Exp pair must fuse into 1 launch, got {:?}", launch_names(&dev));
        assert_eq!(dev.workspace, 0, "1:1 BF16 Exp pair must allocate zero workspace, got {}", dev.workspace);
        let grid = dev
            .steps
            .iter()
            .find_map(|s| match &s.action {
                Action::Launch(k) => Some(k.launches[0].code.abi.grid_rules[0]),
                _ => None,
            })
            .expect("1:1 BF16 Exp launch");
        assert_eq!(grid, rime_ptx::codegen::abi::GridDimRule::Fixed(16), "expected 16-block merged grid, got {grid:?}");
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
    }

    // 2. Reshaped needed intermediate (`[2, 64, 128]` -> `[128, 128]`) fuses via `stores_where_asked`.
    {
        let mut m = Maker::new(207411);
        let a = m.param(Element::F32, &[2, 64, 128]);
        let b = m.param(Element::F32, &[2, 64, 128]);
        let s = m.param(Element::F32, &[128, 128]);
        let h = m.op(0, Op::Binary(Binary::Add), &[a, b], (Element::F32, &[2, 64, 128]));
        let h2 = m.op(0, Op::Reshape, &[h], (Element::F32, &[128, 128]));
        let y = m.op(0, Op::Binary(Binary::Multiply), &[h2, s], (Element::F32, &[128, 128]));

        let prog = m.returns(&[h, y]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host reshaped store");
        let dev = compile(prog, &Options::default(), &b200).expect("dev reshaped store");
        assert_eq!(launch_names(&dev).len(), 1, "reshaped needed intermediate must fuse into 1 launch, got {:?}", launch_names(&dev));
        assert_eq!(dev.workspace, 0, "reshaped needed intermediate must allocate zero workspace");
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
        ]];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs), "reshaped stores_where_asked must match Host bit-for-bit");
    }
}

/// Verifies the four Stage 6 hardware-peak compiler optimizations end to end against Host truth:
/// 1. Expensive 0-D scalar schedules (`1 / -expm1(step * ln(beta))`) shared across multiple
///    consumer groups whose grids exceed `parallel.resident` materialize into one 1-thread launch
///    with zero `.f64` instructions (while single-group AdamW steps stay one launch).
/// 2. `Reshape(Concatenate(a, b))` feeding a stored/GEMM consumer keeps `Concatenate` as a
///    coalesced 2-part root and aliases `Reshape` zero-copy (`views.same`) without `Select`.
/// 3. `rime.row_norm_bwd` absorbs a same-side `Reshape` + residual `Add` into its cotangent hook,
///    while `Op::Barrier` (`stablehlo.optimization_barrier`) strictly separates pre-barrier
///    producers from post-barrier consumers even at sole use.
/// 4. Non-deterministic auto-split `rime.grouped_tgmm(f32) -> Convert(bf16)` narrows directly via
///    CM02 cost comparison when narrow beats `wide + cast`, while deterministic and explicit
///    `requested_splits > 1` pins preserve their split partition.
#[test]
fn hw_peak_scalar_schedule_concat_barrier_hoist_and_tgmm_narrowing() {
    let b200 = Target { device: Some(B200), devices: vec![0], ..Target::default() };

    // 1. AdamW-style 0-D scalar bias correction shared across two distinct parameter groups
    //    (`[64, 64]` and `[32, 96]`, total `7168 > 1-SM resident 2048`).
    {
        let mut m = Maker::new(207420);
        let step = m.param(Element::S32, &[]);
        let lr = m.param(Element::F32, &[]);
        let p1 = m.param(Element::F32, &[64, 64]);
        let g1 = m.param(Element::F32, &[64, 64]);
        let p2 = m.param(Element::F32, &[32, 96]);
        let g2 = m.param(Element::F32, &[32, 96]);
        let step_f = m.op(0, Op::Convert, &[step], (Element::F32, &[]));
        let ln_b1 = m.op(
            0,
            Op::Constant(Literal { bytes: 0.9f32.ln().to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[]),
        );
        let prod = m.op(0, Op::Binary(Binary::Multiply), &[step_f, ln_b1], (Element::F32, &[]));
        let em1 = m.op(0, Op::Unary(Unary::ExpMinusOne), &[prod], (Element::F32, &[]));
        let neg = m.op(0, Op::Unary(Unary::Negate), &[em1], (Element::F32, &[]));
        let scaled_lr = m.op(0, Op::Binary(Binary::Divide), &[lr, neg], (Element::F32, &[]));
        let bcast1 = m.op(0, Op::Broadcast { dims: vec![] }, &[scaled_lr], (Element::F32, &[64, 64]));
        let delta1 = m.op(0, Op::Binary(Binary::Multiply), &[g1, bcast1], (Element::F32, &[64, 64]));
        let out1 = m.op(0, Op::Binary(Binary::Subtract), &[p1, delta1], (Element::F32, &[64, 64]));
        let bcast2 = m.op(0, Op::Broadcast { dims: vec![] }, &[scaled_lr], (Element::F32, &[32, 96]));
        let delta2 = m.op(0, Op::Binary(Binary::Multiply), &[g2, bcast2], (Element::F32, &[32, 96]));
        let out2 = m.op(0, Op::Binary(Binary::Subtract), &[p2, delta2], (Element::F32, &[32, 96]));

        let prog = m.returns(&[out1, out2]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host scalar sched");
        let dev = compile(prog, &Options::default(), &b200).expect("dev scalar sched");
        let launch_steps: Vec<_> = dev
            .steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) => Some((s, &k.launches[0])),
                _ => None,
            })
            .collect();
        assert_eq!(
            launch_steps.len(),
            2,
            "expected 1 shared scalar prep launch + 1 packed multi-part parameter update launch"
        );
        assert_eq!(
            launch_steps[0].1.code.abi.grid_rules[0],
            rime_ptx::codegen::abi::GridDimRule::Fixed(1),
            "scalar schedule must run in 1 block"
        );
        let scalar_tid = launch_steps[0].0.writes[0];
        assert!(
            launch_steps[1].0.reads.contains(&scalar_tid) && launch_steps[1].0.writes.len() == 2,
            "packed parameter update launch must read the materialized 0-D scalar and write both outputs"
        );
        assert!(
            launch_steps.iter().all(|(_, l)| !l.code.ptx.contains(".f64")),
            "pure-F32 expm1 must emit zero .f64 instructions"
        );
        let inputs: Held = vec![vec![
            5i32.to_le_bytes().to_vec(),
            0.01f32.to_le_bytes().to_vec(),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[4]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[5]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
    }

    // 2. `Reshape(Concatenate(a + 1, b * 2, dim=2) -> [2, 16, 32], [32, 32])` stays a coalesced
    //    2-part root with zero-copy `Reshape` alias (even when `[13, 19]` parts have distinct grids
    //    from a 1-part `[32, 32]` Select loop).
    {
        let mut m = Maker::new(207421);
        let a = m.param(Element::F32, &[2, 16, 13]);
        let b = m.param(Element::F32, &[2, 16, 19]);
        let one = m.op(
            0,
            Op::Constant(Literal { bytes: 1.0f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[2, 16, 13]),
        );
        let two = m.op(
            0,
            Op::Constant(Literal { bytes: 2.0f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[2, 16, 19]),
        );
        let pa = m.op(0, Op::Binary(Binary::Add), &[a, one], (Element::F32, &[2, 16, 13]));
        let pb = m.op(0, Op::Binary(Binary::Multiply), &[b, two], (Element::F32, &[2, 16, 19]));
        let cat = m.op(0, Op::Concatenate { dim: 2 }, &[pa, pb], (Element::F32, &[2, 16, 32]));
        let flat = m.op(0, Op::Reshape, &[cat], (Element::F32, &[32, 32]));

        let prog = m.returns(&[flat]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host concat reshape");
        let dev = compile(prog, &Options::default(), &b200).expect("dev concat reshape");
        let launches: Vec<_> = dev
            .steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) => Some(&k.launches[0]),
                _ => None,
            })
            .collect();
        assert_eq!(launches.len(), 1, "Reshape(Concatenate) must stay 1 launch");
        assert_eq!(dev.workspace, 0, "Reshape(Concatenate) must alias zero-copy");
        // A 1-part `[32, 32]` F32 Select loop would vectorize to 256 threads (1 block); keeping
        // `Concatenate` as a 2-part root keeps unaligned `[2, 16, 19]` at >1 block.
        assert_ne!(
            launches[0].code.abi.grid_rules[0],
            rime_ptx::codegen::abi::GridDimRule::Fixed(1),
            "Concatenate must stay a 2-part root rather than collapsing into a 1-part Select loop"
        );
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
        ]];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs));
    }

    // 3a. `Op::Barrier` (`stablehlo.optimization_barrier`) strictly separates pre-barrier `Op::Dot`
    //     from post-barrier `Reshape + Add` even when the barrier output has sole use.
    {
        let mut m = Maker::new(207422);
        let a = m.param(Element::Bf16, &[128, 128]);
        let b = m.param(Element::Bf16, &[128, 128]);
        let prev = m.param(Element::Bf16, &[1, 128, 128]);
        let side = m.param(Element::Bf16, &[128, 128]);
        let dot = m.op(
            0,
            Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() }),
            &[a, b],
            (Element::Bf16, &[128, 128]),
        );
        let b_out = m.value(Element::Bf16, &[128, 128]);
        let s_out = m.value(Element::Bf16, &[128, 128]);
        m.program.bodies[0].nodes.push(Node {
            op: Op::Barrier,
            operands: vec![dot, side],
            results: vec![b_out, s_out],
            captures: Vec::new(),
        });
        let rsh = m.op(0, Op::Reshape, &[b_out], (Element::Bf16, &[1, 128, 128]));
        let sum = m.op(0, Op::Binary(Binary::Add), &[prev, rsh], (Element::Bf16, &[1, 128, 128]));

        let prog = m.returns(&[sum, s_out]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host barrier sep");
        let dev = compile(prog, &Options::default(), &b200).expect("dev barrier sep");
        let names = launch_names(&dev);
        assert_eq!(names.len(), 2, "Op::Barrier must prevent fusing post-barrier Add into pre-barrier GEMM, got {names:?}");
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
    }

    // 3b & 3c. `rime.row_norm_bwd` hook ABI:
    //     (3b) private `Reshape(dx) + residual` sets `omit_dx = true`, writing only `[dw, dx_sum]`;
    //     (3c) escaping `Reshape(dx)` feeding both `Op::Barrier` and `Convert -> Mul` stays
    //          zero-copy outside the hook so `[dx, dw, mul]` are written once each with 0 workspace.
    {
        let check_norm_bwd = |m: &mut Maker, prog: Program, rows: u64, want_writes: usize, msg: &str| {
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host norm bwd");
            let dev = compile(prog, &Options::default(), &b200).expect("dev norm bwd");
            assert_eq!(launch_names(&dev), vec!["rime.row_norm_bwd"], "{msg}");
            let bwd_step = dev
                .steps
                .iter()
                .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.row_norm_bwd"))
                .unwrap();
            assert_eq!(bwd_step.writes.len(), want_writes, "{msg}");
            assert_eq!(dev.workspace, 0, "{msg}: expected zero workspace bytes");
            let msq_vals: Vec<u8> = (0..rows).flat_map(|i| (1.0f32 + (i as f32) * 0.01).to_le_bytes()).collect();
            let inputs: Held = vec![vec![
                m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
                m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
                msq_vals,
                m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
                m.random.tensor(&dev.tensors[dev.inputs[4]].shape),
            ]];
            near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
        };

        let (rows, cols) = (128u64, 128u64);
        let mut m = Maker::new(207424);
        let x = m.param(Element::Bf16, &[rows, cols]);
        let dy = m.param(Element::Bf16, &[rows, cols]);
        let msq = m.param(Element::F32, &[rows]);
        let sc = m.param(Element::Bf16, &[cols]);
        let residual = m.param(Element::Bf16, &[1, rows, cols]);
        let (dx, dw) = push_row_norm_bwd(&mut m, (rows, cols), (x, dy, msq, sc));
        let dx_rsh = m.op(0, Op::Reshape, &[dx], (Element::Bf16, &[1, rows, cols]));
        let dx_sum = m.op(0, Op::Binary(Binary::Add), &[dx_rsh, residual], (Element::Bf16, &[1, rows, cols]));
        let prog = m.returns(&[dx_sum, dw]);
        check_norm_bwd(&mut m, prog, rows, 2, "private-dx Reshape + Add omits p_dx");

        let mut m2 = Maker::new(207425);
        let x2 = m2.param(Element::Bf16, &[rows, cols]);
        let dy2 = m2.param(Element::Bf16, &[rows, cols]);
        let msq2 = m2.param(Element::F32, &[rows]);
        let sc2 = m2.param(Element::Bf16, &[cols]);
        let side = m2.param(Element::F32, &[2, rows / 2, cols]);
        let (dx2, dw2) = push_row_norm_bwd(&mut m2, (rows, cols), (x2, dy2, msq2, sc2));
        let dx_3d = m2.op(0, Op::Reshape, &[dx2], (Element::Bf16, &[2, rows / 2, cols]));
        let bar = m2.value(Element::Bf16, &[2, rows / 2, cols]);
        m2.node(0, Op::Barrier, &[dx_3d], vec![bar]);
        let dx_f32 = m2.op(0, Op::Convert, &[dx_3d], (Element::F32, &[2, rows / 2, cols]));
        let scaled = m2.op(0, Op::Binary(Binary::Multiply), &[dx_f32, side], (Element::F32, &[2, rows / 2, cols]));
        let prog2 = m2.returns(&[bar, scaled, dw2]);
        check_norm_bwd(&mut m2, prog2, rows, 3, "shared Reshape(dx) + Barrier + Convert/Mul writes [dx, dw, scaled]");
    }

    // 4. CM02-priced `rime.grouped_tgmm(f32) -> Convert(bf16)` narrowing on H100 (132 SMs):
    //    auto non-deterministic narrows `[1, 4096, 2560]` directly into 1 bf16 launch (0 cast loop),
    //    deterministic preserves splits=1 parity, and explicit `requested_splits=2` declines narrowing.
    {
        let h100 = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 132,
            clock_mhz: 0,
            smem_per_block_optin: 227 * 1024,
            l2_bytes: 50 * 1024 * 1024,
            driver_ptx_major: 9,
            driver_ptx_minor: 1,
        };
        let h100_target = Target { device: Some(h100), devices: vec![0], ..Target::default() };
        let push_tgmm_composite = |m: &mut Maker,
                                   dy: Value,
                                   x: Value,
                                   offs: Value,
                                   elem: Element,
                                   dims: &[u64],
                                   attrs: Vec<(String, crate::program::Setting)>| {
            use crate::program::Composite;
            let fn_body = m.body(&[dy, x, offs]);
            let [fdy, fx, foffs] = m.program.bodies[fn_body].args[..] else { unreachable!() };
            let fdw = m.op(fn_body, Op::Grouped(crate::program::Grouped::Weight), &[fdy, fx, foffs], (elem, dims));
            m.program.bodies[fn_body].results = vec![fdw];
            let fn_id = m.program.functions.len();
            m.program.functions.push(Function {
                name: "rime.grouped_tgmm".into(),
                body: fn_body,
                params: vec![Param::default(); 3],
                results: vec![None],
                spaces: vec![Space::Device],
            });
            m.op(
                0,
                Op::Composite(Composite { name: "rime.grouped_tgmm".into(), version: 1, attrs, function: fn_id }),
                &[dy, x, offs],
                (elem, dims),
            )
        };
        let build_tgmm = |explicit_splits: Option<i64>| {
            let mut m = Maker::new(207423);
            let dy = m.param(Element::Bf16, &[2048, 4096]);
            let x = m.param(Element::Bf16, &[2048, 2560]);
            let offs = m.op(
                0,
                Op::Constant(Literal {
                    bytes: [0i32, 2048i32].into_iter().flat_map(i32::to_le_bytes).collect(),
                    splat: false,
                }),
                &[],
                (Element::S32, &[2]),
            );
            let dw_f32 = if let Some(splits) = explicit_splits {
                use crate::program::Setting;
                let attrs = vec![
                    ("requested_splits".into(), Setting::Integer(splits)),
                    ("output_dtype".into(), Setting::Text("f32".into())),
                ];
                push_tgmm_composite(&mut m, dy, x, offs, Element::F32, &[1, 4096, 2560], attrs)
            } else {
                m.op(
                    0,
                    Op::Grouped(crate::program::Grouped::Weight),
                    &[dy, x, offs],
                    (Element::F32, &[1, 4096, 2560]),
                )
            };
            let dw_bf16 = m.op(0, Op::Convert, &[dw_f32], (Element::Bf16, &[1, 4096, 2560]));
            m.returns(&[dw_bf16])
        };
        let dev_auto = compile(build_tgmm(None), &Options::default(), &h100_target).expect("h100 auto tgmm");
        assert_eq!(
            launch_names(&dev_auto),
            vec!["rime.grouped_tgmm"],
            "CM02-profitable 4096x2560 TGMM cast must narrow directly into rime.grouped_tgmm"
        );
        assert_eq!(dev_auto.workspace, 0, "narrowed TGMM must allocate zero F32 workspace");
        let det_opts = Options { deterministic: true, ..Options::default() };
        let dev_det = compile(build_tgmm(None), &det_opts, &h100_target).expect("h100 det tgmm");
        assert_eq!(launch_names(&dev_det), vec!["rime.grouped_tgmm"]);
        let dev_pinned = compile(build_tgmm(Some(2)), &Options::default(), &h100_target).expect("h100 pinned tgmm");
        assert_eq!(
            launch_names(&dev_pinned).len(),
            2,
            "explicit requested_splits=2 must not silently narrow to 1 split"
        );

        // 3. Scanned-layer `rime.grouped_tgmm(bf16) -> Reshape -> Convert(f32) -> Reshape ->
        //    DynamicUpdateSlice(stack, update, ...)` through the PJRT bridge keeps the TGMM output
        //    in `Bf16` (the DUS update absorbs the widening cast without doubling TGMM HBM traffic).
        {
            use crate::program::Setting;
            let mut m = Maker::new(0x21086);
            let dy = m.param(Element::Bf16, &[4096, 1024]);
            let x = m.param(Element::Bf16, &[4096, 2816]);
            let offs = m.op(
                0,
                Op::Constant(Literal {
                    bytes: [0i32, 4096i32].into_iter().flat_map(i32::to_le_bytes).collect(),
                    splat: false,
                }),
                &[],
                (Element::S32, &[2]),
            );
            let stack = m.param(Element::F32, &[24, 1024, 2816]);
            let idx = m.param(Element::S32, &[]);
            let zero = m.splat(0, Element::S32, &[], 0);
            let dw_bf16 = push_tgmm_composite(
                &mut m, dy, x, offs, Element::Bf16, &[1, 1024, 2816],
                vec![("output_dtype".into(), Setting::Text("bf16".into()))],
            );
            let dw_2d = m.op(0, Op::Reshape, &[dw_bf16], (Element::Bf16, &[1024, 2816]));
            let dw_f32 = m.op(0, Op::Convert, &[dw_2d], (Element::F32, &[1024, 2816]));
            let dw_3d = m.op(0, Op::Reshape, &[dw_f32], (Element::F32, &[1, 1024, 2816]));
            let updated = m.op(0, Op::DynamicUpdateSlice, &[stack, dw_3d, idx, zero, zero], (Element::F32, &[24, 1024, 2816]));
            let dev = compile(m.returns(&[updated]), &Options::default(), &h100_target)
                .expect("h100 scanned tgmm -> cast -> DUS");
            let tgmm_step = dev
                .steps
                .iter()
                .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.grouped_tgmm"))
                .expect("expected rime.grouped_tgmm launch");
            assert_eq!(
                dev.tensors[tgmm_step.writes[0]].shape.element,
                Element::Bf16,
                "widening cast into DUS update must not widen rime.grouped_tgmm output to F32"
            );
        }
    }
}

/// Verifies barrier-preserving pure forwarding and native recurrent step FLOP accounting:
/// 1. Forwarding static `Slice` through `DynamicUpdateSlice` (contained, stacked, and disjoint) or
///    `Concatenate` carries ordering edges of discarded operands without retaining materialized banks.
/// 2. Native recurrent steps (`rime.recurrence_step_staged`) derive scheduler `turns` and
///    `cost_analysis()` FLOPs (including `bounded_flops` on `has_active=true` and remat provenance)
///    from one launch work description.
#[test]
fn barrier_preserving_forwarding_and_native_recurrent_step_cost() {
    use crate::program::{Composite, Origin, Setting};
    let b200 = Target { device: Some(B200), devices: vec![0], ..Target::default() };

    // 1a. Return fenced `exp` separately and feed `Dot` only the overwritten bank row plus an
    //     independent matrix. `bank` must NOT materialize, while an `Action::Barrier` must still
    //     order `Dot` after `exp`'s barrier.
    {
        let mut m = Maker::new(19010);
        let seed = m.param(Element::Bf16, &[2, 16, 16]);
        let exp_in = m.param(Element::Bf16, &[16, 16]);
        let upd = m.param(Element::Bf16, &[1, 16, 16]);
        let w = m.param(Element::Bf16, &[16, 16]);
        let e = m.op(0, Op::Unary(Unary::Exp), &[exp_in], (Element::Bf16, &[16, 16]));
        let seed_b = m.value(Element::Bf16, &[2, 16, 16]);
        let exp_b = m.value(Element::Bf16, &[16, 16]);
        m.node(0, Op::Barrier, &[seed, e], vec![seed_b, exp_b]);
        let z0 = m.op(0, Op::Constant(Literal { bytes: 0i32.to_le_bytes().to_vec(), splat: true }), &[], (Element::S32, &[]));
        let bank = m.op(0, Op::DynamicUpdateSlice, &[seed_b, upd, z0, z0, z0], (Element::Bf16, &[2, 16, 16]));
        let row3 = m.op(0, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[bank], (Element::Bf16, &[1, 16, 16]));
        let row = m.op(0, Op::Reshape, &[row3], (Element::Bf16, &[16, 16]));
        let out = m.op(
            0,
            Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() }),
            &[row, w],
            (Element::Bf16, &[16, 16]),
        );

        let prog = m.returns(&[out, exp_b]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host dus fence");
        let dev = compile(prog, &Options::default(), &b200).expect("dev dus fence");
        // No materialized `[2, 16, 16]` DUS bank buffer or DUS launch remains.
        assert_eq!(dev.workspace, 0, "forwarded DUS bank must not allocate workspace");
        let dot_pos = dev.steps.iter().position(|s| {
            matches!(s.action, Action::Launch(_)) && s.writes.contains(&dev.outputs[0])
        }).expect("dot step");
        let dot_reads = &dev.steps[dot_pos].reads;
        let carry_barrier = dev.steps[..dot_pos].iter().any(|s| {
            matches!(s.action, Action::Barrier)
                && s.reads.iter().any(|r| dot_reads.contains(r))
                && s.reads.contains(&dev.inputs[0])
        });
        assert!(
            carry_barrier,
            "forwarded slice must retain an Action::Barrier tying Dot's operand to seed_b before Dot"
        );
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
    }

    // 1b. Stacked DUS (`bank1 = DUS(seed_b, upd1, [0..]); bank2 = DUS(bank1, upd2, [1..])`) +
    //     sibling `Concatenate(a_b, b)` forwarding both keep zero materialized bank AND preserve barrier.
    {
        let mut m = Maker::new(19011);
        let seed = m.param(Element::F32, &[2, 8]);
        let upd1 = m.param(Element::F32, &[1, 8]);
        let upd2 = m.param(Element::F32, &[1, 8]);
        let other = m.param(Element::F32, &[1, 8]);
        let seed_b = m.value(Element::F32, &[2, 8]);
        m.node(0, Op::Barrier, &[seed], vec![seed_b]);
        let z0 = m.op(0, Op::Constant(Literal { bytes: 0i32.to_le_bytes().to_vec(), splat: true }), &[], (Element::S32, &[]));
        let z1 = m.op(0, Op::Constant(Literal { bytes: 1i32.to_le_bytes().to_vec(), splat: true }), &[], (Element::S32, &[]));
        let bank1 = m.op(0, Op::DynamicUpdateSlice, &[seed_b, upd1, z0, z0], (Element::F32, &[2, 8]));
        let bank2 = m.op(0, Op::DynamicUpdateSlice, &[bank1, upd2, z1, z0], (Element::F32, &[2, 8]));
        let cat = m.op(0, Op::Concatenate { dim: 0 }, &[bank2, other], (Element::F32, &[3, 8]));
        let slice_other = m.op(0, Op::Slice { start: vec![2, 0], stride: vec![1, 1] }, &[cat], (Element::F32, &[1, 8]));
        let scaled = m.op(0, Op::Binary(Binary::Add), &[slice_other, upd2], (Element::F32, &[1, 8]));

        let prog = m.returns(&[scaled]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host stacked fence");
        let dev = compile(prog, &Options::default(), &b200).expect("dev stacked fence");
        assert_eq!(dev.workspace, 0, "neither stacked DUS bank nor Concatenate may materialize");
        assert!(
            dev.steps.iter().any(|s| matches!(s.action, Action::Barrier) && s.reads.contains(&dev.inputs[3]) && s.reads.contains(&dev.inputs[0])),
            "Concatenate/stacked-DUS forwarding must preserve seed_b barrier onto `other`"
        );
        let inputs: Held = vec![vec![
            m.random.tensor(&dev.tensors[dev.inputs[0]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
        ]];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs));
    }

    // 1c. Zero-byte ordering root: `empty_b, exp_b = Barrier(empty[0, 16], exp(x))`,
    //     `y = Dot(Concat(empty_b, a), w)`, return `(y, exp_b)`. Forwarding `Concat -> a` must
    //     preserve the barrier edge on `exp(x)` both in `simplify` and in `placement` without
    //     materializing `Concat`.
    {
        let mut m = Maker::new(19013);
        let empty = m.param(Element::Bf16, &[0, 16]);
        let x = m.param(Element::Bf16, &[16, 16]);
        let a = m.param(Element::Bf16, &[16, 16]);
        let w = m.param(Element::Bf16, &[16, 16]);
        let ex = m.op(0, Op::Unary(Unary::Exp), &[x], (Element::Bf16, &[16, 16]));
        let empty_b = m.value(Element::Bf16, &[0, 16]);
        let exp_b = m.value(Element::Bf16, &[16, 16]);
        m.node(0, Op::Barrier, &[empty, ex], vec![empty_b, exp_b]);
        let cat = m.op(0, Op::Concatenate { dim: 0 }, &[empty_b, a], (Element::Bf16, &[16, 16]));
        let y = m.op(
            0,
            Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() }),
            &[cat, w],
            (Element::Bf16, &[16, 16]),
        );
        let prog = m.returns(&[y, exp_b]);
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host zero-byte barrier");
        let dev = compile(prog, &Options::default(), &b200).expect("dev zero-byte barrier");
        assert_eq!(dev.workspace, 0, "Concat(empty, a) must not materialize workspace");
        let dot_pos = dev
            .steps
            .iter()
            .position(|s| matches!(s.action, Action::Launch(_)) && s.writes.contains(&dev.outputs[0]))
            .expect("dot step");
        let dot_reads = &dev.steps[dot_pos].reads;
        let carry_barrier = dev.steps[..dot_pos].iter().any(|s| {
            matches!(s.action, Action::Barrier)
                && s.reads.iter().any(|r| dot_reads.contains(r))
                && s.reads.contains(&dev.outputs[1])
        });
        assert!(
            carry_barrier,
            "zero-byte barrier operand must still carry exp(x) ordering edge onto Dot"
        );
        let inputs: Held = vec![vec![
            Vec::new(),
            m.random.tensor(&dev.tensors[dev.inputs[1]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[2]].shape),
            m.random.tensor(&dev.tensors[dev.inputs[3]].shape),
        ]];
        near(&run(&dev, &inputs), &run(&host, &inputs), &dev);
    }

    // 2. Native `rime.recurrence_step_staged` (4-token B300 BF16 staged GatedDeltaNet verify)
    //    reports FLOPs in `cost_analysis()` matching scheduler `turns`, distinguishes `has_active`
    //    runtime masking (`bounded_flops`), and respects remat provenance (`model_flops == 0.0`).
    {
        let b300 = Target {
            device: Some(DeviceTarget { sm_minor: 3, sm_count: 148, ..B200 }),
            devices: vec![0],
            ..Target::default()
        };
        let (b, s, h, dk, dv) = (2u64, 4u64, 4u64, 64u64, 64u64);
        for (has_active, remat) in [(false, false), (true, false), (false, true)] {
            let mut m = Maker::new(19012);
            let q = m.param(Element::Bf16, &[b, s, h, dk]);
            let k = m.param(Element::Bf16, &[b, s, h, dk]);
            let v = m.param(Element::Bf16, &[b, s, h, dv]);
            let state_in = m.param(Element::F32, &[b, h, dk, dv]);
            let log_g = m.param(Element::F32, &[b, s, h, dk]);
            let own = m.param(Element::F32, &[h, dk]);
            let mut ops = vec![q, k, v, state_in, log_g, own];
            if has_active {
                let act = m.param(Element::S32, &[b, s]);
                ops.push(act);
            }
            let body = m.body(&ops);
            let bo = m.op(body, Op::Convert, &[m.program.bodies[body].args[2]], (Element::F32, &[b, s, h, dv]));
            let bs = m.program.bodies[body].args[3];
            m.program.bodies[body].results = vec![bo, bs];
            let f = m.program.functions.len();
            m.program.functions.push(Function {
                name: "rime.recurrence_step_staged".into(),
                body,
                params: vec![Param::default(); ops.len()],
                results: vec![None; 2],
                spaces: vec![Space::Device; 2],
            });
            let out = m.value(Element::F32, &[b, s, h, dv]);
            let state_out = m.value(Element::F32, &[b, h, dk, dv]);
            let mut attrs = vec![
                ("decay".into(), Setting::Text("per_key_dim".into())),
                ("delta_rule".into(), Setting::Bool(false)),
                ("readout".into(), Setting::Text("before".into())),
                ("has_own".into(), Setting::Bool(true)),
                ("last_only".into(), Setting::Bool(true)),
            ];
            if has_active {
                attrs.push(("has_active".into(), Setting::Bool(true)));
            }
            m.node(
                0,
                Op::Composite(Composite {
                    name: "rime.recurrence_step_staged".into(),
                    version: 1,
                    attrs,
                    function: f,
                }),
                &ops,
                vec![out, state_out],
            );
            m.program.origins.insert(
                out,
                Origin {
                    name: Some(if remat { "jit(step)/rematted_computation/gdn".into() } else { "jit(step)/gdn".into() }),
                    source: Some(("gdn.py".into(), 10)),
                    names: Vec::new(),
                },
            );
            let prog = m.returns(&[out, state_out]);
            let dev = compile(prog, &Options::default(), &b300).expect("compile staged recurrence");
            assert_eq!(launch_names(&dev), vec!["rime.recurrence_step_staged"]);
            let launch_k = dev
                .steps
                .iter()
                .find_map(|st| match &st.action {
                    Action::Launch(k) if k.name == "rime.recurrence_step_staged" => Some(k),
                    _ => None,
                })
                .expect("staged launch");
            let expected_macs = (b * s * h * dk * dv) as f64 * 2.0;
            assert_eq!(launch_k.turns, expected_macs);
            let cost = crate::plan::cost_analysis(&dev);
            assert_eq!(cost.hardware_flops, 2.0 * expected_macs);
            assert_eq!(cost.unsized_launches, 0.0);
            assert_eq!(cost.bounded_flops, if has_active { 2.0 * expected_macs } else { 0.0 });
            assert_eq!(cost.model_flops, Some(if remat { 0.0 } else { 2.0 * expected_macs }));
        }

        // 2b. `rime.recurrence_step` delta skips `vhat` when `has_state_in=false` (`2` vs `3` MACs).
        for has_state_in in [false, true] {
            let mut m = Maker::new(19014);
            let q = m.param(Element::Bf16, &[2, 4, 64]);
            let k = m.param(Element::Bf16, &[2, 4, 64]);
            let v = m.param(Element::Bf16, &[2, 4, 64]);
            let mut ops = vec![q, k, v];
            if has_state_in {
                ops.push(m.param(Element::F32, &[2, 4, 64, 64]));
            }
            ops.push(m.param(Element::F32, &[2, 4])); // beta
            let body = m.body(&ops);
            let bo = m.program.bodies[body].args[2];
            m.program.bodies[body].results = vec![bo];
            let f = m.program.functions.len();
            m.program.functions.push(Function {
                name: "rime.recurrence_step".into(),
                body,
                params: vec![Param::default(); ops.len()],
                results: vec![None],
                spaces: vec![Space::Device],
            });
            let out = m.op(
                0,
                Op::Composite(Composite {
                    name: "rime.recurrence_step".into(),
                    version: 1,
                    attrs: vec![
                        ("decay".into(), Setting::Text("none".into())),
                        ("delta_rule".into(), Setting::Bool(true)),
                        ("has_state_in".into(), Setting::Bool(has_state_in)),
                        ("has_state_out".into(), Setting::Bool(false)),
                    ],
                    function: f,
                }),
                &ops,
                (Element::Bf16, &[2, 4, 64]),
            );
            m.program.origins.insert(
                out,
                Origin { name: Some("jit(step)/rec".into()), source: Some(("rec.py".into(), 1)), names: Vec::new() },
            );
            let dev = compile(m.returns(&[out]), &Options::default(), &b300).expect("compile rec step");
            assert_eq!(launch_names(&dev), vec!["rime.recurrence_step"]);
            let state = (2u64 * 4 * 64 * 64) as f64;
            let expected_macs = state * if has_state_in { 3.0 } else { 2.0 };
            let cost = crate::plan::cost_analysis(&dev);
            assert_eq!(cost.hardware_flops, 2.0 * expected_macs);
            assert_eq!(cost.model_flops, Some(2.0 * expected_macs));
        }

        // 2c. `rime.recurrence_bwd` (`decay="none"`) charges `H_t` and delta `vhat` recomputation
        //     only to hardware FLOPs & scheduler turns (`5 vs 4` linear, `8 vs 6` delta).
        for (delta_rule, want_hw, want_model) in [(false, 5.0, 4.0), (true, 8.0, 6.0)] {
            let mut m = Maker::new(19015);
            let q = m.param(Element::Bf16, &[8, 4, 64]);
            let k = m.param(Element::Bf16, &[8, 4, 64]);
            let v = m.param(Element::Bf16, &[8, 4, 64]);
            let do_in = m.param(Element::Bf16, &[8, 4, 64]);
            let states = m.param(Element::F32, &[8, 4, 4096]);
            let dh_final = m.param(Element::F32, &[8, 4096]);
            let mut ops = vec![q, k, v, do_in, states, dh_final];
            if delta_rule {
                ops.push(m.param(Element::F32, &[8, 4])); // beta
            }
            let body = m.body(&ops);
            let args = &m.program.bodies[body].args;
            let mut res_vals = vec![args[0], args[1], args[2], args[5]];
            if delta_rule {
                res_vals.push(args[6]);
            }
            m.program.bodies[body].results = res_vals;
            let res_count = m.program.bodies[body].results.len();
            let f = m.program.functions.len();
            m.program.functions.push(Function {
                name: "rime.recurrence_bwd".into(),
                body,
                params: vec![Param::default(); ops.len()],
                results: vec![None; res_count],
                spaces: vec![Space::Device; res_count],
            });
            let dq = m.value(Element::Bf16, &[8, 4, 64]);
            let dk = m.value(Element::Bf16, &[8, 4, 64]);
            let dv = m.value(Element::Bf16, &[8, 4, 64]);
            let dh0 = m.value(Element::F32, &[8, 4096]);
            let mut outs = vec![dq, dk, dv, dh0];
            if delta_rule {
                outs.push(m.value(Element::F32, &[8, 4]));
            }
            m.node(
                0,
                Op::Composite(Composite {
                    name: "rime.recurrence_bwd".into(),
                    version: 1,
                    attrs: vec![
                        ("decay".into(), Setting::Text("none".into())),
                        ("delta_rule".into(), Setting::Bool(delta_rule)),
                        ("has_state_out".into(), Setting::Bool(true)),
                    ],
                    function: f,
                }),
                &ops,
                outs.clone(),
            );
            m.program.origins.insert(
                dq,
                Origin { name: Some("jit(step)/rec_bwd".into()), source: Some(("rec.py".into(), 2)), names: Vec::new() },
            );
            let dev = compile(m.returns(&outs), &Options::default(), &b300).expect("compile rec bwd");
            assert_eq!(launch_names(&dev), vec!["rime.recurrence_bwd"]);
            let launch_k = dev
                .steps
                .iter()
                .find_map(|st| match &st.action {
                    Action::Launch(k) if k.name == "rime.recurrence_bwd" => Some(k),
                    _ => None,
                })
                .expect("bwd launch");
            let base = (8u64 * 4 * 64 * 64) as f64;
            assert_eq!(launch_k.turns, base * want_hw);
            let cost = crate::plan::cost_analysis(&dev);
            assert_eq!(cost.hardware_flops, 2.0 * base * want_hw);
            assert_eq!(cost.model_flops, Some(2.0 * base * want_model));
        }
    }
}

/// Verifies `chlo.scan` (associative `O(log N)` prefix/suffix fast path + general multi-carry
/// fallback + `N=0` + sharded non-scan axis), `AllocateBuffer` (non-empty, zero-sized, `Pred`,
/// and sharded scatter), and Stage 6 preservation of non-F32 free scalar bindings (`ScalarU32`)
/// on QSA sparse `output_only=true` backward (`rime_attn_row_support`).
#[test]
fn chlo_scan_allocate_buffer_and_row_support_free_scalars() {
    use crate::program::{Composite, Program, Setting};

    let b300_1 = Target::cuda_offline("b300:1", &[]).expect("b300:1 target");
    let b300_2 = Target::cuda_offline("b300:2", &[]).expect("b300:2 target");

    // 1. Associative `chlo.scan`: forward & reverse integer cumsum with non-identity tensor init
    //    lowers to O(log N) parallel prefix/suffix (0 `Action::Loop`s) with exact Host/GPU parity.
    for is_reverse in [false, true] {
        let rev = if is_reverse { "true" } else { "false" };
        let mlir = format!(
            r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<2x3x5xi32>, tensor<2x3xi32>) -> (tensor<2x3x5xi32>, tensor<2x3xi32>)}}> ({{
              ^bb0(%x: tensor<2x3x5xi32>, %init: tensor<2x3xi32>):
                %res:2 = "chlo.scan"(%x, %init) <{{
                  dimension = 2 : i64, is_associative = true, is_reverse = {rev},
                  operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
                }}> ({{
                ^bb0(%in0: tensor<2x3xi32>, %c0: tensor<2x3xi32>):
                  %sum = "stablehlo.add"(%in0, %c0) : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi32>
                  "stablehlo.return"(%sum, %sum) : (tensor<2x3xi32>, tensor<2x3xi32>) -> ()
                }}) : (tensor<2x3x5xi32>, tensor<2x3xi32>) -> (tensor<2x3x5xi32>, tensor<2x3xi32>)
                "func.return"(%res#0, %res#1) : (tensor<2x3x5xi32>, tensor<2x3xi32>) -> ()
              }}) : () -> ()
            }}) : () -> ()"#
        );
        let prog = Program::read(mlir.as_bytes()).expect("parse associative chlo.scan");
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host assoc scan");
        let dev = compile(prog, &Options::default(), &b300_1).expect("dev assoc scan");
        assert!(
            !dev.steps.iter().any(|s| matches!(s.action, Action::Loop { .. })),
            "associative chlo.scan must lower via O(log N) parallel doubling without Action::Loop"
        );
        let xs: Vec<i32> = (1..=30).collect();
        let inits: Vec<i32> = vec![10, 20, 30, 40, 50, 60];
        let inputs: Held = vec![vec![
            xs.iter().flat_map(|v| v.to_le_bytes()).collect(),
            inits.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ]];
        let got_dev = run(&dev, &inputs);
        let got_host = run(&host, &inputs);
        assert_eq!(got_dev, got_host, "reverse={is_reverse}");
        let out: Vec<i32> = got_host[0][0].as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
        let carry: Vec<i32> = got_host[0][1].as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
        // Row 0 (`xs = [1, 2, 3, 4, 5]`, `init = 10`):
        if is_reverse {
            assert_eq!(&out[0..5], &[25, 24, 22, 19, 15]);
            assert_eq!(carry[0], 25);
        } else {
            assert_eq!(&out[0..5], &[11, 13, 16, 20, 25]);
            assert_eq!(carry[0], 25);
        }
    }

    // 2. Float signed-zero preservation (`init = +0.0`, `x = [-0.0, -0.0]` -> `+0.0`, not `-0.0`).
    {
        let mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> (tensor<2xf32>, tensor<f32>)}> ({
          ^bb0(%x: tensor<2xf32>):
            %z = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
            %res:2 = "chlo.scan"(%x, %z) <{
              dimension = 0 : i64, is_associative = true, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<f32>, %c0: tensor<f32>):
              %sum = "stablehlo.add"(%in0, %c0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
              "stablehlo.return"(%sum, %sum) : (tensor<f32>, tensor<f32>) -> ()
            }) : (tensor<2xf32>, tensor<f32>) -> (tensor<2xf32>, tensor<f32>)
            "func.return"(%res#0, %res#1) : (tensor<2xf32>, tensor<f32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let prog = Program::read(mlir.as_bytes()).expect("parse signed-zero chlo.scan");
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host f32 scan");
        let dev = compile(prog, &Options::default(), &b300_1).expect("dev f32 scan");
        let neg_zero = (-0.0f32).to_bits().to_le_bytes();
        let inputs: Held = vec![vec![[neg_zero, neg_zero].concat()]];
        let got_dev = run(&dev, &inputs);
        let got_host = run(&host, &inputs);
        assert_eq!(got_dev, got_host);
        let bits0 = u32::from_le_bytes(got_host[0][0][0..4].try_into().unwrap());
        assert_eq!(bits0, 0.0f32.to_bits(), "(-0.0) + (+0.0) must preserve +0.0 sign bit");
    }

    // 2b. Sub-byte signed `i4` Maximum `chlo.scan` uses `least(S4) = -8` (not `-128 -> 0` truncation):
    //     `x = [-3, -2]`, `init = -8` -> `[-3, -2]` and carry `-2`.
    {
        let mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2xi4>, tensor<i4>) -> (tensor<2xi4>, tensor<i4>)}> ({
          ^bb0(%x: tensor<2xi4>, %init: tensor<i4>):
            %res:2 = "chlo.scan"(%x, %init) <{
              dimension = 0 : i64, is_associative = true, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<i4>, %c0: tensor<i4>):
              %m = "stablehlo.maximum"(%in0, %c0) : (tensor<i4>, tensor<i4>) -> tensor<i4>
              "stablehlo.return"(%m, %m) : (tensor<i4>, tensor<i4>) -> ()
            }) : (tensor<2xi4>, tensor<i4>) -> (tensor<2xi4>, tensor<i4>)
            "func.return"(%res#0, %res#1) : (tensor<2xi4>, tensor<i4>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let prog = Program::read(mlir.as_bytes()).expect("parse i4 max chlo.scan");
        let host = compile(prog, &Options::default(), &Target::default()).expect("host i4 max scan");
        // S4 two's complement low-4-bit encodings: -3 = 0x0d, -2 = 0x0e, -8 = 0x08.
        let inputs: Held = vec![vec![vec![0x0du8, 0x0e], vec![0x08u8]]];
        let got_host = run(&host, &inputs);
        assert_eq!(got_host[0][0], vec![0x0du8, 0x0e], "i4 max scan must yield [-3, -2], not [0, -2]");
        assert_eq!(got_host[0][1], vec![0x0eu8], "i4 max scan carry must be -2");

        // Finite-only `f8E4M3FN` Maximum `chlo.scan` must pad with `-448.0` (`Format::largest(true)`),
        // not `-inf` (which encodes as NaN in `OneNan` and poisons the first prefix element).
        let f8_mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2xf8E4M3FN>, tensor<f8E4M3FN>) -> (tensor<2xf8E4M3FN>, tensor<f8E4M3FN>)}> ({
          ^bb0(%x: tensor<2xf8E4M3FN>, %init: tensor<f8E4M3FN>):
            %res:2 = "chlo.scan"(%x, %init) <{
              dimension = 0 : i64, is_associative = true, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<f8E4M3FN>, %c0: tensor<f8E4M3FN>):
              %m = "stablehlo.maximum"(%in0, %c0) : (tensor<f8E4M3FN>, tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
              "stablehlo.return"(%m, %m) : (tensor<f8E4M3FN>, tensor<f8E4M3FN>) -> ()
            }) : (tensor<2xf8E4M3FN>, tensor<f8E4M3FN>) -> (tensor<2xf8E4M3FN>, tensor<f8E4M3FN>)
            "func.return"(%res#0, %res#1) : (tensor<2xf8E4M3FN>, tensor<f8E4M3FN>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let f8_prog = Program::read(f8_mlir.as_bytes()).expect("parse f8E4M3FN max chlo.scan");
        let f8_host = compile(f8_prog, &Options::default(), &Target::default()).expect("host f8 max scan");
        // f8E4M3FN encodings: 1.0 = 0x38, 2.0 = 0x40, -448.0 = 0xfe.
        let f8_inputs: Held = vec![vec![vec![0x38u8, 0x40], vec![0xfeu8]]];
        let f8_got = run(&f8_host, &f8_inputs);
        assert_eq!(f8_got[0][0], vec![0x38u8, 0x40], "f8E4M3FN max scan must yield [1.0, 2.0], not [NaN, 2.0]");
        assert_eq!(f8_got[0][1], vec![0x40u8], "f8E4M3FN max scan carry must be 2.0");

        // Token operands/results (whose `Shape::token()` aliases `pred[0]`) are rejected for both
        // `chlo.scan` and `AllocateBuffer`.
        let tok_scan = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)}> ({
          ^bb0(%x: tensor<2xi32>, %tok: !stablehlo.token):
            %res:2 = "chlo.scan"(%x, %tok) <{
              dimension = 0 : i64, is_associative = false, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<i32>, %t0: !stablehlo.token):
              "stablehlo.return"(%in0, %t0) : (tensor<i32>, !stablehlo.token) -> ()
            }) : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
            "func.return"(%res#0, %res#1) : (tensor<2xi32>, !stablehlo.token) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        assert_eq!(Program::read(tok_scan.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);

        let tok_alloc = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = () -> !stablehlo.token}> ({
            %t = "stablehlo.custom_call"() <{call_target_name = "AllocateBuffer", has_side_effect = false}> : () -> !stablehlo.token
            "func.return"(%t) : (!stablehlo.token) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        assert_eq!(Program::read(tok_alloc.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);
    }

    // 2c. Non-scalar `sdy.sharding_constraint` inside an otherwise associative `chlo.scan` body
    //     is retained (must not be silently dropped by the prefix-doubling fast path).
    {
        let mlir = r#""builtin.module"() ({
          "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()
          "func.func"() <{
            sym_name = "main",
            arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"d"}, {}]>}, {sdy.sharding = #sdy.sharding<@m, [{"d"}]>}],
            res_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"d"}, {}]>}, {sdy.sharding = #sdy.sharding<@m, [{"d"}]>}],
            function_type = (tensor<2x4xi32>, tensor<2xi32>) -> (tensor<2x4xi32>, tensor<2xi32>)
          }> ({
          ^bb0(%x: tensor<2x4xi32>, %init: tensor<2xi32>):
            %res:2 = "chlo.scan"(%x, %init) <{
              dimension = 1 : i64, is_associative = true, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<2xi32>, %c0: tensor<2xi32>):
              %s = "stablehlo.add"(%in0, %c0) : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
              %constrained = "sdy.sharding_constraint"(%s) <{sharding = #sdy.sharding<@m, [{"d"}]>}> : (tensor<2xi32>) -> tensor<2xi32>
              "stablehlo.return"(%constrained, %constrained) : (tensor<2xi32>, tensor<2xi32>) -> ()
            }) : (tensor<2x4xi32>, tensor<2xi32>) -> (tensor<2x4xi32>, tensor<2xi32>)
            "func.return"(%res#0, %res#1) : (tensor<2x4xi32>, tensor<2xi32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        let prog = Program::read(mlir.as_bytes()).expect("parse constrained chlo.scan");
        let has_constrain = prog
            .bodies
            .iter()
            .flat_map(|b| &b.nodes)
            .any(|n| matches!(n.op, Op::Constrain(_)));
        assert!(has_constrain, "non-scalar sdy.sharding_constraint inside chlo.scan must be preserved");
        let opts = Options { partitions: 2, ..Options::default() };
        compile(prog, &opts, &b300_2).expect("constrained chlo.scan compiles on b300:2");

        // Distinct TypeIds across `builtin.unrealized_conversion_cast` + scalar `sdy.sharding_constraint`
        // inside a `stablehlo.all_reduce` combiner (matching VHLO <-> builtin casts emitted by Shardy).
        let ar_mlir = r#""builtin.module"() ({
          "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()
          "func.func"() <{
            sym_name = "main",
            function_type = (tensor<2xf32>) -> tensor<2xf32>
          }> ({
          ^bb0(%x: tensor<2xf32>):
            %y = "stablehlo.all_reduce"(%x) <{
              channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
              replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
              use_global_device_ids
            }> ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
              %c1 = "builtin.unrealized_conversion_cast"(%s) : (tensor<f32>) -> tensor<f32, #sdy.enc>
              %sc = "sdy.sharding_constraint"(%c1) <{sharding = #sdy.sharding<@m, []>}> : (tensor<f32, #sdy.enc>) -> tensor<f32, #sdy.enc>
              %c2 = "builtin.unrealized_conversion_cast"(%sc) : (tensor<f32, #sdy.enc>) -> tensor<f32>
              "stablehlo.return"(%c2) : (tensor<f32>) -> ()
            }) : (tensor<2xf32>) -> tensor<2xf32>
            "func.return"(%y) : (tensor<2xf32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        let ar_prog = Program::read(ar_mlir.as_bytes()).expect("parse all_reduce with cast+sharding combiner");
        assert!(
            ar_prog.bodies.iter().flat_map(|b| &b.nodes).any(|n| matches!(n.op, Op::Exchange(_))),
            "scalar cast+sharding combiner must lower to Op::Exchange"
        );
    }

    // 2d. `chlo.scan` validates `scan_dim_size` (accepting matching extent, rejecting mismatch)
    //     and rejects extra regions.
    {
        let with_attrs = |extra_attr: &str, extra_region: &str| {
            format!(
                r#""builtin.module"() ({{
                  "func.func"() <{{sym_name = "main", function_type = (tensor<4xi32>, tensor<i32>) -> (tensor<4xi32>, tensor<i32>)}}> ({{
                  ^bb0(%x: tensor<4xi32>, %init: tensor<i32>):
                    %res:2 = "chlo.scan"(%x, %init) <{{
                      dimension = 0 : i64, is_associative = true, is_reverse = false,
                      operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>{extra_attr}
                    }}> ({{
                    ^bb0(%in0: tensor<i32>, %c0: tensor<i32>):
                      %s = "stablehlo.add"(%in0, %c0) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                      "stablehlo.return"(%s, %s) : (tensor<i32>, tensor<i32>) -> ()
                    }}{extra_region}) : (tensor<4xi32>, tensor<i32>) -> (tensor<4xi32>, tensor<i32>)
                    "func.return"(%res#0, %res#1) : (tensor<4xi32>, tensor<i32>) -> ()
                  }}) : () -> ()
                }}) : () -> ()"#
            )
        };
        assert!(Program::read(with_attrs(", scan_dim_size = 4 : i64", "").as_bytes()).is_ok());
        assert_eq!(
            Program::read(with_attrs(", scan_dim_size = 3 : i64", "").as_bytes()).unwrap_err().code,
            crate::Code::InvalidArgument
        );
        let extra = ", { ^bb0(%a: tensor<i32>): \"stablehlo.return\"(%a) : (tensor<i32>) -> () }";
        let bad_regions = with_attrs("", extra);
        assert!(
            crate::read::module(bad_regions.as_bytes()).is_ok(),
            "extra-region MLIR must parse cleanly before Program::read rejects chlo.scan region arity"
        );
        assert_eq!(
            Program::read(bad_regions.as_bytes()).unwrap_err().code,
            crate::Code::InvalidArgument
        );
    }

    // 3. General multi-input / multi-carry / distinct multi-output non-associative `chlo.scan`
    //    with outer capture (forward and reverse) plus `N=0` empty scan.
    for is_reverse in [false, true] {
        let rev = if is_reverse { "true" } else { "false" };
        let mlir = format!(
            r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<4xi32>, tensor<4xi32>, tensor<i32>, tensor<i32>, tensor<i32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<i32>, tensor<i32>)}}> ({{
              ^bb0(%x: tensor<4xi32>, %y: tensor<4xi32>, %init0: tensor<i32>, %init1: tensor<i32>, %scale: tensor<i32>):
                %res:4 = "chlo.scan"(%x, %y, %init0, %init1) <{{
                  dimension = 0 : i64, is_associative = false, is_reverse = {rev},
                  operandSegmentSizes = array<i32: 2, 2>, resultSegmentSizes = array<i32: 2, 2>
                }}> ({{
                ^bb0(%in0: tensor<i32>, %in1: tensor<i32>, %c0: tensor<i32>, %c1: tensor<i32>):
                  %scaled = "stablehlo.multiply"(%c0, %scale) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                  %next0 = "stablehlo.add"(%scaled, %in0) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                  %next1 = "stablehlo.add"(%c1, %in1) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                  %out1 = "stablehlo.subtract"(%next0, %next1) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                  "stablehlo.return"(%next0, %out1, %next0, %next1) : (tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> ()
                }}) : (tensor<4xi32>, tensor<4xi32>, tensor<i32>, tensor<i32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<i32>, tensor<i32>)
                "func.return"(%res#0, %res#1, %res#2, %res#3) : (tensor<4xi32>, tensor<4xi32>, tensor<i32>, tensor<i32>) -> ()
              }}) : () -> ()
            }}) : () -> ()"#
        );
        let prog = Program::read(mlir.as_bytes()).expect("parse multi-carry chlo.scan");
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host multi-carry scan");
        let dev = compile(prog, &Options::default(), &b300_1).expect("dev multi-carry scan");
        let inputs: Held = vec![vec![
            [1i32, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect(),
            [10i32, 20, 30, 40].iter().flat_map(|v| v.to_le_bytes()).collect(),
            5i32.to_le_bytes().to_vec(),
            100i32.to_le_bytes().to_vec(),
            2i32.to_le_bytes().to_vec(),
        ]];
        let got_dev = run(&dev, &inputs);
        let got_host = run(&host, &inputs);
        assert_eq!(got_dev, got_host, "multi-carry reverse={is_reverse}");
        let read_i32s = |bytes: &[u8]| -> Vec<i32> {
            bytes.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect()
        };
        let out0 = read_i32s(&got_host[0][0]);
        let out1 = read_i32s(&got_host[0][1]);
        let carry0 = read_i32s(&got_host[0][2])[0];
        let carry1 = read_i32s(&got_host[0][3])[0];
        if is_reverse {
            // t=0(i=3): next0=14, next1=140, out1=-126; t=1(i=2): next0=31, next1=170, out1=-139;
            // t=2(i=1): next0=64, next1=190, out1=-126; t=3(i=0): next0=129, next1=200, out1=-71
            assert_eq!(out0, [129, 64, 31, 14]);
            assert_eq!(out1, [-71, -126, -139, -126]);
            assert_eq!((carry0, carry1), (129, 200));
        } else {
            // t=0: next0=11, next1=110, out1=-99; t=1: next0=24, next1=130, out1=-106;
            // t=2: next0=51, next1=160, out1=-109; t=3: next0=106, next1=200, out1=-94
            assert_eq!(out0, [11, 24, 51, 106]);
            assert_eq!(out1, [-99, -106, -109, -94]);
            assert_eq!((carry0, carry1), (106, 200));
        }
    }

    // 3b. `N=0` empty `chlo.scan` returns empty output and preserves `init` carry.
    {
        let mlir = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<0xi32>, tensor<i32>) -> (tensor<0xi32>, tensor<i32>)}> ({
          ^bb0(%x: tensor<0xi32>, %init: tensor<i32>):
            %res:2 = "chlo.scan"(%x, %init) <{
              dimension = 0 : i64, is_associative = true, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<i32>, %c0: tensor<i32>):
              %sum = "stablehlo.add"(%in0, %c0) : (tensor<i32>, tensor<i32>) -> tensor<i32>
              "stablehlo.return"(%sum, %sum) : (tensor<i32>, tensor<i32>) -> ()
            }) : (tensor<0xi32>, tensor<i32>) -> (tensor<0xi32>, tensor<i32>)
            "func.return"(%res#0, %res#1) : (tensor<0xi32>, tensor<i32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let prog = Program::read(mlir.as_bytes()).expect("parse empty chlo.scan");
        let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host empty scan");
        let dev = compile(prog, &Options::default(), &b300_1).expect("dev empty scan");
        let inputs: Held = vec![vec![Vec::new(), 42i32.to_le_bytes().to_vec()]];
        let got_dev = run(&dev, &inputs);
        let got_host = run(&host, &inputs);
        assert_eq!(got_dev, got_host);
        assert!(got_host[0][0].is_empty());
        assert_eq!(i32::from_le_bytes(got_host[0][1][0..4].try_into().unwrap()), 42);
    }

    // 4. Sharded 2-device `chlo.scan` along non-scan axis + `AllocateBuffer` (`jax.lax.empty`)
    //    fed into bijective `Scatter` (`inv_perm`) + zero-sized `AllocateBuffer` compile with
    //    0 cross-device exchanges on `b300:2`.
    {
        let mlir = r#""builtin.module"() ({
          "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()
          "func.func"() <{
            sym_name = "main",
            arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"d"}, {}]>}, {sdy.sharding = #sdy.sharding<@m, [{}]>}],
            res_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"d"}, {}]>}, {sdy.sharding = #sdy.sharding<@m, [{}]>}, {}],
            function_type = (tensor<2x8xi32>, tensor<4xi32>) -> (tensor<2x8xi32>, tensor<4xi32>, tensor<0x4xf32>)
          }> ({
          ^bb0(%x: tensor<2x8xi32>, %perm: tensor<4xi32>):
            %z = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
            %init = "stablehlo.broadcast_in_dim"(%z) <{broadcast_dimensions = array<i64>}> : (tensor<i32>) -> tensor<2xi32>
            %scan:2 = "chlo.scan"(%x, %init) <{
              dimension = 1 : i64, is_associative = true, is_reverse = false,
              operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
            }> ({
            ^bb0(%in0: tensor<2xi32>, %c0: tensor<2xi32>):
              %s = "stablehlo.add"(%in0, %c0) : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
              "stablehlo.return"(%s, %s) : (tensor<2xi32>, tensor<2xi32>) -> ()
            }) : (tensor<2x8xi32>, tensor<2xi32>) -> (tensor<2x8xi32>, tensor<2xi32>)
            %buf = "stablehlo.custom_call"() <{call_target_name = "AllocateBuffer", has_side_effect = false}> : () -> tensor<4xi32>
            %idx = "stablehlo.reshape"(%perm) : (tensor<4xi32>) -> tensor<4x1xi32>
            %iota = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<4xi32>
            %inv = "stablehlo.scatter"(%buf, %idx, %iota) <{
              indices_are_sorted = false,
              scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
              unique_indices = true
            }> ({
            ^bb0(%old: tensor<i32>, %upd: tensor<i32>):
              "stablehlo.return"(%upd) : (tensor<i32>) -> ()
            }) : (tensor<4xi32>, tensor<4x1xi32>, tensor<4xi32>) -> tensor<4xi32>
            %empty = "stablehlo.custom_call"() <{call_target_name = "AllocateBuffer", has_side_effect = false}> : () -> tensor<0x4xf32>
            "func.return"(%scan#0, %inv, %empty) : (tensor<2x8xi32>, tensor<4xi32>, tensor<0x4xf32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        let prog = Program::read(mlir.as_bytes()).expect("parse sharded chlo.scan + AllocateBuffer");
        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog, &opts, &b300_2).expect("compile on b300:2");
        assert!(
            !dev.steps.iter().any(|s| matches!(s.action, Action::Exchange(..) | Action::Peer(..))),
            "sharded chlo.scan on non-scan axis + AllocateBuffer must incur 0 collectives"
        );
    }

    // 4b. Hierarchical Stage 4 `rime.chunked_prefix_scan` routing for F32 `Add`/`Multiply`
    //     `stablehlo.reduce_window` and `chlo.scan`:
    //     - 1-tile (`N = 256` add, `N = 16` mul) forward & reverse: 1 launch, 0 workspace;
    //     - Multi-tile (`N = 2051`, `ntiles = 3`) forward & reverse: 2 launches (down from 12);
    //     - 2-level (`N = 8229`, `ntiles = 9`) forward & reverse: 3 launches (down from 14);
    //     - 3-D channel axis (`[2, 1029, 6]`, `dim = 1`, `ntiles = 2`) forward & reverse: 2 launches;
    //     - `chlo.scan` F32 (`N = 256`, `init = 0.0` vs `-0.0` signed-zero preservation);
    //     - 2-device sharded along `rows` (`[4, 256]`) and `channels` (`[2, 256, 8]`): 0 exchanges.
    {
        let rw_mlir = |dims: &[u64], dim: usize, reverse: bool, op: &str, init: &str, shard: Option<&str>| {
            let shape_s = dims.iter().map(u64::to_string).collect::<Vec<_>>().join("x");
            let win_s = dims
                .iter()
                .enumerate()
                .map(|(i, &d)| if i == dim { d.to_string() } else { "1".to_owned() })
                .collect::<Vec<_>>()
                .join(", ");
            let pad_s = dims
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    if i == dim {
                        if reverse { format!("[0, {}]", d - 1) } else { format!("[{}, 0]", d - 1) }
                    } else {
                        "[0, 0]".to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            let ones_s = vec!["1"; dims.len()].join(", ");
            let (mesh_line, func_attrs, mod_attrs) = match shard {
                Some(s) => (
                    r#""sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()"#.to_owned(),
                    format!(
                        "arg_attrs = [{{sdy.sharding = #sdy.sharding<@m, {s}>}}], res_attrs = [{{sdy.sharding = #sdy.sharding<@m, {s}>}}], "
                    ),
                    " {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32}",
                ),
                None => (String::new(), String::new(), ""),
            };
            format!(
                r#""builtin.module"() ({{
                  {mesh_line}
                  "func.func"() <{{sym_name = "main", {func_attrs}function_type = (tensor<{shape_s}xf32>) -> tensor<{shape_s}xf32>}}> ({{
                  ^bb0(%x: tensor<{shape_s}xf32>):
                    %z = "stablehlo.constant"() <{{value = dense<{init}> : tensor<f32>}}> : () -> tensor<f32>
                    %y = "stablehlo.reduce_window"(%x, %z) <{{
                      window_dimensions = array<i64: {win_s}>,
                      window_strides = array<i64: {ones_s}>,
                      base_dilations = array<i64: {ones_s}>,
                      window_dilations = array<i64: {ones_s}>,
                      padding = dense<[{pad_s}]> : tensor<{}x2xi64>
                    }}> ({{
                    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                      %s = "stablehlo.{op}"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                      "stablehlo.return"(%s) : (tensor<f32>) -> ()
                    }}) : (tensor<{shape_s}xf32>, tensor<f32>) -> tensor<{shape_s}xf32>
                    "func.return"(%y) : (tensor<{shape_s}xf32>) -> ()
                  }}) : () -> ()
                }}){mod_attrs} : () -> ()"#,
                dims.len()
            )
        };
        let launches_of = |compiled: &Compiled| -> Vec<String> {
            compiled
                .steps
                .iter()
                .filter_map(|s| match &s.action {
                    Action::Launch(k) => Some(k.name.clone()),
                    _ => None,
                })
                .collect()
        };
        let mut seed = 19010u64;
        // Single-tile 2-D forward & reverse add: 1 launch, 0 workspace.
        for reverse in [false, true] {
            seed += 1;
            let prog = Program::read(rw_mlir(&[4, 256], 1, reverse, "add", "0.000000e+00", None).as_bytes())
                .expect("parse 1-tile add scan");
            let (comp, found, want) = both_on(&prog, &mut Random(seed), B200);
            assert_eq!(launches_of(&comp), vec!["rime.chunked_prefix_scan"], "add rev={reverse}");
            assert_eq!(comp.workspace, 0, "add rev={reverse} 0 workspace");
            near(&found, &want, &comp);
        }
        // Single-tile 2-D forward & reverse mul (`4x16` with non-zero near-unit floats): 1 launch, 0 workspace.
        let mul_bytes: Vec<u8> = (0..64usize)
            .flat_map(|i| (0.94f32 + (i % 7) as f32 * 0.02).to_le_bytes())
            .collect();
        for reverse in [false, true] {
            let prog = Program::read(rw_mlir(&[4, 16], 1, reverse, "multiply", "1.000000e+00", None).as_bytes())
                .expect("parse 1-tile mul scan");
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host mul");
            let dev = compile(prog, &Options::default(), &b300_1).expect("dev mul");
            assert_eq!(launches_of(&dev), vec!["rime.chunked_prefix_scan"], "mul rev={reverse}");
            assert_eq!(dev.workspace, 0, "mul rev={reverse} 0 workspace");
            let ins: Held = vec![vec![mul_bytes.clone()]];
            near(&run(&dev, &ins), &run(&host, &ins), &dev);
        }
        // Multi-tile 2-D (`N = 1539`, 2 tiles -> 2 launches; `N = 2051`, 3 tiles -> 3 launches;
        // `N = 8229`, 9 tiles -> 3 launches).
        for (n, want_launches) in [
            (1539u64, vec!["rime.chunked_prefix_scan", "loops"]),
            (2051u64, vec!["rime.chunked_prefix_scan", "rime.chunked_prefix_scan", "loops"]),
            (8229u64, vec!["rime.chunked_prefix_scan", "rime.chunked_prefix_scan", "loops"]),
        ] {
            for reverse in [false, true] {
                seed += 1;
                let prog = Program::read(rw_mlir(&[2, n], 1, reverse, "add", "0.000000e+00", None).as_bytes())
                    .expect("parse multi");
                let (comp, found, want) = both_on(&prog, &mut Random(seed), B200);
                assert_eq!(launches_of(&comp), want_launches, "N={n} rev={reverse}");
                near(&found, &want, &comp);
            }
        }
        // 3-D channel scan (`[2, 1029, 6]`, `dim = 1`, `channels = 6`, 2 tiles -> 2 launches).
        for reverse in [false, true] {
            seed += 1;
            let prog = Program::read(rw_mlir(&[2, 1029, 6], 1, reverse, "add", "0.000000e+00", None).as_bytes())
                .expect("parse 3d");
            let (comp, found, want) = both_on(&prog, &mut Random(seed), B200);
            assert_eq!(
                launches_of(&comp),
                vec!["rime.chunked_prefix_scan", "loops"],
                "3-D channel scan rev={reverse}"
            );
            near(&found, &want, &comp);
        }
        // `chlo.scan` F32 (`N = 256`, `init = 0.0`) routes through `rime.chunked_prefix_scan`,
        // while explicit `init = -0.0` and runtime mixed-sign carry `[-0.0, +0.0]` preserve
        // bit-exact `-0.0` / `+0.0` sign bits across every prefix output and final carry.
        let chlo_scan_mlir = |n: u64, const_init: Option<&str>| {
            let (fn_sig, block_args, init_def, init_var) = match const_init {
                Some(lit) => (
                    format!("(tensor<2x{n}xf32>) -> (tensor<2x{n}xf32>, tensor<2xf32>)"),
                    format!("%x: tensor<2x{n}xf32>"),
                    format!(r#"%z = "stablehlo.constant"() <{{value = dense<{lit}> : tensor<2xf32>}}> : () -> tensor<2xf32>"#),
                    "%z",
                ),
                None => (
                    format!("(tensor<2x{n}xf32>, tensor<2xf32>) -> (tensor<2x{n}xf32>, tensor<2xf32>)"),
                    format!("%x: tensor<2x{n}xf32>, %init: tensor<2xf32>"),
                    String::new(),
                    "%init",
                ),
            };
            format!(
                r#""builtin.module"() ({{
                  "func.func"() <{{sym_name = "main", function_type = {fn_sig}}}> ({{
                  ^bb0({block_args}):
                    {init_def}
                    %r:2 = "chlo.scan"(%x, {init_var}) <{{
                      dimension = 1 : i64, is_associative = true, is_reverse = false,
                      operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
                    }}> ({{
                    ^bb0(%in0: tensor<2xf32>, %c0: tensor<2xf32>):
                      %s = "stablehlo.add"(%in0, %c0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
                      "stablehlo.return"(%s, %s) : (tensor<2xf32>, tensor<2xf32>) -> ()
                    }}) : (tensor<2x{n}xf32>, tensor<2xf32>) -> (tensor<2x{n}xf32>, tensor<2xf32>)
                    "func.return"(%r#0, %r#1) : (tensor<2x{n}xf32>, tensor<2xf32>) -> ()
                  }}) : () -> ()
                }}) : () -> ()"#
            )
        };
        for (n, init_lit, expect_chunked) in [(256u64, "0.000000e+00", true), (16, "-0.000000e+00", false)] {
            let prog = Program::read(chlo_scan_mlir(n, Some(init_lit)).as_bytes()).expect("parse f32 chlo.scan");
            if expect_chunked {
                seed += 1;
                let (comp, found, want) = both_on(&prog, &mut Random(seed), B200);
                assert!(
                    launches_of(&comp).iter().any(|l| l == "rime.chunked_prefix_scan"),
                    "f32 chlo.scan init=+0.0 must use rime.chunked_prefix_scan; got {:?}",
                    launches_of(&comp)
                );
                near(&found, &want, &comp);
            } else {
                let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host neg0");
                let dev = compile(prog, &Options::default(), &b300_1).expect("dev neg0");
                let neg0: Vec<u8> = (0..32).flat_map(|_| (-0.0f32).to_le_bytes()).collect();
                let ins: Held = vec![vec![neg0]];
                let got_dev = run(&dev, &ins);
                let got_host = run(&host, &ins);
                assert_eq!(got_dev, got_host);
                assert_eq!(
                    u32::from_le_bytes(got_dev[0][0][0..4].try_into().unwrap()),
                    (-0.0f32).to_bits(),
                    "explicit -0.0 chlo.scan must preserve -0.0 sign bit"
                );
            }
        }
        {
            let prog = Program::read(chlo_scan_mlir(16, None).as_bytes()).expect("parse runtime mixed-sign chlo.scan");
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host mixed0");
            let dev = compile(prog, &Options::default(), &b300_1).expect("dev mixed0");
            let x_bytes: Vec<u8> = (0..32).flat_map(|_| (-0.0f32).to_le_bytes()).collect();
            let init_bytes: Vec<u8> = [(-0.0f32).to_le_bytes(), 0.0f32.to_le_bytes()].concat();
            let ins: Held = vec![vec![x_bytes, init_bytes]];
            for (label, got) in [("host", run(&host, &ins)), ("dev", run(&dev, &ins))] {
                let (prefixes, carries) = (&got[0][0], &got[0][1]);
                for row in 0..2usize {
                    let want_bits = if row == 0 { (-0.0f32).to_bits() } else { 0.0f32.to_bits() };
                    for col in 0..16usize {
                        let off = (row * 16 + col) * 4;
                        let bits = u32::from_le_bytes(prefixes[off..off + 4].try_into().unwrap());
                        assert_eq!(bits, want_bits, "{label} prefix ({row},{col}) sign bit mismatch");
                    }
                    let c_bits = u32::from_le_bytes(carries[row * 4..row * 4 + 4].try_into().unwrap());
                    assert_eq!(c_bits, want_bits, "{label} carry ({row}) sign bit mismatch");
                }
            }
        }
        // 2-device sharded along `rows` (`[4, 256]`) and `channels` (`[2, 256, 8]`): 0 collectives,
        // keeping `rime.chunked_prefix_scan` whole on each device.
        for (dims, shard) in [(&[4u64, 256][..], r#"[{"d"}, {}]"#), (&[2, 256, 8][..], r#"[{}, {}, {"d"}]"#)] {
            let prog = Program::read(rw_mlir(dims, 1, false, "add", "0.000000e+00", Some(shard)).as_bytes())
                .expect("parse sharded f32 scan");
            let opts = Options { partitions: 2, ..Options::default() };
            let comp = compile(prog, &opts, &b300_2).expect("compile sharded f32 scan");
            assert!(
                !comp.steps.iter().any(|s| matches!(s.action, Action::Exchange(..) | Action::Peer(..))),
                "sharded f32 scan {dims:?} must incur 0 collectives"
            );
            assert_eq!(launches_of(&comp), vec!["rime.chunked_prefix_scan"], "sharded {dims:?}");
        }

        // Integer (`S32`/`U32`) and extrema (`F32`/`S32`/`U32` `maximum`/`minimum`) hierarchical
        // scans route onto Stage 4 `rime.chunked_prefix_scan` (MoE S32 offsets, U32 cummax/cummin,
        // F32 cummax/cummin with -0.0/NaN, and S32 `chlo.scan` with dynamic runtime carry).
        let rw_typed = |ty: &str, dims: &[u64], dim: usize, reverse: bool, op: &str, init_lit: &str| {
            let shape_s = dims.iter().map(u64::to_string).collect::<Vec<_>>().join("x");
            let win_s = dims
                .iter()
                .enumerate()
                .map(|(i, &d)| if i == dim { d.to_string() } else { "1".to_owned() })
                .collect::<Vec<_>>()
                .join(", ");
            let ones_s = vec!["1"; dims.len()].join(", ");
            let pad_s = dims
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    if i != dim {
                        "[0, 0]".to_owned()
                    } else if reverse {
                        format!("[0, {}]", d - 1)
                    } else {
                        format!("[{}, 0]", d - 1)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                r#""builtin.module"() ({{
                  "func.func"() <{{sym_name = "main", function_type = (tensor<{shape_s}x{ty}>) -> tensor<{shape_s}x{ty}>}}> ({{
                  ^bb0(%x: tensor<{shape_s}x{ty}>):
                    %z = "stablehlo.constant"() <{{value = dense<{init_lit}> : tensor<{ty}>}}> : () -> tensor<{ty}>
                    %y = "stablehlo.reduce_window"(%x, %z) <{{
                      window_dimensions = array<i64: {win_s}>,
                      window_strides = array<i64: {ones_s}>,
                      base_dilations = array<i64: {ones_s}>,
                      window_dilations = array<i64: {ones_s}>,
                      padding = dense<[{pad_s}]> : tensor<{}x2xi64>
                    }}> ({{
                    ^bb0(%a: tensor<{ty}>, %b: tensor<{ty}>):
                      %s = "stablehlo.{op}"(%a, %b) : (tensor<{ty}>, tensor<{ty}>) -> tensor<{ty}>
                      "stablehlo.return"(%s) : (tensor<{ty}>) -> ()
                    }}) : (tensor<{shape_s}x{ty}>, tensor<{ty}>) -> tensor<{shape_s}x{ty}>
                    "func.return"(%y) : (tensor<{shape_s}x{ty}>) -> ()
                  }}) : () -> ()
                }}) : () -> ()"#,
                dims.len()
            )
        };
        // S32 1-tile MoE offsets (`[4, 256]`) and 3-tile (`[2, 2051]`) wrapping cumsum: bit-exact!
        for &(dims, want_l) in &[
            (&[4u64, 256][..], &["rime.chunked_prefix_scan"][..]),
            (&[2u64, 2051][..], &["rime.chunked_prefix_scan", "rime.chunked_prefix_scan", "loops"][..]),
        ] {
            let prog = Program::read(rw_typed("i32", dims, 1, false, "add", "0").as_bytes()).expect("parse s32 cumsum");
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host s32");
            let dev = compile(prog, &Options::default(), &b300_1).expect("dev s32");
            assert_eq!(launches_of(&dev), want_l, "s32 cumsum {dims:?}");
            let count: usize = dims.iter().map(|&d| d as usize).product();
            let data: Vec<u8> = (0..count)
                .flat_map(|i| {
                    let v: i32 = if i % 97 == 0 { i32::MAX / 2 } else { (i as i32 % 17) - 8 };
                    v.to_le_bytes()
                })
                .collect();
            let ins: Held = vec![vec![data]];
            assert_eq!(run(&dev, &ins), run(&host, &ins), "s32 cumsum {dims:?} bit-exact");
        }
        // U32 cummax/cummin (`[2, 256]`): 1 launch, 0 workspace, distinguishes 0x8000_0000u32 > 5u32.
        for (op, init_lit, rev) in [("maximum", "0", false), ("minimum", "4294967295", true)] {
            let prog = Program::read(rw_typed("ui32", &[2, 256], 1, rev, op, init_lit).as_bytes()).expect("parse u32 ext");
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host u32");
            let dev = compile(prog, &Options::default(), &b300_1).expect("dev u32");
            assert_eq!(launches_of(&dev), vec!["rime.chunked_prefix_scan"], "u32 {op}");
            assert_eq!(dev.workspace, 0);
            let data: Vec<u8> = (0..512usize)
                .flat_map(|i| {
                    let v: u32 = if i == 100 || i == 400 { 0x8000_0000 } else { (i as u32 * 37) % 1000 };
                    v.to_le_bytes()
                })
                .collect();
            let ins: Held = vec![vec![data]];
            assert_eq!(run(&dev, &ins), run(&host, &ins), "u32 {op} bit-exact");
        }
        // F32 cummax/cummin (2-D `[2, 256]` & 3-D `[2, 1029, 6]`): preserves -0.0/+0.0 & NaN.
        for &(dims, op, init_lit, rev, want_l) in &[
            (&[2u64, 256][..], "maximum", "0xFF800000", false, &["rime.chunked_prefix_scan"][..]),
            (&[2u64, 1029, 6][..], "minimum", "0x7F800000", true, &["rime.chunked_prefix_scan", "loops"][..]),
        ] {
            let prog = Program::read(rw_typed("f32", dims, 1, rev, op, init_lit).as_bytes()).expect("parse f32 ext");
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host f32 ext");
            let dev = compile(prog, &Options::default(), &b300_1).expect("dev f32 ext");
            assert_eq!(launches_of(&dev), want_l, "f32 {op} {dims:?}");
            let count: usize = dims.iter().map(|&d| d as usize).product();
            let data: Vec<u8> = (0..count)
                .flat_map(|i| {
                    let v = if i == 0 {
                        -0.0f32
                    } else if i == 17 {
                        0.0f32
                    } else if i == count - 7 {
                        f32::NAN
                    } else {
                        ((i % 19) as f32 - 9.0) * 0.5
                    };
                    v.to_le_bytes()
                })
                .collect();
            let ins: Held = vec![vec![data]];
            let (got_d, got_h) = (run(&dev, &ins), run(&host, &ins));
            for (c_d, c_h) in got_d[0][0].as_chunks::<4>().0.iter().zip(got_h[0][0].as_chunks::<4>().0.iter()) {
                let (bd, bh) = (u32::from_le_bytes(*c_d), u32::from_le_bytes(*c_h));
                if f32::from_bits(bh).is_nan() {
                    assert!(f32::from_bits(bd).is_nan(), "f32 {op} NaN propagation lost");
                } else {
                    assert_eq!(bd, bh, "f32 {op} {dims:?} exact bit mismatch: {bd:#010x} vs {bh:#010x}");
                }
            }
        }
        // S32 `chlo.scan` with dynamic runtime carry routes through `rime.chunked_prefix_scan`.
        {
            let s32_chlo = r#""builtin.module"() ({
              "func.func"() <{sym_name = "main", function_type = (tensor<2x256xi32>, tensor<2xi32>) -> (tensor<2x256xi32>, tensor<2xi32>)}> ({
              ^bb0(%x: tensor<2x256xi32>, %init: tensor<2xi32>):
                %r:2 = "chlo.scan"(%x, %init) <{
                  dimension = 1 : i64, is_associative = true, is_reverse = false,
                  operandSegmentSizes = array<i32: 1, 1>, resultSegmentSizes = array<i32: 1, 1>
                }> ({
                ^bb0(%in0: tensor<2xi32>, %c0: tensor<2xi32>):
                  %s = "stablehlo.add"(%in0, %c0) : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
                  "stablehlo.return"(%s, %s) : (tensor<2xi32>, tensor<2xi32>) -> ()
                }) : (tensor<2x256xi32>, tensor<2xi32>) -> (tensor<2x256xi32>, tensor<2xi32>)
                "func.return"(%r#0, %r#1) : (tensor<2x256xi32>, tensor<2xi32>) -> ()
              }) : () -> ()
            }) : () -> ()"#;
            let prog = Program::read(s32_chlo.as_bytes()).expect("parse s32 chlo.scan");
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host s32 chlo");
            let dev = compile(prog, &Options::default(), &b300_1).expect("dev s32 chlo");
            assert!(
                launches_of(&dev).iter().any(|l| l == "rime.chunked_prefix_scan"),
                "S32 dynamic-carry chlo.scan must route through rime.chunked_prefix_scan; got {:?}",
                launches_of(&dev)
            );
            let x_b: Vec<u8> = (0..512i32).flat_map(|i| ((i % 13) - 6).to_le_bytes()).collect();
            let c_b: Vec<u8> = [100i32, -50i32].into_iter().flat_map(i32::to_le_bytes).collect();
            let ins: Held = vec![vec![x_b, c_b]];
            assert_eq!(run(&dev, &ins), run(&host, &ins), "S32 dynamic-carry chlo.scan bit-exact");
        }
    }

    // 5. Stage 6 sparse `output_only=true` QSA backward (`ids=false`, `bits=true`, `runs=1`)
    //    preserves `rime_attn_row_support`'s `ScalarU32(seq_kv)` free scalar binding end to end.
    {
        let mut m = Maker::new(19020);
        let q = m.param(Element::Bf16, &[2, 64, 4, 64]);
        let k = m.param(Element::Bf16, &[2, 64, 2, 64]);
        let v = m.param(Element::Bf16, &[2, 64, 2, 64]);
        let dout = m.param(Element::Bf16, &[2, 64, 4, 64]);
        let lse = m.param(Element::F32, &[2, 4, 64]);
        let delta = m.param(Element::F32, &[2, 4, 64]);
        let scale = m.param(Element::F32, &[2, 4, 64]);
        let dq_zeros = m.param(Element::F32, &[2, 64, 4, 64]);
        let starts = m.param(Element::S32, &[2, 64]);
        let ends = m.param(Element::S32, &[2, 64]);
        let bits = m.param(Element::S32, &[2, 2, 64]);
        let ops = vec![q, k, v, dout, lse, delta, scale, dq_zeros, starts, ends, bits];
        let body = m.body(&ops);
        let bargs = m.program.bodies[body].args.clone();
        let bdq = m.op(body, Op::Convert, &[bargs[0]], (Element::F32, &[2, 64, 4, 64]));
        let bdk = m.op(body, Op::Convert, &[bargs[1]], (Element::F32, &[2, 64, 2, 64]));
        let bdv = m.op(body, Op::Convert, &[bargs[2]], (Element::F32, &[2, 64, 2, 64]));
        m.program.bodies[body].results = vec![bdq, bdk, bdv];
        let f = m.program.functions.len();
        m.program.functions.push(Function {
            name: "rime.attention".into(),
            body,
            params: vec![Param::default(); ops.len()],
            results: vec![None; 3],
            spaces: vec![Space::Device; 3],
        });
        let dq = m.value(Element::F32, &[2, 64, 4, 64]);
        let dk = m.value(Element::F32, &[2, 64, 2, 64]);
        let dv = m.value(Element::F32, &[2, 64, 2, 64]);
        m.node(
            0,
            Op::Composite(Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), Setting::Text("backward".into())),
                    ("layout".into(), Setting::Text("bshd".into())),
                    ("heads".into(), Setting::Integer(4)),
                    ("mask".into(), Setting::Text("causal".into())),
                    ("scale".into(), Setting::Float(0.125)),
                    ("output_only".into(), Setting::Bool(true)),
                    ("spans".into(), Setting::Bool(true)),
                    ("runs".into(), Setting::Integer(1)),
                    ("ids".into(), Setting::Bool(false)),
                    ("bits".into(), Setting::Bool(true)),
                ],
                function: f,
            }),
            &ops,
            vec![dq, dk, dv],
        );
        let dev = compile(m.returns(&[dq, dk, dv]), &Options::default(), &b300_1)
            .expect("sparse output_only attention bwd with ScalarU32 row_support must compile in Stage 6");
        let support_launch = dev
            .steps
            .iter()
            .find_map(|st| match &st.action {
                Action::Launch(k) if k.name == "rime.attention" => k
                    .launches
                    .iter()
                    .find(|l| l.code.symbol.starts_with("rime_attn_row_support_")),
                _ => None,
            })
            .expect("rime_attn_row_support launch must be emitted");
        assert_eq!(support_launch.scalars, vec![64u64], "seq_kv=64 ScalarU32 must survive EmittedKernel -> Launch");
    }
}

/// Batched `Op::Dot` in all four `(a_layout, b_layout)` orientations (`mk|km × nk|kn`, including
/// Muon Newton-Schulz `X^T @ X` and `X @ B`) dispatches directly to `rime.batched_gemm` with
/// zero transpose loops and zero workspace while matching Host execution.
#[test]
fn batched_dot_all_layouts_dispatch_without_transpose() {
    for (seed, a_dims, b_dims, contract, out_dims) in [
        // mk x kn: [4, 128, 64] @ [4, 64, 64]
        (207401u64, vec![4u64, 128, 64], vec![4u64, 64, 64], vec![(2, 1)], vec![4u64, 128, 64]),
        // km x kn (Muon X^T @ X): [4, 128, 64]^T @ [4, 128, 64] -> [4, 64, 64]
        (207402u64, vec![4, 128, 64], vec![4, 128, 64], vec![(1, 1)], vec![4, 64, 64]),
        // km x nk: [4, 64, 128]^T @ [4, 64, 64]^T -> [4, 128, 64]
        (207403u64, vec![4, 64, 128], vec![4, 64, 64], vec![(1, 2)], vec![4, 128, 64]),
        // Multi-dim batch km x kn: [2, 2, 128, 64]^T @ [2, 2, 128, 64] -> [2, 2, 64, 64]
        (207404u64, vec![2, 2, 128, 64], vec![2, 2, 128, 64], vec![(2, 2)], vec![2, 2, 64, 64]),
    ] {
        let mut m = Maker::new(seed);
        let a = m.param(Element::Bf16, &a_dims);
        let b = m.param(Element::Bf16, &b_dims);
        let batch = (0..a_dims.len() - 2).map(|i| (i, i)).collect();
        let dot = Dot { batch, contract, ..Dot::default() };
        let y = m.op(0, Op::Dot(dot), &[a, b], (Element::F32, &out_dims));
        let (dev, found, want) = both(&m.returns(&[y]), &mut m.random);
        near(&found, &want, &dev);
        let bgemm = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.batched_gemm"));
        let loops = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
        assert_eq!(bgemm, 1, "seed={seed}: expected 1 direct rime.batched_gemm launch");
        assert_eq!(loops, 0, "seed={seed}: batched dot must emit 0 transpose loops");
        assert_eq!(dev.workspace, 0, "seed={seed}: batched dot must need 0 workspace");
    }

    // Explicit `Op::Transpose` feeding a distinct-operand batched `Op::Dot` (`swapaxes(A, -1, -2) @ B`)
    // folds directly into `rime.batched_gemm(a_layout="km", b_layout="kn")` with 0 transpose loops.
    {
        let mut m = Maker::new(207405);
        let a = m.param(Element::Bf16, &[4, 128, 64]);
        let b = m.param(Element::Bf16, &[4, 128, 64]);
        let at = m.op(0, Op::Transpose { dims: vec![0, 2, 1] }, &[a], (Element::Bf16, &[4, 64, 128]));
        let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 1)], ..Dot::default() };
        let y = m.op(0, Op::Dot(dot), &[at, b], (Element::F32, &[4, 64, 64]));
        let (dev, found, want) = both(&m.returns(&[y]), &mut m.random);
        near(&found, &want, &dev);
        let bgemm = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.batched_gemm"));
        let loops = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
        assert_eq!(bgemm, 1, "transposed distinct batched dot must emit 1 direct rime.batched_gemm launch");
        assert_eq!(loops, 0, "explicit Op::Transpose feeding batched Op::Dot must fold with 0 loops");
        assert_eq!(dev.workspace, 0);
    }

    // Symmetric self-dots (`X @ X^T` and `swapaxes(X, -1, -2) @ X`, including narrowed `bf16`
    // output) dispatch directly to `rime.syrk` (1 operand, 0 transpose loops, 0 workspace) while
    // non-symmetric `X @ X` stays on `rime.batched_gemm` and tiny unbatched `X @ X^T` stays folded.
    {
        // Batched `X^T @ X` via explicit Transpose -> `rime.syrk(a_layout="km")` (f32 + narrowed bf16).
        for narrow in [false, true] {
            let mut m = Maker::new(207407 + u64::from(narrow));
            let x = m.param(Element::Bf16, &[4, 128, 64]);
            let xt = m.op(0, Op::Transpose { dims: vec![0, 2, 1] }, &[x], (Element::Bf16, &[4, 64, 128]));
            let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 1)], ..Dot::default() };
            let y32 = m.op(0, Op::Dot(dot), &[xt, x], (Element::F32, &[4, 64, 64]));
            let out = if narrow {
                m.op(0, Op::Convert, &[y32], (Element::Bf16, &[4, 64, 64]))
            } else {
                y32
            };
            let (dev, found, want) = both(&m.returns(&[out]), &mut m.random);
            near(&found, &want, &dev);
            let syrk = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.syrk"));
            let loops = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
            assert_eq!(syrk, 1, "narrow={narrow}: symmetric batched X^T @ X must dispatch to rime.syrk");
            assert_eq!(loops, 0, "narrow={narrow}: symmetric batched X^T @ X must emit 0 loops");
            assert_eq!(dev.workspace, 0);
        }
        // Batched `X @ X^T` -> `rime.syrk(a_layout="mk")`.
        {
            let mut m = Maker::new(207409);
            let x = m.param(Element::Bf16, &[4, 64, 128]);
            let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
            let y = m.op(0, Op::Dot(dot), &[x, x], (Element::F32, &[4, 64, 64]));
            let (dev, found, want) = both(&m.returns(&[y]), &mut m.random);
            near(&found, &want, &dev);
            let syrk = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.syrk"));
            let loops = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
            assert_eq!(syrk, 1, "symmetric batched X @ X^T must dispatch to rime.syrk");
            assert_eq!(loops, 0);
            assert_eq!(dev.workspace, 0);
        }
        // Non-symmetric `X @ X` (`a_km != b_kn`) must NOT route to `rime.syrk`.
        {
            let mut m = Maker::new(207410);
            let x = m.param(Element::Bf16, &[4, 64, 64]);
            let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 1)], ..Dot::default() };
            let y = m.op(0, Op::Dot(dot), &[x, x], (Element::F32, &[4, 64, 64]));
            let (dev, found, want) = both(&m.returns(&[y]), &mut m.random);
            near(&found, &want, &dev);
            let syrk = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.syrk"));
            let bgemm = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.batched_gemm"));
            assert_eq!(syrk, 0, "non-symmetric X @ X must not dispatch to rime.syrk");
            assert_eq!(bgemm, 1, "non-symmetric X @ X must stay on rime.batched_gemm");
        }
        // Unbatched 2D `X^T @ X` large enough to exceed L2/SM folding dispatches to 2D `rime.syrk(a_layout="km")`,
        // while tiny unbatched 2D `X @ X^T` stays folded in `loops`.
        {
            let b300_1 = Target::cuda_offline("b300:1", &[]).expect("b300:1 target");
            let mut m = Maker::new(207411);
            let x = m.param(Element::Bf16, &[4096, 2048]);
            let xt = m.op(0, Op::Transpose { dims: vec![1, 0] }, &[x], (Element::Bf16, &[2048, 4096]));
            let dot = Dot { contract: vec![(1, 0)], ..Dot::default() };
            let y = m.op(0, Op::Dot(dot), &[xt, x], (Element::F32, &[2048, 2048]));
            let dev = compile(m.returns(&[y]), &Options::default(), &b300_1).expect("2D X^T @ X compiles");
            let syrk = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.syrk"));
            let loops = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
            assert_eq!(syrk, 1, "large 2D X^T @ X must dispatch to 2D rime.syrk");
            assert_eq!(loops, 0, "large 2D X^T @ X must emit 0 transpose loops");
            assert_eq!(dev.workspace, 0);

            let mut small = Maker::new(207412);
            let xs = small.param(Element::Bf16, &[16, 16]);
            let dots = Dot { contract: vec![(1, 1)], ..Dot::default() };
            let ys = small.op(0, Op::Dot(dots), &[xs, xs], (Element::F32, &[16, 16]));
            let dev_s = compile(small.returns(&[ys]), &Options::default(), &b300_1).expect("small 2D compiles");
            let syrk_s = count(&dev_s.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.syrk"));
            assert_eq!(syrk_s, 0, "tiny L2-resident 2D X @ X^T must stay folded in loops");
        }
    }

    // Negative control: an `Op::Transpose` that swaps two free dimensions of `A` must NOT fold
    // into `Op::Dot` (otherwise output free-dimension order would flip).
    {
        let mut m = Maker::new(207406);
        let a = m.param(Element::Bf16, &[2, 16, 8, 64]);
        let b = m.param(Element::Bf16, &[2, 64, 64]);
        let at = m.op(0, Op::Transpose { dims: vec![0, 2, 1, 3] }, &[a], (Element::Bf16, &[2, 8, 16, 64]));
        let dot = Dot { batch: vec![(0, 0)], contract: vec![(3, 1)], ..Dot::default() };
        let y = m.op(0, Op::Dot(dot), &[at, b], (Element::F32, &[2, 8, 16, 64]));
        let (dev, found, want) = both(&m.returns(&[y]), &mut m.random);
        near(&found, &want, &dev);
    }
}

/// `rime.batched_gemm` and `rime.syrk` absorb single-use `f32 -> bf16|f16` casts (including through
/// byte-preserving reshapes), and counted loops slicing an immutable computed workspace bank into
/// tensor-core products unroll cleanly with zero-copy workspace `within` views without extending
/// peak memory for tiny long-lived slices.
#[test]
fn batched_gemm_syrk_narrowing_and_workspace_within_views() {
    let b300_1 = Target::cuda_offline("b300:1", &[]).expect("b300:1 target");
    let h100_1 = Target::cuda_offline("h100:1", &[]).expect("h100:1 target");

    // 1. Explicit `Op::Composite("rime.batched_gemm")` (`f32`) -> `Reshape` -> `Convert(bf16|f16)`
    //    narrows directly into `rime.batched_gemm` with 0 `loops` launches and 0 workspace on B300
    //    and H100, while non-plain epilogues (`silu`) retain their trailing cast.
    let make_batched_composite = |seed: u64, epilogue: &str, dst: Element| -> Program {
        let mut m = Maker::new(seed);
        let a = m.param(Element::Bf16, &[4, 128, 256]);
        let b = m.param(Element::Bf16, &[4, 128, 256]);
        let cbody = m.body(&[a, b]);
        let [ba, bb] = m.program.bodies[cbody].args[..] else { unreachable!() };
        let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
        let bres = m.op(cbody, Op::Dot(dot), &[ba, bb], (Element::F32, &[4, 128, 128]));
        m.program.bodies[cbody].results = vec![bres];
        let f = m.program.functions.len();
        m.program.functions.push(Function {
            name: "rime.batched_gemm".into(),
            body: cbody,
            params: vec![Param::default(); 2],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let wide = m.op(
            0,
            Op::Composite(crate::program::Composite {
                name: "rime.batched_gemm".into(),
                version: 1,
                attrs: vec![
                    ("epilogue".into(), crate::program::Setting::Text(epilogue.into())),
                    ("output_dtype".into(), crate::program::Setting::Text("f32".into())),
                ],
                function: f,
            }),
            &[a, b],
            (Element::F32, &[4, 128, 128]),
        );
        let rsh = m.op(0, Op::Reshape, &[wide], (Element::F32, &[2, 2, 128, 128]));
        let narrow = m.op(0, Op::Convert, &[rsh], (dst, &[2, 2, 128, 128]));
        m.returns(&[narrow])
    };
    for (target, dst) in [(&b300_1, Element::Bf16), (&h100_1, Element::F16)] {
        let dev = compile(make_batched_composite(207324, "plain", dst), &Options::default(), target)
            .expect("narrowed composite rime.batched_gemm compiles");
        let loop_launches = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
        let bgemm_launches = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.batched_gemm"));
        assert_eq!(bgemm_launches, 1, "expected 1 narrowed rime.batched_gemm launch for {dst:?}");
        assert_eq!(loop_launches, 0, "f32 -> {dst:?} cast after composite rime.batched_gemm must be absorbed");
        assert_eq!(dev.workspace, 0, "narrowed composite rime.batched_gemm must need 0 workspace");
    }
    {
        let dev = compile(make_batched_composite(2073241, "silu", Element::Bf16), &Options::default(), &b300_1)
            .expect("non-plain composite rime.batched_gemm compiles");
        let loop_launches = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
        assert_eq!(loop_launches, 1, "non-plain epilogue composite rime.batched_gemm must retain its cast");
        assert!(dev.workspace > 0, "non-plain epilogue composite must materialize its f32 intermediate");
    }

    // 2. Plain `rime.syrk` (`f32`) -> `Convert(bf16)` narrows directly into `rime.syrk`.
    {
        let mut m = Maker::new(207325);
        let a = m.param(Element::Bf16, &[128, 256]);
        let sbody = m.body(&[a]);
        let ba = m.program.bodies[sbody].args[0];
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 1)], ..Dot::default() };
        let bres = m.op(sbody, Op::Dot(dot), &[ba, ba], (Element::F32, &[128, 128]));
        m.program.bodies[sbody].results = vec![bres];
        let f = m.program.functions.len();
        m.program.functions.push(Function {
            name: "rime.syrk".into(),
            body: sbody,
            params: vec![Param::default()],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let wide = m.op(
            0,
            Op::Composite(crate::program::Composite {
                name: "rime.syrk".into(),
                version: 1,
                attrs: vec![("output_dtype".into(), crate::program::Setting::Text("f32".into()))],
                function: f,
            }),
            &[a],
            (Element::F32, &[128, 128]),
        );
        let narrow = m.op(0, Op::Convert, &[wide], (Element::Bf16, &[128, 128]));
        let dev = compile(m.returns(&[narrow]), &Options::default(), &b300_1)
            .expect("narrowed rime.syrk compiles on b300:1");
        let loop_launches = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"));
        let syrk_launches = count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.syrk"));
        assert_eq!(syrk_launches, 1, "expected 1 narrowed rime.syrk launch");
        assert_eq!(loop_launches, 0, "f32 -> bf16 cast after rime.syrk must be absorbed");
        assert_eq!(dev.workspace, 0, "narrowed rime.syrk must need 0 workspace");
    }

    // 3. Counted `While(4)` slicing an immutable computed `[4, 2, 128, 128] bf16` workspace bank
    //    (produced by a tensor-core `Op::Dot`) into a batched tensor-core `Op::Dot` (`rime.batched_gemm`)
    //    unrolls cleanly with zero-copy workspace `within` views (0 loops, 0 DynamicSlice copies),
    //    matching Host execution.
    {
        let mut m = Maker::new(207326);
        let raw = m.param(Element::Bf16, &[4, 2, 128, 128]);
        let prod_dot = Dot { batch: vec![(0, 0), (1, 1)], contract: vec![(3, 3)], ..Dot::default() };
        let bank = m.op(0, Op::Dot(prod_dot), &[raw, raw], (Element::Bf16, &[4, 2, 128, 128]));
        let z0 = m.splat(0, Element::S32, &[], 0);
        let acc0 = m.splat(0, Element::F32, &[4, 2, 128, 128], 0);
        let cond = m.body(&[z0, acc0]);
        let [ci, _] = m.program.bodies[cond].args[..] else { unreachable!() };
        let lim = m.splat(cond, Element::S32, &[], 4);
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];

        let turn = m.body(&[z0, acc0]);
        let [ti, tacc] = m.program.bodies[turn].args[..] else { unreachable!() };
        let zero = m.splat(turn, Element::S32, &[], 0);
        let sl = m.op(turn, Op::DynamicSlice, &[bank, ti, zero, zero, zero], (Element::Bf16, &[1, 2, 128, 128]));
        let sq = m.op(turn, Op::Reshape, &[sl], (Element::Bf16, &[2, 128, 128]));
        let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
        let prod = m.op(turn, Op::Dot(dot), &[sq, sq], (Element::F32, &[2, 128, 128]));
        let prod4 = m.op(turn, Op::Reshape, &[prod], (Element::F32, &[1, 2, 128, 128]));
        let upd = m.op(turn, Op::DynamicUpdateSlice, &[tacc, prod4, ti, zero, zero, zero], (Element::F32, &[4, 2, 128, 128]));
        let one = m.splat(turn, Element::S32, &[], 1);
        let ni = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![ni, upd];

        let wi = m.value(Element::S32, &[]);
        let wacc = m.value(Element::F32, &[4, 2, 128, 128]);
        m.node(0, Op::While { condition: cond, body: turn }, &[z0, acc0], vec![wi, wacc]);
        let prog = m.returns(&[wacc]);
        let (dev, found, want) = both(&prog, &mut m.random);
        near(&found, &want, &dev);
        assert!(
            !dev.steps.iter().any(|s| matches!(s.action, Action::Loop { .. })),
            "counted loop slicing computed workspace bank into tensor-core Dot must unroll"
        );
        let ws_views = dev
            .tensors
            .iter()
            .filter(|t| t.within.is_some_and(|(root, _)| dev.tensors[root].in_workspace))
            .count();
        assert!(
            ws_views >= 4,
            "expected >= 4 zero-copy workspace `within` views into computed bank, got {ws_views}"
        );
    }

    // 4. Negative memory-safety control: a tiny slice (`1/32` of a materialized workspace bank)
    //    held across an intervening `Op::Barrier` must copy its slice rather than pinning the
    //    whole bank via a workspace `within` view.
    {
        let mut m = Maker::new(207327);
        let x = m.param(Element::F32, &[32, 256, 8]);
        let big = m.reduce(0, x, &[2], Binary::Add, 0);
        let tiny = m.op(
            0,
            Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
            &[big],
            (Element::F32, &[1, 256]),
        );
        let fenced = m.value(Element::F32, &[1, 256]);
        m.node(0, Op::Barrier, &[tiny], vec![fenced]);
        let out = m.op(0, Op::Unary(Unary::Negate), &[fenced], (Element::F32, &[1, 256]));
        let (dev, found, want) = both(&m.returns(&[out]), &mut m.random);
        assert_eq!(found, want);
        let ws_views = dev
            .tensors
            .iter()
            .filter(|t| t.within.is_some_and(|(root, _)| dev.tensors[root].in_workspace))
            .count();
        assert_eq!(ws_views, 0, "tiny slice spanning Barrier must not pin the whole computed bank");
    }

    // 5. Negative mutation-safety control: a computed bank whose reshaped alias is mutated in
    //    place by `DynamicUpdateSlice` must not admit an earlier slice as a workspace `within`
    //    view, preserving exact post-mutation values of both the slice and the updated bank.
    {
        let mut m = Maker::new(207328);
        let x = m.param(Element::F32, &[4, 256, 4]);
        let patch = m.param(Element::F32, &[1, 256]);
        let bank = m.reduce(0, x, &[2], Binary::Add, 0);
        let sl = m.op(
            0,
            Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
            &[bank],
            (Element::F32, &[1, 256]),
        );
        let alias = m.op(0, Op::Reshape, &[bank], (Element::F32, &[2, 2, 256]));
        let alias = m.op(0, Op::Reshape, &[alias], (Element::F32, &[4, 256]));
        let zero = m.splat(0, Element::S32, &[], 0);
        let upd = m.op(0, Op::DynamicUpdateSlice, &[alias, patch, zero, zero], (Element::F32, &[4, 256]));
        let neg = m.op(0, Op::Unary(Unary::Negate), &[sl], (Element::F32, &[1, 256]));
        let (dev, found, want) = both(&m.returns(&[upd, neg]), &mut m.random);
        assert_eq!(found, want, "mutated bank via reshaped alias must not corrupt earlier slice");
        let ws_views = dev
            .tensors
            .iter()
            .filter(|t| t.within.is_some_and(|(root, _)| dev.tensors[root].in_workspace))
            .count();
        assert_eq!(ws_views, 0, "bank mutated through alias must not admit workspace within views");
    }

    // 6. Dynamic `While` condition emitted twice (pre-loop and end-of-body) whose changing
    //    predicate reads an elided workspace `within` view of a `Dot`-produced bank into a
    //    downstream `Dot` must rebind the view to the second emission's fresh bank tensor
    //    instead of reading stale values forever.
    {
        let mut m = Maker::new(207329);
        let init_cur = m.splat(0, Element::Bf16, &[2, 1, 128, 128], 1);
        let eight = m.splat(0, Element::Bf16, &[2, 1, 128, 128], 8);
        let init_cur = m.op(0, Op::Binary(Binary::Divide), &[init_cur, eight], (Element::Bf16, &[2, 1, 128, 128]));
        let init_cnt = m.splat(0, Element::S32, &[], 0);

        let cond = m.body(&[init_cur, init_cnt]);
        let [c_cur, _] = m.program.bodies[cond].args[..] else { unreachable!() };
        let bank_dot = Dot { batch: vec![(0, 0), (1, 1)], contract: vec![(3, 3)], ..Dot::default() };
        let bank = m.op(cond, Op::Dot(bank_dot), &[c_cur, c_cur], (Element::Bf16, &[2, 1, 128, 128]));
        let sl = m.op(
            cond,
            Op::Slice { start: vec![0, 0, 0, 0], stride: vec![1, 1, 1, 1] },
            &[bank],
            (Element::Bf16, &[1, 1, 128, 128]),
        );
        let sq = m.op(cond, Op::Reshape, &[sl], (Element::Bf16, &[1, 128, 128]));
        let prod_dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
        let prod = m.op(cond, Op::Dot(prod_dot), &[sq, sq], (Element::F32, &[1, 128, 128]));
        let total = m.reduce(cond, prod, &[0, 1, 2], Binary::Add, 0);
        let limit = m.splat(cond, Element::F32, &[], 10000);
        let more = m.op(cond, Op::Compare(Compare::Gt), &[total, limit], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];

        let turn = m.body(&[init_cur, init_cnt]);
        let [t_cur, t_cnt] = m.program.bodies[turn].args[..] else { unreachable!() };
        let two = m.splat(turn, Element::Bf16, &[2, 1, 128, 128], 2);
        let next_cur = m.op(turn, Op::Binary(Binary::Divide), &[t_cur, two], (Element::Bf16, &[2, 1, 128, 128]));
        let one = m.splat(turn, Element::S32, &[], 1);
        let next_cnt = m.op(turn, Op::Binary(Binary::Add), &[t_cnt, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![next_cur, next_cnt];

        let w_cur = m.value(Element::Bf16, &[2, 1, 128, 128]);
        let w_cnt = m.value(Element::S32, &[]);
        m.node(0, Op::While { condition: cond, body: turn }, &[init_cur, init_cnt], vec![w_cur, w_cnt]);
        let (dev, found, want) = both(&m.returns(&[w_cnt]), &mut m.random);
        assert_eq!(found, want, "dynamic While condition with workspace within view must match host");
        assert_eq!(
            i32::from_le_bytes(found[0][0].as_slice().try_into().unwrap()),
            3,
            "expected exactly 3 dynamic While iterations"
        );
        let ws_roots: std::collections::BTreeSet<usize> = dev
            .tensors
            .iter()
            .filter_map(|t| t.within.and_then(|(root, _)| dev.tensors[root].in_workspace.then_some(root)))
            .collect();
        assert!(
            ws_roots.len() >= 2,
            "both condition emissions must bind distinct workspace bank roots, got {ws_roots:?}"
        );
    }

    // 7. Negative unroll controls: a counted loop whose `DynamicSlice` (a) uses a runtime start on
    //    the only sliced axis while an unsliced full-size axis passes `ti`, (b) takes a full-size
    //    slice, (c) offsets `ti` by an unfoldable operand-free op (`reduce_add(iota<s32>[2])`), or
    //    (d) reduces a multi-element splat-compressed concat (`concat(6x[1] ti) -> [3,2] -> reduce`)
    //    must stay rolled instead of unrolling without resolvable static views.
    for (seed, kind) in [(207330u64, 0u8), (207331u64, 1u8), (207332u64, 2u8), (207333u64, 3u8)] {
        let mut m = Maker::new(seed);
        let raw = m.param(Element::Bf16, &[2, 128, 128]);
        let runtime_layer = m.param(Element::S32, &[]);
        let bank_dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
        let bank = m.op(0, Op::Dot(bank_dot), &[raw, raw], (Element::Bf16, &[2, 128, 128]));
        let z0 = m.splat(0, Element::S32, &[], 0);
        let acc0 = m.splat(0, Element::F32, &[128, 128], 0);
        let cond = m.body(&[z0, acc0]);
        let [ci, _] = m.program.bodies[cond].args[..] else { unreachable!() };
        let lim = m.splat(cond, Element::S32, &[], 8);
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];

        let turn = m.body(&[z0, acc0]);
        let [ti, tacc] = m.program.bodies[turn].args[..] else { unreachable!() };
        let zero = m.splat(turn, Element::S32, &[], 0);
        let prod = match kind {
            0 => {
                // Sliced axis 0 uses `runtime_layer` (unresolvable); unsliced axis 1 uses `ti`.
                let sl = m.op(turn, Op::DynamicSlice, &[bank, runtime_layer, ti, zero], (Element::Bf16, &[1, 128, 128]));
                let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
                m.op(turn, Op::Dot(dot), &[sl, sl], (Element::F32, &[1, 128, 128]))
            }
            1 => {
                // Full-size slice `[2, 128, 128]` has no sliced axis.
                let sl = m.op(turn, Op::DynamicSlice, &[bank, ti, zero, zero], (Element::Bf16, &[2, 128, 128]));
                let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
                let p = m.op(turn, Op::Dot(dot), &[sl, sl], (Element::F32, &[2, 128, 128]));
                m.op(turn, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[p], (Element::F32, &[1, 128, 128]))
            }
            2 => {
                // `j = ti + reduce_add(iota<s32>[2], 0)`: `iota` does not fold in `simplify::folded`.
                let iota = m.op(turn, Op::Iota { dim: 0 }, &[], (Element::S32, &[2]));
                let red = m.reduce(turn, iota, &[0], Binary::Add, 0);
                let j = m.op(turn, Op::Binary(Binary::Add), &[ti, red], (Element::S32, &[]));
                let sl = m.op(turn, Op::DynamicSlice, &[bank, j, zero, zero], (Element::Bf16, &[1, 128, 128]));
                let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
                m.op(turn, Op::Dot(dot), &[sl, sl], (Element::F32, &[1, 128, 128]))
            }
            _ => {
                // `concat(6x[1] ti) -> [3,2]` compresses to a 4B splat in `simplify::folded`, so
                // reducing axis 1 (`12B > 4B+4B held`) cannot fold and `j` remains dynamic.
                let ti1 = m.op(turn, Op::Reshape, &[ti], (Element::S32, &[1]));
                let cat = m.op(turn, Op::Concatenate { dim: 0 }, &[ti1, ti1, ti1, ti1, ti1, ti1], (Element::S32, &[6]));
                let mat = m.op(turn, Op::Reshape, &[cat], (Element::S32, &[3, 2]));
                let r1 = m.reduce(turn, mat, &[1], Binary::Add, 0);
                let j = m.reduce(turn, r1, &[0], Binary::Add, 0);
                let sl = m.op(turn, Op::DynamicSlice, &[bank, j, zero, zero], (Element::Bf16, &[1, 128, 128]));
                let dot = Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() };
                m.op(turn, Op::Dot(dot), &[sl, sl], (Element::F32, &[1, 128, 128]))
            }
        };
        let prod2 = m.op(turn, Op::Reshape, &[prod], (Element::F32, &[128, 128]));
        let next_acc = m.op(turn, Op::Binary(Binary::Add), &[tacc, prod2], (Element::F32, &[128, 128]));
        let one = m.splat(turn, Element::S32, &[], 1);
        let ni = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![ni, next_acc];

        let wi = m.value(Element::S32, &[]);
        let wacc = m.value(Element::F32, &[128, 128]);
        m.node(0, Op::While { condition: cond, body: turn }, &[z0, acc0], vec![wi, wacc]);
        let dev = compile(m.returns(&[wacc]), &Options::default(), &b300_1)
            .expect("unresolvable-start or full-size slice loop compiles");
        assert!(
            dev.steps.iter().any(|s| matches!(s.action, Action::Loop { .. })),
            "kind={kind}: loop without foldable sliced-axis counter must stay rolled"
        );
    }

    // 8. Row 21154: unbatched K-major `dot(transpose(A_km, [1, 0]), B_kn)` folds the operand
    //    transpose directly into `Op::Dot` -> 1-group `rime.grouped_tgmm` with zero transpose
    //    loops across plain BF16×BF16 -> F32 (no narrowing), narrowed F32 -> BF16, and TF32 F32,
    //    via shared `Dot::absorb_transpose` and dtype-independent `kernel::unbatched_k_major_dot`.
    for (seed, mode) in [(211540u64, 0u8), (211541u64, 1u8), (211542u64, 2u8)] {
        let mut m = Maker::new(seed);
        let in_el = if mode == 2 { Element::F32 } else { Element::Bf16 };
        let a_km = m.param(in_el, &[256, 128]);
        let b_kn = m.param(in_el, &[256, 128]);
        let out = match mode {
            1 => {
                let a32 = m.op(0, Op::Convert, &[a_km], (Element::F32, &[256, 128]));
                let b32 = m.op(0, Op::Convert, &[b_kn], (Element::F32, &[256, 128]));
                let a_t = m.op(0, Op::Transpose { dims: vec![1, 0] }, &[a32], (Element::F32, &[128, 256]));
                let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
                m.op(0, Op::Dot(dot), &[a_t, b32], (Element::F32, &[128, 128]))
            }
            2 => {
                let a_t = m.op(0, Op::Transpose { dims: vec![1, 0] }, &[a_km], (Element::F32, &[128, 256]));
                let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], tf32: true, ..Dot::default() };
                m.op(0, Op::Dot(dot), &[a_t, b_kn], (Element::F32, &[128, 128]))
            }
            _ => {
                let a_t = m.op(0, Op::Transpose { dims: vec![1, 0] }, &[a_km], (Element::Bf16, &[128, 256]));
                let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
                m.op(0, Op::Dot(dot), &[a_t, b_kn], (Element::F32, &[128, 128]))
            }
        };
        let orig = m.returns(&[out]);
        let b200_1 = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let dev = compile(orig.clone(), &Options::default(), &b200_1)
            .expect("unbatched transpose(A_km) x B_kn compiles to 1-group TGMM");
        assert_eq!(
            count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.grouped_tgmm")),
            1,
            "mode={mode}: expected 1-group rime.grouped_tgmm launch"
        );
        assert_eq!(
            count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops")),
            0,
            "mode={mode}: expected zero transpose loops before TGMM"
        );
        let before = compile(orig, &Options::default(), &Target::default()).unwrap();
        let after = compile(dev.program, &Options::default(), &Target::default()).unwrap();
        let inputs = vec![before.inputs.iter().map(|&i| m.random.tensor(&before.tensors[i].shape)).collect()];
        assert_eq!(run(&after, &inputs), run(&before, &inputs), "mode={mode}: TGMM IR must match Host");
    }

    let push_gemm_fn = |m: &mut Maker, body: usize| -> usize {
        let id = m.program.functions.len();
        m.program.functions.push(Function {
            name: "rime.gemm".into(),
            body,
            params: vec![Param::default(); 2],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        id
    };

    let push_gemm_dot_fn = |m: &mut Maker, m_dim: u64, n_dim: u64, k_dim: u64| -> usize {
        let fx = m.value(Element::Bf16, &[m_dim, k_dim]);
        let fw = m.value(Element::Bf16, &[n_dim, k_dim]);
        let fbody = m.body(&[fx, fw]);
        let [bx, bw] = m.program.bodies[fbody].args[..] else { unreachable!() };
        let fdot = Dot { batch: Vec::new(), contract: vec![(1, 1)], ..Dot::default() };
        let fout = m.op(fbody, Op::Dot(fdot), &[bx, bw], (Element::Bf16, &[m_dim, n_dim]));
        m.program.bodies[fbody].results = vec![fout];
        push_gemm_fn(m, fbody)
    };

    // 9. `apart::write_out`, `next::ahead`, and `flat::Copier` skip `rime.*` composite portable fallback
    //    bodies: an outer counted `While(3)` slicing a parameter into `rime.gemm` unrolls cleanly
    //    without unrolling a 128-turn `While` inside `rime.gemm`'s fallback function or cloning
    //    that fallback function per turn.
    {
        let mut m = Maker::new(207331);
        let xs = m.param(Element::Bf16, &[3, 128, 256]);
        let w = m.param(Element::Bf16, &[128, 256]);
        // Build `rime.gemm`'s portable fallback containing a 128-turn `While` slicing its operand.
        let fx = m.value(Element::Bf16, &[128, 256]);
        let fw = m.value(Element::Bf16, &[128, 256]);
        let fbody = m.body(&[fx, fw]);
        let [bx, bw] = m.program.bodies[fbody].args[..] else { unreachable!() };
        let fz = m.splat(fbody, Element::S32, &[], 0);
        let facc = m.splat(fbody, Element::F32, &[128, 128], 0);
        let fcond = m.body(&[fz, facc]);
        let [fci, _] = m.program.bodies[fcond].args[..] else { unreachable!() };
        let flim = m.splat(fcond, Element::S32, &[], 128);
        let fmore = m.op(fcond, Op::Compare(Compare::Lt), &[fci, flim], (Element::Pred, &[]));
        m.program.bodies[fcond].results = vec![fmore];
        let fturn = m.body(&[fz, facc]);
        let [fti, ftacc] = m.program.bodies[fturn].args[..] else { unreachable!() };
        let fzero = m.splat(fturn, Element::S32, &[], 0);
        let fsl = m.op(fturn, Op::DynamicSlice, &[bx, fti, fzero], (Element::Bf16, &[1, 256]));
        let fdot = Dot { batch: Vec::new(), contract: vec![(1, 1)], ..Dot::default() };
        let fp = m.op(fturn, Op::Dot(fdot), &[fsl, bw], (Element::F32, &[1, 128]));
        let fupd = m.op(fturn, Op::DynamicUpdateSlice, &[ftacc, fp, fti, fzero], (Element::F32, &[128, 128]));
        let fone = m.splat(fturn, Element::S32, &[], 1);
        let fni = m.op(fturn, Op::Binary(Binary::Add), &[fti, fone], (Element::S32, &[]));
        m.program.bodies[fturn].results = vec![fni, fupd];
        let fwi = m.value(Element::S32, &[]);
        let fwacc = m.value(Element::F32, &[128, 128]);
        m.node(fbody, Op::While { condition: fcond, body: fturn }, &[fz, facc], vec![fwi, fwacc]);
        m.program.bodies[fbody].results = vec![fwacc];
        let gemm_fn = push_gemm_fn(&mut m, fbody);

        // Outer counted `While(3)` slices `xs` at `ti` and calls `rime.gemm`.
        let z0 = m.splat(0, Element::S32, &[], 0);
        let acc0 = m.splat(0, Element::F32, &[128, 128], 0);
        let cond = m.body(&[z0, acc0]);
        let [ci, _] = m.program.bodies[cond].args[..] else { unreachable!() };
        let lim = m.splat(cond, Element::S32, &[], 3);
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];
        let turn = m.body(&[z0, acc0]);
        let [ti, tacc] = m.program.bodies[turn].args[..] else { unreachable!() };
        let zero = m.splat(turn, Element::S32, &[], 0);
        let sl = m.op(turn, Op::DynamicSlice, &[xs, ti, zero, zero], (Element::Bf16, &[1, 128, 256]));
        let x2 = m.op(turn, Op::Reshape, &[sl], (Element::Bf16, &[128, 256]));
        let prod = m.op(
            turn,
            Op::Composite(crate::program::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), crate::program::Setting::Text("nk".into())),
                    ("output_dtype".into(), crate::program::Setting::Text("f32".into())),
                ],
                function: gemm_fn,
            }),
            &[x2, w],
            (Element::F32, &[128, 128]),
        );
        let next_acc = m.op(turn, Op::Binary(Binary::Add), &[tacc, prod], (Element::F32, &[128, 128]));
        let one = m.splat(turn, Element::S32, &[], 1);
        let ni = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![ni, next_acc];
        let wi = m.value(Element::S32, &[]);
        let wacc = m.value(Element::F32, &[128, 128]);
        m.node(0, Op::While { condition: cond, body: turn }, &[z0, acc0], vec![wi, wacc]);

        let dev = compile(m.returns(&[wacc]), &Options::default(), &b300_1)
            .expect("outer While(3) calling rime.gemm with looped fallback compiles cleanly");
        assert_eq!(count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm")), 3);
        assert_eq!(count(&dev.steps, &|s| matches!(s.action, Action::Loop { .. })), 0);
        // The fallback function and its 128-turn loop must neither be unrolled nor duplicated 3x.
        assert!(
            dev.program.bodies.len() <= 10,
            "rime.* fallback loop/function must not be unrolled or cloned per turn, got {} bodies",
            dev.program.bodies.len()
        );
    }

    // 10. Lazy freshening on shared `rime.*` fallbacks inlined as `Found::Loops`: an outer 2-turn
    //     `While` over `xs=[2, 64, 64]` BF16 (`X0=I`, `X1=2I`), `W=I`, calling plain `rime.gemm`
    //     (only `b_layout="nk"`, no `output_dtype`, so `folded()` returns `Found::Loops`) unrolls
    //     sharing one fallback function; both inlined results must bind distinct internal Value IDs
    //     so returning `(prev, cur)` yields `(I, 2I)` matching Host.
    {
        let mut m = Maker::new(207332);
        let xs = m.param(Element::Bf16, &[2, 64, 64]);
        let w = m.param(Element::Bf16, &[64, 64]);
        let gemm_fn = push_gemm_dot_fn(&mut m, 64, 64, 64);

        let z0 = m.splat(0, Element::S32, &[], 0);
        let init0 = m.splat(0, Element::Bf16, &[64, 64], 0);
        let cond = m.body(&[z0, init0, init0]);
        let [ci, _, _] = m.program.bodies[cond].args[..] else { unreachable!() };
        let lim = m.splat(cond, Element::S32, &[], 2);
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];

        let turn = m.body(&[z0, init0, init0]);
        let [ti, _, tcur] = m.program.bodies[turn].args[..] else { unreachable!() };
        let zero = m.splat(turn, Element::S32, &[], 0);
        let sl = m.op(turn, Op::DynamicSlice, &[xs, ti, zero, zero], (Element::Bf16, &[1, 64, 64]));
        let x2 = m.op(turn, Op::Reshape, &[sl], (Element::Bf16, &[64, 64]));
        let prod = m.op(
            turn,
            Op::Composite(crate::program::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("b_layout".into(), crate::program::Setting::Text("nk".into()))],
                function: gemm_fn,
            }),
            &[x2, w],
            (Element::Bf16, &[64, 64]),
        );
        let one = m.splat(turn, Element::S32, &[], 1);
        let ni = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![ni, tcur, prod];

        let wi = m.value(Element::S32, &[]);
        let wprev = m.value(Element::Bf16, &[64, 64]);
        let wcur = m.value(Element::Bf16, &[64, 64]);
        m.node(0, Op::While { condition: cond, body: turn }, &[z0, init0, init0], vec![wi, wprev, wcur]);

        let prog = m.returns(&[wprev, wcur]);
        let dev = compile(prog.clone(), &Options::default(), &b300_1)
            .expect("folded shared rime.gemm fallback compiles cleanly");
        let host = compile(prog, &Options::default(), &Target::default())
            .expect("host reference compiles");
        assert_eq!(
            count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm")),
            0,
            "plain 64x64 rime.gemm must fold to loops via Found::Loops inline path"
        );
        assert_eq!(
            count(&dev.steps, &|s| matches!(s.action, Action::Loop { .. })),
            0,
            "outer While(2) must unroll so both rime.gemm calls share one fallback function"
        );

        let bf16 = |val: f64| -> [u8; 2] {
            let mut b = [0u8; 2];
            Number::Float(val).write(Element::Bf16, &mut b);
            b
        };
        let eye = |scale: f64| -> Vec<u8> {
            let mut out = Vec::with_capacity(64 * 64 * 2);
            for r in 0..64 {
                for c in 0..64 {
                    out.extend_from_slice(&bf16(if r == c { scale } else { 0.0 }));
                }
            }
            out
        };
        let mut xs_bytes = eye(1.0);
        xs_bytes.extend_from_slice(&eye(2.0));
        let w_bytes = eye(1.0);
        let inputs = vec![vec![xs_bytes, w_bytes]];
        let found = run(&dev, &inputs);
        let want = run(&host, &inputs);
        assert_eq!(found, want, "inlined shared rime.gemm fallbacks must match Host");
        assert_ne!(
            found[0][0], found[0][1],
            "unrolled turn 0 (I) and turn 1 (2I) must bind distinct internal Value IDs"
        );
    }

    // 11. Unrolled `rime.row_norm_fwd` + `rime.gemm` sharing one `row_norm_fwd` fallback function:
    //     `fusion::Read::of` must freshen internal `Value` IDs for each expanded `row_norm_fwd`
    //     so both turns split into 4-operand `rime.gemm` with distinct per-turn definitions matching
    //     Host bit-for-bit.
    {
        let (rows, cols, out_cols) = (128u64, 128u64, 128u64);
        let mut m = Maker::new(207333);
        let xs = m.param(Element::Bf16, &[2, rows, cols]);
        let sc = m.param(Element::F32, &[cols]);
        let ws = m.param(Element::Bf16, &[2, cols, out_cols]);

        let fx_proto = m.value(Element::Bf16, &[rows, cols]);
        let fw_proto = m.value(Element::Bf16, &[cols, out_cols]);
        let fwd_comp = row_norm_fwd_composite(&mut m, (rows, cols), fx_proto, sc, false);
        let gemm_comp = projection(&mut m, fx_proto, fw_proto, rows, out_cols);

        let z0 = m.splat(0, Element::S32, &[], 0);
        let init_out = m.splat(0, Element::Bf16, &[rows, out_cols], 0);
        let init_msq = m.splat(0, Element::F32, &[rows], 0);
        let inits = [z0, init_out, init_out, init_msq, init_msq];
        let cond = m.body(&inits);
        let [ci, ..] = m.program.bodies[cond].args[..] else { unreachable!() };
        let lim = m.splat(cond, Element::S32, &[], 2);
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];

        let turn = m.body(&inits);
        let [ti, _, tcur, _, tcur_msq] = m.program.bodies[turn].args[..] else { unreachable!() };
        let zero = m.splat(turn, Element::S32, &[], 0);
        let sl = m.op(turn, Op::DynamicSlice, &[xs, ti, zero, zero], (Element::Bf16, &[1, rows, cols]));
        let x2 = m.op(turn, Op::Reshape, &[sl], (Element::Bf16, &[rows, cols]));
        let wsl = m.op(turn, Op::DynamicSlice, &[ws, ti, zero, zero], (Element::Bf16, &[1, cols, out_cols]));
        let w2 = m.op(turn, Op::Reshape, &[wsl], (Element::Bf16, &[cols, out_cols]));
        let ny = m.value(Element::Bf16, &[rows, cols]);
        let nmsq = m.value(Element::F32, &[rows]);
        m.node(turn, Op::Composite(fwd_comp), &[x2, sc], vec![ny, nmsq]);
        let g_out = m.op(turn, Op::Composite(gemm_comp), &[ny, w2], (Element::Bf16, &[rows, out_cols]));
        let one = m.splat(turn, Element::S32, &[], 1);
        let ni = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![ni, tcur, g_out, tcur_msq, nmsq];

        let wi = m.value(Element::S32, &[]);
        let wprev = m.value(Element::Bf16, &[rows, out_cols]);
        let wcur = m.value(Element::Bf16, &[rows, out_cols]);
        let wprev_m = m.value(Element::F32, &[rows]);
        let wcur_m = m.value(Element::F32, &[rows]);
        m.node(0, Op::While { condition: cond, body: turn }, &inits, vec![wi, wprev, wcur, wprev_m, wcur_m]);

        let orig = m.returns(&[wprev, wcur, wprev_m, wcur_m]);
        let dev = compile(orig.clone(), &Options::default(), &b300_1)
            .expect("unrolled shared row_norm_fwd + gemm compiles");
        dev.program.clone().checked().expect("recognized program must stay well-typed");
        assert_eq!(
            count(&dev.steps, &|s| matches!(s.action, Action::Loop { .. })),
            0,
            "outer While(2) must unroll so both row_norm_fwd calls share one fallback function"
        );
        let split_gemms = dev
            .program
            .body_of(dev.program.main)
            .nodes
            .iter()
            .filter(|n| n.operands.len() == 4 && matches!(&n.op, Op::Composite(c) if c.name == "rime.gemm"))
            .count();
        assert_eq!(split_gemms, 2, "both unrolled row_norm_fwd + gemm pairs must split cleanly");
        let before = compile(orig, &Options::default(), &Target::default()).unwrap();
        let after = compile(dev.program, &Options::default(), &Target::default()).unwrap();
        let inputs = vec![before.inputs.iter().map(|&i| m.random.tensor(&before.tensors[i].shape)).collect()];
        let after_out = run(&after, &inputs);
        assert_eq!(after_out, run(&before, &inputs), "spliced unrolled row_norm_fwd definitions must match Host");
        assert_ne!(after_out[0][0], after_out[0][1], "turn 0 and turn 1 outputs must stay distinct");
        assert_ne!(after_out[0][2], after_out[0][3], "turn 0 and turn 1 saved msq must stay distinct");
    }

    // 12. Stage 6 stack-elision & DUS-bank forwarding waterfall:
    //     (a) Rolled `While(4)` scan with an `Op::Barrier` on its `DynamicUpdateSlice` inside the
    //         loop body elides the full-bank `Action::Zero` seed via `stacks::barrier_forward`.
    //     (b) Unrolled 3-layer DUS bank separated by unrelated `Op::Barrier`s -> `Op::Reverse` ->
    //         prefix-preserving `Op::Reshape` -> 3 computed-constant `DynamicSlice`s forwards all
    //         slices directly to per-layer tensors with zero `[3, ...]` bank surviving.
    //     (c) `Op::Barrier`-fenced full-coverage DUS bank decomposes into per-slice barrier
    //         operands preserving full fence ordering, checkpoint labels, and zero `[3, ...]` bank,
    //         while negative controls (partial multi-slice read, zero-sized slice, order-dependent
    //         seed) preserve exact semantics without dangling values.
    {
        // (a) Rolled While(4) with DUS -> Op::Barrier inside body.
        let mut m = Maker::new(207401);
        let x = m.param(Element::F32, &[16, 16]);
        let z0 = m.splat(0, Element::S32, &[], 0);
        let bank0 = m.splat(0, Element::F32, &[4, 16, 16], 0);
        let cond = m.body(&[z0, bank0]);
        let [ci, _] = m.program.bodies[cond].args[..] else { unreachable!() };
        let lim = m.splat(cond, Element::S32, &[], 4);
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];
        let turn = m.body(&[z0, bank0]);
        let [ti, tbank] = m.program.bodies[turn].args[..] else { unreachable!() };
        let zero = m.splat(turn, Element::S32, &[], 0);
        let ti_f = m.op(turn, Op::Convert, &[ti], (Element::F32, &[]));
        let ti_b = m.op(turn, Op::Broadcast { dims: Vec::new() }, &[ti_f], (Element::F32, &[16, 16]));
        let row = m.op(turn, Op::Binary(Binary::Add), &[x, ti_b], (Element::F32, &[16, 16]));
        let row3 = m.op(turn, Op::Reshape, &[row], (Element::F32, &[1, 16, 16]));
        let upd = m.op(turn, Op::DynamicUpdateSlice, &[tbank, row3, ti, zero, zero], (Element::F32, &[4, 16, 16]));
        let upd_bar = m.value(Element::F32, &[4, 16, 16]);
        m.node(turn, Op::Barrier, &[upd], vec![upd_bar]);
        let one = m.splat(turn, Element::S32, &[], 1);
        let ni = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn].results = vec![ni, upd_bar];
        let wi = m.value(Element::S32, &[]);
        let wbank = m.value(Element::F32, &[4, 16, 16]);
        m.node(0, Op::While { condition: cond, body: turn }, &[z0, bank0], vec![wi, wbank]);
        let out = m.op(0, Op::Unary(Unary::Negate), &[wbank], (Element::F32, &[4, 16, 16]));
        let prog = m.returns(&[out]);
        let (dev, found, want) = both(&prog, &mut m.random);
        assert_eq!(found, want, "rolled While with Barrier on DUS must match Host");
        assert_eq!(
            count(&dev.steps, &|s| matches!(s.action, Action::Zero)),
            0,
            "full-coverage rolled While DUS with Barrier must elide its Action::Zero seed"
        );
    }
    {
        // (b) Unrolled 3-layer DUS bank across unrelated barriers + Reverse + prefix-Reshape +
        //     computed-constant DynamicSlice.
        let mut m = Maker::new(207402);
        let a0 = m.param(Element::F32, &[2, 16, 16]);
        let a1 = m.param(Element::F32, &[2, 16, 16]);
        let a2 = m.param(Element::F32, &[2, 16, 16]);
        let aux = m.param(Element::F32, &[16]);
        let z0 = m.splat(0, Element::S32, &[], 0);
        let c1 = m.splat(0, Element::S32, &[], 1);
        let c2 = m.splat(0, Element::S32, &[], 2);
        let bank0 = m.splat(0, Element::F32, &[3, 2, 16, 16], 0);
        let r0 = m.op(0, Op::Reshape, &[a0], (Element::F32, &[1, 2, 16, 16]));
        let b1 = m.op(0, Op::DynamicUpdateSlice, &[bank0, r0, z0, z0, z0, z0], (Element::F32, &[3, 2, 16, 16]));
        let aux_b1 = m.value(Element::F32, &[16]);
        m.node(0, Op::Barrier, &[aux], vec![aux_b1]);
        let r1 = m.op(0, Op::Reshape, &[a1], (Element::F32, &[1, 2, 16, 16]));
        let b2 = m.op(0, Op::DynamicUpdateSlice, &[b1, r1, c1, z0, z0, z0], (Element::F32, &[3, 2, 16, 16]));
        let aux_b2 = m.value(Element::F32, &[16]);
        m.node(0, Op::Barrier, &[aux_b1], vec![aux_b2]);
        let r2 = m.op(0, Op::Reshape, &[a2], (Element::F32, &[1, 2, 16, 16]));
        let b3 = m.op(0, Op::DynamicUpdateSlice, &[b2, r2, c2, z0, z0, z0], (Element::F32, &[3, 2, 16, 16]));
        let rev = m.op(0, Op::Reverse { dims: vec![0] }, &[b3], (Element::F32, &[3, 2, 16, 16]));
        let flat = m.op(0, Op::Reshape, &[rev], (Element::F32, &[3, 32, 16]));
        // Computed constant indices including `select(i < 0, i + 3, i)` negative-index
        // normalization (exercising Pred pre-folding in `simplify`) across an unrelated barrier.
        let c3 = m.splat(0, Element::S32, &[], 3);
        let neg2 = m.splat(0, Element::S32, &[], -2);
        let is_neg = m.op(0, Op::Compare(Compare::Lt), &[neg2, z0], (Element::Pred, &[]));
        let wrapped = m.op(0, Op::Binary(Binary::Add), &[neg2, c3], (Element::S32, &[]));
        let i0 = m.op(0, Op::Binary(Binary::Subtract), &[c2, c2], (Element::S32, &[]));
        let i1 = m.op(0, Op::Select, &[is_neg, wrapped, neg2], (Element::S32, &[]));
        let i2 = m.op(0, Op::Binary(Binary::Subtract), &[c2, z0], (Element::S32, &[]));
        let s0 = m.op(0, Op::DynamicSlice, &[flat, i0, z0, z0], (Element::F32, &[1, 32, 16]));
        let aux_b3 = m.value(Element::F32, &[16]);
        m.node(0, Op::Barrier, &[aux_b2], vec![aux_b3]);
        let s1 = m.op(0, Op::DynamicSlice, &[flat, i1, z0, z0], (Element::F32, &[1, 32, 16]));
        let s2 = m.op(0, Op::DynamicSlice, &[flat, i2, z0, z0], (Element::F32, &[1, 32, 16]));
        // Return the ordered layers directly (not a commutative sum) so any wrong reversal or
        // permutation immediately fails parity against Host.
        let prog = m.returns(&[s0, s1, s2, aux_b3]);
        let (dev, found, want) = both(&prog, &mut m.random);
        assert_eq!(found, want, "DUS -> Reverse -> prefix-Reshape -> DynamicSlice must match Host");
        assert_ne!(found[0][0], found[0][1], "ordered slice 0 (a2) and slice 1 (a1) must differ");
        assert_ne!(found[0][1], found[0][2], "ordered slice 1 (a1) and slice 2 (a0) must differ");
        assert!(
            !dev.tensors.iter().any(|t| t.shape.dims.first() == Some(&3)),
            "monolithic 3-layer DUS/Reverse/Reshape bank must be completely eliminated"
        );
    }
    {
        // (c) Op::Barrier-fenced full-coverage DUS bank decomposition + checkpoint Origin label
        //     retention, plus negative controls (partial multi-slice, zero-sized slice, ordered seed).
        let mut m = Maker::new(207403);
        let a0 = m.param(Element::F32, &[16, 16]);
        let a1 = m.param(Element::F32, &[16, 16]);
        let a2 = m.param(Element::F32, &[16, 16]);
        let z = m.param(Element::F32, &[16, 16]);
        let z0 = m.splat(0, Element::S32, &[], 0);
        let c1 = m.splat(0, Element::S32, &[], 1);
        let c2 = m.splat(0, Element::S32, &[], 2);
        let bank0 = m.splat(0, Element::F32, &[3, 16, 16], 0);
        let p0 = m.op(0, Op::Unary(Unary::Negate), &[a0], (Element::F32, &[16, 16]));
        let p1 = m.op(0, Op::Unary(Unary::Negate), &[a1], (Element::F32, &[16, 16]));
        let p2 = m.op(0, Op::Unary(Unary::Negate), &[a2], (Element::F32, &[16, 16]));
        let r0 = m.op(0, Op::Reshape, &[p0], (Element::F32, &[1, 16, 16]));
        let r1 = m.op(0, Op::Reshape, &[p1], (Element::F32, &[1, 16, 16]));
        let r2 = m.op(0, Op::Reshape, &[p2], (Element::F32, &[1, 16, 16]));
        let b1 = m.op(0, Op::DynamicUpdateSlice, &[bank0, r0, z0, z0, z0], (Element::F32, &[3, 16, 16]));
        let b2 = m.op(0, Op::DynamicUpdateSlice, &[b1, r1, c1, z0, z0], (Element::F32, &[3, 16, 16]));
        let b3 = m.op(0, Op::DynamicUpdateSlice, &[b2, r2, c2, z0, z0], (Element::F32, &[3, 16, 16]));
        let ez = m.op(0, Op::Unary(Unary::Exp), &[z], (Element::F32, &[16, 16]));
        let b3_bar = m.value(Element::F32, &[3, 16, 16]);
        let ez_bar = m.value(Element::F32, &[16, 16]);
        m.node(0, Op::Barrier, &[b3, ez], vec![b3_bar, ez_bar]);
        m.program.origins.insert(
            b3_bar,
            crate::program::Origin { names: vec!["scan_stack".into()], ..Default::default() },
        );
        let rev = m.op(0, Op::Reverse { dims: vec![0] }, &[b3_bar], (Element::F32, &[3, 16, 16]));
        let s0 = m.op(0, Op::DynamicSlice, &[rev, z0, z0, z0], (Element::F32, &[1, 16, 16]));
        let s1 = m.op(0, Op::DynamicSlice, &[rev, c1, z0, z0], (Element::F32, &[1, 16, 16]));
        let s2 = m.op(0, Op::DynamicSlice, &[rev, c2, z0, z0], (Element::F32, &[1, 16, 16]));
        // Return the ordered post-barrier slices directly to verify exact reversed order.
        let prog = m.returns(&[s0, s1, s2, ez_bar]);
        let (dev, found, want) = both(&prog, &mut m.random);
        assert_eq!(
            &found[0][..3],
            &want[0][..3],
            "decomposed Op::Barrier full-coverage DUS bank slices must match Host"
        );
        near(&found, &want, &dev);
        assert_ne!(found[0][0], found[0][1], "decomposed reversed slice 0 and slice 1 must differ");
        assert_ne!(found[0][1], found[0][2], "decomposed reversed slice 1 and slice 2 must differ");
        assert!(
            !dev.tensors.iter().any(|t| t.shape.dims.first() == Some(&3)),
            "fenced full-coverage 3-layer bank must decompose across Op::Barrier"
        );
        let live_nodes = &dev.program.body_of(dev.program.main).nodes;
        let bar_node = live_nodes
            .iter()
            .find(|n| matches!(n.op, Op::Barrier))
            .expect("live main must retain Op::Barrier after bank decomposition");
        assert_eq!(
            (bar_node.operands.len(), bar_node.results.len()),
            (4, 4),
            "decomposed Op::Barrier must fence all 3 slices plus ez (4 operands/results)"
        );
        let slice_results: Vec<Value> = bar_node
            .results
            .iter()
            .copied()
            .filter(|&v| dev.program.values[v].dims == [1, 16, 16])
            .collect();
        assert_eq!(slice_results.len(), 3, "live Op::Barrier must expose all 3 decomposed slice outputs");
        for &v in &slice_results {
            assert!(
                dev.program
                    .origins
                    .get(&v)
                    .is_some_and(|o| o.names.iter().any(|n| n == "scan_stack")),
                "live decomposed barrier slice {v} must carry transferred checkpoint label"
            );
        }
        // Each decomposed slice operand must still originate from a live pre-barrier producer.
        let bar_pos = live_nodes.iter().position(|n| matches!(n.op, Op::Barrier)).unwrap();
        let pre_defs: HashSet<Value> = live_nodes[..bar_pos].iter().flat_map(|n| &n.results).copied().collect();
        assert!(
            bar_node.operands.iter().all(|op| pre_defs.contains(op)),
            "every decomposed Op::Barrier operand must be defined strictly before the barrier"
        );

        // Negative controls: partial multi-slice read (`[2, 16, 16]`), zero-sized slice (`[0, 16, 16]`),
        // and barrier-ordered seed must stay sound without decomposing or dangling.
        for neg_kind in 0u8..3 {
            let mut mn = Maker::new(207410 + u64::from(neg_kind));
            let u0 = mn.param(Element::F32, &[1, 16, 16]);
            let u1 = mn.param(Element::F32, &[1, 16, 16]);
            let zz = mn.splat(0, Element::S32, &[], 0);
            let o1 = mn.splat(0, Element::S32, &[], 1);
            let raw_seed = mn.splat(0, Element::F32, &[2, 16, 16], 0);
            let seed = if neg_kind == 2 {
                let s_bar = mn.value(Element::F32, &[2, 16, 16]);
                mn.node(0, Op::Barrier, &[raw_seed], vec![s_bar]);
                s_bar
            } else {
                raw_seed
            };
            let d1 = mn.op(0, Op::DynamicUpdateSlice, &[seed, u0, zz, zz, zz], (Element::F32, &[2, 16, 16]));
            let d2 = mn.op(0, Op::DynamicUpdateSlice, &[d1, u1, o1, zz, zz], (Element::F32, &[2, 16, 16]));
            let d2_bar = mn.value(Element::F32, &[2, 16, 16]);
            mn.node(0, Op::Barrier, &[d2], vec![d2_bar]);
            let out = match neg_kind {
                0 => mn.op(
                    0,
                    Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] },
                    &[d2_bar],
                    (Element::F32, &[2, 16, 16]),
                ),
                1 => mn.op(
                    0,
                    Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] },
                    &[d2_bar],
                    (Element::F32, &[0, 16, 16]),
                ),
                _ => mn.op(
                    0,
                    Op::Slice { start: vec![1, 0, 0], stride: vec![1, 1, 1] },
                    &[d2_bar],
                    (Element::F32, &[1, 16, 16]),
                ),
            };
            let (dev_n, found_n, want_n) = both(&mn.returns(&[out]), &mut mn.random);
            dev_n.program.clone().checked().expect("negative barrier bank control must stay well-typed");
            assert_eq!(found_n, want_n, "neg_kind={neg_kind} must match Host");
        }
    }
    {
        // (d) Multi-launch `Doing::Kernel` (2-launch split-K `rime.gemm` writing scratch + merge
        //     into `results[0]` with zero `cleared_results`) writing directly into `within` slice
        //     views of a returned 2-slice DUS bank: 0 `Action::Zero`, 0 DUS copy loops.
        let mut m = Maker::new(207420);
        let a0 = m.param(Element::Bf16, &[128, 512]);
        let a1 = m.param(Element::Bf16, &[128, 512]);
        let w = m.param(Element::Bf16, &[128, 512]);
        let gemm_fn = push_gemm_dot_fn(&mut m, 128, 128, 512);
        let split_gemm = |m: &mut Maker, a: Value| {
            m.op(
                0,
                Op::Composite(crate::program::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), crate::program::Setting::Text("nk".into())),
                        ("output_dtype".into(), crate::program::Setting::Text("bf16".into())),
                        ("requested_splits".into(), crate::program::Setting::Integer(2)),
                    ],
                    function: gemm_fn,
                }),
                &[a, w],
                (Element::Bf16, &[128, 128]),
            )
        };
        let p0 = split_gemm(&mut m, a0);
        let p1 = split_gemm(&mut m, a1);
        let r0 = m.op(0, Op::Reshape, &[p0], (Element::Bf16, &[1, 128, 128]));
        let r1 = m.op(0, Op::Reshape, &[p1], (Element::Bf16, &[1, 128, 128]));
        let z0 = m.splat(0, Element::S32, &[], 0);
        let c1 = m.splat(0, Element::S32, &[], 1);
        let bank0 = m.splat(0, Element::Bf16, &[2, 128, 128], 0);
        let b1 = m.op(0, Op::DynamicUpdateSlice, &[bank0, r0, z0, z0, z0], (Element::Bf16, &[2, 128, 128]));
        let b2 = m.op(0, Op::DynamicUpdateSlice, &[b1, r1, c1, z0, z0], (Element::Bf16, &[2, 128, 128]));
        let prog = m.returns(&[b2]);
        let dev = compile(prog.clone(), &Options::default(), &b300_1)
            .expect("multi-launch split-K rime.gemm direct bank compiles");
        let host = compile(prog, &Options::default(), &Target::default()).expect("host compiles");
        let gemms: Vec<&Step> = dev
            .steps
            .iter()
            .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm"))
            .collect();
        assert_eq!(gemms.len(), 2, "expected 2 split-K rime.gemm launches");
        assert!(
            gemms.iter().all(|s| matches!(&s.action, Action::Launch(k) if k.launches.len() == 2)),
            "split-K bf16 rime.gemm must exercise the 2-launch (split + merge) kernel path"
        );
        let out_tensor = dev.outputs[0];
        let mut slice_offsets: Vec<u64> = gemms
            .iter()
            .map(|s| {
                let (root, off) = dev.tensors[s.writes[0]]
                    .within
                    .expect("split-K rime.gemm must write directly into a within view of output bank");
                assert_eq!(root, out_tensor);
                off
            })
            .collect();
        slice_offsets.sort_unstable();
        assert_eq!(
            slice_offsets,
            vec![0, 128 * 128 * 2],
            "split-K rime.gemm direct bank views must land at distinct slice offsets [0, 32768]"
        );
        assert_eq!(
            count(&dev.steps, &|s| matches!(s.action, Action::Zero)),
            0,
            "direct 2-launch split-K bank assembly must elide Action::Zero seed"
        );
        assert_eq!(
            count(&dev.steps, &|s| matches!(&s.action, Action::Launch(k) if k.name == "loops")),
            0,
            "direct 2-launch split-K bank assembly must emit zero DUS copy loops"
        );
        // Verify numerical data at both slices (distinct non-zero rows in a0 vs a1) against Host.
        let bf16_fill = |val: f64, elems: usize| -> Vec<u8> {
            let mut b = [0u8; 2];
            Number::Float(val).write(Element::Bf16, &mut b);
            b.repeat(elems)
        };
        let inputs = vec![vec![
            bf16_fill(0.25, 128 * 512),
            bf16_fill(0.5, 128 * 512),
            bf16_fill(0.125, 128 * 512),
        ]];
        let found = run(&dev, &inputs);
        let want = run(&host, &inputs);
        assert_eq!(found, want, "direct 2-launch split-K bank assembly must match Host");
        let half = 128 * 128 * 2;
        assert_ne!(
            found[0][0][..half], found[0][0][half..],
            "bank slice 0 and slice 1 must contain distinct GEMM results"
        );
    }

    // 13. Widening `Op::Convert(bf16 -> f32)` inlines into `loops` consumers even when a
    //     tensor-core kernel forces the `f32` tensor to materialize, strictly when the narrow
    //     `bf16` source is already live at or past that `loops` consumer (zero lifetime extension;
    //     negative control leaves the `loops` consumer on `f32` when `bf16` dies at the convert).
    for keep_bf16_live in [true, false] {
        let mut m = Maker::new(207430 + u64::from(keep_bf16_live));
        let x_in = m.param(Element::Bf16, &[128, 128]);
        let w_f32 = m.param(Element::F32, &[128, 128]);
        let x_bf16 = m.op(0, Op::Unary(Unary::Sine), &[x_in], (Element::Bf16, &[128, 128]));
        let x_bar = m.value(Element::Bf16, &[128, 128]);
        m.node(0, Op::Barrier, &[x_bf16], vec![x_bar]);
        let x_f32 = m.op(0, Op::Convert, &[x_bar], (Element::F32, &[128, 128]));
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], tf32: true, ..Dot::default() };
        let prod = m.op(0, Op::Dot(dot), &[x_f32, w_f32], (Element::F32, &[128, 128]));
        let prod_bar = m.value(Element::F32, &[128, 128]);
        m.node(0, Op::Barrier, &[prod], vec![prod_bar]);
        let sq = m.op(0, Op::Binary(Binary::Multiply), &[x_f32, x_f32], (Element::F32, &[128, 128]));
        let zero = m.splat(0, Element::F32, &[], 0);
        let add = m.body(&[zero, zero]);
        let [ra, rb] = m.program.bodies[add].args[..] else { unreachable!() };
        let rsum = m.op(add, Op::Binary(Binary::Add), &[ra, rb], (Element::F32, &[]));
        m.program.bodies[add].results = vec![rsum];
        let red = m.op(0, Op::Reduce { dims: vec![1], body: add }, &[sq, zero], (Element::F32, &[128]));
        let red_bar = m.value(Element::F32, &[128]);
        m.node(0, Op::Barrier, &[red], vec![red_bar]);
        let prog = if keep_bf16_live {
            let x_late = m.op(0, Op::Unary(Unary::Abs), &[x_bar], (Element::Bf16, &[128, 128]));
            m.returns(&[prod_bar, red_bar, x_late])
        } else {
            m.returns(&[prod_bar, red_bar])
        };
        let (dev, found, want) = both(&prog, &mut m.random);
        near(&found, &want, &dev);
        let gemm_step = dev
            .steps
            .iter()
            .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm"))
            .expect("expected TF32 rime.gemm requiring materialized f32 convert");
        let wide_tensor = *gemm_step
            .reads
            .iter()
            .find(|&&r| {
                dev.tensors[r].in_workspace
                    && dev.tensors[r].shape == Shape { element: Element::F32, dims: vec![128, 128] }
            })
            .expect("rime.gemm must read materialized f32 workspace convert");
        let red_step = dev
            .steps
            .iter()
            .find(|s| {
                matches!(&s.action, Action::Launch(k) if k.name == "loops")
                    && s.writes.iter().any(|&w| dev.tensors[w].shape.dims == [128])
            })
            .expect("expected loops step writing [128] reduction");
        let reads_bf16 = red_step
            .reads
            .iter()
            .any(|&r| dev.tensors[r].shape == Shape { element: Element::Bf16, dims: vec![128, 128] });
        let reads_f32 = red_step.reads.contains(&wide_tensor);
        if keep_bf16_live {
            assert!(
                reads_bf16 && !reads_f32,
                "live bf16 source must inline widening Convert into loops consumer (reads={:?})",
                red_step.reads.iter().map(|&r| &dev.tensors[r].shape).collect::<Vec<_>>()
            );
            let wide_readers = dev
                .steps
                .iter()
                .filter(|s| !matches!(s.action, Action::Barrier) && s.reads.contains(&wide_tensor))
                .count();
            assert_eq!(wide_readers, 1, "materialized f32 convert must only be read by rime.gemm");
        } else {
            assert!(
                reads_f32 && !reads_bf16,
                "dead bf16 source must not extend lifetime into loops consumer (reads={:?})",
                red_step.reads.iter().map(|&r| &dev.tensors[r].shape).collect::<Vec<_>>()
            );
        }
    }
    {
        // (13c) Donated shifted DUS reading the widened `f32` conversion back into donated `x`
        //       must NOT inline `Convert(x)` into its own update (which would fail `can_update`,
        //       drop the donor alias, and emit a whole-bank copy).
        let mut m = Maker::new(207435);
        let x = m.param(Element::Bf16, &[128, 128]);
        let w_f32 = m.param(Element::F32, &[128, 128]);
        let wide = m.op(0, Op::Convert, &[x], (Element::F32, &[128, 128]));
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], tf32: true, ..Dot::default() };
        let prod = m.op(0, Op::Dot(dot), &[wide, w_f32], (Element::F32, &[128, 128]));
        let shifted = m.op(
            0,
            Op::Slice { start: vec![1, 0], stride: vec![1, 1] },
            &[wide],
            (Element::F32, &[64, 128]),
        );
        let narrowed = m.op(0, Op::Convert, &[shifted], (Element::Bf16, &[64, 128]));
        let z0 = m.splat(0, Element::S32, &[], 0);
        let x_updated = m.op(0, Op::DynamicUpdateSlice, &[x, narrowed, z0, z0], (Element::Bf16, &[128, 128]));
        let mut prog = m.returns(&[x_updated, prod]);
        let main_idx = prog.main;
        prog.functions[main_idx].params[0].alias = Some(0);
        let (dev, found, want) = both(&prog, &mut m.random);
        near(&found, &want, &dev);
        assert_eq!(dev.aliases[0], Some(0), "donated shifted DUS must keep in-place alias on x");
        assert_eq!(
            count(&dev.steps, &|s| matches!(s.action, Action::Copy)),
            0,
            "donated shifted DUS reading materialized f32 convert must emit zero whole-bank copies"
        );
    }

    // 14. (a) `Concatenate` bank forwarding across unrelated `Op::Barrier`s (unrolled layer weight
    //         stack) + `Op::Barrier`-fenced full-coverage dim-0 `Concatenate` decomposition, plus
    //         negative control with an order-dependent empty operand.
    {
        let mut m = Maker::new(207440);
        let a0 = m.param(Element::F32, &[1, 16, 16]);
        let a1 = m.param(Element::F32, &[1, 16, 16]);
        let a2 = m.param(Element::F32, &[1, 16, 16]);
        let aux = m.param(Element::F32, &[16]);
        let z0 = m.splat(0, Element::S32, &[], 0);
        let c1 = m.splat(0, Element::S32, &[], 1);
        let c2 = m.splat(0, Element::S32, &[], 2);
        let cat = m.op(0, Op::Concatenate { dim: 0 }, &[a0, a1, a2], (Element::F32, &[3, 16, 16]));
        let s0 = m.op(0, Op::DynamicSlice, &[cat, z0, z0, z0], (Element::F32, &[1, 16, 16]));
        let aux_b1 = m.value(Element::F32, &[16]);
        m.node(0, Op::Barrier, &[aux], vec![aux_b1]);
        let s1 = m.op(0, Op::DynamicSlice, &[cat, c1, z0, z0], (Element::F32, &[1, 16, 16]));
        let aux_b2 = m.value(Element::F32, &[16]);
        m.node(0, Op::Barrier, &[aux_b1], vec![aux_b2]);
        let s2 = m.op(0, Op::DynamicSlice, &[cat, c2, z0, z0], (Element::F32, &[1, 16, 16]));
        // Second concat bank directly fenced by `Op::Barrier`, including a nested pre-barrier
        // alias (`p0 -> p0_bar -> fcat -> fcat_bar -> f0`) so label propagation must follow
        // `views.same` all the way to the canonical producer root in `plan::of`.
        let p0 = m.op(0, Op::Unary(Unary::Negate), &[a0], (Element::F32, &[1, 16, 16]));
        let p0_bar = m.value(Element::F32, &[1, 16, 16]);
        m.node(0, Op::Barrier, &[p0], vec![p0_bar]);
        let p1 = m.op(0, Op::Unary(Unary::Negate), &[a1], (Element::F32, &[1, 16, 16]));
        let fcat = m.op(0, Op::Concatenate { dim: 0 }, &[p0_bar, p1], (Element::F32, &[2, 16, 16]));
        m.program.origins.insert(
            fcat,
            crate::program::Origin { names: vec!["concat_own".into()], ..Default::default() },
        );
        let fcat_bar = m.value(Element::F32, &[2, 16, 16]);
        m.node(0, Op::Barrier, &[fcat], vec![fcat_bar]);
        m.program.origins.insert(
            fcat_bar,
            crate::program::Origin { names: vec!["concat_bank".into()], ..Default::default() },
        );
        let f0 = m.op(0, Op::DynamicSlice, &[fcat_bar, z0, z0, z0], (Element::F32, &[1, 16, 16]));
        let f1 = m.op(0, Op::DynamicSlice, &[fcat_bar, c1, z0, z0], (Element::F32, &[1, 16, 16]));
        let prog = m.returns(&[s0, s1, s2, f0, f1, aux_b2]);
        let (dev, found, want) = both(&prog, &mut m.random);
        assert_eq!(found, want, "Concatenate bank forwarding across barriers must match Host");
        assert!(
            !dev.tensors.iter().any(|t| matches!(t.shape.dims.first(), Some(&2 | &3))),
            "monolithic Concatenate banks must be completely eliminated across barriers"
        );
        assert_eq!(dev.workspace, 0, "eliminated Concatenate banks must allocate 0 workspace");
        let plan = crate::plan::of(&dev);
        for out_idx in [3usize, 4] {
            let names = &plan.tensors[dev.outputs[out_idx]].origin.names;
            assert!(
                names.iter().any(|n| n == "concat_own") && names.iter().any(|n| n == "concat_bank"),
                "placed output {out_idx} must carry both eliminated concat and barrier labels, got {names:?}"
            );
        }
        // Negative control: order-dependent empty `[0, 16, 16]` operand inside a barrier-fenced
        // Concatenate must not be dropped during barrier decomposition.
        let mut mn = Maker::new(207441);
        let u0 = mn.param(Element::F32, &[1, 16, 16]);
        let u1 = mn.param(Element::F32, &[1, 16, 16]);
        let empty = mn.splat(0, Element::F32, &[0, 16, 16], 0);
        let empty_bar = mn.value(Element::F32, &[0, 16, 16]);
        mn.node(0, Op::Barrier, &[empty], vec![empty_bar]);
        let cat_e = mn.op(0, Op::Concatenate { dim: 0 }, &[u0, empty_bar, u1], (Element::F32, &[2, 16, 16]));
        let cat_e_bar = mn.value(Element::F32, &[2, 16, 16]);
        mn.node(0, Op::Barrier, &[cat_e], vec![cat_e_bar]);
        let zz = mn.splat(0, Element::S32, &[], 0);
        let o1 = mn.splat(0, Element::S32, &[], 1);
        let e0 = mn.op(0, Op::DynamicSlice, &[cat_e_bar, zz, zz, zz], (Element::F32, &[1, 16, 16]));
        let e1 = mn.op(0, Op::DynamicSlice, &[cat_e_bar, o1, zz, zz], (Element::F32, &[1, 16, 16]));
        let (dev_e, found_e, want_e) = both(&mn.returns(&[e0, e1]), &mut mn.random);
        dev_e.program.clone().checked().expect("negative concat barrier control stays well-typed");
        assert_eq!(found_e, want_e, "order-dependent empty concat operand control must match Host");
        assert!(
            dev_e.tensors.iter().any(|t| t.shape.dims == [2, 16, 16]),
            "order-dependent empty concat operand must prevent barrier bank decomposition"
        );
    }
    // (b) Non-expanding light `Op::Gather` over padded `bf16 -> f32` `Concatenate(2)` feeding both
    //     a scaled `bf16` cast and a row `reduce_sum` (MoE backward pattern) fuses into both
    //     consumers with zero materialized `f32` gather buffer, while an expanding consumer stays
    //     materialized.
    {
        let mut m = Maker::new(207445);
        let x_bf16 = m.param(Element::Bf16, &[64, 128]);
        let act_bf16 = m.param(Element::Bf16, &[70, 128]);
        let weights = m.param(Element::F32, &[70]);
        let raw_idx = m.param(Element::S32, &[70]);
        let x_f32 = m.op(0, Op::Convert, &[x_bf16], (Element::F32, &[64, 128]));
        let pad_zero = m.splat(0, Element::F32, &[1, 128], 0);
        let padded = m.op(0, Op::Concatenate { dim: 0 }, &[x_f32, pad_zero], (Element::F32, &[65, 128]));
        let c65 = m.splat(0, Element::S32, &[70], 65);
        let z0 = m.splat(0, Element::S32, &[70], 0);
        let is_neg = m.op(0, Op::Compare(Compare::Lt), &[raw_idx, z0], (Element::Pred, &[70]));
        let wrapped = m.op(0, Op::Binary(Binary::Add), &[raw_idx, c65], (Element::S32, &[70]));
        let idx = m.op(0, Op::Select, &[is_neg, wrapped, raw_idx], (Element::S32, &[70]));
        let idx2d = m.op(0, Op::Broadcast { dims: vec![0] }, &[idx], (Element::S32, &[70, 1]));
        let gather = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(1), size: 128 },
            ],
            starts: vec![Some(0)],
        };
        let gathered = m.op(0, Op::Gather(gather), &[padded, idx2d], (Element::F32, &[70, 128]));
        let w2d = m.op(0, Op::Broadcast { dims: vec![0] }, &[weights], (Element::F32, &[70, 128]));
        let scaled = m.op(0, Op::Binary(Binary::Multiply), &[gathered, w2d], (Element::F32, &[70, 128]));
        let out_bf16 = m.op(0, Op::Convert, &[scaled], (Element::Bf16, &[70, 128]));
        let act_f32 = m.op(0, Op::Convert, &[act_bf16], (Element::F32, &[70, 128]));
        let prod = m.op(0, Op::Binary(Binary::Multiply), &[act_f32, gathered], (Element::F32, &[70, 128]));
        let zero = m.splat(0, Element::F32, &[], 0);
        let add = m.body(&[zero, zero]);
        let [ra, rb] = m.program.bodies[add].args[..] else { unreachable!() };
        let rsum = m.op(add, Op::Binary(Binary::Add), &[ra, rb], (Element::F32, &[]));
        m.program.bodies[add].results = vec![rsum];
        let red = m.op(0, Op::Reduce { dims: vec![1], body: add }, &[prod, zero], (Element::F32, &[70]));
        let prog = m.returns(&[out_bf16, red]);
        let (dev, found, want) = both(&prog, &mut m.random);
        near(&found, &want, &dev);
        assert!(
            !dev.tensors.iter().any(|t| {
                t.in_workspace && t.shape == Shape { element: Element::F32, dims: vec![70, 128] }
            }),
            "non-expanding light Gather over padded bf16->f32 must fuse into both consumers with 0 f32 workspace"
        );
        assert_eq!(dev.workspace, 0, "fused dual-consumer MoE backward gather must allocate 0 workspace");

        // Negative control 1: non-bijective slice-and-broadcast of a [70, 128] Gather
        // (`Slice([0,0], [1,128]) -> Broadcast([70,128])`, same step count 70*128!) across 2
        // consumers must stay materialized rather than repeating the same indirect row read 70x.
        let mut me = Maker::new(207446);
        let table = me.param(Element::F32, &[64, 128]);
        let eidx = me.param(Element::S32, &[70]);
        let mat0 = me.param(Element::F32, &[70, 128]);
        let mat1 = me.param(Element::F32, &[70, 128]);
        let c64 = me.splat(0, Element::S32, &[70], 64);
        let ez0 = me.splat(0, Element::S32, &[70], 0);
        let eneg = me.op(0, Op::Compare(Compare::Lt), &[eidx, ez0], (Element::Pred, &[70]));
        let ewrap = me.op(0, Op::Binary(Binary::Add), &[eidx, c64], (Element::S32, &[70]));
        let epos = me.op(0, Op::Select, &[eneg, ewrap, eidx], (Element::S32, &[70]));
        let eidx2d = me.op(0, Op::Broadcast { dims: vec![0] }, &[epos], (Element::S32, &[70, 1]));
        let g2d = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(1), size: 128 },
            ],
            starts: vec![Some(0)],
        };
        let picked = me.op(0, Op::Gather(g2d.clone()), &[table, eidx2d], (Element::F32, &[70, 128]));
        let row0 = me.op(
            0,
            Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
            &[picked],
            (Element::F32, &[1, 128]),
        );
        let sq0 = me.op(0, Op::Reshape, &[row0], (Element::F32, &[128]));
        let bcast = me.op(0, Op::Broadcast { dims: vec![1] }, &[sq0], (Element::F32, &[70, 128]));
        let o0 = me.op(0, Op::Binary(Binary::Add), &[mat0, bcast], (Element::F32, &[70, 128]));
        let o1 = me.op(0, Op::Binary(Binary::Multiply), &[mat1, bcast], (Element::F32, &[70, 128]));
        let (dev_e, found_e, want_e) = both(&me.returns(&[o0, o1]), &mut me.random);
        near(&found_e, &want_e, &dev_e);
        assert!(
            dev_e.tensors.iter().any(|t| {
                t.in_workspace && t.shape == Shape { element: Element::F32, dims: vec![70, 128] }
            }),
            "slice+broadcast of [70, 128] Gather must stay materialized instead of repeating row 0 70x"
        );

        // Negative control 2: `Gather(x) -> Barrier(x)=b -> DUS(b)` followed by two consumers of
        // the gather must propagate `updated_in_frame` across `Op::Barrier` so `Gather` stays
        // materialized before the in-place update and `b`/`x` keeps its in-place update without copy.
        let mut mb = Maker::new(207447);
        let x_in = mb.param(Element::F32, &[64, 128]);
        let upd = mb.param(Element::F32, &[1, 128]);
        let bidx = mb.param(Element::S32, &[64]);
        let m0 = mb.param(Element::F32, &[64, 128]);
        let m1 = mb.param(Element::F32, &[64, 128]);
        let x = mb.op(0, Op::Unary(Unary::Negate), &[x_in], (Element::F32, &[64, 128]));
        let bc64 = mb.splat(0, Element::S32, &[64], 64);
        let bz0 = mb.splat(0, Element::S32, &[64], 0);
        let bneg = mb.op(0, Op::Compare(Compare::Lt), &[bidx, bz0], (Element::Pred, &[64]));
        let bwrap = mb.op(0, Op::Binary(Binary::Add), &[bidx, bc64], (Element::S32, &[64]));
        let bpos = mb.op(0, Op::Select, &[bneg, bwrap, bidx], (Element::S32, &[64]));
        let bidx2d = mb.op(0, Op::Broadcast { dims: vec![0] }, &[bpos], (Element::S32, &[64, 1]));
        let g = mb.op(0, Op::Gather(g2d), &[x, bidx2d], (Element::F32, &[64, 128]));
        let b = mb.value(Element::F32, &[64, 128]);
        mb.node(0, Op::Barrier, &[x], vec![b]);
        let sz0 = mb.splat(0, Element::S32, &[], 0);
        let x_upd = mb.op(0, Op::DynamicUpdateSlice, &[b, upd, sz0, sz0], (Element::F32, &[64, 128]));
        let c0 = mb.op(0, Op::Binary(Binary::Add), &[g, m0], (Element::F32, &[64, 128]));
        let c1 = mb.op(0, Op::Binary(Binary::Multiply), &[g, m1], (Element::F32, &[64, 128]));
        let (dev_b, found_b, want_b) = both(&mb.returns(&[x_upd, c0, c1]), &mut mb.random);
        near(&found_b, &want_b, &dev_b);
        assert_eq!(
            count(&dev_b.steps, &|s| matches!(s.action, Action::Copy)),
            0,
            "Barrier-aliased DUS after Gather must keep Gather materialized so DUS updates x in place"
        );
    }

    // 15. Linearized `apart::write_out` (lazy `same` resolution across nested counted loops) and
    //     `Placer::direct_parts` / `Assembly::elide` (multi-bank hoisted seeds + dependent banks).
    for mode in 0u8..3 {
        // (a) Outer 1-turn counted loop containing an inner 2-turn DUS stack-builder whose result
        //     becomes the outer loop's returned stack (`same` maps outer result -> inner result).
        //     mode 0: exclusively unpacked by static slices -> `resolve_same` unrolls inner loop.
        //     mode 1: outer result escapes in main results -> `parent_results` blocks unroll.
        //     mode 2: non-slice `Add` consumes outer result -> `remaining` blocks unroll.
        let mut m = Maker::new(207450 + u64::from(mode));
        let x0 = m.param(Element::F32, &[16, 16]);
        let bias = m.param(Element::F32, &[2, 16, 16]);
        let z0 = m.splat(0, Element::S32, &[], 0);
        let init_stk = m.splat(0, Element::F32, &[2, 16, 16], 0);
        let outer_cond = m.body(&[z0, x0, init_stk]);
        let oc_i = m.program.bodies[outer_cond].args[0];
        let oc_lim = m.splat(outer_cond, Element::S32, &[], 1);
        let oc_p = m.op(outer_cond, Op::Compare(Compare::Lt), &[oc_i, oc_lim], (Element::Pred, &[]));
        m.program.bodies[outer_cond].results = vec![oc_p];

        let outer_body = m.body(&[z0, x0, init_stk]);
        let [ob_i, ob_x, _ob_stk] = m.program.bodies[outer_body].args[..] else { unreachable!() };
        let ob_z = m.splat(outer_body, Element::S32, &[], 0);
        let ob_one = m.splat(outer_body, Element::S32, &[], 1);
        let ob_x_next = m.op(outer_body, Op::Unary(Unary::Negate), &[ob_x], (Element::F32, &[16, 16]));
        let ob_init = m.splat(outer_body, Element::F32, &[2, 16, 16], 0);
        let inner_cond = m.body(&[ob_z, ob_init]);
        let ic_j = m.program.bodies[inner_cond].args[0];
        let ic_lim = m.splat(inner_cond, Element::S32, &[], 2);
        let ic_p = m.op(inner_cond, Op::Compare(Compare::Lt), &[ic_j, ic_lim], (Element::Pred, &[]));
        m.program.bodies[inner_cond].results = vec![ic_p];

        let inner_body = m.body(&[ob_z, ob_init]);
        let [ib_j, ib_stk] = m.program.bodies[inner_body].args[..] else { unreachable!() };
        let ib_z = m.splat(inner_body, Element::S32, &[], 0);
        let ib_one = m.splat(inner_body, Element::S32, &[], 1);
        let j_f = m.op(inner_body, Op::Convert, &[ib_j], (Element::F32, &[]));
        let j_b = m.op(inner_body, Op::Broadcast { dims: vec![] }, &[j_f], (Element::F32, &[16, 16]));
        let row2d = m.op(inner_body, Op::Binary(Binary::Add), &[ob_x_next, j_b], (Element::F32, &[16, 16]));
        let row3d = m.op(inner_body, Op::Reshape, &[row2d], (Element::F32, &[1, 16, 16]));
        let stk_next = m.op(
            inner_body,
            Op::DynamicUpdateSlice,
            &[ib_stk, row3d, ib_j, ib_z, ib_z],
            (Element::F32, &[2, 16, 16]),
        );
        let j_next = m.op(inner_body, Op::Binary(Binary::Add), &[ib_j, ib_one], (Element::S32, &[]));
        m.program.bodies[inner_body].results = vec![j_next, stk_next];

        let ib_res_j = m.value(Element::S32, &[]);
        let ib_res_stk = m.value(Element::F32, &[2, 16, 16]);
        m.node(
            outer_body,
            Op::While { condition: inner_cond, body: inner_body },
            &[ob_z, ob_init],
            vec![ib_res_j, ib_res_stk],
        );
        let i_next = m.op(outer_body, Op::Binary(Binary::Add), &[ob_i, ob_one], (Element::S32, &[]));
        m.program.bodies[outer_body].results = vec![i_next, ob_x_next, ib_res_stk];

        let r_i = m.value(Element::S32, &[]);
        let r_x = m.value(Element::F32, &[16, 16]);
        let r_stk = m.value(Element::F32, &[2, 16, 16]);
        m.node(
            0,
            Op::While { condition: outer_cond, body: outer_body },
            &[z0, x0, init_stk],
            vec![r_i, r_x, r_stk],
        );
        let s0 = m.op(
            0,
            Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] },
            &[r_stk],
            (Element::F32, &[1, 16, 16]),
        );
        let s1 = m.op(
            0,
            Op::Slice { start: vec![1, 0, 0], stride: vec![1, 1, 1] },
            &[r_stk],
            (Element::F32, &[1, 16, 16]),
        );
        let sum = m.op(0, Op::Binary(Binary::Add), &[s0, s1], (Element::F32, &[1, 16, 16]));
        let prog = match mode {
            0 => m.returns(&[r_x, sum]),
            1 => m.returns(&[r_x, sum, r_stk]),
            _ => {
                let shifted = m.op(0, Op::Binary(Binary::Add), &[r_stk, bias], (Element::F32, &[2, 16, 16]));
                m.returns(&[r_x, sum, shifted])
            }
        };
        let (dev, found, want) = both(&prog, &mut m.random);
        dev.program.clone().checked().expect("nested unrolled program must stay well-typed");
        near(&found, &want, &dev);
        let has_loop = dev.steps.iter().any(|s| matches!(s.action, Action::Loop { .. }));
        assert_eq!(
            has_loop,
            mode != 0,
            "inner stack loop must unroll iff outer result is unpacked only by static slices (mode={mode})"
        );
    }
    {
        // (b) Multiple DUS banks whose `rime.gemm` slice writers precede their pure zero seeds
        //     (`hoisted_roots`) plus a downstream `Concatenate` bank consuming slices of the
        //     earlier banks: verifies incremental `DirectIndex`, single-pass seed hoisting,
        //     `Assembly::elide`, and Host parity.
        let mut m = Maker::new(207455);
        let a = m.param(Element::Bf16, &[64, 64]);
        let b = m.param(Element::Bf16, &[64, 64]);
        let c = m.param(Element::Bf16, &[64, 64]);
        let d = m.param(Element::Bf16, &[64, 64]);
        let ps = [a, b, c, d];
        let z0 = m.splat(0, Element::S32, &[], 0);
        let c1 = m.splat(0, Element::S32, &[], 1);
        let c2 = m.splat(0, Element::S32, &[], 2);
        let idxs = [z0, c1, c2];
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let mut banks = Vec::new();
        for bank_i in 0..3 {
            let mut slices = Vec::new();
            for s_i in 0..3 {
                let lhs = ps[bank_i];
                let rhs = ps[(bank_i + 1 + s_i) % 4];
                let prod = m.op(0, Op::Dot(dot.clone()), &[lhs, rhs], (Element::F32, &[64, 64]));
                slices.push(m.op(0, Op::Reshape, &[prod], (Element::F32, &[1, 64, 64])));
            }
            // Place the zero seed AFTER all slice writers so hoisted_roots triggers on all 3 banks.
            let mut acc = m.splat(0, Element::F32, &[3, 64, 64], 0);
            for (sl, &idx) in slices.into_iter().zip(&idxs) {
                acc = m.op(0, Op::DynamicUpdateSlice, &[acc, sl, idx, z0, z0], (Element::F32, &[3, 64, 64]));
            }
            banks.push(acc);
        }
        // Dependent 4th bank assembled via Concatenate from GEMMs reading slice 1 of each bank.
        let mut dep_pieces = Vec::new();
        for &bk in &banks {
            let sl = m.op(
                0,
                Op::Slice { start: vec![1, 0, 0], stride: vec![1, 1, 1] },
                &[bk],
                (Element::F32, &[1, 64, 64]),
            );
            let sl2d = m.op(0, Op::Reshape, &[sl], (Element::F32, &[64, 64]));
            let sl_bf16 = m.op(0, Op::Convert, &[sl2d], (Element::Bf16, &[64, 64]));
            let p = m.op(0, Op::Dot(dot.clone()), &[sl_bf16, a], (Element::F32, &[64, 64]));
            dep_pieces.push(m.op(0, Op::Reshape, &[p], (Element::F32, &[1, 64, 64])));
        }
        let dep_bank = m.op(0, Op::Concatenate { dim: 0 }, &dep_pieces, (Element::F32, &[3, 64, 64]));
        let prog = m.returns(&[banks[0], banks[1], banks[2], dep_bank]);
        let (dev, found, want) = both(&prog, &mut m.random);
        near(&found, &want, &dev);
        assert_eq!(
            count(&dev.steps, &|s| matches!(s.action, Action::Zero)),
            0,
            "all 3 hoisted-seed DUS banks must elide Action::Zero via single-pass hoist + Assembly::elide"
        );
        let direct_gemms = dev
            .steps
            .iter()
            .filter(|s| {
                matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm")
                    && s.writes.iter().any(|&w| dev.tensors[w].within.is_some())
            })
            .count();
        assert_eq!(
            direct_gemms,
            3 * 3 + 3,
            "all 9 DUS slices and 3 Concatenate pieces must write directly into bank within views"
        );
    }
    {
        // (c) & (d) Mixed-placement witnesses:
        //   (c) 1-turn loop taking device bank `x` and returning `Place(PinnedHost, arg)` must NOT
        //       poison `x` as pinned-host during unrolling.
        //   (d) 1-turn loop taking a `PinnedHost` initial state and returning `Place(Device, arg)`
        //       must clear stale hosted membership on a downstream `Reshape` of its result.
        //   In both cases a following 2-turn hardware-product scan slicing the device bank unrolls.
        let one_turn_place = |m: &mut Maker, z0: Value, init: Value, dims: &[u64], to: Space| {
            let c1 = m.body(&[z0, init]);
            let c1_i = m.program.bodies[c1].args[0];
            let c1_lim = m.splat(c1, Element::S32, &[], 1);
            let c1_p = m.op(c1, Op::Compare(Compare::Lt), &[c1_i, c1_lim], (Element::Pred, &[]));
            m.program.bodies[c1].results = vec![c1_p];

            let b1 = m.body(&[z0, init]);
            let [b1_i, b1_arg] = m.program.bodies[b1].args[..] else { unreachable!() };
            let b1_one = m.splat(b1, Element::S32, &[], 1);
            let b1_next = m.op(b1, Op::Binary(Binary::Add), &[b1_i, b1_one], (Element::S32, &[]));
            let b1_out = m.op(b1, Op::Place(to), &[b1_arg], (Element::Bf16, dims));
            m.program.bodies[b1].results = vec![b1_next, b1_out];

            let r1_i = m.value(Element::S32, &[]);
            let r1_out = m.value(Element::Bf16, dims);
            m.node(0, Op::While { condition: c1, body: b1 }, &[z0, init], vec![r1_i, r1_out]);
            r1_out
        };
        let two_turn_dot_scan = |m: &mut Maker, z0: Value, x0: Value, bank: Value| {
            let c2 = m.body(&[z0, x0]);
            let c2_i = m.program.bodies[c2].args[0];
            let c2_lim = m.splat(c2, Element::S32, &[], 2);
            let c2_p = m.op(c2, Op::Compare(Compare::Lt), &[c2_i, c2_lim], (Element::Pred, &[]));
            m.program.bodies[c2].results = vec![c2_p];

            let b2 = m.body(&[z0, x0]);
            let [b2_i, b2_x] = m.program.bodies[b2].args[..] else { unreachable!() };
            let b2_z = m.splat(b2, Element::S32, &[], 0);
            let b2_one = m.splat(b2, Element::S32, &[], 1);
            let w_sl = m.op(b2, Op::DynamicSlice, &[bank, b2_i, b2_z, b2_z], (Element::Bf16, &[1, 64, 64]));
            let w_2d = m.op(b2, Op::Reshape, &[w_sl], (Element::Bf16, &[64, 64]));
            let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
            let y_f32 = m.op(b2, Op::Dot(dot), &[b2_x, w_2d], (Element::F32, &[64, 64]));
            let y_bf16 = m.op(b2, Op::Convert, &[y_f32], (Element::Bf16, &[64, 64]));
            let b2_next = m.op(b2, Op::Binary(Binary::Add), &[b2_i, b2_one], (Element::S32, &[]));
            m.program.bodies[b2].results = vec![b2_next, y_bf16];

            let r2_i = m.value(Element::S32, &[]);
            let r2_x = m.value(Element::Bf16, &[64, 64]);
            m.node(0, Op::While { condition: c2, body: b2 }, &[z0, x0], vec![r2_i, r2_x]);
            r2_x
        };

        // (c) device bank -> 1-turn Place(PinnedHost) -> 2-turn Dot scan slicing caller bank.
        let mut mc = Maker::new(207458);
        let raw_bank = mc.param(Element::Bf16, &[2, 64, 64]);
        let x0 = mc.param(Element::Bf16, &[64, 64]);
        let bank = mc.op(0, Op::Unary(Unary::Negate), &[raw_bank], (Element::Bf16, &[2, 64, 64]));
        let z0 = mc.splat(0, Element::S32, &[], 0);
        let r1_host = one_turn_place(&mut mc, z0, bank, &[2, 64, 64], Space::PinnedHost);
        let r1_dev = mc.op(0, Op::Place(Space::Device), &[r1_host], (Element::Bf16, &[2, 64, 64]));
        let r2_x = two_turn_dot_scan(&mut mc, z0, x0, bank);
        let (dev_c, found_c, want_c) = both(&mc.returns(&[r2_x, r1_dev]), &mut mc.random);
        near(&found_c, &want_c, &dev_c);
        assert!(
            !dev_c.steps.iter().any(|s| matches!(s.action, Action::Loop { .. })),
            "unrolling mixed-placement 1-turn loop must keep caller device bank unhosted so the 2-turn Dot scan unrolls"
        );

        // (d) PinnedHost init -> 1-turn Place(Device) -> Reshape -> 2-turn Dot scan vs expanded baseline.
        let build_rev = |with_one_turn_loop: bool| {
            let mut m = Maker::new(207459);
            let raw = m.param(Element::Bf16, &[1, 2, 64, 64]);
            let x0 = m.param(Element::Bf16, &[64, 64]);
            let pinned_init = m.op(0, Op::Place(Space::PinnedHost), &[raw], (Element::Bf16, &[1, 2, 64, 64]));
            let z0 = m.splat(0, Element::S32, &[], 0);
            let dev_bank_4d = if with_one_turn_loop {
                one_turn_place(&mut m, z0, pinned_init, &[1, 2, 64, 64], Space::Device)
            } else {
                m.op(0, Op::Place(Space::Device), &[pinned_init], (Element::Bf16, &[1, 2, 64, 64]))
            };
            let bank = m.op(0, Op::Reshape, &[dev_bank_4d], (Element::Bf16, &[2, 64, 64]));
            let r2_x = two_turn_dot_scan(&mut m, z0, x0, bank);
            (m.returns(&[r2_x]), m.random)
        };
        let (prog_loop, mut rng) = build_rev(true);
        let (prog_flat, _) = build_rev(false);
        let dev_loop = compile(prog_loop, &Options::default(), &b300_1)
            .expect("reverse mixed-placement 1-turn loop must compile on device");
        let host_flat = compile(prog_flat, &Options::default(), &Target::default())
            .expect("explicitly expanded baseline must compile on host");
        assert!(
            !dev_loop.steps.iter().any(|s| matches!(s.action, Action::Loop { .. })),
            "demoting pinned->device across 1-turn loop must clear stale hosted membership on downstream Reshape so the 2-turn Dot scan unrolls"
        );
        let inputs = vec![dev_loop.inputs.iter().map(|t| rng.tensor(&dev_loop.tensors[*t].shape)).collect()];
        let found = run(&dev_loop, &inputs);
        let want = run(&host_flat, &inputs);
        near(&found, &want, &dev_loop);
    }

    // 16. Structured CSE keys in `simplify.rs`: structurally identical composites across distinct
    //     function IDs deduplicate within a barrier region, do not cross `Op::Barrier`,
    //     distinguish signed-zero float attributes (`+0.0` vs `-0.0`) and distinct bodies, and
    //     intern a 20-level diamond composite DAG linearly without exponential re-hashing.
    {
        let push_fn = |m: &mut Maker, body: usize, prefix: &str| {
            m.program.functions.push(crate::program::Function {
                name: format!("{prefix}_{}", m.program.functions.len()),
                body,
                params: vec![crate::program::Param::default()],
                results: vec![None],
                spaces: vec![Space::Device],
            });
            m.program.functions.len() - 1
        };
        let make_unary_fn = |m: &mut Maker, param: Value, dims: &[u64], op: Op| {
            let body = m.body(&[param]);
            let arg = m.program.bodies[body].args[0];
            let res = m.op(body, op, &[arg], (Element::F32, dims));
            m.program.bodies[body].results = vec![res];
            push_fn(m, body, "unary_fn")
        };
        let call_comp = |m: &mut Maker, body: usize, name: &str, func: usize, arg: Value, dims: &[u64], scale: Option<f64>| {
            let attrs = scale
                .map(|s| vec![("scale".into(), crate::program::Setting::Float(s))])
                .unwrap_or_default();
            m.op(
                body,
                Op::Composite(crate::program::Composite {
                    name: name.into(),
                    version: 1,
                    attrs,
                    function: func,
                }),
                &[arg],
                (Element::F32, dims),
            )
        };

        let mut m = Maker::new(207460);
        let x = m.param(Element::F32, &[16, 16]);
        let f_neg1 = make_unary_fn(&mut m, x, &[16, 16], Op::Unary(Unary::Negate));
        let f_neg2 = make_unary_fn(&mut m, x, &[16, 16], Op::Unary(Unary::Negate));
        let f_abs = make_unary_fn(&mut m, x, &[16, 16], Op::Unary(Unary::Abs));
        let c0 = call_comp(&mut m, 0, "custom.unary", f_neg1, x, &[16, 16], Some(0.0));
        let c1 = call_comp(&mut m, 0, "custom.unary", f_neg2, x, &[16, 16], Some(0.0));
        let c_neg0 = call_comp(&mut m, 0, "custom.unary", f_neg1, x, &[16, 16], Some(-0.0));
        let c_abs = call_comp(&mut m, 0, "custom.unary", f_abs, x, &[16, 16], Some(0.0));
        let bar = m.value(Element::F32, &[16, 16]);
        m.node(0, Op::Barrier, &[c0], vec![bar]);
        let c2 = call_comp(&mut m, 0, "custom.unary", f_neg1, x, &[16, 16], Some(0.0));
        let c3 = call_comp(&mut m, 0, "custom.unary", f_neg2, x, &[16, 16], Some(0.0));
        let mut prog = m.returns(&[c0, c1, c_neg0, c_abs, bar, c2, c3]);
        crate::simplify::simplify(&mut prog).expect("structured CSE simplifies");
        let main = prog.body_of(prog.main);
        assert_eq!(main.results[0], main.results[1], "identical composite bodies must CSE");
        assert_ne!(main.results[0], main.results[2], "+0.0 and -0.0 float attrs must not CSE");
        assert_ne!(main.results[0], main.results[3], "distinct composite bodies must not CSE");
        assert_ne!(main.results[0], main.results[5], "CSE must not cross Op::Barrier");
        assert_eq!(main.results[5], main.results[6], "post-barrier identical composites must CSE");
        let live_comps = main.nodes.iter().filter(|n| matches!(n.op, Op::Composite(_))).count();
        assert_eq!(live_comps, 4, "expected 4 surviving composites after structured CSE (c0, c_neg0, c_abs, c2)");

        let mut md = Maker::new(207461);
        let dx = md.param(Element::F32, &[4]);
        let mut f_a = make_unary_fn(&mut md, dx, &[4], Op::Unary(Unary::Negate));
        let mut f_b = make_unary_fn(&mut md, dx, &[4], Op::Unary(Unary::Negate));
        let mut f_c = make_unary_fn(&mut md, dx, &[4], Op::Unary(Unary::Abs));
        for _ in 0..20 {
            for func in [&mut f_a, &mut f_b, &mut f_c] {
                let body = md.body(&[dx]);
                let a = md.program.bodies[body].args[0];
                let l = call_comp(&mut md, body, "dag.node", *func, a, &[4], None);
                let r = call_comp(&mut md, body, "dag.node", *func, a, &[4], None);
                let s = md.op(body, Op::Binary(Binary::Add), &[l, r], (Element::F32, &[4]));
                md.program.bodies[body].results = vec![s];
                *func = push_fn(&mut md, body, "dag_lvl");
            }
        }
        let ra = call_comp(&mut md, 0, "dag.root", f_a, dx, &[4], None);
        let rb = call_comp(&mut md, 0, "dag.root", f_b, dx, &[4], None);
        let rc = call_comp(&mut md, 0, "dag.root", f_c, dx, &[4], None);
        let mut dag_prog = md.returns(&[ra, rb, rc]);
        crate::simplify::simplify(&mut dag_prog).expect("20-level diamond composite DAG simplifies linearly");
        let dag_main = dag_prog.body_of(dag_prog.main);
        assert_eq!(dag_main.results[0], dag_main.results[1], "identical 20-level diamond DAGs must CSE");
        assert_ne!(dag_main.results[0], dag_main.results[2], "distinct leaf in 20-level DAG must not CSE");
    }

    // 17. Indexed `copack_alias_siblings`, `defer_alias_writers`, and `beside` across a large
    //     donated-alias Adam batch + cyclic 3-way alias + deferred `rime.gemm` reader + pure-zero
    //     DUS hoisting: preserves every donated alias with zero copies and exact Host parity.
    {
        let mut m = Maker::new(207470);
        let n_pairs = 24usize;
        let lr = m.param(Element::F32, &[32]);
        let mut ps = Vec::with_capacity(n_pairs);
        let mut ms = Vec::with_capacity(n_pairs);
        let mut gs = Vec::with_capacity(n_pairs);
        for _ in 0..n_pairs {
            ps.push(m.param(Element::F32, &[32]));
            ms.push(m.param(Element::F32, &[32]));
            gs.push(m.param(Element::F32, &[32]));
        }
        let cyc_a = m.param(Element::F32, &[32]);
        let cyc_b = m.param(Element::F32, &[32]);
        let cyc_c = m.param(Element::F32, &[32]);
        let q = m.param(Element::Bf16, &[64, 64]);
        let qw = m.param(Element::Bf16, &[64, 64]);
        let new_a = m.op(0, Op::Binary(Binary::Subtract), &[cyc_a, cyc_b], (Element::F32, &[32]));
        let new_b = m.op(0, Op::Binary(Binary::Subtract), &[cyc_b, cyc_c], (Element::F32, &[32]));
        let new_c = m.op(0, Op::Binary(Binary::Subtract), &[cyc_c, cyc_a], (Element::F32, &[32]));

        let mut outs = Vec::with_capacity(2 * n_pairs + 6);
        let mut new_ms = Vec::with_capacity(n_pairs);
        for k in 0..n_pairs {
            let scaled = m.op(0, Op::Binary(Binary::Multiply), &[gs[k], lr], (Element::F32, &[32]));
            let m_next = m.op(0, Op::Binary(Binary::Add), &[ms[k], scaled], (Element::F32, &[32]));
            new_ms.push(m_next);
        }
        for k in 0..n_pairs {
            // Reads old `ms[k]` independently of `new_ms[k]` so forward copack merges both.
            let m_scaled = m.op(0, Op::Binary(Binary::Multiply), &[ms[k], lr], (Element::F32, &[32]));
            let step = m.op(0, Op::Binary(Binary::Add), &[m_scaled, gs[k]], (Element::F32, &[32]));
            let p_next = m.op(0, Op::Binary(Binary::Subtract), &[ps[k], step], (Element::F32, &[32]));
            outs.push(p_next);
            outs.push(new_ms[k]);
        }
        outs.extend([new_a, new_b, new_c]);
        // Donated `q` negated BEFORE `Dot(q, qw)` (`rime.gemm`), requiring `defer_alias_writers`.
        let q_next = m.op(0, Op::Unary(Unary::Negate), &[q], (Element::Bf16, &[64, 64]));
        let q_dot = m.op(
            0,
            Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() }),
            &[q, qw],
            (Element::F32, &[64, 64]),
        );
        outs.extend([q_next, q_dot]);
        // Two independent pure-zero 2-slice DUS banks (bank1's zero sits between bank0's DUS and
        // bank1's DUS, so `beside` must hoist bank1's zero before bank0's DUS to pack both into
        // one launch, and `Assembly::elide` must then eliminate both `Action::Zero` seeds).
        let z0 = m.splat(0, Element::S32, &[], 0);
        let c1 = m.splat(0, Element::S32, &[], 1);
        let bank0 = m.splat(0, Element::F32, &[2, 32], 0);
        let bank1 = m.splat(0, Element::F32, &[2, 32], 0);
        let r0 = m.op(0, Op::Reshape, &[new_a], (Element::F32, &[1, 32]));
        let r1 = m.op(0, Op::Reshape, &[new_b], (Element::F32, &[1, 32]));
        let r2 = m.op(0, Op::Reshape, &[new_c], (Element::F32, &[1, 32]));
        let d1 = m.op(0, Op::DynamicUpdateSlice, &[bank0, r0, z0, z0], (Element::F32, &[2, 32]));
        let d2 = m.op(0, Op::DynamicUpdateSlice, &[d1, r1, c1, z0], (Element::F32, &[2, 32]));
        let e1 = m.op(0, Op::DynamicUpdateSlice, &[bank1, r1, z0, z0], (Element::F32, &[2, 32]));
        let e2 = m.op(0, Op::DynamicUpdateSlice, &[e1, r2, c1, z0], (Element::F32, &[2, 32]));
        let bank0_out_idx = outs.len();
        outs.push(d2);
        let bank1_out_idx = outs.len();
        outs.push(e2);

        let mut prog = m.returns(&outs);
        let main_idx = prog.main;
        for k in 0..n_pairs {
            prog.functions[main_idx].params[1 + 3 * k].alias = Some(2 * k);
            prog.functions[main_idx].params[1 + 3 * k + 1].alias = Some(2 * k + 1);
        }
        let cyc_base = 1 + 3 * n_pairs;
        for j in 0..3 {
            prog.functions[main_idx].params[cyc_base + j].alias = Some(2 * n_pairs + j);
        }
        prog.functions[main_idx].params[cyc_base + 3].alias = Some(2 * n_pairs + 3);
        let (compiled, found, want) = both(&prog, &mut m.random);
        near(&found, &want, &compiled);
        let aliased = compiled.aliases.iter().filter(|a| a.is_some()).count();
        assert_eq!(aliased, 2 * n_pairs + 4, "every donated Adam + cyclic + deferred-gemm alias must stay in place");
        assert_eq!(
            count(&compiled.steps, &|s| matches!(s.action, Action::Copy)),
            0,
            "indexed copack/defer/beside must preserve all donated aliases with zero copies"
        );
        assert_eq!(
            count(&compiled.steps, &|s| matches!(s.action, Action::Zero)),
            0,
            "both hoisted-zero DUS banks must elide Action::Zero completely"
        );
        let loop_steps: Vec<&Step> = compiled
            .steps
            .iter()
            .filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"))
            .collect();
        assert!(
            !loop_steps.is_empty() && loop_steps.len() < n_pairs,
            "beside must pack 24 independent pairs into 1..{n_pairs} loops (got {})",
            loop_steps.len()
        );
        assert!(
            loop_steps.iter().any(|s| {
                compiled.outputs[..2 * n_pairs]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .filter(|&[p, m]| s.writes.contains(p) && s.writes.contains(m))
                    .count()
                    >= 2
            }),
            "at least one packed loops launch must write multiple complete donated Adam pairs"
        );
        let (t_bank0, t_bank1) = (compiled.outputs[bank0_out_idx], compiled.outputs[bank1_out_idx]);
        assert!(
            loop_steps.iter().any(|s| s.writes.contains(&t_bank0) && s.writes.contains(&t_bank1)),
            "beside pure-zero hoisting must pack both independent zero-seeded DUS banks into one launch"
        );
    }
}

/// Column-factorized epilogue (`[64, 128] -> [1, 64, 4, 32]` with `[1, 64, 4]` `col: Block(32)`
/// and `[32]` `col: Periodic(32)` sides), multi-consumer shared weight transpose unwrapping, and
/// pre-norm residual `Add` folded into split `rime.row_norm_fwd(residual="add")` all splice cleanly
/// through `rime-pjrt`, eliminate standalone epilogue/transpose/add launches, and match host truth.
#[test]
fn stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host() {
    let h100_1sm = Target::cuda_offline("h100:1", &[("sm_count".into(), crate::Value::Integer(1))])
        .expect("1-SM h100 target");
    let dev = h100_1sm.device.unwrap();

    let decode_bf16 = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect()
    };

    // 1. Column-factorized epilogue on `dot([64, 128], [128, 128])` reshaped to `[1, 64, 4, 32]`
    //    with `Block(32)` (`[1, 64, 4]`) and `Periodic(32)` (`[32]`) broadcast sides.
    {
        let mlir = r#"
"builtin.module"() <{sym_name = "col_fact_epi"}> ({
  "func.func"() <{function_type = (tensor<64x128xbf16>, tensor<128x128xbf16>, tensor<1x64x4xf32>, tensor<32xbf16>) -> tensor<1x64x4x32xbf16>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%a: tensor<64x128xbf16>, %b: tensor<128x128xbf16>, %ps: tensor<1x64x4xf32>, %pc: tensor<32xbf16>):
    %d = "stablehlo.dot_general"(%a, %b) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
    %r = "stablehlo.reshape"(%d) : (tensor<64x128xbf16>) -> tensor<1x64x4x32xbf16>
    %rf = "stablehlo.convert"(%r) : (tensor<1x64x4x32xbf16>) -> tensor<1x64x4x32xf32>
    %psb = "stablehlo.broadcast_in_dim"(%ps) <{broadcast_dimensions = array<i64: 0, 1, 2>}> : (tensor<1x64x4xf32>) -> tensor<1x64x4x32xf32>
    %pcf = "stablehlo.convert"(%pc) : (tensor<32xbf16>) -> tensor<32xf32>
    %pcb = "stablehlo.broadcast_in_dim"(%pcf) <{broadcast_dimensions = array<i64: 3>}> : (tensor<32xf32>) -> tensor<1x64x4x32xf32>
    %sum = "stablehlo.add"(%rf, %psb) : (tensor<1x64x4x32xf32>, tensor<1x64x4x32xf32>) -> tensor<1x64x4x32xf32>
    %mul = "stablehlo.multiply"(%sum, %pcb) : (tensor<1x64x4x32xf32>, tensor<1x64x4x32xf32>) -> tensor<1x64x4x32xf32>
    %out = "stablehlo.convert"(%mul) : (tensor<1x64x4x32xf32>) -> tensor<1x64x4x32xbf16>
    "func.return"(%out) : (tensor<1x64x4x32xbf16>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
        let program = Program::read(mlir.as_bytes()).expect("parse col_fact_epi");
        let mut random = Maker::new(41001).random;
        let (compiled, found, want) = both_on(&program, &mut random, dev);
        compiled.program.clone().checked().expect("col_fact_epi checked");
        assert_eq!(
            compiled.steps.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm")).count(),
            1,
            "column-factorized epilogue must fuse into 1 rime.gemm"
        );
        assert_eq!(
            compiled.steps.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops")).count(),
            0,
            "no standalone epilogue loop should survive"
        );
        let got = decode_bf16(&found[0][0]);
        let exp = decode_bf16(&want[0][0]);
        for (i, (g, e)) in got.into_iter().zip(exp).enumerate() {
            assert!((g - e).abs() <= 0.1 * e.abs().max(1.0), "col_fact_epi[{i}]: got {g} want {e}");
        }
    }

    // 2. Shared `transpose([1, 0])` feeding two `rime.gemm` composites (one with fused residual add
    //    epilogue, one plain): both flip `b_layout` and DCE removes the transpose (0 loops).
    {
        let (rows, cols, out_cols) = (64u64, 128u64, 128u64);
        let mut m = Maker::new(41002);
        let a1 = m.param(Element::Bf16, &[rows, cols]);
        let a2 = m.param(Element::Bf16, &[rows, cols]);
        let w = m.param(Element::Bf16, &[out_cols, cols]);
        let res = m.param(Element::Bf16, &[rows, out_cols]);
        let wt = m.op(0, Op::Transpose { dims: vec![1, 0] }, &[w], (Element::Bf16, &[cols, out_cols]));
        let c1 = projection(&mut m, a1, wt, rows, out_cols);
        let c2 = projection(&mut m, a2, wt, rows, out_cols);
        let g1 = m.op(0, Op::Composite(c1), &[a1, wt], (Element::Bf16, &[rows, out_cols]));
        let y1 = m.op(0, Op::Binary(Binary::Add), &[g1, res], (Element::Bf16, &[rows, out_cols]));
        let y2 = m.op(0, Op::Composite(c2), &[a2, wt], (Element::Bf16, &[rows, out_cols]));
        let program = m.returns(&[y1, y2]);

        let (compiled, found, want) = both_on(&program, &mut m.random, dev);
        compiled.program.clone().checked().expect("shared_tr_gemm checked");
        assert_eq!(
            compiled.steps.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "rime.gemm")).count(),
            2
        );
        assert_eq!(
            compiled.steps.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops")).count(),
            0,
            "shared transpose must be eliminated by multi-consumer unwrap + DCE"
        );
        for out_idx in 0..2 {
            let got = decode_bf16(&found[0][out_idx]);
            let exp = decode_bf16(&want[0][out_idx]);
            for (i, (g, e)) in got.into_iter().zip(exp).enumerate() {
                assert!((g - e).abs() <= 0.1 * e.abs().max(1.0), "shared_tr[{out_idx}][{i}]: got {g} want {e}");
            }
        }
    }

    // 3. Pre-norm residual `Add(x, branch)` -> `rime.row_norm_fwd(residual="none")` -> `rime.gemm`:
    //    `rms_split_fusion` absorbs `Add` into `residual="add", epilogue="stats_only"` with 0
    //    standalone `loops` and exact host fallback parity.
    {
        let (rows, cols, out_cols) = (128u64, 128u64, 128u64);
        let mut m = Maker::new(41003);
        let x = m.param(Element::Bf16, &[rows, cols]);
        let br = m.param(Element::Bf16, &[rows, cols]);
        let sc = m.param(Element::F32, &[cols]);
        let w = m.param(Element::Bf16, &[cols, out_cols]);
        let sum = m.op(0, Op::Binary(Binary::Add), &[x, br], (Element::Bf16, &[rows, cols]));
        let fwd_comp = row_norm_fwd_composite(&mut m, (rows, cols), sum, sc, false);
        let ny = m.value(Element::Bf16, &[rows, cols]);
        let nmsq = m.value(Element::F32, &[rows]);
        m.node(0, Op::Composite(fwd_comp), &[sum, sc], vec![ny, nmsq]);
        let gemm_comp = projection(&mut m, ny, w, rows, out_cols);
        let out = m.op(0, Op::Composite(gemm_comp), &[ny, w], (Element::Bf16, &[rows, out_cols]));
        let orig = m.returns(&[out, sum, nmsq]);

        let compiled = compile(orig.clone(), &Options::default(), &h100_1sm)
            .expect("split norm + pre-norm add compiles");
        compiled.program.clone().checked().expect("split norm + add checked");
        assert_eq!(
            compiled.steps.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops")).count(),
            0,
            "pre-norm residual Add must fuse into split row_norm_fwd(residual=\"add\")"
        );
        let before = compile(orig, &Options::default(), &Target::default()).unwrap();
        let after = compile(compiled.program, &Options::default(), &Target::default()).unwrap();
        let inputs = vec![before.inputs.iter().map(|&i| m.random.tensor(&before.tensors[i].shape)).collect()];
        assert_eq!(run(&after, &inputs), run(&before, &inputs));
    }
}

/// Canonical warp-fold `Held`/`Beside` ordering in `Writer::part` ensures identical
/// multi-layer warp reductions (both 2-accumulator tuple folds and `beside`-packed paired
/// Q/K-norm reductions) deduplicate to one kernel ABI and serialize bit-for-bit identically
/// across independent compiles.
#[test]
fn warp_fold_loops_deduplicate_deterministically_across_identical_layers() {
    let layers = 12usize;
    let opts = Options::default();
    let loop_launches_info = |c: &Compiled| -> (usize, BTreeSet<[u8; 32]>, HashSet<*const Code>) {
        let mut hashes = BTreeSet::new();
        let mut ptrs = HashSet::new();
        let mut count = 0usize;
        for step in &c.steps {
            if let Action::Launch(k) = &step.action
                && k.name == "loops"
            {
                for l in &k.launches {
                    count += 1;
                    hashes.insert(l.code.abi.ptx_blake3);
                    ptrs.insert(std::sync::Arc::as_ptr(&l.code));
                }
            }
        }
        (count, hashes, ptrs)
    };

    // Case A: 12 identical 2-accumulator `(Add, Maximum)` warp reductions (`Held(0..2)` +
    // `Beside(0..2)` = 24 random HashMap permutations before canonical sorting).
    let mut m = Maker::new(42001);
    let x0 = m.param(Element::F32, &[64, 128]);
    let y0 = m.param(Element::F32, &[64, 128]);
    let z = m.splat(0, Element::F32, &[], 0);
    let ninf = m.op(
        0,
        Op::Constant(Literal { bytes: f32::NEG_INFINITY.to_le_bytes().to_vec(), splat: true }),
        &[],
        (Element::F32, &[]),
    );
    let mut cur_x = x0;
    let mut cur_y = y0;
    for _ in 0..layers {
        let rbody = m.body(&[z; 4]);
        let rargs = m.program.bodies[rbody].args.clone();
        let next_s = m.op(rbody, Op::Binary(Binary::Add), &[rargs[0], rargs[2]], (Element::F32, &[]));
        let next_m = m.op(rbody, Op::Binary(Binary::Maximum), &[rargs[1], rargs[3]], (Element::F32, &[]));
        m.program.bodies[rbody].results = vec![next_s, next_m];

        let r_sum = m.value(Element::F32, &[64]);
        let r_max = m.value(Element::F32, &[64]);
        m.node(0, Op::Reduce { dims: vec![1], body: rbody }, &[cur_x, cur_y, z, ninf], vec![r_sum, r_max]);
        let sb = m.op(0, Op::Broadcast { dims: vec![0] }, &[r_sum], (Element::F32, &[64, 128]));
        let mb = m.op(0, Op::Broadcast { dims: vec![0] }, &[r_max], (Element::F32, &[64, 128]));
        let nx = m.op(0, Op::Binary(Binary::Add), &[cur_x, sb], (Element::F32, &[64, 128]));
        let ny = m.op(0, Op::Binary(Binary::Add), &[cur_y, mb], (Element::F32, &[64, 128]));
        let bx = m.value(Element::F32, &[64, 128]);
        let by = m.value(Element::F32, &[64, 128]);
        m.node(0, Op::Barrier, &[nx, ny], vec![bx, by]);
        cur_x = bx;
        cur_y = by;
    }
    let prog_a = m.returns(&[cur_x, cur_y]);

    let t1 = Target::cuda_offline("h100:1", &[]).expect("h100 target 1");
    let t2 = Target::cuda_offline("h100:1", &[]).expect("h100 target 2");
    let c1 = compile(prog_a.clone(), &opts, &t1).expect("compile A1");
    let c2 = compile(prog_a, &opts, &t2).expect("compile A2");
    c1.program.clone().checked().expect("A1 checked");
    let (launch_count_a, hashes_a, ptrs_a) = loop_launches_info(&c1);
    assert_eq!(launch_count_a, layers * 2, "expected 2 launches (reduce + add) per barrier-separated layer");
    assert_eq!(hashes_a.len(), 2, "all {layers} identical 2-accumulator warp-fold layers must share 1 reduce + 1 add hash");
    assert_eq!(ptrs_a.len(), 2, "all {layers} identical 2-accumulator warp-fold layers must reuse 2 Arc<Code> objects");
    let b1 = crate::serial::write(&c1, (&[], &[]), &t1.devices, t1.device.as_ref()).expect("serialize 1");
    let b2 = crate::serial::write(&c2, (&[], &[]), &t2.devices, t2.device.as_ref()).expect("serialize 2");
    assert_eq!(b1, b2, "independent offline compiles of identical warp-fold layers must serialize identically");
    let (reloaded, _) = crate::serial::read(&b1, t1.device.as_ref()).expect("deserialize A1");
    let (r_count, r_hashes, r_ptrs) = loop_launches_info(&reloaded);
    assert_eq!((r_count, r_hashes.len(), r_ptrs.len()), (layers * 2, 2, 2));

    // Case B: 12 identical layers of paired `beside`-packed `[64, 32, 128]` + `[64, 8, 128]` BF16
    // warp-shared `x - max(x)` reductions (4 random permutations before fix -> 1 kernel after).
    let mut mk = Maker::new(42002);
    let q0 = mk.param(Element::Bf16, &[64, 32, 128]);
    let k0 = mk.param(Element::Bf16, &[64, 8, 128]);
    let ninf_f = mk.op(
        0,
        Op::Constant(Literal { bytes: f32::NEG_INFINITY.to_le_bytes().to_vec(), splat: true }),
        &[],
        (Element::F32, &[]),
    );
    let mut cq = q0;
    let mut ck = k0;
    let mut outs_b = Vec::with_capacity(layers * 2);
    let add_shift_max = |mk: &mut Maker, x: Value, heads: u64| -> Value {
        let xf = mk.op(0, Op::Convert, &[x], (Element::F32, &[64, heads, 128]));
        let rb = mk.combine(Element::F32, Binary::Maximum);
        let mx = mk.op(0, Op::Reduce { dims: vec![2], body: rb }, &[xf, ninf_f], (Element::F32, &[64, heads]));
        let mxb = mk.op(0, Op::Broadcast { dims: vec![0, 1] }, &[mx], (Element::F32, &[64, heads, 128]));
        let sub = mk.op(0, Op::Binary(Binary::Subtract), &[xf, mxb], (Element::F32, &[64, heads, 128]));
        mk.op(0, Op::Convert, &[sub], (Element::Bf16, &[64, heads, 128]))
    };
    for _ in 0..layers {
        let nq = add_shift_max(&mut mk, cq, 32);
        let nk = add_shift_max(&mut mk, ck, 8);
        let bq = mk.value(Element::Bf16, &[64, 32, 128]);
        let bk = mk.value(Element::Bf16, &[64, 8, 128]);
        mk.node(0, Op::Barrier, &[nq, nk], vec![bq, bk]);
        outs_b.push(bq);
        outs_b.push(bk);
        cq = bq;
        ck = bk;
    }
    let prog_b = mk.returns(&outs_b);
    let cb = compile(prog_b, &opts, &t1).expect("compile B");
    cb.program.clone().checked().expect("B checked");
    let (launch_count_b, hashes_b, ptrs_b) = loop_launches_info(&cb);
    assert_eq!(launch_count_b, layers, "paired warp-fold layers must pack into 1 launch per layer");
    assert_eq!(hashes_b.len(), 1, "all {layers} identical paired warp-fold layers must share 1 PTX hash");
    assert_eq!(ptrs_b.len(), 1, "all {layers} identical paired warp-fold layers must reuse 1 Arc<Code>");
}

/// Non-folding `Op::Concatenate` consumers (RoPE `Convert(Concat(lo, hi))`, KV-cache
/// `Scatter(Concat(lo, hi))`, and donated in-place residual `Add(x, Concat(lo, hi))`) split into
/// aligned vector parts with zero `Start::Padded` / `Select` dead reads, preserve odd-width
/// vectorization by not splitting misaligned inner concats, fold in-bounds `Pad` slices, and
/// match both Host and emulated B300 PTX execution bit-for-bit.
#[test]
fn rope_concat_convert_kv_scatter_and_inplace_residual_split_vectorized_with_host_parity() {
    use crate::program::{Along, Scatter};

    let (t, hq, hk, d, half) = (8u64, 4u64, 2u64, 128u64, 64u64);
    let mut m = Maker::new(42100);
    let q_in = m.param(Element::Bf16, &[t, hq, d]);
    let k_in = m.param(Element::Bf16, &[t, hk, d]);
    let cos = m.param(Element::F32, &[t, 1, half]);
    let sin = m.param(Element::F32, &[t, 1, half]);
    let kv_in = m.param(Element::Bf16, &[2, hk, 4, 8, d]);
    let kv_idx = m.param(Element::S32, &[t, 3]);
    let res_in = m.param(Element::Bf16, &[t, hq, d]);
    let odd_a = m.param(Element::Bf16, &[t, 3]);
    let odd_b = m.param(Element::Bf16, &[t, 125]);
    let pad_src = m.param(Element::F32, &[t, 16]);
    let pad_val = m.splat(0, Element::F32, &[], 0);
    // Donate `kv_in` (param 4 -> result 1) and `res_in` (param 6 -> result 2) to verify zero-copy
    // in-place multi-part updates.
    m.program.functions[0].params[4].alias = Some(1);
    m.program.functions[0].params[6].alias = Some(2);

    let rope = |m: &mut Maker, x: Value, heads: u64| -> Value {
        let lo = m.op(
            0,
            Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] },
            &[x],
            (Element::Bf16, &[t, heads, half]),
        );
        let hi = m.op(
            0,
            Op::Slice { start: vec![0, 0, half], stride: vec![1, 1, 1] },
            &[x],
            (Element::Bf16, &[t, heads, half]),
        );
        let lo_f = m.op(0, Op::Convert, &[lo], (Element::F32, &[t, heads, half]));
        let hi_f = m.op(0, Op::Convert, &[hi], (Element::F32, &[t, heads, half]));
        let cb = m.op(0, Op::Broadcast { dims: vec![0, 1, 2] }, &[cos], (Element::F32, &[t, heads, half]));
        let sb = m.op(0, Op::Broadcast { dims: vec![0, 1, 2] }, &[sin], (Element::F32, &[t, heads, half]));
        let lc = m.op(0, Op::Binary(Binary::Multiply), &[lo_f, cb], (Element::F32, &[t, heads, half]));
        let hs = m.op(0, Op::Binary(Binary::Multiply), &[hi_f, sb], (Element::F32, &[t, heads, half]));
        let out_lo = m.op(0, Op::Binary(Binary::Subtract), &[lc, hs], (Element::F32, &[t, heads, half]));
        let hc = m.op(0, Op::Binary(Binary::Multiply), &[hi_f, cb], (Element::F32, &[t, heads, half]));
        let ls = m.op(0, Op::Binary(Binary::Multiply), &[lo_f, sb], (Element::F32, &[t, heads, half]));
        let out_hi = m.op(0, Op::Binary(Binary::Add), &[hc, ls], (Element::F32, &[t, heads, half]));
        let cat = m.op(0, Op::Concatenate { dim: 2 }, &[out_lo, out_hi], (Element::F32, &[t, heads, d]));
        m.op(0, Op::Convert, &[cat], (Element::Bf16, &[t, heads, d]))
    };

    // 1. Q RoPE -> Convert(Concat(q_lo, q_hi))
    let q_rot = rope(&mut m, q_in, hq);

    // 2. K RoPE -> Scatter into paged KV cache `[layers=2, hk=2, pages=4, page_size=8, d=128]`
    let k_rot = rope(&mut m, k_in, hk);
    let scatter_op = Op::Scatter(Scatter {
        to: vec![
            Along { size: 1, at: None, start: Some(0) },
            Along { size: hk, at: Some(1), start: None },
            Along { size: 1, at: None, start: Some(1) },
            Along { size: 1, at: None, start: Some(2) },
            Along { size: d, at: Some(2), start: None },
        ],
        starts: vec![Some(0), None],
        by: None,
        unique: true,
    });
    let kv_out = m.op(0, scatter_op.clone(), &[kv_in, kv_idx, k_rot], (Element::Bf16, &[2, hk, 4, 8, d]));

    // 3. Donated in-place residual add `res_in + Concat(q_hi, q_lo)` (tests disjoint 2-part `can_update`).
    let r_lo = m.op(0, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[q_in], (Element::Bf16, &[t, hq, half]));
    let r_hi = m.op(0, Op::Slice { start: vec![0, 0, half], stride: vec![1, 1, 1] }, &[q_in], (Element::Bf16, &[t, hq, half]));
    let r_cat = m.op(0, Op::Concatenate { dim: 2 }, &[r_hi, r_lo], (Element::Bf16, &[t, hq, d]));
    let res_out = m.op(0, Op::Binary(Binary::Add), &[res_in, r_cat], (Element::Bf16, &[t, hq, d]));

    // 4. Odd-width innermost concat `(3 + 125 = 128)` stays unsplit so 16B store alignment holds.
    let odd_cat = m.op(0, Op::Concatenate { dim: 1 }, &[odd_a, odd_b], (Element::Bf16, &[t, d]));
    let odd_out = m.op(0, Op::Unary(Unary::Negate), &[odd_cat], (Element::Bf16, &[t, d]));

    // 5. Sliced interior of a padded tensor skips `Start::Padded` / `Select`.
    let padded = m.op(
        0,
        Op::Pad { low: vec![0, 4], interior: vec![0, 0] },
        &[pad_src, pad_val],
        (Element::F32, &[t, 24]),
    );
    let pad_inside = m.op(
        0,
        Op::Slice { start: vec![0, 4], stride: vec![1, 1] },
        &[padded],
        (Element::F32, &[t, 16]),
    );
    let pad_out = m.op(0, Op::Unary(Unary::Negate), &[pad_inside], (Element::F32, &[t, 16]));

    let prog = m.returns(&[q_rot, kv_out, res_out, odd_out, pad_out]);

    // Compile on B300 offline target and verify in-place multi-part donation on both KV cache and residual.
    let b300 = Target::cuda_offline("b300:1", &[]).expect("b300 target");
    let opts = Options::default();
    let compiled = compile(prog.clone(), &opts, &b300).expect("compile b300");
    compiled.program.clone().checked().expect("b300 checked");
    assert_eq!(
        compiled.outputs[1], compiled.inputs[4],
        "split K-RoPE scatter must still update donated kv_cache in place"
    );
    assert_eq!(
        compiled.outputs[2], compiled.inputs[6],
        "disjoint 2-part residual add must still update donated res_in in place"
    );

    // Inspect fused `Loops` structure directly via `Fuser::frame`:
    // - Q RoPE, K scatter, and residual add split into >= 6 select-free 64-wide parts;
    // - `pad_out` folds away `Select`/`Start::Padded`;
    // - `odd_out` keeps 1 unsplit `Select` part because 3 is not 16-byte aligned.
    let fused_frame = fuse_main_frame(&prog, &b300, &[(1, 4), (2, 6)]);
    let mut split_64_parts = 0usize;
    let mut select_parts_128 = 0usize;
    let mut pad_selects = 0usize;
    for work in &fused_frame.work {
        if let crate::frames::Doing::Loops(loops) = &work.doing {
            for part in &loops.parts {
                let has_select = part.nodes.iter().any(|n| matches!(n, rime_xla::loops::Node::Select(..)));
                if part.dims.last() == Some(&64) && !has_select {
                    split_64_parts += 1;
                }
                if part.dims.as_slice() == [t, d] && has_select {
                    select_parts_128 += 1;
                }
                if part.dims.as_slice() == [t, 16] && has_select {
                    pad_selects += 1;
                }
            }
        }
    }
    assert!(
        split_64_parts >= 6,
        "Q RoPE (2), K RoPE scatter (2), and residual add (2) must split into >=6 select-free 64-wide parts; got {split_64_parts}"
    );
    assert_eq!(select_parts_128, 1, "only odd (3+125) concat should remain a single Select part");
    assert_eq!(pad_selects, 0, "in-bounds sliced Pad must fold away Select/Start::Padded");

    // End-to-end execution parity on BOTH emulated B300 PTX and Host against independent oracle.
    let to_bf16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    };
    let from_bf16 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };
    let pack_bf16 = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|&v| to_bf16(v).to_le_bytes()).collect() };
    let unpack_bf16 = |bs: &[u8]| -> Vec<u16> {
        bs.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };

    let q_f: Vec<f32> = (0..(t * hq * d) as usize).map(|i| ((i % 31) as f32 - 15.0) * 0.125).collect();
    let k_f: Vec<f32> = (0..(t * hk * d) as usize).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
    let cos_f: Vec<f32> = (0..(t * half) as usize).map(|i| (i as f32 * 0.03).cos()).collect();
    let sin_f: Vec<f32> = (0..(t * half) as usize).map(|i| (i as f32 * 0.03).sin()).collect();
    let kv_f: Vec<f32> = vec![0.0; (2 * hk * 4 * 8 * d) as usize];
    let idx_vals: Vec<i32> = (0..t as i32).flat_map(|i| [i % 2, (i / 2) % 4, i]).collect();
    let res_f: Vec<f32> = (0..(t * hq * d) as usize).map(|i| ((i % 19) as f32 - 9.0) * 0.5).collect();
    let odd_a_f: Vec<f32> = (0..(t * 3) as usize).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let odd_b_f: Vec<f32> = (0..(t * 125) as usize).map(|i| -((i % 17) as f32) * 0.25).collect();
    let pad_f: Vec<f32> = (0..(t * 16) as usize).map(|i| (i as f32) * 0.75 - 3.0).collect();

    let inputs: Vec<Vec<u8>> = vec![
        pack_bf16(&q_f),
        pack_bf16(&k_f),
        cos_f.iter().flat_map(|v| v.to_le_bytes()).collect(),
        sin_f.iter().flat_map(|v| v.to_le_bytes()).collect(),
        pack_bf16(&kv_f),
        idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        pack_bf16(&res_f),
        pack_bf16(&odd_a_f),
        pack_bf16(&odd_b_f),
        pad_f.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ];
    let host_compiled = compile(prog, &opts, &Target::default()).expect("compile host");
    let ptx_outs = run(&compiled, &vec![inputs.clone()]);
    let host_outs = run(&host_compiled, &vec![inputs]);
    assert_eq!(ptx_outs, host_outs, "B300 emulated PTX must match Host bit-for-bit");
    let outs = &ptx_outs[0];

    // Oracle check: Q RoPE
    let mut want_q = vec![0u16; (t * hq * d) as usize];
    for ti in 0..t as usize {
        for hi in 0..hq as usize {
            for di in 0..half as usize {
                let base = (ti * hq as usize + hi) * d as usize;
                let lo = from_bf16(to_bf16(q_f[base + di]));
                let hi_v = from_bf16(to_bf16(q_f[base + half as usize + di]));
                let c = cos_f[ti * half as usize + di];
                let s = sin_f[ti * half as usize + di];
                want_q[base + di] = to_bf16(lo * c - hi_v * s);
                want_q[base + half as usize + di] = to_bf16(hi_v * c + lo * s);
            }
        }
    }
    assert_eq!(unpack_bf16(&outs[0]), want_q, "split Q RoPE must match exact oracle");

    // Oracle check: K RoPE scattered into paged KV cache
    let mut want_kv = vec![0u16; (2 * hk * 4 * 8 * d) as usize];
    for ti in 0..t as usize {
        let (layer, page, slot) = (idx_vals[ti * 3] as usize, idx_vals[ti * 3 + 1] as usize, idx_vals[ti * 3 + 2] as usize);
        for hi in 0..hk as usize {
            let k_base = (ti * hk as usize + hi) * d as usize;
            let dst_base = ((((layer * hk as usize + hi) * 4 + page) * 8) + slot) * d as usize;
            for di in 0..half as usize {
                let lo = from_bf16(to_bf16(k_f[k_base + di]));
                let hi_v = from_bf16(to_bf16(k_f[k_base + half as usize + di]));
                let c = cos_f[ti * half as usize + di];
                let s = sin_f[ti * half as usize + di];
                want_kv[dst_base + di] = to_bf16(lo * c - hi_v * s);
                want_kv[dst_base + half as usize + di] = to_bf16(hi_v * c + lo * s);
            }
        }
    }
    assert_eq!(unpack_bf16(&outs[1]), want_kv, "split K RoPE scatter must match exact oracle");

    // Oracle check: donated in-place residual add `res_in + Concat(q_hi, q_lo)`
    let mut want_res = vec![0u16; (t * hq * d) as usize];
    for ti in 0..t as usize {
        for hi in 0..hq as usize {
            let base = (ti * hq as usize + hi) * d as usize;
            for di in 0..d as usize {
                let swapped = if di < half as usize { di + half as usize } else { di - half as usize };
                let a = from_bf16(to_bf16(res_f[base + di]));
                let b = from_bf16(to_bf16(q_f[base + swapped]));
                want_res[base + di] = to_bf16(a + b);
            }
        }
    }
    assert_eq!(unpack_bf16(&outs[2]), want_res, "split in-place residual add must match exact oracle");

    // Oracle check: odd (3+125) concat negate
    let mut want_odd = vec![0u16; (t * d) as usize];
    for ti in 0..t as usize {
        for di in 0..d as usize {
            let raw = if di < 3 { odd_a_f[ti * 3 + di] } else { odd_b_f[ti * 125 + (di - 3)] };
            want_odd[ti * d as usize + di] = to_bf16(-from_bf16(to_bf16(raw)));
        }
    }
    assert_eq!(unpack_bf16(&outs[3]), want_odd, "odd unsplit concat must match exact oracle");

    // Oracle check: in-bounds sliced Pad negate
    let got_pad: Vec<f32> = outs[4].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let want_pad: Vec<f32> = pad_f.iter().map(|&v| -v).collect();
    assert_eq!(got_pad, want_pad, "folded in-bounds sliced Pad must match exact oracle");

    // 6. Orthogonal outer concats (`12` distinct size-2 outer axes on `[2, ..., 2, 8]`) must
    //    fuse into `1` part (zero Cartesian `2^12` explosion), while `18` distinct aligned
    //    innermost BF16 pieces (`18 * 8 = 144`) split into all 18 select-free parts (no static cap).
    let mut ms = Maker::new(42101);
    let shape_12d = [2u64, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8];
    let mut outer_sum: Option<Value> = None;
    for ax in 0..12usize {
        let outer_a = ms.param(Element::Bf16, &[1, 8]);
        let outer_b = ms.param(Element::Bf16, &[1, 8]);
        let pair = ms.op(0, Op::Concatenate { dim: 0 }, &[outer_a, outer_b], (Element::Bf16, &[2, 8]));
        let bcast = ms.op(0, Op::Broadcast { dims: vec![ax, 12] }, &[pair], (Element::Bf16, &shape_12d));
        outer_sum = Some(match outer_sum {
            None => bcast,
            Some(prev) => ms.op(0, Op::Binary(Binary::Add), &[prev, bcast], (Element::Bf16, &shape_12d)),
        });
    }
    let outer_out = outer_sum.expect("12 outer concats");

    let inner_pieces = 18usize;
    let inner_srcs: Vec<Value> = (0..inner_pieces).map(|_| ms.param(Element::Bf16, &[4, 8])).collect();
    let mut inner_chain = ms.op(
        0,
        Op::Concatenate { dim: 1 },
        &[inner_srcs[0], inner_srcs[1]],
        (Element::Bf16, &[4, 16]),
    );
    for (idx, &piece) in inner_srcs.iter().enumerate().skip(2) {
        let neg = ms.op(
            0,
            Op::Unary(Unary::Negate),
            &[inner_chain],
            (Element::Bf16, &[4, (idx as u64) * 8]),
        );
        inner_chain = ms.op(
            0,
            Op::Concatenate { dim: 1 },
            &[neg, piece],
            (Element::Bf16, &[4, ((idx + 1) as u64) * 8]),
        );
    }
    let inner_out = ms.op(0, Op::Convert, &[inner_chain], (Element::F32, &[4, (inner_pieces as u64) * 8]));

    let scale_prog = ms.returns(&[outer_out, inner_out]);
    let scale_compiled = compile(scale_prog.clone(), &opts, &b300).expect("compile scale prog");
    scale_compiled.program.clone().checked().expect("scale prog checked");
    let sfused = fuse_main_frame(&scale_prog, &b300, &[]);
    let mut total_parts = 0usize;
    let mut outer_parts = 0usize;
    let mut outer_selects = 0usize;
    let mut inner_split_f32_parts = 0usize;
    for work in &sfused.work {
        if let crate::frames::Doing::Loops(loops) = &work.doing {
            for part in &loops.parts {
                total_parts += 1;
                let selects = part
                    .nodes
                    .iter()
                    .filter(|n| matches!(n, rime_xla::loops::Node::Select(..)))
                    .count();
                if part.dims.as_slice() == shape_12d {
                    outer_parts += 1;
                    outer_selects += selects;
                }
                if part.dims.as_slice() == [4, 8]
                    && selects == 0
                    && part.stores.iter().any(|s| loops.outputs[s.output].ty == rime_xla::loops::Ty::F32)
                {
                    inner_split_f32_parts += 1;
                }
            }
        }
    }
    assert_eq!(outer_parts, 1, "12 orthogonal outer concats must stay 1 part (no 2^12 blowup)");
    assert_eq!(
        outer_selects, 12,
        "all 12 distinct outer concats must fuse into the single outer loop"
    );
    assert_eq!(
        inner_split_f32_parts, inner_pieces,
        "all {inner_pieces} aligned innermost concat pieces must split cleanly without any static cap"
    );
    assert_eq!(
        total_parts,
        1 + inner_pieces,
        "zero intermediate concats should materialize outside the 1 outer + {inner_pieces} split inner parts"
    );

    // 7. Serving decode pattern: 3-operand `Op::Concatenate([layer_const, page, slot])` (`[t, 3]`)
    //    feeding paged KV-cache `Op::Scatter` alongside an independent `Q RoPE` loop must inline
    //    all 3 index axes directly (zero `[t, 3]` HBM materialization) and pack Q RoPE + KV scatter
    //    into ONE `Doing::Loops` launch with bit-exact Host parity; 5-operand aligned innermost
    //    `Concat -> Convert` splits directly into 5 select-free parts, while 3-operand unaligned
    //    `Concat([3, 5, 120]) -> Negate` materializes cleanly as a 3-part root (zero multi-way Select).
    let mut md = Maker::new(42102);
    let dq = md.param(Element::Bf16, &[t, hq, d]);
    let dk = md.param(Element::Bf16, &[t, hk, d]);
    let dkv = md.param(Element::Bf16, &[2, hk, 4, 8, d]);
    let dpage = md.param(Element::S32, &[t, 1]);
    let dslot = md.param(Element::S32, &[t, 1]);
    md.program.functions[0].params[2].alias = Some(1);
    let dlayer = md.splat(0, Element::S32, &[t, 1], 1);
    let dstarts = md.op(0, Op::Concatenate { dim: 1 }, &[dlayer, dpage, dslot], (Element::S32, &[t, 3]));
    let dq_lo = md.op(0, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[dq], (Element::Bf16, &[t, hq, half]));
    let dq_hi = md.op(0, Op::Slice { start: vec![0, 0, half], stride: vec![1, 1, 1] }, &[dq], (Element::Bf16, &[t, hq, half]));
    let dq_neg = md.op(0, Op::Unary(Unary::Negate), &[dq_hi], (Element::Bf16, &[t, hq, half]));
    let dq_cat = md.op(0, Op::Concatenate { dim: 2 }, &[dq_neg, dq_lo], (Element::Bf16, &[t, hq, d]));
    let dq_out = md.op(0, Op::Convert, &[dq_cat], (Element::F32, &[t, hq, d]));
    let dk_lo = md.op(0, Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] }, &[dk], (Element::Bf16, &[t, hk, half]));
    let dk_hi = md.op(0, Op::Slice { start: vec![0, 0, half], stride: vec![1, 1, 1] }, &[dk], (Element::Bf16, &[t, hk, half]));
    let dk_neg = md.op(0, Op::Unary(Unary::Negate), &[dk_hi], (Element::Bf16, &[t, hk, half]));
    let dk_cat = md.op(0, Op::Concatenate { dim: 2 }, &[dk_neg, dk_lo], (Element::Bf16, &[t, hk, d]));
    let dkv_out = md.op(0, scatter_op, &[dkv, dstarts, dk_cat], (Element::Bf16, &[2, hk, 4, 8, d]));
    let dprog = md.returns(&[dq_out, dkv_out]);
    let dcompiled = compile(dprog.clone(), &opts, &b300).expect("compile decode 3-way concat scatter");
    dcompiled.program.clone().checked().expect("decode prog checked");
    assert_eq!(dcompiled.outputs[1], dcompiled.inputs[2], "donated kv_cache must stay in place");
    let dfused = fuse_main_frame(&dprog, &b300, &[(1, 2)]);
    let loop_works: Vec<_> = dfused
        .work
        .iter()
        .filter_map(|w| match &w.doing {
            crate::frames::Doing::Loops(loops) => Some(loops),
            _ => None,
        })
        .collect();
    assert_eq!(
        loop_works.len(),
        1,
        "3-way index Concat must inline into Scatter so Q RoPE and KV scatter pack into 1 launch"
    );
    assert!(
        loop_works[0]
            .parts
            .iter()
            .all(|p| !p.nodes.iter().any(|n| matches!(n, rime_xla::loops::Node::Select(..)))),
        "packed Q RoPE + KV scatter parts must be 100% select-free"
    );
    let dpage_vals: Vec<i32> = (0..t as i32).map(|i| i % 4).collect();
    let dslot_vals: Vec<i32> = (0..t as i32).collect();
    let dinputs: Vec<Vec<u8>> = vec![
        pack_bf16(&q_f),
        pack_bf16(&k_f),
        pack_bf16(&kv_f),
        dpage_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        dslot_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ];
    let dhost = compile(dprog, &opts, &Target::default()).expect("compile decode host");
    assert_eq!(
        run(&dcompiled, &vec![dinputs.clone()]),
        run(&dhost, &vec![dinputs]),
        "3-way inlined Scatter starts + packed Q RoPE must match Host bit-for-bit"
    );

    // 5-operand aligned innermost Concat -> Convert splits directly into 5 select-free parts,
    // whereas 3-operand unaligned Concat([3, 5, 120]) -> Negate stays a 3-part root + consumer.
    // Use `64` / `32` rows so vectorized step counts exceed `BLOCK` (256) and stay `Doing::Loops`.
    let mut mn = Maker::new(42103);
    let p5: Vec<Value> = (0..5).map(|_| mn.param(Element::Bf16, &[64, 8])).collect();
    let c5 = mn.op(0, Op::Concatenate { dim: 1 }, &p5, (Element::Bf16, &[64, 40]));
    let o5 = mn.op(0, Op::Convert, &[c5], (Element::F32, &[64, 40]));
    let u0 = mn.param(Element::Bf16, &[32, 3]);
    let u1 = mn.param(Element::Bf16, &[32, 5]);
    let u2 = mn.param(Element::Bf16, &[32, 120]);
    let c3_unaligned = mn.op(0, Op::Concatenate { dim: 1 }, &[u0, u1, u2], (Element::Bf16, &[32, 128]));
    let o3_unaligned = mn.op(0, Op::Unary(Unary::Negate), &[c3_unaligned], (Element::Bf16, &[32, 128]));
    let nprog = mn.returns(&[o5, o3_unaligned]);
    let ncompiled = compile(nprog.clone(), &opts, &b300).expect("compile n-way concat prog");
    ncompiled.program.clone().checked().expect("n-way prog checked");
    let nfused = fuse_main_frame(&nprog, &b300, &[]);
    let mut split5_f32_parts = 0usize;
    let mut unaligned_root_parts = 0usize;
    for work in &nfused.work {
        if let crate::frames::Doing::Loops(loops) = &work.doing {
            for part in &loops.parts {
                let selects = part
                    .nodes
                    .iter()
                    .filter(|n| matches!(n, rime_xla::loops::Node::Select(..)))
                    .count();
                assert_eq!(selects, 0, "neither aligned 5-way split nor unaligned 3-way root may emit Select");
                if part.dims.as_slice() == [64, 8]
                    && part.stores.iter().any(|s| loops.outputs[s.output].ty == rime_xla::loops::Ty::F32)
                {
                    split5_f32_parts += 1;
                }
                if matches!(part.dims.as_slice(), [32, 3] | [32, 5] | [32, 120]) {
                    unaligned_root_parts += 1;
                }
            }
        }
    }
    assert_eq!(split5_f32_parts, 5, "5-operand aligned innermost Concat must split into 5 select-free F32 parts");
    assert_eq!(unaligned_root_parts, 3, "3-operand unaligned Concat must materialize cleanly as a 3-part root");
    let ninputs: Vec<Vec<u8>> = (0..5)
        .map(|k| pack_bf16(&(0..512).map(|i| ((k * 512 + i) % 37) as f32 * 0.25).collect::<Vec<_>>()))
        .chain([
            pack_bf16(&(0..96).map(|i| (i % 17) as f32 + 1.0).collect::<Vec<_>>()),
            pack_bf16(&(0..160).map(|i| -((i % 23) as f32) * 0.5).collect::<Vec<_>>()),
            pack_bf16(&(0..3840).map(|i| ((i % 19) as f32) * 0.125).collect::<Vec<_>>()),
        ])
        .collect();
    let nhost = compile(nprog, &opts, &Target::default()).expect("compile n-way host");
    assert_eq!(
        run(&ncompiled, &vec![ninputs.clone()]),
        run(&nhost, &vec![ninputs]),
        "5-way split and 3-way unaligned root must match Host bit-for-bit"
    );
}

#[test]
fn large_grid_coalesced_row_folds_stay_warp_shared_and_fused() {
    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let b300_target = Target::cuda_offline("b300:1", &[]).expect("b300:1 target");
    let opts = Options::default();

    // 1. Strided QKV head norm exceeding `resident / WARP`: on 1-SM B200 (`resident = 2048`,
    //    `resident / 32 = 64` rows), `[16, 48, 128]` sliced into Q (`512` rows > 64) + K (`128`
    //    rows > 64) fuses and matches Host parity, and compiles cleanly at B300 4160-token scale.
    let build_head_norm = |batch: u64, seed: u64| {
        let mut maker = Maker::new(seed);
        let qkv = maker.param(Element::F32, &[batch, 48, 128]);
        let norm_heads = |maker: &mut Maker, first: u64, heads: u64| {
            let x = maker.op(
                0,
                Op::Slice { start: vec![0, first, 0], stride: vec![1, 1, 1] },
                &[qkv],
                (Element::F32, &[batch, heads, 128]),
            );
            let sq = maker.op(0, Op::Binary(Binary::Multiply), &[x, x], (Element::F32, &[batch, heads, 128]));
            let sum = maker.reduce(0, sq, &[2], Binary::Add, 0);
            let eps = maker.splat(0, Element::F32, &[batch, heads], 1);
            let denom = maker.op(0, Op::Binary(Binary::Add), &[sum, eps], (Element::F32, &[batch, heads]));
            let inv = maker.op(0, Op::Unary(Unary::Rsqrt), &[denom], (Element::F32, &[batch, heads]));
            let bcast = maker.op(0, Op::Broadcast { dims: vec![0, 1] }, &[inv], (Element::F32, &[batch, heads, 128]));
            maker.op(0, Op::Binary(Binary::Multiply), &[x, bcast], (Element::F32, &[batch, heads, 128]))
        };
        let q = norm_heads(&mut maker, 0, 32);
        let k = norm_heads(&mut maker, 32, 8);
        (maker.returns(&[q, k]), maker.random)
    };
    let (hn_small, mut rng_hn) = build_head_norm(16, 31);
    let (c_hn, f_hn, w_hn) = both_on(&hn_small, &mut rng_hn, one_sm);
    assert_eq!(launch_names(&c_hn), vec!["loops"]);
    near(&f_hn, &w_hn, &c_hn);

    // Real 148-SM B300 prefill shape: `[4160, 48, 128]` -> `133,120` Q rows + `33,280` K rows.
    let (hn_b300, _) = build_head_norm(4160, 32);
    let c_hn_b300 = compile(hn_b300, &opts, &b300_target).expect("compile B300 prefill head norm");
    assert_eq!(launch_names(&c_hn_b300), vec!["loops"]);

    // 2. Coalesced 2D trailing fold `[128, 4, 32]` reduced over `[1, 2]` + broadcast shift on
    //    1-SM B200 (`128 > 64`) coalesces `[4, 32] -> 128` and matches Host bit-for-bit.
    let mut m2d = Maker::new(33);
    let x2d = m2d.param(Element::S32, &[128, 4, 32]);
    let s2d = m2d.reduce(0, x2d, &[1, 2], Binary::Add, 0);
    let b2d = m2d.op(0, Op::Broadcast { dims: vec![0] }, &[s2d], (Element::S32, &[128, 4, 32]));
    let y2d = m2d.op(0, Op::Binary(Binary::Subtract), &[x2d, b2d], (Element::S32, &[128, 4, 32]));
    let p2d = m2d.returns(&[y2d]);
    let (_, f2d, w2d) = both_on(&p2d, &mut m2d.random, one_sm);
    assert_eq!(f2d, w2d);

    // 3. Large-row Softmax above `resident / 32` verified with Host parity on 1-SM B200
    //    (`[128, 256]`) and offline on 148-SM B300 (`[16384, 256]`).
    let (sm_1sm, mut rng_sm) = softmax_program(128, 256, 34);
    let (c_sm, f_sm, w_sm) = both_on(&sm_1sm, &mut rng_sm, one_sm);
    near(&f_sm, &w_sm, &c_sm);

    let (sm_b300, _) = softmax_program(16_384, 256, 35);
    let _c_sm_b300 = compile(sm_b300, &opts, &b300_target).expect("compile B300 16k softmax");

    // 4. Column and non-contiguous multi-axis reductions match Host parity.
    let mut m_col = Maker::new(36);
    let x_col = m_col.param(Element::S32, &[128, 128]);
    let r_col = m_col.reduce(0, x_col, &[0], Binary::Add, 0);
    let p_col = m_col.returns(&[r_col]);
    let (_, f_col, w_col) = both_on(&p_col, &mut m_col.random, one_sm);
    assert_eq!(f_col, w_col);

    let mut m_str = Maker::new(37);
    let x_str = m_str.param(Element::S32, &[33, 128, 32]);
    let r_str = m_str.reduce(0, x_str, &[0, 2], Binary::Add, 0);
    let p_str = m_str.returns(&[r_str]);
    let (_, f_str, w_str) = both_on(&p_str, &mut m_str.random, one_sm);
    assert_eq!(f_str, w_str);

    let mut m_grp = Maker::new(38);
    let x_grp = m_grp.param(Element::S32, &[8, 8, 128, 32]);
    let r_grp = m_grp.reduce(0, x_grp, &[0, 1, 3], Binary::Add, 0);
    let p_grp = m_grp.returns(&[r_grp]);
    let (_, f_grp, w_grp) = both_on(&p_grp, &mut m_grp.random, one_sm);
    assert_eq!(f_grp, w_grp);

    // 5. Non-neutral initializers across warp-shared standalone, fused-then, dynamic-init,
    //    split-stage, and multi-output tuple reductions must apply the initializer exactly once.
    // 5a. Standalone warp-shared S32 Add(init=3) on [128, 32] (above resident/32 = 64).
    let mut m_add = Maker::new(39);
    let x_add = m_add.param(Element::S32, &[128, 32]);
    let r_add = m_add.reduce(0, x_add, &[1], Binary::Add, 3);
    let p_add = m_add.returns(&[r_add]);
    let (_, f_add, w_add) = both_on(&p_add, &mut m_add.random, one_sm);
    assert_eq!(f_add, w_add, "warp-shared Add(init=3) must match Host once-initialized sum");

    // 5b. Fused-then warp-shared S32 Add(init=3), Multiply(init=2 on odd inputs), and Xor(init=7).
    let mut m_then = Maker::new(40);
    let x_t = m_then.param(Element::S32, &[128, 32]);
    let r_t = m_then.reduce(0, x_t, &[1], Binary::Add, 3);
    let b_t = m_then.op(0, Op::Broadcast { dims: vec![0] }, &[r_t], (Element::S32, &[128, 32]));
    let y_t = m_then.op(0, Op::Binary(Binary::Add), &[x_t, b_t], (Element::S32, &[128, 32]));
    let one_s32 = m_then.splat(0, Element::S32, &[128, 32], 1);
    let x_odd = m_then.op(0, Op::Binary(Binary::Or), &[x_t, one_s32], (Element::S32, &[128, 32]));
    let r_mul = m_then.reduce(0, x_odd, &[1], Binary::Multiply, 2);
    let r_xor = m_then.reduce(0, x_t, &[1], Binary::Xor, 7);
    let p_then = m_then.returns(&[y_t, r_mul, r_xor]);
    let (_, f_then, w_then) = both_on(&p_then, &mut m_then.random, one_sm);
    assert_eq!(f_then, w_then, "fused-then Add(3), Multiply(2), and Xor(7) must match Host");

    // 5c. Runtime dynamic scalar initializer fused into a warp-shared F32 row fold + then epilogue.
    let mut m_dyn = Maker::new(41);
    let x_dyn = m_dyn.param(Element::F32, &[128, 64]);
    let init_dyn = m_dyn.param(Element::F32, &[]);
    let add_f32 = m_dyn.combine(Element::F32, Binary::Add);
    let r_dyn = m_dyn.op(0, Op::Reduce { dims: vec![1], body: add_f32 }, &[x_dyn, init_dyn], (Element::F32, &[128]));
    let b_dyn = m_dyn.op(0, Op::Broadcast { dims: vec![0] }, &[r_dyn], (Element::F32, &[128, 64]));
    let y_dyn = m_dyn.op(0, Op::Binary(Binary::Subtract), &[x_dyn, b_dyn], (Element::F32, &[128, 64]));
    let p_dyn = m_dyn.returns(&[y_dyn]);
    let (c_dyn, f_dyn, w_dyn) = both_on(&p_dyn, &mut m_dyn.random, one_sm);
    near(&f_dyn, &w_dyn, &c_dyn);

    // 5d. Multi-stage split reduction with non-neutral Add(3) standalone and Add(5) fused into a
    //     consumer, plus multi-output tuple (Add(3), Max(-100)).
    let mut m_split = Maker::new(42);
    let x_sp = m_split.param(Element::S32, &[1, 66_000]);
    let r_sp = m_split.reduce(0, x_sp, &[1], Binary::Add, 3);
    let x_sp2 = m_split.param(Element::S32, &[1, 66_000]);
    let bias = m_split.param(Element::S32, &[1]);
    let r_sp2 = m_split.reduce(0, x_sp2, &[1], Binary::Add, 5);
    let y_sp2 = m_split.op(0, Op::Binary(Binary::Add), &[r_sp2, bias], (Element::S32, &[1]));
    let p_split = m_split.returns(&[r_sp, y_sp2]);
    let (_, f_split, w_split) = both_on(&p_split, &mut m_split.random, one_sm);
    assert_eq!(f_split, w_split, "split-stage Add(3) standalone & Add(5) fused must apply init once");

    let mut m_tup = Maker::new(43);
    let xt0 = m_tup.param(Element::S32, &[128, 32]);
    let xt1 = m_tup.param(Element::S32, &[128, 32]);
    let init_s = m_tup.splat(0, Element::S32, &[], 3);
    let init_m = m_tup.splat(0, Element::S32, &[], -100);
    let tbody = m_tup.body(&[init_s, init_m, init_s, init_m]);
    let [h0, h1, e0, e1] = m_tup.program.bodies[tbody].args[..] else { unreachable!() };
    let n0 = m_tup.op(tbody, Op::Binary(Binary::Add), &[h0, e0], (Element::S32, &[]));
    let n1 = m_tup.op(tbody, Op::Binary(Binary::Maximum), &[h1, e1], (Element::S32, &[]));
    m_tup.program.bodies[tbody].results = vec![n0, n1];
    let r_sum = m_tup.value(Element::S32, &[128]);
    let r_max = m_tup.value(Element::S32, &[128]);
    m_tup.node(0, Op::Reduce { dims: vec![1], body: tbody }, &[xt0, xt1, init_s, init_m], vec![r_sum, r_max]);
    let p_tup = m_tup.returns(&[r_sum, r_max]);
    let (_, f_tup, w_tup) = both_on(&p_tup, &mut m_tup.random, one_sm);
    assert_eq!(f_tup, w_tup, "tuple Reduce(Add(3), Maximum(-100)) must apply Add init once");
}

/// Production `composed::sort` shares `rime-ptx`'s radix-key recognition via `sort_passes_for`:
/// on SM86 (`99 KiB` SMEM), a `3 x 256` `U32` key + `12 x U64` payload (`100 B/elem`) top-8 sort
/// takes the direct single-launch `0 B`-SMEM warp-bitonic path (zero separate gathers), while a
/// non-radix `U64` key of the same width stays conservative and lowers cleanly via index gathers.
#[test]
fn sm86_wide_payload_radix_sort_uses_direct_zero_smem_warp_bitonic() {
    let sm86 = Target::cuda_offline("sm86:1", &[])
        .expect("sm86 offline target")
        .device
        .expect("sm86 device");
    let build_sort_top8 = |key_el: Element, seed: u64| -> (Program, Random) {
        let mut m = Maker::new(seed);
        let mut operands = Vec::with_capacity(13);
        let mut arg_shapes = Vec::with_capacity(26);
        let key_in = m.param(key_el, &[3, 256]);
        operands.push(key_in);
        let k_sc = m.value(key_el, &[]);
        arg_shapes.extend([k_sc, k_sc]);
        let u64_sc = m.value(Element::U64, &[]);
        for _ in 0..12 {
            operands.push(m.param(Element::U64, &[3, 256]));
            arg_shapes.extend([u64_sc, u64_sc]);
        }
        let less = m.body(&arg_shapes);
        let (a0, a1) = (m.program.bodies[less].args[0], m.program.bodies[less].args[1]);
        let cmp = m.op(less, Op::Compare(Compare::Lt), &[a0, a1], (Element::Pred, &[]));
        m.program.bodies[less].results = vec![cmp];
        let mut sorted_vals = Vec::with_capacity(13);
        for &op in &operands {
            let el = m.program.values[op].element;
            sorted_vals.push(m.value(el, &[3, 256]));
        }
        m.node(0, Op::Sort { dim: 1, body: less }, &operands, sorted_vals.clone());
        let mut top8 = Vec::with_capacity(13);
        for v in sorted_vals {
            let el = m.program.values[v].element;
            top8.push(m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[v], (el, &[3, 8])));
        }
        (m.returns(&top8), m.random)
    };

    // 1. Direct zero-SMEM warp bitonic on SM86 (`U32` key + `12 x U64` = 100 B/elem): 1 launch,
    //    0 B SMEM, 0 barriers, 0 separate gather loops, exact Host parity.
    let (prog_u32, mut rng_u32) = build_sort_top8(Element::U32, 861);
    let (c_u32, f_u32, w_u32) = both_on(&prog_u32, &mut rng_u32, sm86);
    assert_eq!(launch_names(&c_u32), vec!["sort"], "SM86 100B radix sort must pick direct single-launch warp bitonic");
    let sort_launch = c_u32
        .steps
        .iter()
        .find_map(|s| match &s.action {
            Action::Launch(k) if k.name == "sort" => k.launches.first(),
            _ => None,
        })
        .expect("sort launch");
    assert_eq!(sort_launch.code.abi.smem_bytes, 0);
    assert!(!sort_launch.code.ptx.contains("bar.sync"));
    assert!(sort_launch.code.ptx.contains("shfl.sync"));
    assert_eq!(f_u32, w_u32);

    // 2. Non-radix `U64` key + `12 x U64` (104 B/elem) on SM86 stays conservative on `is_fetched=false`
    //    and lowers via `is_fetched=true` (`sort` + `loops` gathers) with exact Host parity.
    let (prog_u64, mut rng_u64) = build_sort_top8(Element::U64, 862);
    let (c_u64, f_u64, w_u64) = both_on(&prog_u64, &mut rng_u64, sm86);
    let names_u64 = launch_names(&c_u64);
    assert!(
        names_u64.contains(&"sort") && names_u64.contains(&"loops"),
        "SM86 104B non-radix U64 sort must stay conservative and use index gathers, got {names_u64:?}"
    );
    assert_eq!(f_u64, w_u64);

    // 3a. Valid scalar comparator wrapped in singleton `[1]` reshapes (`[] -> [1]`, compare `[1]`,
    //     `[1] -> []`) normalizes to the same scalar lookup key, hits zero-SMEM warp bitonic, and
    //     matches Host output parity.
    let mut m_s1 = Maker::new(863);
    let x_s1 = m_s1.param(Element::U32, &[3, 256]);
    let s_s1 = m_s1.value(Element::U32, &[]);
    let less_s1 = m_s1.body(&[s_s1, s_s1]);
    let [sa0, sa1] = m_s1.program.bodies[less_s1].args[..] else { unreachable!() };
    let r0 = m_s1.op(less_s1, Op::Reshape, &[sa0], (Element::U32, &[1]));
    let r1 = m_s1.op(less_s1, Op::Reshape, &[sa1], (Element::U32, &[1]));
    let rc = m_s1.op(less_s1, Op::Compare(Compare::Lt), &[r0, r1], (Element::Pred, &[1]));
    let rb = m_s1.op(less_s1, Op::Reshape, &[rc], (Element::Pred, &[]));
    m_s1.program.bodies[less_s1].results = vec![rb];
    let sorted_s1 = m_s1.value(Element::U32, &[3, 256]);
    m_s1.node(0, Op::Sort { dim: 1, body: less_s1 }, &[x_s1], vec![sorted_s1]);
    let (c_s1, f_s1, w_s1) = both_on(&m_s1.returns(&[sorted_s1]), &mut m_s1.random, sm86);
    assert_eq!(launch_names(&c_s1), vec!["sort"]);
    assert_eq!(f_s1, w_s1, "singleton-reshaped comparator must sort with exact Host parity");

    // 3b. Genuinely unsupported multi-element `[2]` comparator intermediate refuses cleanly with
    //     `Unimplemented` instead of panicking.
    let sm86_target = Target::cuda_offline("sm86:1", &[]).expect("sm86 target");
    let mut m_multi = Maker::new(864);
    let x_m = m_multi.param(Element::U32, &[3, 256]);
    let s_m = m_multi.value(Element::U32, &[]);
    let less_m = m_multi.body(&[s_m, s_m]);
    let [ma0, ma1] = m_multi.program.bodies[less_m].args[..] else { unreachable!() };
    let b0 = m_multi.op(less_m, Op::Broadcast { dims: vec![] }, &[ma0], (Element::U32, &[2]));
    let b1 = m_multi.op(less_m, Op::Broadcast { dims: vec![] }, &[ma1], (Element::U32, &[2]));
    let mc = m_multi.op(less_m, Op::Compare(Compare::Lt), &[b0, b1], (Element::Pred, &[2]));
    let ms = m_multi.op(less_m, Op::Slice { start: vec![0], stride: vec![1] }, &[mc], (Element::Pred, &[1]));
    let mr = m_multi.op(less_m, Op::Reshape, &[ms], (Element::Pred, &[]));
    m_multi.program.bodies[less_m].results = vec![mr];
    let sorted_m = m_multi.value(Element::U32, &[3, 256]);
    m_multi.node(0, Op::Sort { dim: 1, body: less_m }, &[x_m], vec![sorted_m]);
    let err = compile(m_multi.returns(&[sorted_m]), &Options::default(), &sm86_target)
        .expect_err("multi-element comparator intermediates must be refused cleanly");
    assert_eq!(err.code, crate::Code::Unimplemented, "unexpected error: {err:?}");
}

/// Parallel multi-stage reductions (such as global gradient-norm `sum(g_i^2)` across many
/// independent parameter tensors) pack at their true DAG depth in `beside()` instead of
/// serializing Stage 1 of tensor `i+1` into Stage 2 of tensor `i` (`N+1` launches -> 2 launches),
/// while never hoisting shrinking loops across non-`Loops` barriers/kernels.
#[test]
fn parallel_split_reductions_pack_by_dag_depth_in_beside() {
    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let mut m = Maker::new(901);
    let mut partials = Vec::with_capacity(16);
    for _ in 0..16 {
        let g = m.param(Element::S32, &[1, 66_000]);
        let sq = m.op(0, Op::Binary(Binary::Multiply), &[g, g], (Element::S32, &[1, 66_000]));
        let s = m.reduce(0, sq, &[1], Binary::Add, 0);
        partials.push(s);
    }
    let mut total = partials[0];
    for &p in &partials[1..] {
        total = m.op(0, Op::Binary(Binary::Add), &[total, p], (Element::S32, &[1]));
    }
    let prog = m.returns(&[total]);
    let (c, f, w) = both_on(&prog, &mut m.random, one_sm);
    let names = launch_names(&c);
    assert!(
        names.len() <= 3,
        "16 parallel split-fold grad norms must pack by DAG depth into <=3 launches, got {}",
        names.len()
    );
    assert_eq!(f, w, "DAG-depth packed parallel split reductions must match Host exactly");
}

/// Plain `rime.row_norm_fwd` on a sole-use non-contiguous row-contiguous `Op::Slice` (such as
/// Qwen3 QK-norm sliced from fused `[tokens, 6144]` QKV) inlines into warp-shared `FoldCache`
/// `rime_loops`, eliminating the strided copy kernel + temp buffer and packing Q-norm and K-norm
/// into one single launch, while contiguous/multi-use/accurate/unaligned calls stay on `rime.row_norm_fwd`.
#[test]
fn strided_slice_plain_row_norm_fwd_inlines_into_single_launch_loops() {
    use crate::program::Setting;

    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let b300_target = Target::cuda_offline("b300:1", &[]).expect("B300 target");
    let opts = Options::default();

    // 1. Qwen3-style fused QKV `[tokens, 6144]` BF16 -> strided Q `[tokens*32, 128]` + K `[tokens*8, 128]`
    //    both calling `rime.row_norm_fwd` (inference: msq dead; training: msq live).
    let build_qkv_qk_norm = |tokens: u64, training: bool, seed: u64| -> (Program, Random) {
        let mut m = Maker::new(seed);
        let qkv = m.param(Element::Bf16, &[tokens, 6144]);
        let w_dt = if training { Element::Bf16 } else { Element::F32 };
        let wq = m.param(w_dt, &[128]);
        let wk = m.param(w_dt, &[128]);
        let q_sl = m.op(
            0,
            Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
            &[qkv],
            (Element::Bf16, &[tokens, 4096]),
        );
        let q_2d = m.op(0, Op::Reshape, &[q_sl], (Element::Bf16, &[tokens * 32, 128]));
        let q_comp = row_norm_fwd_composite(&mut m, (tokens * 32, 128), q_2d, wq, training);
        let yq = m.value(Element::Bf16, &[tokens * 32, 128]);
        let msq_q = m.value(Element::F32, &[tokens * 32]);
        m.node(0, Op::Composite(q_comp), &[q_2d, wq], vec![yq, msq_q]);

        let k_sl = m.op(
            0,
            Op::Slice { start: vec![0, 4096], stride: vec![1, 1] },
            &[qkv],
            (Element::Bf16, &[tokens, 1024]),
        );
        let k_2d = m.op(0, Op::Reshape, &[k_sl], (Element::Bf16, &[tokens * 8, 128]));
        let k_comp = row_norm_fwd_composite(&mut m, (tokens * 8, 128), k_2d, wk, training);
        let yk = m.value(Element::Bf16, &[tokens * 8, 128]);
        let msq_k = m.value(Element::F32, &[tokens * 8]);
        m.node(0, Op::Composite(k_comp), &[k_2d, wk], vec![yk, msq_k]);

        let rets: Vec<Value> = if training { vec![yq, msq_q, yk, msq_k] } else { vec![yq, yk] };
        (m.returns(&rets), m.random)
    };

    // 1a & 1b. Both inference (msq dead) and training (msq live, fused via
    //          `fuse_fold_into_consumers` with lane-0 `emit_stores_once` + `FoldCache` replay)
    //          inline Q-norm + K-norm and pack into 1 single warp-shared loops launch (0 copy!),
    //          verified on 1-SM B200 Host parity and 148-SM B300 `4160`-token real admission shape.
    for (label, training, seed) in [("inference", false, 61u64), ("training", true, 63)] {
        let (prog_1sm, mut rng) = build_qkv_qk_norm(16, training, seed);
        let (c_1sm, f_1sm, w_1sm) = both_on(&prog_1sm, &mut rng, one_sm);
        assert_eq!(launch_names(&c_1sm), vec!["loops"], "{label} strided Q+K row_norm_fwd must pack into 1 loops launch");
        near(&f_1sm, &w_1sm, &c_1sm);

        let (prog_b300, _) = build_qkv_qk_norm(4160, training, seed + 1);
        let c_b300 = compile(prog_b300, &opts, &b300_target)
            .unwrap_or_else(|e| panic!("compile B300 4160-token {label} Q+K norm: {e}"));
        assert_eq!(launch_names(&c_b300), vec!["loops"], "B300 4160-token {label} Q+K norm must be 1 loops launch");
    }

    // 1c. `fuse_fold_into_consumers` respects `Op::Barrier` fences and shifted-row reads without
    //     miscompiling or losing Host parity: `msq` crosses a barrier before `y` reads it.
    {
        let mut m = Maker::new(69);
        let x = m.param(Element::Bf16, &[16, 128]);
        let x32 = m.op(0, Op::Convert, &[x], (Element::F32, &[16, 128]));
        let sq = m.op(0, Op::Binary(Binary::Multiply), &[x32, x32], (Element::F32, &[16, 128]));
        let sum = m.reduce(0, sq, &[1], Binary::Add, 0);
        let fenced = m.op(0, Op::Barrier, &[sum], (Element::F32, &[16]));
        let bcast = m.op(0, Op::Broadcast { dims: vec![0] }, &[fenced], (Element::F32, &[16, 128]));
        let y = m.op(0, Op::Binary(Binary::Add), &[x32, bcast], (Element::F32, &[16, 128]));
        let p = m.returns(&[y, fenced]);
        let (c, f, w) = both_on(&p, &mut m.random, one_sm);
        assert_eq!(launch_names(&c).len(), 2, "Op::Barrier must prevent fold-into-consumer merge");
        near(&f, &w, &c);
    }

    // 2. Negative controls: contiguous full input, ALIGN-aligned dim-0 slice, multi-use slice,
    //    `accurate=true`, odd outer stride `[16, 129]`, and singleton-from-wider `[4, 128, 1]`
    //    from `[4, 256, 2]` must all stay on `rime.row_norm_fwd`.
    let check_stays_row_norm = |label: &str, prog: Program| {
        let compiled = compile(prog, &opts, &b300_target).unwrap_or_else(|e| panic!("{label}: {e}"));
        let names = launch_names(&compiled);
        assert!(names.contains(&"rime.row_norm_fwd"), "{label} must stay on rime.row_norm_fwd, got {names:?}");
    };

    // 2a. Contiguous full input.
    {
        let mut m = Maker::new(64);
        let x = m.param(Element::Bf16, &[128, 128]);
        let w = m.param(Element::F32, &[128]);
        let comp = row_norm_fwd_composite(&mut m, (128, 128), x, w, false);
        let y = m.value(Element::Bf16, &[128, 128]);
        let msq = m.value(Element::F32, &[128]);
        m.node(0, Op::Composite(comp), &[x, w], vec![y, msq]);
        check_stays_row_norm("contiguous full input", m.returns(&[y]));
    }
    // 2b. Contiguous ALIGN-aligned dim-0 slice (`offset = 2*128*2 = 512 B % 256 == 0`).
    {
        let mut m = Maker::new(65);
        let x = m.param(Element::Bf16, &[8, 128]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(0, Op::Slice { start: vec![2, 0], stride: vec![1, 1] }, &[x], (Element::Bf16, &[4, 128]));
        let comp = row_norm_fwd_composite(&mut m, (4, 128), sl, w, false);
        let y = m.value(Element::Bf16, &[4, 128]);
        let msq = m.value(Element::F32, &[4]);
        m.node(0, Op::Composite(comp), &[sl, w], vec![y, msq]);
        check_stays_row_norm("aligned contiguous dim-0 slice", m.returns(&[y]));
    }
    // 2c. Multi-use strided slice (`sl` also returned directly).
    {
        let mut m = Maker::new(66);
        let qkv = m.param(Element::Bf16, &[16, 256]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[qkv], (Element::Bf16, &[16, 128]));
        let comp = row_norm_fwd_composite(&mut m, (16, 128), sl, w, false);
        let y = m.value(Element::Bf16, &[16, 128]);
        let msq = m.value(Element::F32, &[16]);
        m.node(0, Op::Composite(comp), &[sl, w], vec![y, msq]);
        check_stays_row_norm("multi-use strided slice", m.returns(&[y, sl]));
    }
    // 2d. `accurate = true` on strided slice.
    {
        let mut m = Maker::new(67);
        let qkv = m.param(Element::Bf16, &[16, 256]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[qkv], (Element::Bf16, &[16, 128]));
        let mut comp = row_norm_fwd_composite(&mut m, (16, 128), sl, w, false);
        comp.attrs.push(("accurate".into(), Setting::Bool(true)));
        let y = m.value(Element::Bf16, &[16, 128]);
        let msq = m.value(Element::F32, &[16]);
        m.node(0, Op::Composite(comp), &[sl, w], vec![y, msq]);
        check_stays_row_norm("accurate=true strided slice", m.returns(&[y]));
    }
    // 2e. Odd outer stride (`129 * 2 = 258 B`, not 4-byte aligned).
    {
        let mut m = Maker::new(68);
        let qkv = m.param(Element::Bf16, &[16, 129]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[qkv], (Element::Bf16, &[16, 128]));
        let comp = row_norm_fwd_composite(&mut m, (16, 128), sl, w, false);
        let y = m.value(Element::Bf16, &[16, 128]);
        let msq = m.value(Element::F32, &[16]);
        m.node(0, Op::Composite(comp), &[sl, w], vec![y, msq]);
        check_stays_row_norm("odd outer stride slice", m.returns(&[y]));
    }
    // 2f. Singleton trailing slice out of wider dim (`[4, 256, 2] -> [4, 128, 1] -> [4, 128]` has stride 2).
    {
        let mut m = Maker::new(69);
        let src = m.param(Element::Bf16, &[4, 256, 2]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(
            0,
            Op::Slice { start: vec![0, 0, 0], stride: vec![1, 1, 1] },
            &[src],
            (Element::Bf16, &[4, 128, 1]),
        );
        let r = m.op(0, Op::Reshape, &[sl], (Element::Bf16, &[4, 128]));
        let comp = row_norm_fwd_composite(&mut m, (4, 128), r, w, false);
        let y = m.value(Element::Bf16, &[4, 128]);
        let msq = m.value(Element::F32, &[4]);
        m.node(0, Op::Composite(comp), &[r, w], vec![y, msq]);
        check_stays_row_norm("non-unit stride via trailing singleton slice", m.returns(&[y]));
    }
    // 2g. Contiguous 3D slice `[2, 8, 128]` -> `[1, 4, 128]` starting `[1, 2, 0]` (`offset = 2560 B % 256 == 0`).
    {
        let mut m = Maker::new(70);
        let src = m.param(Element::Bf16, &[2, 8, 128]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(
            0,
            Op::Slice { start: vec![1, 2, 0], stride: vec![1, 1, 1] },
            &[src],
            (Element::Bf16, &[1, 4, 128]),
        );
        let r = m.op(0, Op::Reshape, &[sl], (Element::Bf16, &[4, 128]));
        let comp = row_norm_fwd_composite(&mut m, (4, 128), r, w, false);
        let y = m.value(Element::Bf16, &[4, 128]);
        let msq = m.value(Element::F32, &[4]);
        m.node(0, Op::Composite(comp), &[r, w], vec![y, msq]);
        check_stays_row_norm("contiguous 3D ALIGN-aligned slice", m.returns(&[y]));
    }
    // 2h. Explicit launch overrides (`threads_per_block`, `uses_pdl`) on a strided slice stay on `rime.row_norm_fwd`.
    for (label, attr) in [
        ("explicit threads_per_block override", ("threads_per_block", Setting::Integer(256))),
        ("explicit uses_pdl override", ("uses_pdl", Setting::Bool(true))),
    ] {
        let mut m = Maker::new(71);
        let qkv = m.param(Element::Bf16, &[16, 256]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[qkv], (Element::Bf16, &[16, 128]));
        let mut comp = row_norm_fwd_composite(&mut m, (16, 128), sl, w, false);
        comp.attrs.push((attr.0.into(), attr.1));
        let y = m.value(Element::Bf16, &[16, 128]);
        let msq = m.value(Element::F32, &[16]);
        m.node(0, Op::Composite(comp), &[sl, w], vec![y, msq]);
        check_stays_row_norm(label, m.returns(&[y]));
    }
    // 2i. Malformed `rime.row_norm_fwd` (missing required `kind` attr) on a strided slice is still declined.
    {
        let mut m = Maker::new(72);
        let qkv = m.param(Element::Bf16, &[16, 256]);
        let w = m.param(Element::F32, &[128]);
        let sl = m.op(0, Op::Slice { start: vec![0, 0], stride: vec![1, 1] }, &[qkv], (Element::Bf16, &[16, 128]));
        let mut comp = row_norm_fwd_composite(&mut m, (16, 128), sl, w, false);
        comp.attrs.retain(|(k, _)| k != "kind");
        let y = m.value(Element::Bf16, &[16, 128]);
        let msq = m.value(Element::F32, &[16]);
        m.node(0, Op::Composite(comp), &[sl, w], vec![y, msq]);
        assert!(
            compile(m.returns(&[y]), &opts, &b300_target).is_err(),
            "missing required kind attr on strided rime.row_norm_fwd must still be declined by Stage 4"
        );
    }
}

/// Runs `partition -> simplify -> frames -> Fuser::frame` on `program` for `target`, returning the
/// fused main `Frame` for structural inspection of `Doing::Loops` parts without duplicating setup.
fn fuse_main_frame(program: &Program, target: &Target, donated: &[(usize, usize)]) -> crate::frames::Frame {
    let opts = Options::default();
    let loop_target = rime_xla::loops::LoopTarget::new(
        target.device.as_ref().expect("target device"),
        target.sku().as_deref(),
    )
    .expect("loop target");
    let mut local = crate::partition::partition(program, &opts, target, true).expect("partition");
    crate::simplify::simplify(&mut local.program).expect("simplify");
    let (mut without, mut declined, mut refused) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let hosted = crate::spaces::hosted(&local.program).expect("hosted");
    let mut fresh = HashMap::new();
    let main = crate::frames::frames(
        &mut local,
        &hosted,
        Some(loop_target.parallelism()),
        (target, false),
        &mut without,
        &mut declined,
        &mut refused,
    )
    .expect("frames");
    let viewable: HashSet<Value> = main.args.iter().copied().collect();
    let constants = crate::flat::constants(&local.program);
    let aliases: Vec<(Value, Value)> = donated
        .iter()
        .map(|&(res_i, arg_i)| (main.results[res_i], main.args[arg_i]))
        .collect();
    let empty_winners = HashMap::new();
    let mut fuser = Fuser {
        program: &mut local.program,
        parallel: loop_target.parallelism(),
        views: Views::default(),
        constants,
        viewable: &viewable,
        updated: HashMap::new(),
        refused: BTreeSet::new(),
        hosted: &hosted,
        fresh: &mut fresh,
        winning_group_of: &empty_winners,
    };
    fuser.frame(main, &aliases)
}

/// Standalone and consumer-fused zero-interior `Op::Pad` (including negative truncating `low`,
/// innermost-axis vocab/feature padding, and outer-axis row padding) split into separate aligned
/// data and zero-read pad parts so loads and stores stay 16-byte vectorized with exact Host parity.
#[test]
fn pad_splits_into_vectorized_data_and_zero_read_pad_parts() {
    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let b300 = Target::cuda_offline("b300:1", &[]).expect("b300");
    let fused_loops = |program: &Program| -> Vec<rime_xla::loops::Loops> {
        fuse_main_frame(program, &b300, &[])
            .work
            .into_iter()
            .filter_map(|w| match w.doing {
                crate::frames::Doing::Loops(loops) => Some(*loops),
                _ => None,
            })
            .collect()
    };

    // 1. Standalone innermost-axis BF16 pad `[32, 64] -> [32, 80]` (`low=[0, 8], high=[0, 8]`)
    //    splits into 3 aligned parts (`[8, 64, 8]`): zero `Node::Start` in any part, zero loads
    //    of `x` in the two pad strips, and full 16B alignment on the data strip.
    {
        let mut m = Maker::new(81);
        let x = m.param(Element::Bf16, &[32, 64]);
        let pad_v = m.param(Element::Bf16, &[]);
        let padded = m.op(
            0,
            Op::Pad { low: vec![0, 8], interior: vec![0, 0] },
            &[x, pad_v],
            (Element::Bf16, &[32, 80]),
        );
        let prog = m.returns(&[padded]);
        let loops = fused_loops(&prog);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].parts.len(), 3, "innermost Pad [32,64]->[32,80] must split into 3 parts");
        assert!(
            loops[0].parts.iter().all(|p| !p.nodes.iter().any(|n| matches!(n, rime_xla::loops::Node::Start { .. }))),
            "split Pad must eliminate all Start::Padded clamps"
        );
        let pad_only_parts = loops[0]
            .parts
            .iter()
            .filter(|p| !p.nodes.iter().any(|n| matches!(n, rime_xla::loops::Node::Load { input, .. } if loops[0].inputs[*input].count > 1)))
            .count();
        assert_eq!(pad_only_parts, 2, "both low and high pad strips must read zero elements from x");
        let (compiled, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(launch_names(&compiled), vec!["loops"]);
        assert_eq!(found, wanted, "innermost-axis Pad [32,64]->[32,80] must match Host");
    }

    // 2. Consumer-fused `Convert(Pad(x))` with negative truncating `low = [0, -8]` on `[16, 72]`
    //    BF16 -> `[16, 80]` F32 splits `[0..64)` data + `[64..80)` pad in one vectorized launch.
    {
        let mut m = Maker::new(82);
        let x = m.param(Element::Bf16, &[16, 72]);
        let pad_v = m.param(Element::Bf16, &[]);
        let padded = m.op(
            0,
            Op::Pad { low: vec![0, -8], interior: vec![0, 0] },
            &[x, pad_v],
            (Element::Bf16, &[16, 80]),
        );
        let wide = m.op(0, Op::Convert, &[padded], (Element::F32, &[16, 80]));
        let prog = m.returns(&[wide]);
        let loops = fused_loops(&prog);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].parts.len(), 2, "fused Convert(Pad) with negative low must split into 2 parts");
        assert!(
            loops[0].parts.iter().all(|p| !p.nodes.iter().any(|n| matches!(n, rime_xla::loops::Node::Start { .. }))),
            "fused Convert(Pad) must eliminate Start::Padded"
        );
        let (compiled, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(launch_names(&compiled), vec!["loops"]);
        assert_eq!(found, wanted, "fused Convert(Pad) with negative low must match Host");
    }

    // 3. Standalone outer-axis pad `[32, 64] -> [48, 64]` (`low=[8, 0], high=[8, 0]`) splits into
    //    3 parts so padded rows read zero elements from `x`, and misaligned innermost pad `[16, 63] ->
    //    [16, 64]` still executes bit-exact without breaking store alignment.
    {
        let mut m = Maker::new(83);
        let x = m.param(Element::F32, &[32, 64]);
        let pad_v = m.param(Element::F32, &[]);
        let out_outer = m.op(
            0,
            Op::Pad { low: vec![8, 0], interior: vec![0, 0] },
            &[x, pad_v],
            (Element::F32, &[48, 64]),
        );
        let x_odd = m.param(Element::Bf16, &[16, 63]);
        let pad_h = m.param(Element::Bf16, &[]);
        let out_odd = m.op(
            0,
            Op::Pad { low: vec![0, 0], interior: vec![0, 0] },
            &[x_odd, pad_h],
            (Element::Bf16, &[16, 64]),
        );
        let prog = m.returns(&[out_outer, out_odd]);
        let loops = fused_loops(&prog);
        assert_eq!(loops.len(), 1);
        assert_eq!(
            loops[0].parts.len(),
            4,
            "outer-axis Pad must split into 3 parts while misaligned odd-innermost Pad stays 1 part"
        );
        let (_, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(found, wanted, "outer-axis and odd-innermost Pad must match Host");
    }
}

/// StableHLO `Op::Transpose` (pure batched `[3, 50, 40] -> [3, 40, 50]`, `NCHW -> NHWC`, and
/// fused `Convert(Transpose) + bias`) lowers through Stage 6 into coalesced bank-conflict-free
/// tiled SMEM `rime_loops` (`smem_bytes == 4224`, `bar.sync 0`) with exact Host parity.
#[test]
fn tiled_transpose_lowers_pure_and_fused_stablehlo_transposes_through_smem() {
    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let mut m = Maker::new(73);
    let x = m.param(Element::Bf16, &[3, 50, 40]);
    let t_batched = m.op(0, Op::Transpose { dims: vec![0, 2, 1] }, &[x], (Element::Bf16, &[3, 40, 50]));

    let w = m.param(Element::Bf16, &[96, 64]);
    let bias = m.param(Element::F32, &[96]);
    let wt = m.op(0, Op::Transpose { dims: vec![1, 0] }, &[w], (Element::Bf16, &[64, 96]));
    let wt32 = m.op(0, Op::Convert, &[wt], (Element::F32, &[64, 96]));
    let bias_b = m.op(0, Op::Broadcast { dims: vec![1] }, &[bias], (Element::F32, &[64, 96]));
    let fused = m.op(0, Op::Binary(Binary::Add), &[wt32, bias_b], (Element::F32, &[64, 96]));

    let nchw = m.param(Element::F32, &[2, 32, 8, 8]);
    let nhwc = m.op(0, Op::Transpose { dims: vec![0, 2, 3, 1] }, &[nchw], (Element::F32, &[2, 8, 8, 32]));

    let prog = m.returns(&[t_batched, fused, nhwc]);
    let (compiled, found, wanted) = both_on(&prog, &mut m.random, one_sm);
    let launches: Vec<_> = compiled
        .steps
        .iter()
        .flat_map(|s| match &s.action {
            Action::Launch(k) => k.launches.iter().collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect();
    assert!(!launches.is_empty());
    assert!(
        launches.iter().all(|l| l.code.abi.smem_bytes == 4224),
        "all three transposes must lower to 4224 B tiled SMEM loops"
    );
    assert_eq!(found, wanted, "tiled SMEM StableHLO transposes must match Host bit-for-bit");
}

/// Small zero-seeded and splat-seeded in-place `Op::Scatter` chains (such as MoE inverse-perm
/// scatter after routing) inline their fill directly into a single-block `Doing::Phases` launch
/// with zero `Action::Zero` memset launches and zero materialized constant buffer reads.
#[test]
fn small_zero_and_splat_scatters_inline_fill_into_phases_without_memset() {
    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let scatter_unique = Op::Scatter(Scatter {
        unique: true,
        to: vec![Along { at: None, start: Some(0), size: 1 }],
        starts: vec![Some(0)],
        by: None,
    });
    let scatter_add = Op::Scatter(Scatter {
        unique: false,
        to: vec![Along { at: None, start: Some(0), size: 1 }],
        starts: vec![Some(0)],
        by: Some(Binary::Add),
    });

    // 1. Two small `Scatter`s sharing one zero splat constant (so `initial_zeros` emits
    //    `Doing::Zero` for each): a partial bijective `unique: true` scatter (`64` rows into
    //    `128` destinations leaving 64 untouched `0` slots observable) and a `unique: false`
    //    atomic-add scatter. Each `Zero + Scatter` collapses into `Doing::Phases` with zero
    //    `Action::Zero` steps and exact Host parity.
    {
        let mut m = Maker::new(91);
        let key_a = m.param(Element::S32, &[]);
        let idx_b = m.param(Element::S32, &[128, 1]);
        let upd_a = m.param(Element::S32, &[64]);
        let upd_b = m.param(Element::S32, &[128]);
        let zeros = m.splat(0, Element::S32, &[128], 0);
        let mask_scalar = m.splat(0, Element::S32, &[], 127);
        let key_m = m.op(0, Op::Binary(Binary::And), &[key_a, mask_scalar], (Element::S32, &[]));
        let key_b = m.op(0, Op::Broadcast { dims: vec![] }, &[key_m], (Element::S32, &[64, 1]));
        let iota = m.op(0, Op::Iota { dim: 0 }, &[], (Element::S32, &[64, 1]));
        // `iota(64) ^ (key & 127)` maps 64 distinct indices into `0..128`, leaving 64 untouched 0s.
        let idx_a_m = m.op(0, Op::Binary(Binary::Xor), &[iota, key_b], (Element::S32, &[64, 1]));
        let mask_vec = m.splat(0, Element::S32, &[128, 1], 127);
        let idx_b_m = m.op(0, Op::Binary(Binary::And), &[idx_b, mask_vec], (Element::S32, &[128, 1]));
        let out_a = m.op(0, scatter_unique.clone(), &[zeros, idx_a_m, upd_a], (Element::S32, &[128]));
        let out_b = m.op(0, scatter_add, &[zeros, idx_b_m, upd_b], (Element::S32, &[128]));
        let prog = m.returns(&[out_a, out_b]);
        let (compiled, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(
            count(&compiled.steps, &|s| matches!(s.action, Action::Zero)),
            0,
            "small zero-seeded Scatters must inline fill into Phases with zero Action::Zero"
        );
        assert!(
            compiled.steps.len() <= 2,
            "shared zero-seeded small Scatters should fuse into <= 2 launches, got {}",
            compiled.steps.len()
        );
        assert_eq!(found, wanted, "inlined zero-seeded Scatters must match Host");
    }

    // 2. Two partial bijective `Scatter`s (`32` rows into `64` destinations, leaving 32 observable
    //    `-1` slots in each) sharing one `-1` splat seed (plus returning the seed itself): the
    //    first update cannot overwrite the shared seed and uses a zero-read `splat_of(-1)` phase
    //    instead of `copy_of` reading the materialized seed buffer from HBM.
    {
        let mut m = Maker::new(92);
        let key_a = m.param(Element::S32, &[]);
        let key_b = m.param(Element::S32, &[]);
        let upd_a = m.param(Element::S32, &[32]);
        let upd_b = m.param(Element::S32, &[32]);
        let minus_one = m.splat(0, Element::S32, &[64], -1);
        let mask = m.splat(0, Element::S32, &[], 63);
        let iota = m.op(0, Op::Iota { dim: 0 }, &[], (Element::S32, &[32, 1]));
        let idx_for = |m: &mut Maker, key: Value| {
            let km = m.op(0, Op::Binary(Binary::And), &[key, mask], (Element::S32, &[]));
            let kb = m.op(0, Op::Broadcast { dims: vec![] }, &[km], (Element::S32, &[32, 1]));
            m.op(0, Op::Binary(Binary::Xor), &[iota, kb], (Element::S32, &[32, 1]))
        };
        let idx_a = idx_for(&mut m, key_a);
        let idx_b = idx_for(&mut m, key_b);
        let out_a = m.op(0, scatter_unique.clone(), &[minus_one, idx_a, upd_a], (Element::S32, &[64]));
        let out_b = m.op(0, scatter_unique, &[minus_one, idx_b, upd_b], (Element::S32, &[64]));
        let prog = m.returns(&[minus_one, out_a, out_b]);
        let target = Target { device: Some(one_sm), devices: vec![0], ..Target::default() };
        let frame = fuse_main_frame(&prog, &target, &[]);
        assert_eq!(frame.work.len(), 1, "shared -1 seed + two partial Scatters must fuse into 1 Phases work item");
        let Doing::Phases(phases) = &frame.work[0].doing else {
            panic!("expected Doing::Phases for shared -1 partial Scatters");
        };
        let zero_read_fills = phases
            .phases
            .iter()
            .filter(|p| {
                p.inputs.is_empty()
                    && p.parts.iter().all(|part| part.nodes.iter().all(|n| matches!(n, loops::Node::Const(..))))
            })
            .count();
        assert_eq!(
            zero_read_fills, 3,
            "returned -1 seed and both partial Scatter copies must all be 0-input Const fills (zero seed buffer reads)"
        );
        let (compiled, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(compiled.steps.len(), 1, "shared -1 seed + two partial Scatters must fuse into 1 Phases launch");
        assert!(
            compiled.tensors.iter().all(|t| t.constant.is_none()),
            "shared -1 splat Scatters must not materialize a constant buffer in HBM"
        );
        assert_eq!(found, wanted, "shared -1 partial Scatters must match Host (including 32 untouched -1 slots)");
        let minus_one_bytes = (-1i32).to_le_bytes();
        assert!(
            found[0][1].as_chunks::<4>().0.iter().filter(|c| **c == minus_one_bytes).count() >= 32,
            "out_a must retain at least 32 untouched -1 slots"
        );
        assert!(
            found[0][2].as_chunks::<4>().0.iter().filter(|c| **c == minus_one_bytes).count() >= 32,
            "out_b must retain at least 32 untouched -1 slots"
        );
    }
}

/// Folding `Open` parts split along their innermost own axis when asking for an `Op::Concatenate`
/// (e.g. merged Q+K RMSNorm `Reduce(Concat(Q, K, dim=2), dim=3)`) or zero-interior `Op::Pad`
/// (e.g. padded row reduction `Reduce(Pad(x), dim=last)`), eliminating `Start::Padded` / `Select`
/// and dead-branch reads inside the fold loop while matching Host bit-for-bit.
#[test]
fn folding_parts_split_inner_own_concat_and_pad_without_select_or_padded_reads() {
    let one_sm = DeviceTarget { sm_count: 1, ..B200 };
    let target = Target { device: Some(one_sm), devices: vec![0], ..Target::default() };
    let fused_loops = |prog: &Program| -> Vec<Loops> {
        fuse_main_frame(prog, &target, &[])
            .work
            .into_iter()
            .filter_map(|w| match w.doing {
                Doing::Loops(loops) => Some(*loops),
                _ => None,
            })
            .collect()
    };

    // 1. `Reduce(Add, dim=3)` over `Concat(Q:[4, 1, 16, 128], K:[4, 1, 4, 128], dim=2)` splits
    //    into 2 direct warp-fold parts (`[4, 1, 16]` reading Q, `[4, 1, 4]` reading K) with zero
    //    `Select` and zero `Start` nodes inside the fold loop.
    {
        let mut m = Maker::new(93);
        let q = m.param(Element::Bf16, &[4, 1, 16, 128]);
        let k = m.param(Element::Bf16, &[4, 1, 4, 128]);
        let cat = m.op(0, Op::Concatenate { dim: 2 }, &[q, k], (Element::Bf16, &[4, 1, 20, 128]));
        let cat_f = m.op(0, Op::Convert, &[cat], (Element::F32, &[4, 1, 20, 128]));
        let sq = m.op(0, Op::Binary(Binary::Multiply), &[cat_f, cat_f], (Element::F32, &[4, 1, 20, 128]));
        let sum = m.reduce(0, sq, &[3], Binary::Add, 0);
        let prog = m.returns(&[sum]);
        let loops = fused_loops(&prog);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].parts.len(), 2, "Concat-fed warp fold must split into Q and K parts");
        assert!(
            loops[0].parts.iter().all(|p| !p.nodes.iter().any(|n| matches!(n, loops::Node::Select(..) | loops::Node::Start { .. }))),
            "split Concat warp fold must emit zero Select/Start nodes"
        );
        let (_, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(found, wanted, "split Concat warp fold must match Host");
    }

    // 2. `Reduce(Add, dim=2)` over `Pad(x:[4, 12, 128], low=[0, 2, 0], high=[0, 2, 0])` splits
    //    into 3 warp-fold parts so the 2 low-pad and 2 high-pad rows emit zero loads from `x`.
    {
        let mut m = Maker::new(94);
        let x = m.param(Element::F32, &[4, 12, 128]);
        let pad_v = m.param(Element::F32, &[]);
        let padded = m.op(
            0,
            Op::Pad { low: vec![0, 2, 0], interior: vec![0, 0, 0] },
            &[x, pad_v],
            (Element::F32, &[4, 16, 128]),
        );
        let sum = m.reduce(0, padded, &[2], Binary::Add, 0);
        let prog = m.returns(&[sum]);
        let loops = fused_loops(&prog);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].parts.len(), 3, "Pad-fed warp fold must split into low/data/high parts");
        assert!(
            loops[0].parts.iter().all(|p| !p.nodes.iter().any(|n| matches!(n, loops::Node::Select(..) | loops::Node::Start { .. }))),
            "split Pad warp fold must emit zero Select/Start nodes"
        );
        let (_, found, wanted) = both_on(&prog, &mut m.random, one_sm);
        assert_eq!(found, wanted, "split Pad warp fold must match Host");
    }
}

/// Dew's `xla_passthrough` (`mhlo.frontend_attributes = {rime_no_fusion = "1"}`) keeps forced-portable
/// contractions out of `rime.gemm` / `rime.grouped_tgmm` / `fusion::recognize` while keeping adjacent
/// unmarked or `rime_no_fusion = "0"` contractions on native GEMM and preventing CSE from merging them.
#[test]
fn rime_no_fusion_keeps_forced_portable_contractions_out_of_native_gemm() {
    let t = "tensor<128x128xbf16>";
    let t_f32 = "tensor<128x128xf32>";
    let mixed_mlir = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({t}, {t}, {t_f32}) -> ({t_f32}, {t_f32})}}> ({{
             ^bb0(%a: {t}, %b: {t}, %bias: {t_f32}):
             %portable_dot = \"stablehlo.dot_general\"(%a, %b) <{{
               dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
               precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
             }}> {{mhlo.frontend_attributes = {{rime_no_fusion = \"1\"}}}} : ({t}, {t}) -> {t_f32}
             %portable_out = \"stablehlo.add\"(%portable_dot, %bias) {{mhlo.frontend_attributes = {{rime_no_fusion = \"1\"}}}} : ({t_f32}, {t_f32}) -> {t_f32}
             %native_dot = \"stablehlo.dot_general\"(%a, %b) <{{
               dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
               precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
             }}> {{mhlo.frontend_attributes = {{rime_no_fusion = \"0\"}}}} : ({t}, {t}) -> {t_f32}
             %native_out = \"stablehlo.add\"(%native_dot, %bias) : ({t_f32}, {t_f32}) -> {t_f32}
             \"func.return\"(%portable_out, %native_out) : ({t_f32}, {t_f32}) -> ()
           }}) : () -> ()
         }}) : () -> ()"
    );
    let mixed = Program::read(mixed_mlir.as_bytes()).expect("read mixed rime_no_fusion MLIR");
    assert_eq!(mixed.no_fusion.len(), 2, "only rime_no_fusion=\"1\" ops must enter Program::no_fusion");
    let (compiled_mixed, found_mixed, wanted_mixed) = both_on(&mixed, &mut Random(101), B200);
    let mixed_names = launch_names(&compiled_mixed);
    assert!(
        mixed_names.contains(&"rime.gemm"),
        "adjacent rime_no_fusion=\"0\" dot must still use native rime.gemm; got {mixed_names:?}"
    );
    assert!(
        mixed_names.contains(&"loops"),
        "rime_no_fusion=\"1\" dot must run in portable loops and not CSE into native rime.gemm; got {mixed_names:?}"
    );
    near(&found_mixed, &wanted_mixed, &compiled_mixed);

    // K-major `[K, M] x [K, N]` contraction marked `rime_no_fusion = "1"` must stay out of both
    // `prepare_dots_for_fusion` (`rime.grouped_tgmm`) and `rime.gemm`, emitting zero native `rime.*` launches.
    let km_mlir = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({t}, {t}) -> {t_f32}}}> ({{
             ^bb0(%a: {t}, %b: {t}):
             %dot = \"stablehlo.dot_general\"(%a, %b) <{{
               dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>,
               precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
             }}> {{mhlo.frontend_attributes = {{rime_no_fusion = \"1\"}}}} : ({t}, {t}) -> {t_f32}
             \"func.return\"(%dot) : ({t_f32}) -> ()
           }}) : () -> ()
         }}) : () -> ()"
    );
    let km = Program::read(km_mlir.as_bytes()).expect("read K-major rime_no_fusion MLIR");
    let km_native_mlir = km_mlir.replace("rime_no_fusion = \"1\"", "rime_no_fusion = \"0\"");
    let km_native = Program::read(km_native_mlir.as_bytes()).expect("read K-major native MLIR");
    let b200_target = Target { device: Some(B200), ..Target::default() };
    let compiled_km_native = compile(km_native, &Options::default(), &b200_target).expect("compile K-major native");
    let (compiled_km, found_km, wanted_km) = both_on(&km, &mut Random(102), B200);
    assert_ne!(
        compiled_km.fingerprint, compiled_km_native.fingerprint,
        "rime_no_fusion=\"1\" must distinguish program fingerprint from unmarked/\"0\" program"
    );
    let km_names = launch_names(&compiled_km);
    assert!(
        !km_names.is_empty() && km_names.iter().all(|&n| n == "loops"),
        "forced-portable K-major dot must emit only portable loops (zero rime.* kernels); got {km_names:?}"
    );
    near(&found_km, &wanted_km, &compiled_km);
}

#[test]
fn multi_replica_collectives_and_shardy_dialect_ops_run_end_to_end() {
    let read_u32 = |bytes: &[u8]| -> Vec<u32> {
        bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    };
    let read_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    };

    // 1. Pure `jax.pmap` (`R = 2, P = 1`): `replica_id`, `partition_id`, cross-replica
    //    `all_reduce`, `all_gather`, `all_to_all`, and `collective_permute`, plus serialization round-trip.
    let pmap_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> (tensor<ui32>, tensor<ui32>, tensor<2xf32>, tensor<4xf32>, tensor<2xf32>, tensor<2xf32>)}> ({
      ^bb0(%x: tensor<2xf32>):
        %rid = "stablehlo.replica_id"() : () -> tensor<ui32>
        %pid = "stablehlo.partition_id"() : () -> tensor<ui32>
        %ar = "stablehlo.all_reduce"(%x) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<2xf32>) -> tensor<2xf32>
        %ag = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<2xf32>) -> tensor<4xf32>
        %a2a = "stablehlo.all_to_all"(%x) <{split_dimension = 0 : i64, concat_dimension = 0 : i64, split_count = 2 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<2xf32>) -> tensor<2xf32>
        %perm = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<2xf32>) -> tensor<2xf32>
        "func.return"(%rid, %pid, %ar, %ag, %a2a, %perm) : (tensor<ui32>, tensor<ui32>, tensor<2xf32>, tensor<4xf32>, tensor<2xf32>, tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} : () -> ()"#;
    let pmap_prog = Program::read(pmap_mlir.as_bytes()).expect("read pmap MLIR");
    assert_eq!((pmap_prog.replicas, pmap_prog.partitions, pmap_prog.devices()), (2, 1, 2));
    let pmap_in: Held = vec![
        vec![[1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect()],
        vec![[10.0f32, 20.0].iter().flat_map(|v| v.to_le_bytes()).collect()],
    ];
    let (pmap_dev, found, wanted) = compare_runs(&pmap_prog, B200, true, |_| pmap_in.clone());
    assert_eq!(found, wanted);
    for (r, row) in found.iter().enumerate() {
        assert_eq!(read_u32(&row[0]), vec![r as u32]);
        assert_eq!(read_u32(&row[1]), vec![0u32]);
        assert_eq!(read_f32(&row[2]), vec![11.0, 22.0]);
        assert_eq!(read_f32(&row[3]), vec![1.0, 2.0, 10.0, 20.0]);
        assert_eq!(read_f32(&row[4]), if r == 0 { vec![1.0, 10.0] } else { vec![2.0, 20.0] });
        assert_eq!(read_f32(&row[5]), if r == 0 { vec![10.0, 20.0] } else { vec![1.0, 2.0] });
    }
    let blob = crate::serial::write(&pmap_dev, (pmap_mlir.as_bytes(), &[]), &[0, 1], Some(&B200)).expect("serialize pmap");
    let (back, _) = crate::serial::read(&blob, Some(&B200)).expect("deserialize pmap");
    assert_eq!(run(&back, &pmap_in), found);

    // 2. Deadlock soundness (`alike::check`) under `R = 2, P = 1`: per-replica input branch around
    //    cross-replica `all_reduce` is refused, whereas `all_reduce(x) > 0` branch is accepted.
    let cond_mlir = |use_reduced: bool| -> String {
        let cond_src = if use_reduced { "%s" } else { "%x" };
        format!(
            r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<f32>) -> tensor<f32>}}> ({{
              ^bb0(%x: tensor<f32>):
                %z = "stablehlo.constant"() <{{value = dense<0.0> : tensor<f32>}}> : () -> tensor<f32>
                %s = "stablehlo.all_reduce"(%x) <{{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}}> ({{
                ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                  %ab = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                  "stablehlo.return"(%ab) : (tensor<f32>) -> ()
                }}) : (tensor<f32>) -> tensor<f32>
                %p = "stablehlo.compare"({cond_src}, %z) <{{comparison_direction = #stablehlo<comparison_direction GT>}}> : (tensor<f32>, tensor<f32>) -> tensor<i1>
                %out = "stablehlo.if"(%p) ({{
                  %ar = "stablehlo.all_reduce"(%x) <{{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}}> ({{
                  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %ab = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    "stablehlo.return"(%ab) : (tensor<f32>) -> ()
                  }}) : (tensor<f32>) -> tensor<f32>
                  "stablehlo.return"(%ar) : (tensor<f32>) -> ()
                }}, {{
                  "stablehlo.return"(%x) : (tensor<f32>) -> ()
                }}) : (tensor<i1>) -> tensor<f32>
                "func.return"(%out) : (tensor<f32>) -> ()
              }}) : () -> ()
            }}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32}} : () -> ()"#
        )
    };
    let opts_r2 = Options { replicas: 2, partitions: 1, ..Options::default() };
    let target2 = Target { device: Some(B200), devices: vec![0, 1], ..Target::default() };
    assert!(
        compile(Program::read(cond_mlir(false).as_bytes()).unwrap(), &opts_r2, &target2).is_err(),
        "per-replica unreduced branch around cross-replica all_reduce must be refused"
    );
    assert!(
        compile(Program::read(cond_mlir(true).as_bytes()).unwrap(), &opts_r2, &target2).is_ok(),
        "all_reduce-agreed branch around cross-replica all_reduce must compile"
    );

    // 3. Hybrid `R = 2, P = 2` (4 devices): Shardy TP sharding + partition-invariant `replica_id`
    //    + pure cross-replica `all_reduce` preserving TP sharding + `cross_replica_and_partition`
    //    `all_gather` verifying StableHLO partition-major order `[r=0,p=0; r=1,p=0; r=0,p=1; r=1,p=1]`.
    let hybrid_mlir = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["tp"=2]>, sym_name = "m"}> : () -> ()
      "func.func"() <{
        sym_name = "main",
        function_type = (tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4xui32>),
        arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"tp"}, {}]>}],
        res_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"tp"}, {}]>}, {}]
      }> ({
      ^bb0(%x: tensor<4x2xf32>):
        %rid = "stablehlo.replica_id"() : () -> tensor<ui32>
        %pid = "stablehlo.partition_id"() : () -> tensor<ui32>
        %rid_f = "stablehlo.convert"(%rid) : (tensor<ui32>) -> tensor<f32>
        %rid_b = "stablehlo.broadcast_in_dim"(%rid_f) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<4x2xf32>
        %shifted = "stablehlo.add"(%x, %rid_b) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
        %dp_ar = "stablehlo.all_reduce"(%shifted) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<4x2xf32>) -> tensor<4x2xf32>
        %ten = "stablehlo.constant"() <{value = dense<10> : tensor<ui32>}> : () -> tensor<ui32>
        %r10 = "stablehlo.multiply"(%rid, %ten) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
        %tag = "stablehlo.add"(%r10, %pid) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
        %tag1 = "stablehlo.reshape"(%tag) : (tensor<ui32>) -> tensor<1xui32>
        %all_tags = "stablehlo.all_gather"(%tag1) <{
          all_gather_dim = 0 : i64,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
          use_global_device_ids = false
        }> : (tensor<1xui32>) -> tensor<4xui32>
        "func.return"(%dp_ar, %all_tags) : (tensor<4x2xf32>, tensor<4xui32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 2 : i32} : () -> ()"#;
    let hybrid_prog = Program::read(hybrid_mlir.as_bytes()).expect("read hybrid 2x2 MLIR");
    // Device layout: d=0 (r=0,p=0), d=1 (r=0,p=1), d=2 (r=1,p=0), d=3 (r=1,p=1). Each holds [2,2].
    let hybrid_in: Held = (0..4u32)
        .map(|d| {
            let base = (d as f32) * 10.0;
            vec![[base + 1.0, base + 2.0, base + 3.0, base + 4.0].iter().flat_map(|v| v.to_le_bytes()).collect()]
        })
        .collect();
    let (hybrid_dev, h_found, h_wanted) = compare_runs(&hybrid_prog, B200, true, |_| hybrid_in.clone());
    assert_eq!(h_found, h_wanted);
    // Input 0 & output 0 keep TP split across `P = 2` partitions.
    assert!(hybrid_dev.splits.0[0].is_some() && hybrid_dev.splits.1[0].is_some());
    for (d, row) in h_found.iter().enumerate() {
        // StableHLO `cross_replica_and_partition`: p=0 -> (r=0,p=0)=0, (r=1,p=0)=10; p=1 -> (r=0,p=1)=1, (r=1,p=1)=11.
        assert_eq!(read_u32(&row[1]), vec![0, 10, 1, 11]);
        // Pure cross-replica sum of `(x + replica_id)`:
        // p=0: (d=0: [1..4] + 0) + (d=2: [21..24] + 1) = [23, 25, 27, 29]
        // p=1: (d=1: [11..14] + 0) + (d=3: [31..34] + 1) = [43, 45, 47, 49]
        let want_dp = if d % 2 == 0 { vec![23.0, 25.0, 27.0, 29.0] } else { vec![43.0, 45.0, 47.0, 49.0] };
        assert_eq!(read_f32(&row[0]), want_dp);
    }

    // 4. Shardy dialect ops (`sdy.constant`, `sdy.reshard`) and `custom_call @xla.sdy.FuncResultSharding`
    //    / `@Sharding` under `partitions = 2`.
    let sdy_mlir = r##""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()
      "func.func"() <{
        sym_name = "main",
        function_type = (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>),
        arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"d"}, {}]>}],
        res_attrs = [{}, {}]
      }> ({
      ^bb0(%x: tensor<4x4xf32>):
        %c = "sdy.constant"() <{value = dense<2.0> : tensor<4x4xf32>}> : () -> tensor<4x4xf32>
        %sum = "stablehlo.add"(%x, %c) : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
        %r = "sdy.reshard"(%sum) <{sharding = #sdy.sharding<@m, [{}, {"d"}]>}> : (tensor<4x4xf32>) -> tensor<4x4xf32>
        %out0 = "stablehlo.custom_call"(%r) <{call_target_name = "xla.sdy.FuncResultSharding", has_side_effect = true}> {
          mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<@m, [{\"d\"}, {}]>]>"}
        } : (tensor<4x4xf32>) -> tensor<4x4xf32>
        %mid = "stablehlo.custom_call"(%sum) <{call_target_name = "Sharding"}> {
          sdy.sharding = #sdy.sharding<@m, [{}, {"d"}]>
        } : (tensor<4x4xf32>) -> tensor<4x4xf32>
        %out1 = "stablehlo.custom_call"(%mid) <{call_target_name = "Sharding"}> {
          mhlo.sharding = "{replicated}"
        } : (tensor<4x4xf32>) -> tensor<4x4xf32>
        "func.return"(%out0, %out1) : (tensor<4x4xf32>, tensor<4x4xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"##;
    let sdy_prog = Program::read(sdy_mlir.as_bytes()).expect("read sdy dialect & custom_call sharding MLIR");
    assert!(sdy_prog.unknown().is_empty(), "unexpected unknown ops: {:?}", sdy_prog.unknown());
    let (sdy_dev, s_found, s_wanted) = both_as(&sdy_prog, &mut Random(105), B200, true);
    assert_eq!(s_found, s_wanted);
    // `out0` keeps `{"d"}, {}` (2x4 per rank), while `out1` is replicated (`4x4` per rank).
    assert_eq!(sdy_dev.tensors[sdy_dev.outputs[0]].shape.dims, vec![2, 4]);
    assert_eq!(sdy_dev.tensors[sdy_dev.outputs[1]].shape.dims, vec![4, 4]);
    assert_eq!(s_found[0][1], s_found[1][1]);

    // Unsupported legacy GSPMD `mhlo.sharding` without `sdy.sharding` remains explicitly
    // `Op::Unknown`, while malformed `xla.sdy.sharding` or `BOTH` propagation barrier fails
    // parsing as `InvalidArgument`.
    let legacy_gspmd = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
      ^bb0(%x: tensor<4xf32>):
        %y = "stablehlo.custom_call"(%x) <{call_target_name = "Sharding"}> {mhlo.sharding = "{devices=[2]0,1}"} : (tensor<4xf32>) -> tensor<4xf32>
        "func.return"(%y) : (tensor<4xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    assert_eq!(
        Program::read(legacy_gspmd.as_bytes()).unwrap().unknown(),
        vec!["stablehlo.custom_call that asks for a sharding"]
    );
    let bad_fa = sdy_mlir.replace(
        r##"xla.sdy.sharding = "#sdy.sharding_per_value<[<@m, [{\"d\"}, {}]>]>""##,
        r#"xla.sdy.sharding = "not_a_sharding""#,
    );
    assert!(Program::read(bad_fa.as_bytes()).is_err());

    // 5. Directional `sdy.propagation_barrier` (`NONE`, `FORWARD`, `BACKWARD` via real MLIR
    //    `I32EnumAttr` integer storage `0/1/2 : i32` and `#sdy<propagation_direction ...>`),
    //    `sdy.data_flow_edge` (with and without explicit `sharding`), and plain-VHLO
    //    `manual.1.9.0.plain.mlirbc` parity.
    let barrier_case = |dir_attr: &str| {
        format!(
            r##""builtin.module"() ({{
              "sdy.mesh"() <{{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}}> : () -> ()
              "func.func"() <{{
                sym_name = "main",
                function_type = (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>),
                arg_attrs = [{{sdy.sharding = #sdy.sharding<@m, [{{"d"}}, {{}}]>}}, {{}}],
                res_attrs = [{{}}, {{}}]
              }}> ({{
              ^bb0(%x: tensor<4x4xf32>, %u: tensor<4x4xf32>):
                %bx = "sdy.propagation_barrier"(%x) <{{allowed_direction = {dir_attr}}}> : (tensor<4x4xf32>) -> tensor<4x4xf32>
                %out0 = "stablehlo.add"(%bx, %bx) : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                %bu = "sdy.propagation_barrier"(%u) <{{allowed_direction = {dir_attr}}}> : (tensor<4x4xf32>) -> tensor<4x4xf32>
                %out1 = "sdy.data_flow_edge"(%bu) <{{sharding = #sdy.sharding<@m, [{{}}, {{"d"}}]>}}> : (tensor<4x4xf32>) -> tensor<4x4xf32>
                %out0_edge = "sdy.data_flow_edge"(%out0) : (tensor<4x4xf32>) -> tensor<4x4xf32>
                "func.return"(%out0_edge, %out1) : (tensor<4x4xf32>, tensor<4x4xf32>) -> ()
              }}) : () -> ()
            }}) {{mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"##
        )
    };
    assert!(Program::read(barrier_case("3 : i32").as_bytes()).is_err(), "BOTH (3 : i32) is forbidden");
    assert!(Program::read(barrier_case("1 : i64").as_bytes()).is_err(), "non-i32 integer direction rejected");
    assert!(Program::read(barrier_case("#sdy<propagation_direction BOTH>").as_bytes()).is_err(), "BOTH case is forbidden");
    let open_all = Options {
        partitions: 2,
        inputs: crate::options::Which(vec![true]),
        outputs: crate::options::Which(vec![true]),
        ..Options::default()
    };
    let target2 = Target { device: Some(B200), devices: vec![0, 1], ..Target::default() };
    for (dir_attr, out0_dims, in1_dims) in [
        ("0 : i32", vec![4, 4], vec![4, 4]),
        ("1 : i32", vec![2, 4], vec![4, 4]),
        ("2 : i32", vec![4, 4], vec![4, 2]),
        ("#sdy<propagation_direction FORWARD>", vec![2, 4], vec![4, 4]),
    ] {
        let prog = Program::read(barrier_case(dir_attr).as_bytes()).expect(dir_attr);
        assert!(prog.unknown().is_empty(), "{dir_attr}: {:?}", prog.unknown());
        let compiled = compile(prog.clone(), &open_all, &target2).expect(dir_attr);
        assert_eq!(compiled.tensors[compiled.outputs[0]].shape.dims, out0_dims, "dir={dir_attr} out0");
        assert_eq!(compiled.tensors[compiled.inputs[1]].shape.dims, in1_dims, "dir={dir_attr} in1");
        let (_, found, wanted) = both_as(&prog, &mut Random(106), B200, true);
        assert_eq!(found, wanted, "dir={dir_attr} execution parity");
    }

    let manual_generic = Program::read(&crate::fixtures::read("manual.generic.mlir")).expect("manual.generic");
    let manual_plain = Program::read(&crate::fixtures::read("manual.1.9.0.plain.mlirbc")).expect("manual.plain");
    let (_, plain_found, plain_wanted) = both_as(&manual_plain, &mut Random(107), B200, true);
    let (_, gen_found, _) = both_as(&manual_generic, &mut Random(107), B200, true);
    assert_eq!(plain_found, plain_wanted);
    assert_eq!(plain_found, gen_found);

    // 6. `sdy.manual_computation` closing over outer constants, non-constant tensors (including
    //    both outer-`dp`-sharded zero-comm captures and outer-`tp`-sharded boundary-gathered
    //    captures), nested `stablehlo.if`, and nested `sdy.manual_computation` over a 2x2 mesh.
    let manual_capture_mlir = r##""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["dp"=2, "tp"=2]>, sym_name = "m"}> : () -> ()
      "func.func"() <{
        sym_name = "main",
        function_type = (tensor<4x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i1>) -> tensor<4x4xf32>,
        arg_attrs = [
          {sdy.sharding = #sdy.sharding<@m, [{"dp"}, {"tp"}]>},
          {sdy.sharding = #sdy.sharding<@m, [{"dp"}]>},
          {sdy.sharding = #sdy.sharding<@m, [{"dp"}, {"tp"}]>},
          {}
        ],
        res_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"dp"}, {"tp"}]>}]
      }> ({
      ^bb0(%x: tensor<4x4xf32>, %bias: tensor<4xf32>, %ext: tensor<4x4xf32>, %flag: tensor<i1>):
        %c = "stablehlo.constant"() <{value = dense<1.5> : tensor<4x2xf32>}> : () -> tensor<4x2xf32>
        %out = "sdy.manual_computation"(%x) <{
          in_shardings = #sdy.sharding_per_value<[<@m, [{?}, {"tp"}]>]>,
          manual_axes = #sdy<manual_axes{"tp"}>,
          out_shardings = #sdy.sharding_per_value<[<@m, [{?}, {"tp"}]>]>
        }> ({
        ^bb0(%lx: tensor<4x2xf32>):
          %with_c = "stablehlo.add"(%lx, %c) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
          %nested = "sdy.manual_computation"(%with_c) <{
            in_shardings = #sdy.sharding_per_value<[<@m, [{?}, {?}]>]>,
            manual_axes = #sdy<manual_axes{}>,
            out_shardings = #sdy.sharding_per_value<[<@m, [{?}, {?}]>]>
          }> ({
          ^bb0(%nx: tensor<4x2xf32>):
            %b2 = "stablehlo.broadcast_in_dim"(%bias) <{broadcast_dimensions = array<i64: 0>}> : (tensor<4xf32>) -> tensor<4x2xf32>
            %sum = "stablehlo.add"(%nx, %b2) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
            "sdy.return"(%sum) : (tensor<4x2xf32>) -> ()
          }) : (tensor<4x2xf32>) -> tensor<4x2xf32>
          %picked = "stablehlo.if"(%flag) ({
            %s = "stablehlo.slice"(%ext) <{
              limit_indices = array<i64: 4, 2>,
              start_indices = array<i64: 0, 0>,
              strides = array<i64: 1, 1>
            }> : (tensor<4x4xf32>) -> tensor<4x2xf32>
            %r = "stablehlo.add"(%nested, %s) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
            "stablehlo.return"(%r) : (tensor<4x2xf32>) -> ()
          }, {
            "stablehlo.return"(%nested) : (tensor<4x2xf32>) -> ()
          }) : (tensor<i1>) -> tensor<4x2xf32>
          "sdy.return"(%picked) : (tensor<4x2xf32>) -> ()
        }) : (tensor<4x4xf32>) -> tensor<4x4xf32>
        "func.return"(%out) : (tensor<4x4xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"##;
    let cap_prog = Program::read(manual_capture_mlir.as_bytes()).expect("read manual captures MLIR");
    assert!(cap_prog.unknown().is_empty(), "manual captures must lift cleanly: {:?}", cap_prog.unknown());
    let cap_in: Held = (0..4usize)
        .map(|d| {
            let (dp, tp) = (d / 2, d % 2);
            let mut x = Vec::with_capacity(16);
            let mut ext = Vec::with_capacity(16);
            let mut bias = Vec::with_capacity(8);
            for lr in 0..2 {
                let r = 2 * dp + lr;
                bias.extend_from_slice(&(((r + 1) * 100) as f32).to_le_bytes());
                for lc in 0..2 {
                    let c = 2 * tp + lc;
                    x.extend_from_slice(&((10 * r + c) as f32).to_le_bytes());
                    ext.extend_from_slice(&((1000 * r + 100 * c + 7) as f32).to_le_bytes());
                }
            }
            vec![x, bias, ext, vec![1u8]]
        })
        .collect();
    let (cap_dev, cap_found, cap_wanted) = compare_runs(&cap_prog, B200, true, |_| cap_in.clone());
    assert_eq!(cap_found, cap_wanted);
    // Only the intended TP gather for `%ext` emits communication; `%bias` stays `[2]` per rank.
    let is_comm = |step: &Step| matches!(step.action, Action::Exchange(..) | Action::Peer(..));
    assert_eq!(count(&cap_dev.steps, &is_comm), 1, "only `%ext` needs a TP boundary gather");
    assert_eq!(cap_dev.tensors[cap_dev.inputs[1]].shape.dims, vec![2]);
    assert_eq!(cap_dev.tensors[cap_dev.outputs[0]].shape.dims, vec![2, 2]);
    for (d, row) in cap_found.iter().enumerate() {
        let (dp, tp) = (d / 2, d % 2);
        let mut expected = Vec::with_capacity(4);
        for lr in 0..2 {
            let r = 2 * dp + lr;
            for lc in 0..2 {
                let c = 2 * tp + lc;
                let x = (10 * r + c) as f32;
                let bias = ((r + 1) * 100) as f32;
                let ext_col01 = (1000 * r + 100 * lc + 7) as f32;
                expected.push(x + 1.5 + bias + ext_col01);
            }
        }
        assert_eq!(read_f32(&row[0]), expected, "device {d} (dp={dp}, tp={tp})");
    }

    // Bias-only capture + `rime_no_fusion = "1"` marked splat constant: zero communication across
    // all 4 devices, and the cloned local constant retains `no_fusion` metadata.
    let bias_only_mlir = r##""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["dp"=2, "tp"=2]>, sym_name = "m"}> : () -> ()
      "func.func"() <{
        sym_name = "main",
        function_type = (tensor<4x4xf32>, tensor<4xf32>) -> tensor<4x4xf32>,
        arg_attrs = [
          {sdy.sharding = #sdy.sharding<@m, [{"dp"}, {"tp"}]>},
          {sdy.sharding = #sdy.sharding<@m, [{"dp"}]>}
        ],
        res_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"dp"}, {"tp"}]>}]
      }> ({
      ^bb0(%x: tensor<4x4xf32>, %bias: tensor<4xf32>):
        %c = "stablehlo.constant"() <{value = dense<1.5> : tensor<4x2xf32>}> {
          mhlo.frontend_attributes = {rime_no_fusion = "1"}
        } : () -> tensor<4x2xf32>
        %out = "sdy.manual_computation"(%x) <{
          in_shardings = #sdy.sharding_per_value<[<@m, [{?}, {"tp"}]>]>,
          manual_axes = #sdy<manual_axes{"tp"}>,
          out_shardings = #sdy.sharding_per_value<[<@m, [{?}, {"tp"}]>]>
        }> ({
        ^bb0(%lx: tensor<4x2xf32>):
          %b2 = "stablehlo.broadcast_in_dim"(%bias) <{broadcast_dimensions = array<i64: 0>}> : (tensor<4xf32>) -> tensor<4x2xf32>
          %s1 = "stablehlo.add"(%lx, %b2) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
          %s2 = "stablehlo.add"(%s1, %c) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
          "sdy.return"(%s2) : (tensor<4x2xf32>) -> ()
        }) : (tensor<4x4xf32>) -> tensor<4x4xf32>
        "func.return"(%out) : (tensor<4x4xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"##;
    let bias_prog = Program::read(bias_only_mlir.as_bytes()).expect("read bias-only manual capture");
    let manual_body = bias_prog.bodies[bias_prog.main().body]
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::Manual { body, .. } => Some(body),
            _ => None,
        })
        .expect("manual node");
    let cloned_const = bias_prog.bodies[manual_body]
        .nodes
        .iter()
        .find_map(|n| matches!(n.op, Op::Constant(_)).then_some(n.results[0]))
        .expect("cloned splat constant inside manual body");
    assert!(
        bias_prog.no_fusion.contains(&cloned_const),
        "cloned splat constant must retain rime_no_fusion opt-out",
    );
    let (bias_dev, bias_found, bias_wanted) = both_as(&bias_prog, &mut Random(109), B200, true);
    assert_eq!(bias_found, bias_wanted);
    assert_eq!(
        count(&bias_dev.steps, &is_comm),
        0,
        "outer dp-sharded bias capture must incur zero communication",
    );
}

#[test]
fn stage6_collectives_device_send_recv_roundtrip_lanes_and_map() {
    let f32_vals = |bytes: &[u8]| -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };

    // 1. Uneven `replica_groups` (`[[0, 1, 2], [3, -1, -1]]`) on `stablehlo.all_reduce`:
    //    both cross-replica (`4x1`) and flattened global IDs (`1x4`, `channel_id = 1`) execute
    //    identically on device vs interpreter, with rank 3 passing through untouched.
    for (label, attrs, replicas, partitions) in [
        (
            "cross_replica",
            "replica_groups = dense<[[0, 1, 2], [3, -1, -1]]> : tensor<2x3xi64>",
            4,
            1,
        ),
        (
            "global_ids",
            "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1, 2], [3, -1, -1]]> : tensor<2x3xi64>, use_global_device_ids",
            1,
            4,
        ),
    ] {
        let mlir = format!(
            r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<2xf32>) -> tensor<2xf32>}}> ({{
              ^bb0(%x: tensor<2xf32>):
                %r = "stablehlo.all_reduce"(%x) <{{{attrs}}}> ({{
                ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                  %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                  "stablehlo.return"(%s) : (tensor<f32>) -> ()
                }}) : (tensor<2xf32>) -> tensor<2xf32>
                "func.return"(%r) : (tensor<2xf32>) -> ()
              }}) : () -> ()
            }}) {{mhlo.num_partitions = {partitions} : i32, mhlo.num_replicas = {replicas} : i32}} : () -> ()"#
        );
        let prog = Program::read(mlir.as_bytes()).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(prog.unknown().is_empty(), "{label}: {:?}", prog.unknown());
        let opts = Options { replicas, partitions, ..Options::default() };
        let target = Target { device: Some(B200), devices: vec![0, 1, 2, 3], ..Target::default() };
        let compiled = compile(prog.clone(), &opts, &target).unwrap_or_else(|e| panic!("{label}: {e}"));
        let host = compile(prog, &opts, &Target { devices: vec![0, 1, 2, 3], ..Target::default() })
            .unwrap_or_else(|e| panic!("{label} host: {e}"));
        let inputs: Held = (0..4usize)
            .map(|d| {
                let base = (d + 1) as f32;
                vec![[base, base * 10.0].into_iter().flat_map(f32::to_le_bytes).collect()]
            })
            .collect();
        let found = run(&compiled, &inputs);
        let wanted = run(&host, &inputs);
        assert_eq!(found, wanted, "{label}: device vs interpreter mismatch");
        for (rank, out) in found.iter().enumerate().take(3) {
            assert_eq!(f32_vals(&out[0]), vec![6.0, 60.0], "{label} rank {rank}");
        }
        assert_eq!(f32_vals(&found[3][0]), vec![4.0, 40.0], "{label} singleton rank 3");
    }
    // Uneven `all_gather` still refuses as Unimplemented; all-`-1` empty row rejects as InvalidArgument.
    let uneven_ag = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> tensor<6xf32>}> ({
      ^bb0(%x: tensor<2xf32>):
        %g = "stablehlo.all_gather"(%x) <{
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1, 2], [3, -1, -1]]> : tensor<2x3xi64>
        }> : (tensor<2xf32>) -> tensor<6xf32>
        "func.return"(%g) : (tensor<6xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} : () -> ()"#;
    assert_eq!(Program::read(uneven_ag.as_bytes()).unwrap_err().code, crate::Code::Unimplemented);
    let empty_row_ar = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
      ^bb0(%x: tensor<2xf32>):
        %r = "stablehlo.all_reduce"(%x) <{
          replica_groups = dense<[[0, 1], [-1, -1]]> : tensor<2x2xi64>
        }> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<2xf32>) -> tensor<2xf32>
        "func.return"(%r) : (tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} : () -> ()"#;
    assert_eq!(Program::read(empty_row_ar.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);

    // 2. Device-to-device `stablehlo.send`/`stablehlo.recv`:
    //    (a) 4-partition ring (`channel = 1`, compute overlapped between send and recv) +
    //        LIFO-chained partial-target multi-tensor pair (`channel = 2, 3`, untargeted ranks zeroed).
    let d2d_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>)}> ({
      ^bb0(%x: tensor<2xf32>, %y: tensor<2xf32>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %t1 = "stablehlo.send"(%x, %t0) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
        }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %local = "stablehlo.add"(%x, %y) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
        %r1:2 = "stablehlo.recv"(%t1) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
        }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
        %out0 = "stablehlo.add"(%r1#0, %local) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
        %t3 = "stablehlo.send"(%x, %y, %r1#1) <{
          channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
        }> : (tensor<2xf32>, tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %t4 = "stablehlo.send"(%y, %t3) <{
          channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[3, 1]]> : tensor<1x2xi64>
        }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %r3:2 = "stablehlo.recv"(%t4) <{
          channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[3, 1]]> : tensor<1x2xi64>
        }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
        %r2:3 = "stablehlo.recv"(%r3#1) <{
          channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
        }> : (!stablehlo.token) -> (tensor<2xf32>, tensor<2xf32>, !stablehlo.token)
        %out1 = "stablehlo.add"(%r2#0, %r2#1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
        "func.return"(%out0, %out1, %r3#0) : (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let d2d_prog = Program::read(d2d_mlir.as_bytes()).expect("read d2d send/recv");
    assert!(d2d_prog.unknown().is_empty(), "d2d send/recv must lower cleanly: {:?}", d2d_prog.unknown());
    let d2d_opts = Options { replicas: 1, partitions: 4, ..Options::default() };
    let d2d_dev = compile(
        d2d_prog.clone(),
        &d2d_opts,
        &Target { device: Some(B200), devices: vec![0, 1, 2, 3], ..Target::default() },
    )
    .expect("compile d2d send/recv");
    let d2d_host = compile(
        d2d_prog,
        &d2d_opts,
        &Target { devices: vec![0, 1, 2, 3], ..Target::default() },
    )
    .expect("compile d2d host");
    let d2d_in: Held = (0..4usize)
        .map(|d| {
            let x = [(d + 1) as f32, (d + 1) as f32 * 2.0];
            let y = [10.0 * (d + 1) as f32, 20.0 * (d + 1) as f32];
            vec![
                x.into_iter().flat_map(f32::to_le_bytes).collect(),
                y.into_iter().flat_map(f32::to_le_bytes).collect(),
            ]
        })
        .collect();
    let d2d_found = run(&d2d_dev, &d2d_in);
    let d2d_wanted = run(&d2d_host, &d2d_in);
    assert_eq!(d2d_found, d2d_wanted);
    // Ring: rank 0 receives from rank 3 (`x3=[4,8]`) + local (`x0+y0=[11,22]`) = `[15, 30]`.
    assert_eq!(f32_vals(&d2d_found[0][0]), vec![15.0, 30.0]);
    // Partial ch=2 (`0->2, 1->3`): rank 0 & 1 receive zeros, rank 2 gets `x0+y0=[11,22]`.
    assert_eq!(f32_vals(&d2d_found[0][1]), vec![0.0, 0.0]);
    assert_eq!(f32_vals(&d2d_found[2][1]), vec![11.0, 22.0]);
    // Partial ch=3 (`3->1`): only rank 1 gets `y3=[40,80]`, others get zeros.
    assert_eq!(f32_vals(&d2d_found[1][2]), vec![40.0, 80.0]);
    assert_eq!(f32_vals(&d2d_found[0][2]), vec![0.0, 0.0]);

    // (b) Cross-replica `channel_id = 0` (`2x2` replicas x partitions) + negative checks
    //     (wrong `channel_type = 2`, mismatched pairs, and sandwiched host fence).
    let xrep_d2d = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
      ^bb0(%x: tensor<2xf32>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %t1 = "stablehlo.send"(%x, %t0) <{
          channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
        }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %ry:2 = "stablehlo.recv"(%t1) <{
          channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
        }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
        "func.return"(%ry#0) : (tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 2 : i32} : () -> ()"#;
    let xrep_prog = Program::read(xrep_d2d.as_bytes()).expect("read cross-replica d2d");
    assert!(xrep_prog.unknown().is_empty());
    let xrep_opts = Options { replicas: 2, partitions: 2, ..Options::default() };
    let xrep_dev = compile(
        xrep_prog,
        &xrep_opts,
        &Target { device: Some(B200), devices: vec![0, 1, 2, 3], ..Target::default() },
    )
    .expect("compile cross-replica d2d");
    let xrep_in: Held = (0..4usize)
        .map(|d| vec![[(d + 1) as f32, (d + 10) as f32].into_iter().flat_map(f32::to_le_bytes).collect()])
        .collect();
    let xrep_out = run(&xrep_dev, &xrep_in);
    // Replica 0 <-> Replica 1 within each partition: 0<->2 and 1<->3.
    assert_eq!(f32_vals(&xrep_out[0][0]), vec![3.0, 12.0]);
    assert_eq!(f32_vals(&xrep_out[1][0]), vec![4.0, 13.0]);
    assert_eq!(f32_vals(&xrep_out[2][0]), vec![1.0, 10.0]);
    assert_eq!(f32_vals(&xrep_out[3][0]), vec![2.0, 11.0]);

    let bad_type = xrep_d2d.replace("type = 1", "type = 2");
    assert_eq!(Program::read(bad_type.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);
    let sandwiched_fence = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
      ^bb0(%x: tensor<2xf32>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %t1 = "stablehlo.send"(%x, %t0) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
        }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %th = "stablehlo.send"(%x, %t1) <{
          channel_handle = #stablehlo.channel_handle<handle = 9, type = 2>,
          is_host_transfer = true
        }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %ry:2 = "stablehlo.recv"(%th) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
        }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
        "func.return"(%ry#0) : (tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let fence_prog = Program::read(sandwiched_fence.as_bytes()).expect("sandwiched fence parses");
    assert!(!fence_prog.unknown().is_empty(), "sandwiched host transfer must block lowering");

    // (c) Nested `Case` capturing `send_tok_out` must block moving `send` across it.
    let case_capture_send = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>, tensor<i1>) -> tensor<2xf32>}> ({
      ^bb0(%x: tensor<2xf32>, %p: tensor<i1>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %t1 = "stablehlo.send"(%x, %t0) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
        }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
        %t_mid = "stablehlo.if"(%p) ({
          %th = "stablehlo.send"(%x, %t1) <{
            channel_handle = #stablehlo.channel_handle<handle = 9, type = 2>,
            is_host_transfer = true
          }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%th) : (!stablehlo.token) -> ()
        }, {
          "stablehlo.return"(%t1) : (!stablehlo.token) -> ()
        }) : (tensor<i1>) -> !stablehlo.token
        %ry:2 = "stablehlo.recv"(%t_mid) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          is_host_transfer = false,
          source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
        }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
        "func.return"(%ry#0) : (tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let case_prog = Program::read(case_capture_send.as_bytes()).expect("case-capture send parses");
    assert!(!case_prog.unknown().is_empty(), "Case capturing send_tok_out must block lowering");

    let d2d_2p_module = |body: &str| -> String {
        format!(
            "\"builtin.module\"() ({{\n\
               \"func.func\"() <{{sym_name = \"main\", function_type = (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>}}> ({{\n\
               ^bb0(%x: tensor<2xf32>, %z: tensor<2xf32>):\n\
                 %t0 = \"stablehlo.create_token\"() : () -> !stablehlo.token\n\
                 %t1 = \"stablehlo.send\"(%x, %t0) <{{\n\
                   channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,\n\
                   is_host_transfer = false,\n\
                   source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>\n\
                 }}> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token\n\
                 {body}\n\
               }}) : () -> ()\n\
             }}) {{mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
        )
    };
    let count_2p_perms = |label: &str, body: &str| -> usize {
        let mlir = d2d_2p_module(body);
        let prog = Program::read(mlir.as_bytes()).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(prog.unknown().is_empty(), "{label}: {:?}", prog.unknown());
        let opts = Options { replicas: 1, partitions: 2, ..Options::default() };
        let dev = compile(
            prog,
            &opts,
            &Target { device: Some(B200), devices: vec![0, 1], ..Target::default() },
        )
        .unwrap_or_else(|e| panic!("{label} compile: {e}"));
        dev.steps
            .iter()
            .filter(|s| matches!(&s.action, Action::Exchange(w, _) if matches!(w.kind, Kind::Permute(_))))
            .count()
    };

    // (d) Token-only live `recv` (unused data, live output token feeding host send) keeps the
    //     exchange alive, and two identical permutations separated by a host token fence stay
    //     distinct (never merged across the host callback by `Frame::join`).
    assert_eq!(
        count_2p_perms(
            "token-fenced permutations",
            r#"%rd1:2 = "stablehlo.recv"(%t1) <{
              channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
            %t3 = "stablehlo.send"(%z, %rd1#1) <{
              channel_handle = #stablehlo.channel_handle<handle = 7, type = 2>,
              is_host_transfer = true
            }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
            %t4 = "stablehlo.send"(%z, %t3) <{
              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
            %rd2:2 = "stablehlo.recv"(%t4) <{
              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
            "func.return"(%rd2#0) : (tensor<2xf32>) -> ()"#,
        ),
        2,
        "token-only live recv must stay alive and host-separated identical permutations must not merge",
    );

    // (e) `AtRecv(false)` with an independent `optimization_barrier` between `send(x, t0) -> t1`
    //     and `recv(t1) -> (y, t2)` must eliminate the `t1` self-edge with valid SSA, AND
    //     `AtRecv(true)` with `t1 = send; j = after_all(t1); (dead, t2) = recv(j); host_send(z, j)`
    //     must preserve the transitive token frontier so `drop_unused` keeps the Exchange alive.
    assert_eq!(
        count_2p_perms(
            "barrier+frontier d2d",
            r#"%bx = "stablehlo.optimization_barrier"(%x) : (tensor<2xf32>) -> tensor<2xf32>
            %re1:2 = "stablehlo.recv"(%t1) <{
              channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
            %t3 = "stablehlo.send"(%bx, %re1#1) <{
              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
            %j = "stablehlo.after_all"(%t3) : (!stablehlo.token) -> !stablehlo.token
            %re2:2 = "stablehlo.recv"(%j) <{
              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
            %th = "stablehlo.send"(%z, %j) <{
              channel_handle = #stablehlo.channel_handle<handle = 8, type = 2>,
              is_host_transfer = true
            }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
            "func.return"(%re1#0) : (tensor<2xf32>) -> ()"#,
        ),
        2,
        "both barrier-separated AtRecv and transitive-frontier Exchange must survive",
    );

    // (f) LIFO inner-pair token frontier: `t1 = sendA(t0); t2 = sendB(t1); (_, t3) = recvB(t2);
    //     (dead, t4) = recvA(t3); host_send(z, t3)` must keep BOTH ExchangeB AND dead-data ExchangeA.
    assert_eq!(
        count_2p_perms(
            "lifo inner-pair frontier",
            r#"%t2 = "stablehlo.send"(%z, %t1) <{
              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
            %rf1:2 = "stablehlo.recv"(%t2) <{
              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
            %rf2:2 = "stablehlo.recv"(%rf1#1) <{
              channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
              is_host_transfer = false,
              source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
            }> : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
            %th = "stablehlo.send"(%z, %rf1#1) <{
              channel_handle = #stablehlo.channel_handle<handle = 9, type = 2>,
              is_host_transfer = true
            }> : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
            "func.return"(%rf1#0) : (tensor<2xf32>) -> ()"#,
        ),
        2,
        "LIFO inner-pair token feeding host_send must keep both ExchangeB and dead-data ExchangeA",
    );

    // 3. `recover_roundtrip_manuals` with zero-element / constant-folded boundary lanes, unused
    //    `GlobalToLocalShape` lane, standalone constant-folded `LocalToGlobalShape`, and dead `g2l`.
    let roundtrip_zero_mlir = r##""builtin.module"() ({
      "func.func"() <{
        sym_name = "main",
        function_type = (tensor<4x4xf32>, tensor<0x4xf32>) -> (tensor<4x4xf32>, tensor<0x4xf32>, tensor<4x2xf32>),
        arg_attrs = [
          {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{\"dp\"}, {\"tp\"}]>"}},
          {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}, {\"tp\"}]>"}}
        ],
        res_attrs = [
          {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{\"dp\"}, {\"tp\"}]>"}},
          {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}, {\"tp\"}]>"}},
          {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{\"dp\"}, {\"tp\"}]>"}}
        ]
      }> ({
      ^bb0(%x: tensor<4x4xf32>, %empty_in: tensor<0x4xf32>):
        %dead_g2l = "stablehlo.custom_call"(%empty_in) <{
          call_target_name = "xla.sdy.GlobalToLocalShape"
        }> {
          mhlo.frontend_attributes = {
            xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@mesh, [{}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<0x4xf32>) -> tensor<0x2xf32>
        %l:2 = "stablehlo.custom_call"(%x, %empty_in) <{
          call_target_name = "xla.sdy.GlobalToLocalShape"
        }> {
          mhlo.frontend_attributes = {
            xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"dp\"}, {\"tp\"}]>, <@mesh, [{}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<4x4xf32>, tensor<0x4xf32>) -> (tensor<4x2xf32>, tensor<0x2xf32>)
        %zero_local = "stablehlo.constant"() <{value = dense<> : tensor<0x2xf32>}> : () -> tensor<0x2xf32>
        %c_bias = "stablehlo.constant"() <{value = dense<2.5> : tensor<4x2xf32>}> : () -> tensor<4x2xf32>
        %ly = "func.call"(%l#0, %zero_local, %c_bias) <{callee = @shmap_body}> : (tensor<4x2xf32>, tensor<0x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
        %g:2 = "stablehlo.custom_call"(%ly, %zero_local) <{
          call_target_name = "xla.sdy.LocalToGlobalShape"
        }> {
          mhlo.frontend_attributes = {
            xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"dp\"}, {\"tp\"}]>, <@mesh, [{}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<4x2xf32>, tensor<0x2xf32>) -> (tensor<4x4xf32>, tensor<0x4xf32>)
        %c_only = "stablehlo.constant"() <{value = dense<7.0> : tensor<4x1xf32>}> : () -> tensor<4x1xf32>
        %gconst = "stablehlo.custom_call"(%c_only) <{
          call_target_name = "xla.sdy.LocalToGlobalShape"
        }> {
          mhlo.frontend_attributes = {
            xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"dp\"}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<4x1xf32>) -> tensor<4x2xf32>
        "func.return"(%g#0, %g#1, %gconst) : (tensor<4x4xf32>, tensor<0x4xf32>, tensor<4x2xf32>) -> ()
      }) : () -> ()
      "func.func"() <{
        sym_name = "shmap_body",
        function_type = (tensor<4x2xf32>, tensor<0x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
      }> ({
      ^bb0(%a: tensor<4x2xf32>, %z0: tensor<0x2xf32>, %b: tensor<4x2xf32>):
        %a_cast = "builtin.unrealized_conversion_cast"(%a) : (tensor<4x2xf32>) -> tensor<4x2xf32>
        %one = "stablehlo.constant"() <{value = dense<1.0> : tensor<f32>}> : () -> tensor<f32>
        %mapped = "stablehlo.map"(%a_cast, %b) <{dimensions = array<i64: 0, 1>}> ({
        ^bb0(%ma: tensor<f32>, %mb: tensor<f32>):
          %s = "stablehlo.add"(%ma, %mb) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          %s1 = "stablehlo.add"(%s, %one) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s1) : (tensor<f32>) -> ()
        }) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
        %neg = "stablehlo.negate"(%mapped) : (tensor<4x2xf32>) -> tensor<4x2xf32>
        "func.return"(%neg) : (tensor<4x2xf32>) -> ()
      }) : () -> ()
    }) {
      mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = #sdy.mesh<[\"dp\"=2, \"tp\"=2]>}"},
      mhlo.num_partitions = 4 : i32,
      mhlo.num_replicas = 1 : i32
    } : () -> ()"##;
    let rt_prog = Program::read(roundtrip_zero_mlir.as_bytes()).expect("read zero-lane roundtrip manual");
    assert!(rt_prog.unknown().is_empty(), "zero-lane roundtrip must recover cleanly: {:?}", rt_prog.unknown());
    let (_, rt_found, rt_wanted) = both_as(&rt_prog, &mut Random(111), B200, true);
    assert_eq!(rt_found, rt_wanted);
    for (rank, out) in rt_found.iter().enumerate() {
        assert!(out[1].is_empty(), "zero-element output must stay 0 bytes");
        assert_eq!(f32_vals(&out[2]), vec![7.0, 7.0], "standalone constant l2g rank {rank}");
    }
    // Malformed `GlobalToLocalShape` (1 operand, 2 results) must return InvalidArgument, never panic.
    let bad_g2l_arity = r##""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4x4xf32>) -> tensor<4x2xf32>}> ({
      ^bb0(%x: tensor<4x4xf32>):
        %ab:2 = "stablehlo.custom_call"(%x) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
          mhlo.frontend_attributes = {
            xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"dp\"}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<4x4xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
        "func.return"(%ab#1) : (tensor<4x2xf32>) -> ()
      }) : () -> ()
    }) {
      mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = #sdy.mesh<[\"dp\"=2, \"tp\"=2]>}"},
      mhlo.num_partitions = 4 : i32,
      mhlo.num_replicas = 1 : i32
    } : () -> ()"##;
    assert_eq!(Program::read(bad_g2l_arity.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);
    // A `!stablehlo.token` bypassing `GlobalToLocalShape` must NOT be fabricated as an empty constant.
    let token_bypass_g2l = r##""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4x4xf32>) -> tensor<4x4xf32>}> ({
      ^bb0(%x: tensor<4x4xf32>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %lx = "stablehlo.custom_call"(%x) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
          mhlo.frontend_attributes = {
            xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"dp\"}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<4x4xf32>) -> tensor<4x2xf32>
        %ly = "func.call"(%lx, %t0) <{callee = @tok_body}> : (tensor<4x2xf32>, !stablehlo.token) -> tensor<4x2xf32>
        %gy = "stablehlo.custom_call"(%ly) <{call_target_name = "xla.sdy.LocalToGlobalShape"}> {
          mhlo.frontend_attributes = {
            xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"dp\"}, {\"tp\"}]>]>",
            xla.sdy.manual_axes = "#sdy<manual_axes{\"tp\"}>"
          }
        } : (tensor<4x2xf32>) -> tensor<4x4xf32>
        "func.return"(%gy) : (tensor<4x4xf32>) -> ()
      }) : () -> ()
      "func.func"() <{sym_name = "tok_body", function_type = (tensor<4x2xf32>, !stablehlo.token) -> tensor<4x2xf32>}> ({
      ^bb0(%a: tensor<4x2xf32>, %t: !stablehlo.token):
        %th = "stablehlo.send"(%a, %t) <{
          channel_handle = #stablehlo.channel_handle<handle = 5, type = 2>,
          is_host_transfer = true
        }> : (tensor<4x2xf32>, !stablehlo.token) -> !stablehlo.token
        "func.return"(%a) : (tensor<4x2xf32>) -> ()
      }) : () -> ()
    }) {
      mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = #sdy.mesh<[\"dp\"=2, \"tp\"=2]>}"},
      mhlo.num_partitions = 4 : i32,
      mhlo.num_replicas = 1 : i32
    } : () -> ()"##;
    let tok_rt = Program::read(token_bypass_g2l.as_bytes()).expect("token bypass parses");
    assert!(
        !tok_rt.unknown().is_empty(),
        "token bypassing GlobalToLocalShape must not be erased as an empty constant",
    );

    // 4. `stablehlo.map`: 2-input mixed-dtype 2D map calling an inner helper + capturing an outer
    //    scalar constant (fusing into 1 `loops` launch), plus 0-D scalar map and bad `dimensions`.
    let map_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "scale_add", function_type = (tensor<f32>, tensor<f32>) -> tensor<f32>}> ({
      ^bb0(%u: tensor<f32>, %v: tensor<f32>):
        %s = "stablehlo.map"(%u, %v) <{dimensions = array<i64>}> ({
        ^bb0(%mu: tensor<f32>, %mv: tensor<f32>):
          %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<f32>}> : () -> tensor<f32>
          %p = "stablehlo.multiply"(%mu, %two) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          %sum = "stablehlo.add"(%p, %mv) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%sum) : (tensor<f32>) -> ()
        }) : (tensor<f32>, tensor<f32>) -> tensor<f32>
        "func.return"(%s) : (tensor<f32>) -> ()
      }) : () -> ()
      "func.func"() <{sym_name = "main", function_type = (tensor<4x8xf32>, tensor<4x8xi32>, tensor<f32>) -> (tensor<4x8xf32>, tensor<f32>)}> ({
      ^bb0(%x: tensor<4x8xf32>, %k: tensor<4x8xi32>, %bias: tensor<f32>):
        %mapped = "stablehlo.map"(%x, %k) <{dimensions = array<i64: 0, 1>}> ({
        ^bb0(%a: tensor<f32>, %b: tensor<i32>):
          %bf = "stablehlo.convert"(%b) : (tensor<i32>) -> tensor<f32>
          %z = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
          %pos = "stablehlo.compare"(%b, %z) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
          %called = "func.call"(%a, %bf) <{callee = @scale_add}> : (tensor<f32>, tensor<f32>) -> tensor<f32>
          %with_bias = "stablehlo.add"(%called, %bias) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          %res = "stablehlo.select"(%pos, %with_bias, %a) : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%res) : (tensor<f32>) -> ()
        }) : (tensor<4x8xf32>, tensor<4x8xi32>) -> tensor<4x8xf32>
        %scalar_mapped = "stablehlo.map"(%bias) <{dimensions = array<i64>}> ({
        ^bb0(%s: tensor<f32>):
          %sq = "stablehlo.multiply"(%s, %s) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%sq) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        "func.return"(%mapped, %scalar_mapped) : (tensor<4x8xf32>, tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let map_prog = Program::read(map_mlir.as_bytes()).expect("read stablehlo.map");
    assert!(map_prog.unknown().is_empty(), "stablehlo.map must lower cleanly: {:?}", map_prog.unknown());
    let (map_compiled, map_found, map_wanted) = both_on(&map_prog, &mut Random(112), B200);
    assert_eq!(map_found, map_wanted);
    assert!(
        launch_names(&map_compiled).iter().all(|&n| n == "loops"),
        "stablehlo.map must fuse cleanly into portable loops; got {:?}",
        launch_names(&map_compiled),
    );
    let bad_map_dims = map_mlir.replace("array<i64: 0, 1>", "array<i64: 1, 0>");
    assert_eq!(Program::read(bad_map_dims.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);
    // Recursive `stablehlo.map` calling its enclosing function must be rejected cleanly.
    let rec_map = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<f32>) -> tensor<f32>}> ({
      ^bb0(%x: tensor<f32>):
        %r = "stablehlo.map"(%x) <{dimensions = array<i64>}> ({
        ^bb0(%a: tensor<f32>):
          %c = "func.call"(%a) <{callee = @main}> : (tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%c) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        "func.return"(%r) : (tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    assert_eq!(Program::read(rec_map.as_bytes()).unwrap_err().code, crate::Code::InvalidArgument);
}

#[test]
fn matrix_first_dot_with_canceling_transpose_fuses_rms_prologue_and_epilogue() {
    let (rows, cols, out_cols) = (256u64, 192u64, 128u64);
    let mut maker = Maker::new(207320);
    let x = maker.param(Element::Bf16, &[rows, cols]);
    let sc = maker.param(Element::F32, &[cols]);
    let w = maker.param(Element::Bf16, &[cols, out_cols]);
    let bias = maker.param(Element::F32, &[out_cols]);
    let fwd_comp = row_norm_fwd_composite(&mut maker, (rows, cols), x, sc, false);
    let y = maker.value(Element::Bf16, &[rows, cols]);
    let msq = maker.value(Element::F32, &[rows]);
    maker.node(0, Op::Composite(fwd_comp), &[x, sc], vec![y, msq]);
    // Matrix-first `einsum("dv,bd->bv", w, y)`: `dot(w [cols, out_cols], y [rows, cols])`
    // produces `[out_cols, rows]`, followed by its sole canceling `Transpose([1, 0])`.
    let dot = Dot { contract: vec![(0, 1)], ..Dot::default() };
    let d = maker.op(0, Op::Dot(dot), &[w, y], (Element::F32, &[out_cols, rows]));
    let t = maker.op(0, Op::Transpose { dims: vec![1, 0] }, &[d], (Element::F32, &[rows, out_cols]));
    let bias_b = maker.op(0, Op::Broadcast { dims: vec![1] }, &[bias], (Element::F32, &[rows, out_cols]));
    let added = maker.op(0, Op::Binary(Binary::Add), &[t, bias_b], (Element::F32, &[rows, out_cols]));
    let out = maker.op(0, Op::Convert, &[added], (Element::Bf16, &[rows, out_cols]));
    let prog = maker.returns(&[out, msq]);

    // Fusible canceling transpose swaps before `fusion::recognize`, unlocking bias+cast epilogue
    // fusion into native `rime.gemm` with zero `loops` (under F2's honest TMA cost gate on B200,
    // a single small 96 KiB consumer may keep `Plain` norm + TMA GEMM).
    let (compiled, found, wanted) = both_on(&prog, &mut Random(207321), B200);
    compiled.program.clone().checked().expect("fused matrix-first program must stay well-typed");
    let names = launch_names(&compiled);
    assert!(
        names.contains(&"rime.row_norm_fwd")
            && names.contains(&"rime.gemm")
            && names.iter().all(|&n| matches!(n, "rime.row_norm_fwd" | "rime.gemm")),
        "matrix-first dot + canceling transpose must fuse bias+cast epilogue with zero loops; got {names:?}"
    );
    near(&found, &wanted, &compiled);

    // Paired matrix-first SwiGLU projections (`dot(w_gate, y)^T` and `dot(w_up, y)^T`) swap
    // before `fusion::recognize`, collapsing both projections, both transposes, and `silu * up`
    // into one `b_parts=2` `rime.gemm` launch with zero `loops`.
    let mut m_swiglu = Maker::new(207324);
    let sx = m_swiglu.param(Element::Bf16, &[rows, cols]);
    let ssc = m_swiglu.param(Element::F32, &[cols]);
    let wg = m_swiglu.param(Element::Bf16, &[cols, out_cols]);
    let wu = m_swiglu.param(Element::Bf16, &[cols, out_cols]);
    let sfwd = row_norm_fwd_composite(&mut m_swiglu, (rows, cols), sx, ssc, false);
    let sy = m_swiglu.value(Element::Bf16, &[rows, cols]);
    let smsq = m_swiglu.value(Element::F32, &[rows]);
    m_swiglu.node(0, Op::Composite(sfwd), &[sx, ssc], vec![sy, smsq]);
    let sdot = Dot { contract: vec![(0, 1)], ..Dot::default() };
    let gd = m_swiglu.op(0, Op::Dot(sdot.clone()), &[wg, sy], (Element::F32, &[out_cols, rows]));
    let gt = m_swiglu.op(0, Op::Transpose { dims: vec![1, 0] }, &[gd], (Element::F32, &[rows, out_cols]));
    let ud = m_swiglu.op(0, Op::Dot(sdot), &[wu, sy], (Element::F32, &[out_cols, rows]));
    let ut = m_swiglu.op(0, Op::Transpose { dims: vec![1, 0] }, &[ud], (Element::F32, &[rows, out_cols]));
    let sig = m_swiglu.op(0, Op::Unary(Unary::Logistic), &[gt], (Element::F32, &[rows, out_cols]));
    let silu = m_swiglu.op(0, Op::Binary(Binary::Multiply), &[gt, sig], (Element::F32, &[rows, out_cols]));
    let sw_f32 = m_swiglu.op(0, Op::Binary(Binary::Multiply), &[silu, ut], (Element::F32, &[rows, out_cols]));
    let sw_out = m_swiglu.op(0, Op::Convert, &[sw_f32], (Element::Bf16, &[rows, out_cols]));
    let sw_prog = m_swiglu.returns(&[sw_out, smsq]);
    let (sw_compiled, sw_found, sw_wanted) = both_on(&sw_prog, &mut Random(207325), B200);
    sw_compiled.program.clone().checked().expect("fused matrix-first SwiGLU must stay well-typed");
    let sw_names = launch_names(&sw_compiled);
    assert_eq!(
        sw_names,
        vec!["rime.row_norm_fwd", "rime.gemm"],
        "paired matrix-first SwiGLU must fuse into 1 b_parts=2 rime.gemm with zero loops; got {sw_names:?}"
    );
    near(&sw_found, &sw_wanted, &sw_compiled);

    // When the returned consumer transpose is marked `no_fusion` (with no trailing bias/cast and
    // output transpose bytes `f32[64, 256]` (64 KiB) strictly larger than weight transpose bytes
    // `bf16[128, 64]` (16 KiB)), neither pre-fusion swap, `in_kernel_order`'s byte-cost swap, nor
    // `simplify` may cancel it out of portable `loops`.
    let mut m_blocked = Maker::new(207322);
    let bx = m_blocked.param(Element::Bf16, &[256, 128]);
    let bw = m_blocked.param(Element::Bf16, &[128, 64]);
    let bdot = Dot { contract: vec![(0, 1)], ..Dot::default() };
    let bd = m_blocked.op(0, Op::Dot(bdot), &[bw, bx], (Element::F32, &[64, 256]));
    let bt = m_blocked.op(0, Op::Transpose { dims: vec![1, 0] }, &[bd], (Element::F32, &[256, 64]));
    m_blocked.program.no_fusion.insert(bt);
    let blocked = m_blocked.returns(&[bt]);
    let (compiled_blocked, blocked_found, blocked_wanted) = both_on(&blocked, &mut Random(207323), B200);
    let blocked_names = launch_names(&compiled_blocked);
    assert!(
        blocked_names.contains(&"loops"),
        "returned no_fusion consumer transpose must remain a portable loop; got {blocked_names:?}"
    );
    near(&blocked_found, &blocked_wanted, &compiled_blocked);
}

#[test]
fn stage6_beat_xla_fold_then_sfu_multi_output_and_row_factorized_fusion() {
    let f32_const = |m: &mut Maker, val: f32| -> Value {
        m.op(
            0,
            Op::Constant(Literal { bytes: val.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[]),
        )
    };
    let bf16_ordered = |bits: u16| -> i32 {
        if bits & 0x7fff == 0 {
            0
        } else if bits & 0x8000 != 0 {
            -((bits & 0x7fff) as i32)
        } else {
            bits as i32
        }
    };
    let near_bf16_1ulp = |found: &Held, want: &Held, compiled: &Compiled| {
        for ((f_buf, w_buf), shape) in found[0].iter().zip(&want[0]).zip(&compiled.results) {
            if shape.element == Element::Bf16 {
                for (&fb, &wb) in f_buf.as_chunks::<2>().0.iter().zip(w_buf.as_chunks::<2>().0) {
                    let fu = u16::from_le_bytes(fb);
                    let wu = u16::from_le_bytes(wb);
                    let ff = Number::read(Element::Bf16, &fb).float();
                    let wf = Number::read(Element::Bf16, &wb).float();
                    assert!(
                        ff.is_finite() && wf.is_finite() && bf16_ordered(fu).abs_diff(bf16_ordered(wu)) <= 1,
                        "BF16 > 1 ULP: {ff} (0x{fu:04x}) for {wf} (0x{wu:04x})"
                    );
                }
            } else {
                let nums = |bytes: &[u8]| -> Vec<f64> {
                    bytes
                        .chunks_exact(shape.element.bytes())
                        .map(|b| Number::read(shape.element, b).float())
                        .collect()
                };
                for (f, w) in nums(f_buf).into_iter().zip(nums(w_buf)) {
                    assert!(f == w || (f - w).abs() <= 1e-5 * w.abs().max(1.0), "{f} for {w}");
                }
            }
        }
    };

    // 1. Fold-then bijective pair fusion (`is_bijective_in_part`) + F32/BF16 bijective SFU:
    //    (a) BF16 centered-variance norm (`mean -> d = f32(x) - mean -> var = mean(d^2) ->
    //        bf16(d / (var + 1.0) * g + b)`): `convert(bf16->f32)` and `d = x_f32 - mean` must
    //        fuse across BOTH `fold` and `then` into 2 total `loops` launches (1 `mean` + 1 fused
    //        `var+norm` with `FoldCache` caching `x_bf16`), zero materialized `[16, 256]` F32 buffer.
    let (rows, cols) = (16u64, 256u64);
    let mut m_ln = Maker::new(207326);
    let x = m_ln.param(Element::Bf16, &[rows, cols]);
    let gamma = m_ln.param(Element::F32, &[cols]);
    let beta = m_ln.param(Element::F32, &[cols]);
    let x_f32 = m_ln.op(0, Op::Convert, &[x], (Element::F32, &[rows, cols]));
    let sum_x = m_ln.reduce(0, x_f32, &[1], Binary::Add, 0);
    let inv_cols = f32_const(&mut m_ln, 1.0 / cols as f32);
    let inv_cols_r = m_ln.op(0, Op::Broadcast { dims: Vec::new() }, &[inv_cols], (Element::F32, &[rows]));
    let mean = m_ln.op(0, Op::Binary(Binary::Multiply), &[sum_x, inv_cols_r], (Element::F32, &[rows]));
    let mean_b = m_ln.op(0, Op::Broadcast { dims: vec![0] }, &[mean], (Element::F32, &[rows, cols]));
    let centered = m_ln.op(0, Op::Binary(Binary::Subtract), &[x_f32, mean_b], (Element::F32, &[rows, cols]));
    let sq = m_ln.op(0, Op::Binary(Binary::Multiply), &[centered, centered], (Element::F32, &[rows, cols]));
    let sum_sq = m_ln.reduce(0, sq, &[1], Binary::Add, 0);
    let var = m_ln.op(0, Op::Binary(Binary::Multiply), &[sum_sq, inv_cols_r], (Element::F32, &[rows]));
    let one = f32_const(&mut m_ln, 1.0);
    let one_r = m_ln.op(0, Op::Broadcast { dims: Vec::new() }, &[one], (Element::F32, &[rows]));
    let var_one = m_ln.op(0, Op::Binary(Binary::Add), &[var, one_r], (Element::F32, &[rows]));
    let var_b = m_ln.op(0, Op::Broadcast { dims: vec![0] }, &[var_one], (Element::F32, &[rows, cols]));
    let norm = m_ln.op(0, Op::Binary(Binary::Divide), &[centered, var_b], (Element::F32, &[rows, cols]));
    let g_b = m_ln.op(0, Op::Broadcast { dims: vec![1] }, &[gamma], (Element::F32, &[rows, cols]));
    let b_b = m_ln.op(0, Op::Broadcast { dims: vec![1] }, &[beta], (Element::F32, &[rows, cols]));
    let scaled = m_ln.op(0, Op::Binary(Binary::Multiply), &[norm, g_b], (Element::F32, &[rows, cols]));
    let shifted = m_ln.op(0, Op::Binary(Binary::Add), &[scaled, b_b], (Element::F32, &[rows, cols]));
    let ln_out = m_ln.op(0, Op::Convert, &[shifted], (Element::Bf16, &[rows, cols]));
    let ln_prog = m_ln.returns(&[ln_out]);
    let (ln_compiled, ln_found, ln_wanted) = both_on(&ln_prog, &mut Random(207327), B200);
    near_bf16_1ulp(&ln_found, &ln_wanted, &ln_compiled);
    assert_eq!(
        launch_names(&ln_compiled),
        vec!["loops"],
        "BF16 centered-var norm must chain mean->var->norm into 1 single loops launch; got {:?}",
        launch_names(&ln_compiled)
    );
    assert_eq!(
        ln_compiled.workspace, 0,
        "1-launch centered-var norm must allocate 0 workspace; workspace={} B",
        ln_compiled.workspace
    );

    //    (b) F32 Softmax (`m = max(x); p = exp(x - m); s = sum(p); y = p / s`):
    //        `exp(x - m)` must fuse across both `fold` (`sum`) and `then` (`div`) into 2 launches
    //        total with zero materialized `[16, 256]` F32 `exp` buffer.
    let mut m_sm = Maker::new(207328);
    let sx = m_sm.param(Element::F32, &[rows, cols]);
    let sm_max = m_sm.reduce(0, sx, &[1], Binary::Maximum, -1_000_000);
    let sm_max_b = m_sm.op(0, Op::Broadcast { dims: vec![0] }, &[sm_max], (Element::F32, &[rows, cols]));
    let sm_diff = m_sm.op(0, Op::Binary(Binary::Subtract), &[sx, sm_max_b], (Element::F32, &[rows, cols]));
    let sm_exp = m_sm.op(0, Op::Unary(Unary::Exp), &[sm_diff], (Element::F32, &[rows, cols]));
    let sm_sum = m_sm.reduce(0, sm_exp, &[1], Binary::Add, 0);
    let sm_sum_b = m_sm.op(0, Op::Broadcast { dims: vec![0] }, &[sm_sum], (Element::F32, &[rows, cols]));
    let sm_out = m_sm.op(0, Op::Binary(Binary::Divide), &[sm_exp, sm_sum_b], (Element::F32, &[rows, cols]));
    let sm_prog = m_sm.returns(&[sm_out]);
    let (sm_compiled, sm_found, sm_wanted) = both_on(&sm_prog, &mut Random(207329), B200);
    near(&sm_found, &sm_wanted, &sm_compiled);
    assert_eq!(
        launch_names(&sm_compiled),
        vec!["loops"],
        "F32 Softmax must chain max->sum_exp->div into 1 single loops launch; got {:?}",
        launch_names(&sm_compiled)
    );
    assert_eq!(
        sm_compiled.workspace, 0,
        "1-launch F32 Softmax must allocate 0 workspace; workspace={} B",
        sm_compiled.workspace
    );

    //    (c) Paired F32 RoPE `sin(theta)` / `cos(theta)` consumed by both `q` and `k` (bijective
    //        SFU across sibling outputs): fuses into 1 single `loops` launch with zero workspace.
    let mut m_rope = Maker::new(207330);
    let theta = m_rope.param(Element::F32, &[rows, cols]);
    let q = m_rope.param(Element::F32, &[rows, cols]);
    let k = m_rope.param(Element::F32, &[rows, cols]);
    let sin_t = m_rope.op(0, Op::Unary(Unary::Sine), &[theta], (Element::F32, &[rows, cols]));
    let cos_t = m_rope.op(0, Op::Unary(Unary::Cosine), &[theta], (Element::F32, &[rows, cols]));
    let q_rot = m_rope.op(0, Op::Binary(Binary::Multiply), &[q, cos_t], (Element::F32, &[rows, cols]));
    let q_s = m_rope.op(0, Op::Binary(Binary::Add), &[q_rot, sin_t], (Element::F32, &[rows, cols]));
    let k_rot = m_rope.op(0, Op::Binary(Binary::Multiply), &[k, cos_t], (Element::F32, &[rows, cols]));
    let k_s = m_rope.op(0, Op::Binary(Binary::Subtract), &[k_rot, sin_t], (Element::F32, &[rows, cols]));
    let rope_prog = m_rope.returns(&[q_s, k_s]);
    let (rope_compiled, rope_found, rope_wanted) = both_on(&rope_prog, &mut Random(207331), B200);
    near(&rope_found, &rope_wanted, &rope_compiled);
    assert_eq!(
        launch_names(&rope_compiled),
        vec!["loops"],
        "paired F32 sin/cos RoPE across Q and K must fuse into 1 loops launch; got {:?}",
        launch_names(&rope_compiled)
    );
    assert_eq!(rope_compiled.workspace, 0);

    // 2. Multi-output fusion (`stores_where_asked`):
    //    `y = silu(x)` (`[32, 256]` BF16) consumed first by linear loop `z = y * up` and LATER
    //    by a GEMM `y @ w` AND returned as a frame output fuses `y` and `z` into ONE multi-output
    //    loop launch (before `rime.gemm`), whereas inserting an intervening `Op::Barrier` before
    //    `z` keeps `y` separate and exact.
    let (m_rows, m_cols, m_n) = (32u64, 256u64, 128u64);
    let build_mo = |with_barrier: bool| {
        let mut m = Maker::new(207332);
        let x = m.param(Element::Bf16, &[m_rows, m_cols]);
        let up = m.param(Element::Bf16, &[m_rows, m_cols]);
        let w = m.param(Element::Bf16, &[m_cols, m_n]);
        let xf = m.op(0, Op::Convert, &[x], (Element::F32, &[m_rows, m_cols]));
        let sig = m.op(0, Op::Unary(Unary::Logistic), &[xf], (Element::F32, &[m_rows, m_cols]));
        let yf = m.op(0, Op::Binary(Binary::Multiply), &[xf, sig], (Element::F32, &[m_rows, m_cols]));
        let y = m.op(0, Op::Convert, &[yf], (Element::Bf16, &[m_rows, m_cols]));
        let y_for_z = if with_barrier {
            m.op(0, Op::Barrier, &[y], (Element::Bf16, &[m_rows, m_cols]))
        } else {
            y
        };
        let z = m.op(0, Op::Binary(Binary::Multiply), &[y_for_z, up], (Element::Bf16, &[m_rows, m_cols]));
        let dot = Dot { contract: vec![(1, 0)], ..Dot::default() };
        let g = m.op(0, Op::Dot(dot), &[y_for_z, w], (Element::Bf16, &[m_rows, m_n]));
        m.returns(&[z, g, y])
    };
    let (mo_compiled, mo_found, mo_wanted) = both_on(&build_mo(false), &mut Random(207333), B200);
    near_bf16_1ulp(&mo_found, &mo_wanted, &mo_compiled);
    let mo_loops = launch_names(&mo_compiled).into_iter().filter(|&n| n == "loops").count();
    assert_eq!(
        mo_loops,
        1,
        "multi-output fusion must fuse y=silu(x) into first consumer z=y*up even with later GEMM + output reads; got {:?}",
        launch_names(&mo_compiled)
    );
    let (bar_compiled, bar_found, bar_wanted) = both_on(&build_mo(true), &mut Random(207334), B200);
    near_bf16_1ulp(&bar_found, &bar_wanted, &bar_compiled);
    let bar_loops = launch_names(&bar_compiled).into_iter().filter(|&n| n == "loops").count();
    assert!(
        bar_loops >= 2,
        "intervening Op::Barrier must prevent hoisting multi-output store across barrier; got {:?}",
        launch_names(&bar_compiled)
    );

    // 3. Row-factorized `fuse_fold_into_consumers`:
    //    (a) `[4, 8, 256]` saved `row_l1 = sum(abs(x), axis=-1)` (`[4, 8]`) feeding a reshaped
    //        `[32, 256]` consumer fuses into ONE warp-shared `FoldCache` launch (storing `row_l1`
    //        once per row on lane 0), AND
    //    (b) 1-D `[256]` saved `sum(abs(v))` (`[]`) feeding `v / (sum + 1.0)` (`[256]`) fuses into 1 launch.
    let mut m_rf = Maker::new(207335);
    let rfx = m_rf.param(Element::F32, &[4, 8, 256]);
    let rfabs = m_rf.op(0, Op::Unary(Unary::Abs), &[rfx], (Element::F32, &[4, 8, 256]));
    let row_l1 = m_rf.reduce(0, rfabs, &[2], Binary::Add, 0);
    let row_l1_flat = m_rf.op(0, Op::Reshape, &[row_l1], (Element::F32, &[32]));
    let row_l1_b = m_rf.op(0, Op::Broadcast { dims: vec![0] }, &[row_l1_flat], (Element::F32, &[32, 256]));
    let x_flat = m_rf.op(0, Op::Reshape, &[rfx], (Element::F32, &[32, 256]));
    let one1 = f32_const(&mut m_rf, 1.0);
    let one1_b = m_rf.op(0, Op::Broadcast { dims: Vec::new() }, &[one1], (Element::F32, &[32, 256]));
    let denom = m_rf.op(0, Op::Binary(Binary::Add), &[row_l1_b, one1_b], (Element::F32, &[32, 256]));
    let rfy = m_rf.op(0, Op::Binary(Binary::Divide), &[x_flat, denom], (Element::F32, &[32, 256]));
    let rf_prog = m_rf.returns(&[rfy, row_l1]);
    let (rf_compiled, rf_found, rf_wanted) = both_on(&rf_prog, &mut Random(207336), B200);
    near(&rf_found, &rf_wanted, &rf_compiled);
    assert_eq!(
        launch_names(&rf_compiled),
        vec!["loops"],
        "row-factorized [4,8] fold feeding reshaped [32,256] consumer must fuse into 1 launch; got {:?}",
        launch_names(&rf_compiled)
    );

    let mut m_1d = Maker::new(207337);
    let v = m_1d.param(Element::F32, &[256]);
    let v_abs = m_1d.op(0, Op::Unary(Unary::Abs), &[v], (Element::F32, &[256]));
    let v_sum = m_1d.reduce(0, v_abs, &[0], Binary::Add, 0);
    let v_one = f32_const(&mut m_1d, 1.0);
    let v_den = m_1d.op(0, Op::Binary(Binary::Add), &[v_sum, v_one], (Element::F32, &[]));
    let v_den_b = m_1d.op(0, Op::Broadcast { dims: Vec::new() }, &[v_den], (Element::F32, &[256]));
    let v_norm = m_1d.op(0, Op::Binary(Binary::Divide), &[v, v_den_b], (Element::F32, &[256]));
    let p_1d = m_1d.returns(&[v_norm, v_sum]);
    let (c_1d, f_1d, w_1d) = both_on(&p_1d, &mut Random(207338), B200);
    near(&f_1d, &w_1d, &c_1d);
    assert_eq!(
        launch_names(&c_1d),
        vec!["loops"],
        "1-D [256] saved reduction feeding [256] elementwise consumer must fuse into 1 launch; got {:?}",
        launch_names(&c_1d)
    );

    // 4. Negative controls for SFU broadcast/fence isolation, multi-output workspace & transitive
    //    leaf liveness, and donated-alias preservation:
    //    (a) F32 `Exp` on `[16, 256]` consumed by BOTH a `(fold, then)` softmax consumer AND a
    //        64x broadcast `[16, 256, 64]` consumer stays materialized (never amplified 64x).
    let mut m_bsfu = Maker::new(207339);
    let bx = m_bsfu.param(Element::F32, &[16, 256]);
    let bscale = m_bsfu.param(Element::F32, &[16, 256, 64]);
    let bexp = m_bsfu.op(0, Op::Unary(Unary::Exp), &[bx], (Element::F32, &[16, 256]));
    let bsum = m_bsfu.reduce(0, bexp, &[1], Binary::Add, 0);
    let bsum_b = m_bsfu.op(0, Op::Broadcast { dims: vec![0] }, &[bsum], (Element::F32, &[16, 256]));
    let bprob = m_bsfu.op(0, Op::Binary(Binary::Divide), &[bexp, bsum_b], (Element::F32, &[16, 256]));
    let bexp_3d = m_bsfu.op(0, Op::Broadcast { dims: vec![0, 1] }, &[bexp], (Element::F32, &[16, 256, 64]));
    let bwide = m_bsfu.op(0, Op::Binary(Binary::Multiply), &[bexp_3d, bscale], (Element::F32, &[16, 256, 64]));
    let (c_bsfu, f_bsfu, w_bsfu) = both_on(&m_bsfu.returns(&[bprob, bwide]), &mut Random(207340), B200);
    near(&f_bsfu, &w_bsfu, &c_bsfu);
    assert!(
        c_bsfu.workspace >= 16 * 256 * 4,
        "F32 Exp with a 64x broadcast consumer must stay materialized rather than amplifying; workspace={} B",
        c_bsfu.workspace
    );

    //    (b) Sibling F32 `Exp` consumers on opposite sides of an independent fence (`Op::Barrier`)
    //        must stay materialized rather than duplicating across the fence.
    let mut m_fsfu = Maker::new(207341);
    let fx = m_fsfu.param(Element::F32, &[32, 256]);
    let fa = m_fsfu.param(Element::F32, &[32, 256]);
    let fb = m_fsfu.param(Element::F32, &[32, 256]);
    let fside = m_fsfu.param(Element::F32, &[32, 256]);
    let fexp = m_fsfu.op(0, Op::Unary(Unary::Exp), &[fx], (Element::F32, &[32, 256]));
    let fy0 = m_fsfu.op(0, Op::Binary(Binary::Multiply), &[fexp, fa], (Element::F32, &[32, 256]));
    let fbar = m_fsfu.op(0, Op::Barrier, &[fside], (Element::F32, &[32, 256]));
    let fy1 = m_fsfu.op(0, Op::Binary(Binary::Add), &[fexp, fb], (Element::F32, &[32, 256]));
    let (c_fsfu, f_fsfu, w_fsfu) = both_on(&m_fsfu.returns(&[fy0, fy1, fbar]), &mut Random(207342), B200);
    near(&f_fsfu, &w_fsfu, &c_fsfu);
    assert!(
        c_fsfu.workspace >= 32 * 256 * 4,
        "sibling F32 Exp consumers across an independent fence must stay materialized rather than duplicating; workspace={} B",
        c_fsfu.workspace
    );

    //    (b2) Even a SINGLE F32 `Exp` consumer after an independent `Op::Barrier` fence must not
    //         sink past the fence (`is_sfu` returns directly on failed safety checks).
    let mut m_f1 = Maker::new(207351);
    let f1x = m_f1.param(Element::F32, &[32, 256]);
    let f1w = m_f1.param(Element::F32, &[32, 256]);
    let f1side = m_f1.param(Element::F32, &[32, 256]);
    let f1exp = m_f1.op(0, Op::Unary(Unary::Exp), &[f1x], (Element::F32, &[32, 256]));
    let f1bar = m_f1.op(0, Op::Barrier, &[f1side], (Element::F32, &[32, 256]));
    let f1y = m_f1.op(0, Op::Binary(Binary::Multiply), &[f1exp, f1w], (Element::F32, &[32, 256]));
    let (c_f1, f_f1, w_f1) = both_on(&m_f1.returns(&[f1y, f1bar]), &mut Random(207352), B200);
    near(&f_f1, &w_f1, &c_f1);
    assert!(
        c_f1.workspace >= 32 * 256 * 4,
        "single F32 Exp consumer after an independent fence must stay before the fence; workspace={} B",
        c_f1.workspace
    );

    //    (b3) Axis-0 column reduction `[256, 16] -> sum[16] -> exp[16] -> broadcast[16, 256] * w`
    //         picks `!shared` in `fold_plan` (unit-stride output rows), so `exp[16]` must evaluate
    //         on the `[16]` reduction grid rather than amplifying 256x onto `[16, 256]`.
    let b200_target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let exp_part_dims = |prog: &Program| -> Vec<Vec<u64>> {
        let frame = fuse_main_frame(prog, &b200_target, &[]);
        frame
            .work
            .iter()
            .flat_map(|w| match &w.doing {
                Doing::Loops(loops) => std::slice::from_ref(loops.as_ref()),
                Doing::Phases(phases) => phases.phases.as_slice(),
                _ => &[],
            })
            .flat_map(|loops| loops.parts.iter())
            .filter(|part| {
                part.nodes
                    .iter()
                    .any(|n| matches!(n, rime_xla::loops::Node::Unary(rime_xla::loops::Unary::Exp, _)))
            })
            .map(|part| part.dims.clone())
            .collect()
    };
    let mut m_col = Maker::new(207353);
    let col_x = m_col.param(Element::F32, &[256, 16]);
    let col_w = m_col.param(Element::F32, &[16, 256]);
    let col_sum = m_col.reduce(0, col_x, &[0], Binary::Add, 0);
    let col_exp = m_col.op(0, Op::Unary(Unary::Exp), &[col_sum], (Element::F32, &[16]));
    let col_exp_b = m_col.op(0, Op::Broadcast { dims: vec![0] }, &[col_exp], (Element::F32, &[16, 256]));
    let col_y = m_col.op(0, Op::Binary(Binary::Multiply), &[col_exp_b, col_w], (Element::F32, &[16, 256]));
    let col_prog = m_col.returns(&[col_y]);
    assert_eq!(
        exp_part_dims(&col_prog),
        vec![vec![16]],
        "axis-0 !shared fold epilogue exp[16] must run on [16], not amplify onto [16, 256]"
    );
    let (c_col, f_col, w_col) = both_on(&col_prog, &mut Random(207354), B200);
    near(&f_col, &w_col, &c_col);

    //    (b4) Row reduction `[16, 256] -> a = neg(sum) (returned!) -> unrelated Barrier -> e = exp(a) ->
    //         broadcast * w`: the unrelated barrier keeps `a` and `y` separated across `fuse_fold_into_consumers`
    //         while `e` and `y` share the same fence epoch; returned `a` stops `fold_source` so `exp` runs on `[16]`.
    let mut m_midret = Maker::new(207357);
    let mr_x = m_midret.param(Element::F32, &[16, 256]);
    let mr_w = m_midret.param(Element::F32, &[16, 256]);
    let mr_side = m_midret.param(Element::F32, &[16]);
    let mr_sum = m_midret.reduce(0, mr_x, &[1], Binary::Add, 0);
    let mr_a = m_midret.op(0, Op::Unary(Unary::Negate), &[mr_sum], (Element::F32, &[16]));
    let mr_bar = m_midret.op(0, Op::Barrier, &[mr_side], (Element::F32, &[16]));
    let mr_e = m_midret.op(0, Op::Unary(Unary::Exp), &[mr_a], (Element::F32, &[16]));
    let mr_eb = m_midret.op(0, Op::Broadcast { dims: vec![0] }, &[mr_e], (Element::F32, &[16, 256]));
    let mr_y = m_midret.op(0, Op::Binary(Binary::Multiply), &[mr_eb, mr_w], (Element::F32, &[16, 256]));
    let mr_prog = m_midret.returns(&[mr_a, mr_bar, mr_y]);
    assert_eq!(
        exp_part_dims(&mr_prog),
        vec![vec![16]],
        "exp(a) after returned neg(sum) must evaluate on [16], never amplify 256x into [16, 256]"
    );
    let (c_mr, f_mr, w_mr) = both_on(&mr_prog, &mut Random(207358), B200);
    near(&f_mr, &w_mr, &c_mr);

    //    (c) Returned output after a workspace producer with an intervening GEMM must NOT hoist
    //        past the GEMM (would extend the dead workspace producer across the GEMM).
    let mut m_ret = Maker::new(207343);
    let ru = m_ret.param(Element::Bf16, &[32, 256]);
    let rv = m_ret.param(Element::Bf16, &[256, 256]);
    let ru2 = m_ret.param(Element::Bf16, &[32, 256]);
    let rv2 = m_ret.param(Element::Bf16, &[256, 256]);
    let rscale = m_ret.param(Element::Bf16, &[32, 256]);
    let rdot = Dot { contract: vec![(1, 0)], ..Dot::default() };
    let rprod = m_ret.op(0, Op::Dot(rdot.clone()), &[ru, rv], (Element::Bf16, &[32, 256]));
    let ry = m_ret.op(0, Op::Unary(Unary::Sine), &[rprod], (Element::Bf16, &[32, 256]));
    let rmid = m_ret.op(0, Op::Dot(rdot.clone()), &[ru2, rv2], (Element::Bf16, &[32, 256]));
    let rz = m_ret.op(0, Op::Binary(Binary::Multiply), &[ry, rscale], (Element::Bf16, &[32, 256]));
    let (c_ret, f_ret, w_ret) = both_on(&m_ret.returns(&[ry, rmid, rz]), &mut Random(207344), B200);
    near_bf16_1ulp(&f_ret, &w_ret, &c_ret);
    let ret_loops = launch_names(&c_ret).into_iter().filter(|&n| n == "loops").count();
    assert_eq!(
        ret_loops,
        2,
        "returned output y after workspace GEMM must not hoist across intervening GEMM into z; got {:?}",
        launch_names(&c_ret)
    );

    //    (d) Transitive `Slice(big)` operand across an intervening GEMM must NOT hoist `y = sin(s)`
    //        past the intervening GEMM (would keep the whole 128 KiB `big` GEMM alive).
    let mut m_tr = Maker::new(207345);
    let tu = m_tr.param(Element::Bf16, &[256, 256]);
    let tv = m_tr.param(Element::Bf16, &[256, 256]);
    let tu2 = m_tr.param(Element::Bf16, &[256, 256]);
    let tv2 = m_tr.param(Element::Bf16, &[256, 256]);
    let tw = m_tr.param(Element::Bf16, &[256, 128]);
    let tscale = m_tr.param(Element::Bf16, &[32, 256]);
    let tbig = m_tr.op(0, Op::Dot(rdot.clone()), &[tu, tv], (Element::Bf16, &[256, 256]));
    let ts = m_tr.op(
        0,
        Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
        &[tbig],
        (Element::Bf16, &[32, 256]),
    );
    let ty = m_tr.op(0, Op::Unary(Unary::Sine), &[ts], (Element::Bf16, &[32, 256]));
    let tmid = m_tr.op(0, Op::Dot(rdot.clone()), &[tu2, tv2], (Element::Bf16, &[256, 256]));
    let tz = m_tr.op(0, Op::Binary(Binary::Multiply), &[ty, tscale], (Element::Bf16, &[32, 256]));
    let tlast = m_tr.op(0, Op::Dot(rdot.clone()), &[ty, tw], (Element::Bf16, &[32, 128]));
    let (c_tr, f_tr, w_tr) = both_on(&m_tr.returns(&[tmid, tz, tlast]), &mut Random(207346), B200);
    near_bf16_1ulp(&f_tr, &w_tr, &c_tr);
    let tr_loops = launch_names(&c_tr).into_iter().filter(|&n| n == "loops").count();
    assert_eq!(
        tr_loops,
        2,
        "y = sin(Slice(big)) must not hoist across intervening GEMM and extend big; got {:?}",
        launch_names(&c_tr)
    );

    //    (d2) Earlier non-loop GEMM consumer of a light intermediate (`H = x * x [256, 256]`,
    //         `A = GEMM(H, u)`, `s = Slice(H) [32, 256]`, `y = sin(s)`, intervening `B = GEMM2`,
    //         `z = y * scale`, `C = GEMM(y, v)`): pre-indexed `pre_needed` marks `H` materialized
    //         before `A` is reached in the reverse walk so `y` does not sink past `B` and pin `H`.
    let mut m_eh = Maker::new(207355);
    let eh_x = m_eh.param(Element::Bf16, &[256, 256]);
    let eh_u = m_eh.param(Element::Bf16, &[256, 256]);
    let eh_u2 = m_eh.param(Element::Bf16, &[256, 256]);
    let eh_v2 = m_eh.param(Element::Bf16, &[256, 256]);
    let eh_v = m_eh.param(Element::Bf16, &[256, 128]);
    let eh_scale = m_eh.param(Element::Bf16, &[32, 256]);
    let eh_h = m_eh.op(0, Op::Binary(Binary::Multiply), &[eh_x, eh_x], (Element::Bf16, &[256, 256]));
    m_eh.program.no_fusion.insert(eh_h);
    let eh_a = m_eh.op(0, Op::Dot(rdot.clone()), &[eh_h, eh_u], (Element::Bf16, &[256, 256]));
    let eh_s = m_eh.op(
        0,
        Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
        &[eh_h],
        (Element::Bf16, &[32, 256]),
    );
    let eh_y = m_eh.op(0, Op::Unary(Unary::Sine), &[eh_s], (Element::Bf16, &[32, 256]));
    let eh_b = m_eh.op(0, Op::Dot(rdot.clone()), &[eh_u2, eh_v2], (Element::Bf16, &[256, 256]));
    let eh_z = m_eh.op(0, Op::Binary(Binary::Multiply), &[eh_y, eh_scale], (Element::Bf16, &[32, 256]));
    let eh_c = m_eh.op(0, Op::Dot(rdot.clone()), &[eh_y, eh_v], (Element::Bf16, &[32, 128]));
    let (c_eh, f_eh, w_eh) = both_on(&m_eh.returns(&[eh_a, eh_b, eh_z, eh_c]), &mut Random(207356), B200);
    near_bf16_1ulp(&f_eh, &w_eh, &c_eh);
    let eh_loops = launch_names(&c_eh).into_iter().filter(|&n| n == "loops").count();
    assert!(
        eh_loops >= 3,
        "y = sin(Slice(H)) must not sink past intervening GEMM B when earlier GEMM A forces H stored; got {:?}",
        launch_names(&c_eh)
    );

    //    (d3) Earlier GEMM A directly on `s = Slice(big)` (putting `s` in `pre_needed`):
    //         `potential_alloc_root(s)` still resolves to `big` (128 KiB) so `y = sin(s)` does not
    //         sink past intervening GEMM B and pin `big` via late `views.within`.
    let mut m_vs = Maker::new(207359);
    let vs_u = m_vs.param(Element::Bf16, &[256, 256]);
    let vs_v = m_vs.param(Element::Bf16, &[256, 256]);
    let vs_w0 = m_vs.param(Element::Bf16, &[256, 128]);
    let vs_u2 = m_vs.param(Element::Bf16, &[256, 256]);
    let vs_v2 = m_vs.param(Element::Bf16, &[256, 256]);
    let vs_w1 = m_vs.param(Element::Bf16, &[256, 128]);
    let vs_scale = m_vs.param(Element::Bf16, &[32, 256]);
    let vs_big = m_vs.op(0, Op::Dot(rdot.clone()), &[vs_u, vs_v], (Element::Bf16, &[256, 256]));
    let vs_s = m_vs.op(
        0,
        Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
        &[vs_big],
        (Element::Bf16, &[32, 256]),
    );
    let vs_a = m_vs.op(0, Op::Dot(rdot.clone()), &[vs_s, vs_w0], (Element::Bf16, &[32, 128]));
    let vs_y = m_vs.op(0, Op::Unary(Unary::Sine), &[vs_s], (Element::Bf16, &[32, 256]));
    let vs_b = m_vs.op(0, Op::Dot(rdot.clone()), &[vs_u2, vs_v2], (Element::Bf16, &[256, 256]));
    let vs_z = m_vs.op(0, Op::Binary(Binary::Multiply), &[vs_y, vs_scale], (Element::Bf16, &[32, 256]));
    let vs_c = m_vs.op(0, Op::Dot(rdot.clone()), &[vs_y, vs_w1], (Element::Bf16, &[32, 128]));
    let (c_vs, f_vs, w_vs) = both_on(&m_vs.returns(&[vs_a, vs_b, vs_z, vs_c]), &mut Random(207360), B200);
    near_bf16_1ulp(&f_vs, &w_vs, &c_vs);
    let vs_loops = launch_names(&c_vs).into_iter().filter(|&n| n == "loops").count();
    assert_eq!(
        vs_loops,
        2,
        "y = sin(s) after GEMM(s, w0) must not sink past intervening GEMM B and pin views.within root big; got {:?}",
        launch_names(&c_vs)
    );

    //    (e) Donated alias zero-copy preservation:
    //        - `y = Reverse(x); z = x + y; GEMM(y, w); return (z, y, g)` with `x` donated to `z`
    //          must keep `y` separate so `z` overwrites `x` in place with 0 copies.
    //        - Same-index `y = x * x; z = x + y; GEMM(y, w); return (z, y, g)` with `x` donated
    //          to `z` fuses `(z, y)` into 1 multi-output launch while STILL overwriting `x` with 0 copies.
    let build_donated = |reversing: bool, seed: u64| {
        let mut m = Maker::new(seed);
        let dx = m.param(Element::Bf16, &[32, 256]);
        let dw = m.param(Element::Bf16, &[256, 128]);
        let dy = if reversing {
            m.op(0, Op::Reverse { dims: vec![1] }, &[dx], (Element::Bf16, &[32, 256]))
        } else {
            m.op(0, Op::Binary(Binary::Multiply), &[dx, dx], (Element::Bf16, &[32, 256]))
        };
        let dz = m.op(0, Op::Binary(Binary::Add), &[dx, dy], (Element::Bf16, &[32, 256]));
        let dg = m.op(0, Op::Dot(rdot.clone()), &[dy, dw], (Element::Bf16, &[32, 128]));
        m.program.functions[0].params[0].alias = Some(0);
        m.returns(&[dz, dy, dg])
    };
    let (c_rev, f_rev, w_rev) = both_on(&build_donated(true, 207347), &mut Random(207348), B200);
    assert_eq!(f_rev[0][0], w_rev[0][0], "donated z = x + reverse(x) must stay bit-exact");
    assert_eq!(f_rev[0][1], w_rev[0][1], "reverse(x) must stay bit-exact");
    near_bf16_1ulp(&f_rev, &w_rev, &c_rev);
    let rev_copies = c_rev.steps.iter().filter(|s| matches!(s.action, Action::Copy)).count();
    assert_eq!(rev_copies, 0, "donated z = x + reverse(x) must preserve zero-copy donation");
    let rev_loops = launch_names(&c_rev).into_iter().filter(|&n| n == "loops").count();
    assert_eq!(rev_loops, 2, "donated z = x + reverse(x) must keep reverse(x) separate; got {:?}", launch_names(&c_rev));

    let (c_same, f_same, w_same) = both_on(&build_donated(false, 207349), &mut Random(207350), B200);
    assert_eq!(f_same[0][0], w_same[0][0], "donated z = x + (x*x) must stay bit-exact");
    assert_eq!(f_same[0][1], w_same[0][1], "y = x*x must stay bit-exact");
    near_bf16_1ulp(&f_same, &w_same, &c_same);
    let same_copies = c_same.steps.iter().filter(|s| matches!(s.action, Action::Copy)).count();
    assert_eq!(same_copies, 0, "donated z = x + (x*x) must keep zero-copy donation");
    let same_loops = launch_names(&c_same).into_iter().filter(|&n| n == "loops").count();
    assert_eq!(same_loops, 1, "same-index donated z = x + (x*x) must fuse into 1 multi-output launch; got {:?}", launch_names(&c_same));

    //    (f) Saved fold + Reshape (`[32, 32]` feeding GEMM and singleton `[1, 1024]` feeding
    //        `Op::Barrier`, returning `(s, consumer)`): `fuse_fold_into_consumers` must NOT merge
    //        the pure linear `Reshape` copy into `s` (which would emit a 2-store loop and defeat
    //        `views.same`), including when singleton dims normalize `1024*d0 + d1` to `d1`.
    for (seed, mat_dims, use_gemm) in [(207361u64, [32u64, 32], true), (207363, [1, 1024], false)] {
        let mut m_rs = Maker::new(seed);
        let rs_x = m_rs.param(Element::Bf16, &[1024, 256]);
        let rs_w = use_gemm.then(|| m_rs.param(Element::Bf16, &[mat_dims[1], 64]));
        let rs_xf = m_rs.op(0, Op::Convert, &[rs_x], (Element::F32, &[1024, 256]));
        let rs_sum_f = m_rs.reduce(0, rs_xf, &[1], Binary::Add, 0);
        let rs_sum = m_rs.op(0, Op::Convert, &[rs_sum_f], (Element::Bf16, &[1024]));
        let rs_mat = m_rs.op(0, Op::Reshape, &[rs_sum], (Element::Bf16, &mat_dims));
        let rs_use = if let Some(w) = rs_w {
            m_rs.op(0, Op::Dot(rdot.clone()), &[rs_mat, w], (Element::Bf16, &[mat_dims[0], 64]))
        } else {
            m_rs.op(0, Op::Barrier, &[rs_mat], (Element::Bf16, &mat_dims))
        };
        let rs_prog = m_rs.returns(&[rs_sum, rs_use]);
        let rs_frame = fuse_main_frame(&rs_prog, &b200_target, &[]);
        let fold_loop_outputs: Vec<usize> = rs_frame
            .work
            .iter()
            .filter_map(|w| match &w.doing {
                Doing::Loops(loops) => Some(loops.outputs.len()),
                _ => None,
            })
            .collect();
        assert_eq!(
            fold_loop_outputs,
            vec![1],
            "saved fold + Reshape({mat_dims:?}) must stay a 1-output fold with zero-copy views.same; got {fold_loop_outputs:?}"
        );
        let (c_rs, f_rs, w_rs) = both_on(&rs_prog, &mut Random(seed + 1), B200);
        near_bf16_1ulp(&f_rs, &w_rs, &c_rs);
    }

    // 5. Chained multi-stage warp-shared folds (`Fold::stages`):
    let single_launch_reads = |compiled: &Compiled| -> HashMap<usize, u64> {
        let launch_steps: Vec<&Step> = compiled
            .steps
            .iter()
            .filter(|s| matches!(s.action, Action::Launch(_)))
            .collect();
        assert_eq!(launch_steps.len(), 1, "expected exactly one launch step");
        let step = launch_steps[0];
        let Action::Launch(kernel) = &step.action else {
            unreachable!();
        };
        assert_eq!(kernel.launches.len(), 1, "expected exactly one Launch inside kernel");
        let mut mem: Vec<Vec<u8>> = compiled.tensors.iter().map(|t| vec![0u8; t.shape.bytes()]).collect();
        launch_kernel(kernel, &step.reads, &step.writes, &mut mem)
    };
    let fold_summaries = |frame: &Frame| -> Vec<(usize, Vec<usize>)> {
        frame
            .work
            .iter()
            .filter_map(|w| match &w.doing {
                Doing::Loops(loops) => Some(loops),
                _ => None,
            })
            .flat_map(|l| l.parts.iter())
            .filter_map(|p| p.fold.as_ref().map(|f| (f.inits.len(), f.stages.clone())))
            .collect()
    };
    //    (a) Training BF16 LayerNorm saving `(y, mean, var)` chains into 1 launch, 0 workspace,
    //        with `fold.stages == [1, 2]` and exact mean/var + <=1 BF16 ULP output parity.
    {
        let mut m_tln = Maker::new(207365);
        let tx = m_tln.param(Element::Bf16, &[rows, cols]);
        let tx_f = m_tln.op(0, Op::Convert, &[tx], (Element::F32, &[rows, cols]));
        let sum_x = m_tln.reduce(0, tx_f, &[1], Binary::Add, 0);
        let inv_c = f32_const(&mut m_tln, 1.0 / cols as f32);
        let inv_cr = m_tln.op(0, Op::Broadcast { dims: Vec::new() }, &[inv_c], (Element::F32, &[rows]));
        let mean = m_tln.op(0, Op::Binary(Binary::Multiply), &[sum_x, inv_cr], (Element::F32, &[rows]));
        let mean_b = m_tln.op(0, Op::Broadcast { dims: vec![0] }, &[mean], (Element::F32, &[rows, cols]));
        let diff = m_tln.op(0, Op::Binary(Binary::Subtract), &[tx_f, mean_b], (Element::F32, &[rows, cols]));
        let sq = m_tln.op(0, Op::Binary(Binary::Multiply), &[diff, diff], (Element::F32, &[rows, cols]));
        let sum_sq = m_tln.reduce(0, sq, &[1], Binary::Add, 0);
        let var = m_tln.op(0, Op::Binary(Binary::Multiply), &[sum_sq, inv_cr], (Element::F32, &[rows]));
        let eps = f32_const(&mut m_tln, 1e-5);
        let eps_r = m_tln.op(0, Op::Broadcast { dims: Vec::new() }, &[eps], (Element::F32, &[rows]));
        let v_eps = m_tln.op(0, Op::Binary(Binary::Add), &[var, eps_r], (Element::F32, &[rows]));
        let rstd = m_tln.op(0, Op::Unary(Unary::Rsqrt), &[v_eps], (Element::F32, &[rows]));
        let rstd_b = m_tln.op(0, Op::Broadcast { dims: vec![0] }, &[rstd], (Element::F32, &[rows, cols]));
        let y_f = m_tln.op(0, Op::Binary(Binary::Multiply), &[diff, rstd_b], (Element::F32, &[rows, cols]));
        let y = m_tln.op(0, Op::Convert, &[y_f], (Element::Bf16, &[rows, cols]));
        let prog = m_tln.returns(&[y, mean, var]);
        let frame = fuse_main_frame(&prog, &b200_target, &[]);
        assert_eq!(
            fold_summaries(&frame),
            vec![(2, vec![1, 2])],
            "training LayerNorm must emit 2-stage Fold::stages"
        );
        let (c_tln, f_tln, w_tln) = both_on(&prog, &mut Random(207366), B200);
        assert_eq!(launch_names(&c_tln), vec!["loops"]);
        assert_eq!(c_tln.workspace, 0);
        near_bf16_1ulp(&f_tln, &w_tln, &c_tln);
    }

    //    (b) Standalone 2-pass variance (`mean -> var`, empty `then`), plus shared `@add` reduction
    //        body collision freshening: compiles to 1 launch, 0 workspace, `stages == [1, 2]`.
    {
        let mut m_var = Maker::new(207367);
        let vx = m_var.param(Element::F32, &[rows, cols]);
        let add_body = m_var.body(&[]);
        let a0 = m_var.value(Element::F32, &[]);
        let a1 = m_var.value(Element::F32, &[]);
        let asum = m_var.op(add_body, Op::Binary(Binary::Add), &[a0, a1], (Element::F32, &[]));
        m_var.program.bodies[add_body].args = vec![a0, a1];
        m_var.program.bodies[add_body].results = vec![asum];
        let zero = f32_const(&mut m_var, 0.0);
        let s1 = m_var.op(0, Op::Reduce { dims: vec![1], body: add_body }, &[vx, zero], (Element::F32, &[rows]));
        let inv_c = f32_const(&mut m_var, 1.0 / cols as f32);
        let inv_cr = m_var.op(0, Op::Broadcast { dims: Vec::new() }, &[inv_c], (Element::F32, &[rows]));
        let mean = m_var.op(0, Op::Binary(Binary::Multiply), &[s1, inv_cr], (Element::F32, &[rows]));
        let mean_b = m_var.op(0, Op::Broadcast { dims: vec![0] }, &[mean], (Element::F32, &[rows, cols]));
        let diff = m_var.op(0, Op::Binary(Binary::Subtract), &[vx, mean_b], (Element::F32, &[rows, cols]));
        let sq = m_var.op(0, Op::Binary(Binary::Multiply), &[diff, diff], (Element::F32, &[rows, cols]));
        let s2 = m_var.op(0, Op::Reduce { dims: vec![1], body: add_body }, &[sq, zero], (Element::F32, &[rows]));
        let var = m_var.op(0, Op::Binary(Binary::Multiply), &[s2, inv_cr], (Element::F32, &[rows]));
        let prog = m_var.returns(&[var]);
        let (c_var, f_var, w_var) = both_on(&prog, &mut Random(207368), B200);
        assert_eq!(launch_names(&c_var), vec!["loops"]);
        assert_eq!(c_var.workspace, 0);
        near(&f_var, &w_var, &c_var);
    }

    //    (c) Intervening `Op::Barrier` between `max(x)` and `sum_exp` prevents merging across fence.
    {
        let mut m_bsm = Maker::new(207369);
        let bx = m_bsm.param(Element::F32, &[rows, cols]);
        let bm = m_bsm.reduce(0, bx, &[1], Binary::Maximum, -1_000_000);
        let bm_bar = m_bsm.op(0, Op::Barrier, &[bm], (Element::F32, &[rows]));
        let bm_b = m_bsm.op(0, Op::Broadcast { dims: vec![0] }, &[bm_bar], (Element::F32, &[rows, cols]));
        let bd = m_bsm.op(0, Op::Binary(Binary::Subtract), &[bx, bm_b], (Element::F32, &[rows, cols]));
        let be = m_bsm.op(0, Op::Unary(Unary::Exp), &[bd], (Element::F32, &[rows, cols]));
        let bs = m_bsm.reduce(0, be, &[1], Binary::Add, 0);
        let bs_b = m_bsm.op(0, Op::Broadcast { dims: vec![0] }, &[bs], (Element::F32, &[rows, cols]));
        let by = m_bsm.op(0, Op::Binary(Binary::Divide), &[be, bs_b], (Element::F32, &[rows, cols]));
        let (c_bsm, f_bsm, w_bsm) = both_on(&m_bsm.returns(&[by]), &mut Random(207370), B200);
        assert_eq!(launch_names(&c_bsm), vec!["loops", "loops"]);
        near(&f_bsm, &w_bsm, &c_bsm);
    }

    //    (d) LayerNorm backward (`s1 = sum(dx_hat)` + `s2 = sum(dx_hat * x_hat)` -> `dx`):
    //        independent sibling folds merge into ONE parallel Stage-0 fold (`stages == []`,
    //        2 accumulators, 1 launch, 0 workspace) rather than 2 sequential stages.
    {
        let mut m_lnb = Maker::new(207371);
        let l_dy = m_lnb.param(Element::F32, &[rows, cols]);
        let l_x = m_lnb.param(Element::F32, &[rows, cols]);
        let l_mean = m_lnb.param(Element::F32, &[rows]);
        let l_rstd = m_lnb.param(Element::F32, &[rows]);
        let l_gamma = m_lnb.param(Element::F32, &[cols]);
        let gamma_b = m_lnb.op(0, Op::Broadcast { dims: vec![1] }, &[l_gamma], (Element::F32, &[rows, cols]));
        let mean_b = m_lnb.op(0, Op::Broadcast { dims: vec![0] }, &[l_mean], (Element::F32, &[rows, cols]));
        let rstd_b = m_lnb.op(0, Op::Broadcast { dims: vec![0] }, &[l_rstd], (Element::F32, &[rows, cols]));
        let dx_hat = m_lnb.op(0, Op::Binary(Binary::Multiply), &[l_dy, gamma_b], (Element::F32, &[rows, cols]));
        let centered = m_lnb.op(0, Op::Binary(Binary::Subtract), &[l_x, mean_b], (Element::F32, &[rows, cols]));
        let x_hat = m_lnb.op(0, Op::Binary(Binary::Multiply), &[centered, rstd_b], (Element::F32, &[rows, cols]));
        let s1 = m_lnb.reduce(0, dx_hat, &[1], Binary::Add, 0);
        let prod = m_lnb.op(0, Op::Binary(Binary::Multiply), &[dx_hat, x_hat], (Element::F32, &[rows, cols]));
        let s2 = m_lnb.reduce(0, prod, &[1], Binary::Add, 0);
        let inv_c = f32_const(&mut m_lnb, 1.0 / cols as f32);
        let inv_cb = m_lnb.op(0, Op::Broadcast { dims: Vec::new() }, &[inv_c], (Element::F32, &[rows, cols]));
        let s1_b = m_lnb.op(0, Op::Broadcast { dims: vec![0] }, &[s1], (Element::F32, &[rows, cols]));
        let s2_b = m_lnb.op(0, Op::Broadcast { dims: vec![0] }, &[s2], (Element::F32, &[rows, cols]));
        let s2_x = m_lnb.op(0, Op::Binary(Binary::Multiply), &[x_hat, s2_b], (Element::F32, &[rows, cols]));
        let corr_sum = m_lnb.op(0, Op::Binary(Binary::Add), &[s1_b, s2_x], (Element::F32, &[rows, cols]));
        let corr = m_lnb.op(0, Op::Binary(Binary::Multiply), &[corr_sum, inv_cb], (Element::F32, &[rows, cols]));
        let diff = m_lnb.op(0, Op::Binary(Binary::Subtract), &[dx_hat, corr], (Element::F32, &[rows, cols]));
        let dx = m_lnb.op(0, Op::Binary(Binary::Multiply), &[diff, rstd_b], (Element::F32, &[rows, cols]));
        let prog = m_lnb.returns(&[dx]);
        let frame = fuse_main_frame(&prog, &b200_target, &[]);
        assert_eq!(
            fold_summaries(&frame),
            vec![(2, Vec::new())],
            "LayerNorm backward independent sibling folds must co-merge into 1 parallel Stage-0 fold"
        );
        let (c_lnb, f_lnb, w_lnb) = both_on(&prog, &mut Random(207372), B200);
        assert_eq!(launch_names(&c_lnb), vec!["loops"]);
        assert_eq!(c_lnb.workspace, 0);
        near(&f_lnb, &w_lnb, &c_lnb);
        let lnb_reads = single_launch_reads(&c_lnb);
        assert_eq!(
            lnb_reads[&c_lnb.inputs[0]],
            rows * cols * 4,
            "LayerNorm bwd must read per-row dy matrix 1x from HBM"
        );
        assert_eq!(
            lnb_reads[&c_lnb.inputs[1]],
            rows * cols * 4,
            "LayerNorm bwd must read per-row x matrix 1x from HBM (not evicted by broadcast gamma)"
        );
        assert_eq!(
            lnb_reads[&c_lnb.inputs[4]],
            2 * rows * cols * 4,
            "row-broadcast gamma must yield FoldCache slot to per-row dy and x matrices"
        );
    }

    //    (e) Masked Softmax (`max(x)` -> `sum(exp(x - max) * mask)` -> `exp(x - max) * mask / sum`):
    //        compiles to 1 single launch, 0 workspace, `stages == [1, 2]`, promoting Stage-1 `mask`
    //        into `FoldCache` alongside Stage-0 `x`.
    {
        let mut m_ms = Maker::new(207373);
        let mx = m_ms.param(Element::F32, &[rows, cols]);
        let mraw = m_ms.param(Element::F32, &[rows, cols]);
        let one = f32_const(&mut m_ms, 1.0);
        let one_b = m_ms.op(0, Op::Broadcast { dims: Vec::new() }, &[one], (Element::F32, &[rows, cols]));
        let mabs = m_ms.op(0, Op::Unary(Unary::Abs), &[mraw], (Element::F32, &[rows, cols]));
        let mask = m_ms.op(0, Op::Binary(Binary::Add), &[mabs, one_b], (Element::F32, &[rows, cols]));
        let mmax = m_ms.reduce(0, mx, &[1], Binary::Maximum, -1_000_000);
        let mmax_b = m_ms.op(0, Op::Broadcast { dims: vec![0] }, &[mmax], (Element::F32, &[rows, cols]));
        let mdiff = m_ms.op(0, Op::Binary(Binary::Subtract), &[mx, mmax_b], (Element::F32, &[rows, cols]));
        let mexp = m_ms.op(0, Op::Unary(Unary::Exp), &[mdiff], (Element::F32, &[rows, cols]));
        let mnum = m_ms.op(0, Op::Binary(Binary::Multiply), &[mexp, mask], (Element::F32, &[rows, cols]));
        let msum = m_ms.reduce(0, mnum, &[1], Binary::Add, 0);
        let msum_b = m_ms.op(0, Op::Broadcast { dims: vec![0] }, &[msum], (Element::F32, &[rows, cols]));
        let my = m_ms.op(0, Op::Binary(Binary::Divide), &[mnum, msum_b], (Element::F32, &[rows, cols]));
        let prog = m_ms.returns(&[my]);
        let frame = fuse_main_frame(&prog, &b200_target, &[]);
        assert_eq!(fold_summaries(&frame), vec![(2, vec![1, 2])]);
        let (c_ms, f_ms, w_ms) = both_on(&prog, &mut Random(207374), B200);
        assert_eq!(launch_names(&c_ms), vec!["loops"]);
        assert_eq!(c_ms.workspace, 0);
        near(&f_ms, &w_ms, &c_ms);
        let ms_reads = single_launch_reads(&c_ms);
        assert_eq!(ms_reads[&c_ms.inputs[0]], rows * cols * 4, "masked Softmax must read x 1x from HBM");
        assert_eq!(ms_reads[&c_ms.inputs[1]], rows * cols * 4, "masked Softmax must read mask 1x from HBM");
    }

    // 6. CTA-wide block-cooperative folds (`BLOCK = 256` threads = 8 warps per row):
    //    (a) `[4, 4096]` BF16 LayerNorm on H100 (`132` SMs) compiles to 1 CTA/row (`block = [256,1,1]`,
    //        `smem = 80 B`), fits all 3 passes (`mean -> var -> norm`) inside `FoldCache` (`2` turns
    //        = `8` regs <= `16`), reads `x` exactly 1x from HBM, and matches reference within 1 BF16 ULP.
    //    (b) `[160, 8192]` BF16 Softmax and `[160, 32768]` BF16 LogSoftmax on B300 (`148` SMs) keep
    //        all SMs active at 1 CTA/row (`160 >= 148`), staying 100% unsplit into 1 launch with 0
    //        workspace (instead of 5 split launches + partial buffers), and `[2, 8192]` BF16 Softmax
    //        executes end-to-end on 1-SM `B200` with 1x HBM read (`4` turns = `16` regs) and parity.
    {
        let h100 = Target::cuda_offline("h100:1", &[]).expect("h100:1").device.expect("h100 device");
        let b300_target = Target::cuda_offline("b300:1", &[]).expect("b300:1");
        let make_bf16_softmax = |seed: u64, r: u64, c: u64, log_sm: bool| -> Program {
            let mut m = Maker::new(seed);
            let x = m.param(Element::Bf16, &[r, c]);
            let xf = m.op(0, Op::Convert, &[x], (Element::F32, &[r, c]));
            let mx = m.reduce(0, xf, &[1], Binary::Maximum, -1_000_000);
            let mx_b = m.op(0, Op::Broadcast { dims: vec![0] }, &[mx], (Element::F32, &[r, c]));
            let diff = m.op(0, Op::Binary(Binary::Subtract), &[xf, mx_b], (Element::F32, &[r, c]));
            let ex = m.op(0, Op::Unary(Unary::Exp), &[diff], (Element::F32, &[r, c]));
            let sm = m.reduce(0, ex, &[1], Binary::Add, 0);
            let out_f = if log_sm {
                let lse = m.op(0, Op::Unary(Unary::Log), &[sm], (Element::F32, &[r]));
                let lse_b = m.op(0, Op::Broadcast { dims: vec![0] }, &[lse], (Element::F32, &[r, c]));
                m.op(0, Op::Binary(Binary::Subtract), &[diff, lse_b], (Element::F32, &[r, c]))
            } else {
                let sm_b = m.op(0, Op::Broadcast { dims: vec![0] }, &[sm], (Element::F32, &[r, c]));
                m.op(0, Op::Binary(Binary::Divide), &[ex, sm_b], (Element::F32, &[r, c]))
            };
            let out = m.op(0, Op::Convert, &[out_f], (Element::Bf16, &[r, c]));
            m.returns(&[out])
        };
        let single_launch_abi = |compiled: &Compiled| -> (u32, [u32; 3], u32) {
            let step = compiled
                .steps
                .iter()
                .find(|s| matches!(s.action, Action::Launch(_)))
                .expect("launch step");
            let Action::Launch(kernel) = &step.action else {
                unreachable!();
            };
            assert_eq!(kernel.launches.len(), 1);
            let abi = &kernel.launches[0].code.abi;
            let grid_x = match abi.grid_rules[0] {
                rime_ptx::codegen::abi::GridDimRule::Fixed(g) => g,
                other => panic!("expected fixed grid_x, got {other:?}"),
            };
            (grid_x, abi.required_block, abi.smem_bytes)
        };

        // (a) [4, 4096] BF16 training LayerNorm (returning y, mean, var so Stage 4 row_norm_fwd
        //     does not intercept it) on H100 (132 SMs): 1 launch, 0 workspace, 1x HBM read.
        let (ln_r, ln_c) = (4u64, 4096u64);
        let mut m_wln = Maker::new(207375);
        let wx = m_wln.param(Element::Bf16, &[ln_r, ln_c]);
        let wxf = m_wln.op(0, Op::Convert, &[wx], (Element::F32, &[ln_r, ln_c]));
        let wsum = m_wln.reduce(0, wxf, &[1], Binary::Add, 0);
        let inv_c = f32_const(&mut m_wln, 1.0 / ln_c as f32);
        let inv_cr = m_wln.op(0, Op::Broadcast { dims: Vec::new() }, &[inv_c], (Element::F32, &[ln_r]));
        let wmean = m_wln.op(0, Op::Binary(Binary::Multiply), &[wsum, inv_cr], (Element::F32, &[ln_r]));
        let wmean_b = m_wln.op(0, Op::Broadcast { dims: vec![0] }, &[wmean], (Element::F32, &[ln_r, ln_c]));
        let wdiff = m_wln.op(0, Op::Binary(Binary::Subtract), &[wxf, wmean_b], (Element::F32, &[ln_r, ln_c]));
        let wsq = m_wln.op(0, Op::Binary(Binary::Multiply), &[wdiff, wdiff], (Element::F32, &[ln_r, ln_c]));
        let wsum_sq = m_wln.reduce(0, wsq, &[1], Binary::Add, 0);
        let wvar = m_wln.op(0, Op::Binary(Binary::Multiply), &[wsum_sq, inv_cr], (Element::F32, &[ln_r]));
        let weps = f32_const(&mut m_wln, 1e-5);
        let weps_r = m_wln.op(0, Op::Broadcast { dims: Vec::new() }, &[weps], (Element::F32, &[ln_r]));
        let wveps = m_wln.op(0, Op::Binary(Binary::Add), &[wvar, weps_r], (Element::F32, &[ln_r]));
        let wrstd = m_wln.op(0, Op::Unary(Unary::Rsqrt), &[wveps], (Element::F32, &[ln_r]));
        let wrstd_b = m_wln.op(0, Op::Broadcast { dims: vec![0] }, &[wrstd], (Element::F32, &[ln_r, ln_c]));
        let wyf = m_wln.op(0, Op::Binary(Binary::Multiply), &[wdiff, wrstd_b], (Element::F32, &[ln_r, ln_c]));
        let wy = m_wln.op(0, Op::Convert, &[wyf], (Element::Bf16, &[ln_r, ln_c]));
        let wln_prog = m_wln.returns(&[wy, wmean, wvar]);
        let (c_wln, f_wln, w_wln) = both_on(&wln_prog, &mut Random(207376), h100);
        assert_eq!(launch_names(&c_wln), vec!["loops"]);
        assert_eq!(c_wln.workspace, 0);
        assert_eq!(single_launch_abi(&c_wln), (ln_r as u32, [256, 1, 1], 80));
        assert_eq!(
            single_launch_reads(&c_wln)[&c_wln.inputs[0]],
            ln_r * ln_c * 2,
            "H100 [4, 4096] BF16 LayerNorm must read x 1x via CTA-wide block FoldCache"
        );
        near_bf16_1ulp(&f_wln, &w_wln, &c_wln);

        // (b) [160, 8192] Softmax and [160, 32768] LogSoftmax on B300 (148 SMs): 1 launch, 0 ws.
        for (cols_wide, log_sm) in [(8192u64, false), (32768u64, true)] {
            let p_wide = make_bf16_softmax(207377 + cols_wide, 160, cols_wide, log_sm);
            let c_wide = compile(p_wide, &Options::default(), &b300_target)
                .expect("B300 wide CTA block-fold compile");
            assert_eq!(
                launch_names(&c_wide),
                vec!["loops"],
                "B300 [160, {cols_wide}] BF16 must fuse into 1 CTA-wide launch"
            );
            assert_eq!(c_wide.workspace, 0, "B300 [160, {cols_wide}] must need 0 workspace");
            assert_eq!(single_launch_abi(&c_wide), (160, [256, 1, 1], 80));
        }

        // Executed end-to-end 1x-HBM-read FoldCache parity at D=8192 BF16 (`4` turns = `16` regs).
        let sm8k_prog = make_bf16_softmax(207379, 2, 8192, false);
        let (c_sm8k, f_sm8k, w_sm8k) = both_on(&sm8k_prog, &mut Random(207380), B200);
        assert_eq!(launch_names(&c_sm8k), vec!["loops"]);
        assert_eq!(c_sm8k.workspace, 0);
        assert_eq!(single_launch_abi(&c_sm8k), (2, [256, 1, 1], 80));
        assert_eq!(
            single_launch_reads(&c_sm8k)[&c_sm8k.inputs[0]],
            2 * 8192 * 2,
            "D=8192 BF16 Softmax must read x 1x via CTA-wide block FoldCache"
        );
        near_bf16_1ulp(&f_sm8k, &w_sm8k, &c_sm8k);

        // (c) Multi-row `Phases` sizing uses `Loops::phase_steps` (`allow_cta = false`), matching
        //     `write_phases`: both `[4, 1024]` and `[4, 2048]` F32 row-sums feeding a `[4] -> []`
        //     scalar reduction pack into 1 `Doing::Phases` launch (`128` threads, `smem == 0`),
        //     preserving warp-cooperative `fold.joined` (never serializing `[4, 1024]` via `alone`
        //     and never rejecting `[4, 2048]` into 2 launches).
        for cols_ph in [1024u64, 2048u64] {
            let mut m_ph = Maker::new(207381 + cols_ph);
            let px = m_ph.param(Element::F32, &[4, cols_ph]);
            let row_sums = m_ph.reduce(0, px, &[1], Binary::Add, 0);
            let total = m_ph.reduce(0, row_sums, &[0], Binary::Add, 0);
            let ph_prog = m_ph.returns(&[row_sums, total]);
            let ph_frame = fuse_main_frame(&ph_prog, &b200_target, &[]);
            assert_eq!(ph_frame.work.len(), 1, "[4, {cols_ph}] -> [] must pack into 1 Phases work item");
            let Doing::Phases(phases) = &ph_frame.work[0].doing else {
                panic!("expected Doing::Phases for [4, {cols_ph}] -> [], got {:?}", ph_frame.work[0].doing);
            };
            assert_eq!(phases.phases.len(), 2);
            assert!(
                !phases.phases[0].parts[0].fold.as_ref().expect("phase 0 fold").joined.is_empty(),
                "Phase 0 of [4, {cols_ph}] must stay warp-cooperative, not serialized via alone"
            );
            let (c_ph, f_ph, w_ph) = both_on(&ph_prog, &mut Random(207383 + cols_ph), B200);
            assert_eq!(launch_names(&c_ph), vec!["loops"]);
            assert_eq!(single_launch_abi(&c_ph), (1, [128, 1, 1], 0));
            near(&f_ph, &w_ph, &c_ph);
        }

        // (d) Planner/emitter agreement on uncollapsible multi-dim folds and SM89 (`1536` resident
        //     threads/SM):
        //     - H100 (`132` SMs) `[160, 128, 64]` reducing `[1, 2]` with per-axis bias `[160, 128]`
        //       preventing axis collapse has `shared_extent = 128 < 4096` (so emitter would use
        //       WARP, not BLOCK); planner keeps WARP limits (`4096`) and splits across SMs.
        //     - SM89 (`58` SMs, `1536` resident threads/SM) uses `parallel.multiprocessors()` (`58`)
        //       directly rather than `resident / 8` (`43.5`), so `rows = 50` (`44..57`) splits `8192`
        //       while `rows = 58` keeps 1 unsplit CTA-wide launch (`[58, 1, 1]`, `block=[256,1,1]`).
        {
            let h100_target = Target { device: Some(h100), devices: vec![0], ..Target::default() };
            let mut m_uncoll = Maker::new(207390);
            let ux = m_uncoll.param(Element::F32, &[160, 128, 64]);
            let ub = m_uncoll.param(Element::F32, &[160, 128]);
            let ub_b = m_uncoll.op(0, Op::Broadcast { dims: vec![0, 1] }, &[ub], (Element::F32, &[160, 128, 64]));
            let uadd = m_uncoll.op(0, Op::Binary(Binary::Add), &[ux, ub_b], (Element::F32, &[160, 128, 64]));
            let usum = m_uncoll.reduce(0, uadd, &[1, 2], Binary::Add, 0);
            let c_uncoll = compile(m_uncoll.returns(&[usum]), &Options::default(), &h100_target)
                .expect("compile uncollapsible [160,128,64]");
            assert_eq!(
                launch_names(&c_uncoll).len(),
                2,
                "uncollapsible [160,128,64] (shared_extent=128) must split rather than taking CTA unsplit limit"
            );
            let mut m_coll = Maker::new(207393);
            let cx = m_coll.param(Element::F32, &[160, 128, 64]);
            let csum = m_coll.reduce(0, cx, &[1, 2], Binary::Add, 0);
            let c_coll = compile(m_coll.returns(&[csum]), &Options::default(), &h100_target)
                .expect("compile collapsible [160,128,64]");
            assert_eq!(launch_names(&c_coll), vec!["loops"]);
            assert_eq!(single_launch_abi(&c_coll), (160, [256, 1, 1], 80));

            let l4_target = Target::cuda_offline("l4:1", &[]).expect("l4:1");
            let l4_sms = u64::from(l4_target.device.expect("l4 device").sm_count);
            assert!(l4_sms > 4, "L4 catalog SM count must exceed 4");
            let below_sms = l4_sms - 4;
            let mut m_below = Maker::new(207391);
            let bx = m_below.param(Element::Bf16, &[below_sms, 8192]);
            let bxf = m_below.op(0, Op::Convert, &[bx], (Element::F32, &[below_sms, 8192]));
            let bsum = m_below.reduce(0, bxf, &[1], Binary::Add, 0);
            let c_below = compile(m_below.returns(&[bsum]), &Options::default(), &l4_target)
                .expect("compile SM89 below-SM 8192");
            assert_eq!(
                launch_names(&c_below).len(),
                2,
                "SM89 ({l4_sms} SMs, 1536 thr/SM) {below_sms} rows < {l4_sms} SMs must split 8192 instead of using resident/8"
            );

            let p_at = make_bf16_softmax(207392, l4_sms, 8192, false);
            let c_at = compile(p_at, &Options::default(), &l4_target).expect("compile SM89 at-SM 8192");
            assert_eq!(launch_names(&c_at), vec!["loops"]);
            assert_eq!(single_launch_abi(&c_at), (l4_sms as u32, [256, 1, 1], 80));
        }
    }
}

/// Stage 6 `Op::Case` (2-branch `cond`, 3-branch `switch`, and nested `Case`) lowers directly
/// to `Until::Select` (single native `CU_GRAPH_COND_TYPE_IF`/`SWITCH` node with zero per-arm
/// flag clears and one shared arm workspace envelope), preserves StableHLO clamping for
/// negative, out-of-range, and 64-bit selectors, and roundtrips cleanly through `serial`.
#[test]
fn stage6_native_if_else_and_switch_cond_lowering() {
        let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let x_data: Vec<f32> = (0..16).map(|i| i as f32 * 0.5 - 3.0).collect();

        // 1. 2-branch `Op::Case` on `Pred` and `S32` (incl. negative/OOB -> arm 1) + serial roundtrip.
        for elem in [Element::Pred, Element::S32] {
            let mut m = Maker::new(215780);
            let idx = m.param(elem, &[]);
            let x = m.param(Element::F32, &[16]);
            let b0 = m.body(&[]);
            let c2 = m.splat(b0, Element::F32, &[16], 2);
            let r0 = m.op(b0, Op::Binary(Binary::Add), &[x, c2], (Element::F32, &[16]));
            m.program.bodies[b0].results = vec![r0];
            let b1 = m.body(&[]);
            let c3 = m.splat(b1, Element::F32, &[16], 3);
            let r1 = m.op(b1, Op::Binary(Binary::Multiply), &[x, c3], (Element::F32, &[16]));
            m.program.bodies[b1].results = vec![r1];
            let out = m.op(0, Op::Case { bodies: vec![b0, b1] }, &[idx], (Element::F32, &[16]));
            let prog = m.returns(&[out]);

            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host 2-arm");
            let dev = compile(prog, &Options::default(), &target).expect("dev 2-arm");
            let select_steps: Vec<_> = dev
                .steps
                .iter()
                .filter(|s| matches!(s.action, Action::Loop { until: Until::Select(_), ref steps, .. } if steps.len() == 2))
                .collect();
            assert_eq!(select_steps.len(), 1, "2-arm Case ({elem:?}) must lower to one Until::Select");
            assert!(
                dev.steps.iter().all(|s| !matches!(s.action, Action::Loop { until: Until::Choice, .. })),
                "2-arm device-local Case must not emit Until::Choice flag loops"
            );
            let raw = crate::serial::write(&dev, (&[], &[]), &[0], Some(&B200)).expect("serialize select");
            let rt = crate::serial::read(&raw, Some(&B200)).expect("deserialize select").0;
            let test_inputs: Vec<Vec<u8>> = if elem == Element::Pred {
                vec![vec![0u8], vec![1u8]]
            } else {
                [-1i32, 0, 1, 99].into_iter().map(|v| v.to_le_bytes().to_vec()).collect()
            };
            for idx_bytes in test_inputs {
                let given = vec![vec![idx_bytes, f32_bytes(&x_data)]];
                let want = run(&host, &given);
                assert_eq!(run(&dev, &given), want, "2-arm Case ({elem:?}) diverged from Host");
                assert_eq!(run(&rt, &given), want, "2-arm Case ({elem:?}) roundtrip diverged");
            }
        }

        // 2. 3-branch `Op::Case` on `S32` (-5, 0, 1, 2, 9) and `U64` (0, 1, 2, 1<<32 -> arm 2),
        //    plus nested 2-branch `Op::Case` inside arm 2.
        for elem in [Element::S32, Element::U64] {
            let mut m = Maker::new(215781);
            let idx = m.param(elem, &[]);
            let inner_flag = m.param(Element::Pred, &[]);
            let x = m.param(Element::F32, &[16]);
            let b0 = m.body(&[]);
            let c1 = m.splat(b0, Element::F32, &[16], 1);
            let r0 = m.op(b0, Op::Binary(Binary::Add), &[x, c1], (Element::F32, &[16]));
            m.program.bodies[b0].results = vec![r0];

            let b1 = m.body(&[]);
            let c2 = m.splat(b1, Element::F32, &[16], 2);
            let r1 = m.op(b1, Op::Binary(Binary::Subtract), &[x, c2], (Element::F32, &[16]));
            m.program.bodies[b1].results = vec![r1];

            let b2 = m.body(&[]);
            let nb0 = m.body(&[]);
            let nr0 = m.op(nb0, Op::Unary(Unary::Negate), &[x], (Element::F32, &[16]));
            m.program.bodies[nb0].results = vec![nr0];
            let nb1 = m.body(&[]);
            let c4 = m.splat(nb1, Element::F32, &[16], 4);
            let nr1 = m.op(nb1, Op::Binary(Binary::Multiply), &[x, c4], (Element::F32, &[16]));
            m.program.bodies[nb1].results = vec![nr1];
            let r2 = m.op(b2, Op::Case { bodies: vec![nb0, nb1] }, &[inner_flag], (Element::F32, &[16]));
            m.program.bodies[b2].results = vec![r2];

            let out = m.op(0, Op::Case { bodies: vec![b0, b1, b2] }, &[idx], (Element::F32, &[16]));
            let prog = m.returns(&[out]);
            let host = compile(prog.clone(), &Options::default(), &Target::default()).expect("host 3-arm");
            let dev = compile(prog, &Options::default(), &target).expect("dev 3-arm");
            assert!(
                dev.steps.iter().any(|s| matches!(s.action, Action::Loop { until: Until::Select(_), ref steps, .. } if steps.len() == 3)),
                "3-arm Case ({elem:?}) must lower to one 3-arm Until::Select"
            );
            let vals: Vec<Vec<u8>> = if elem == Element::S32 {
                [-5i32, 0, 1, 2, 9].into_iter().map(|v| v.to_le_bytes().to_vec()).collect()
            } else {
                [0u64, 1, 2, 1u64 << 32, u64::MAX].into_iter().map(|v| v.to_le_bytes().to_vec()).collect()
            };
            for idx_bytes in vals {
                for flag in [0u8, 1u8] {
                    let given = vec![vec![idx_bytes.clone(), vec![flag], f32_bytes(&x_data)]];
                    assert_eq!(
                        run(&dev, &given),
                        run(&host, &given),
                        "3-arm nested Case ({elem:?}, flag={flag}) diverged from Host"
                    );
                }
            }
    }
}

#[test]
fn stage6_unified_milp_tiled_lowering_and_batch_summed_dot() {
    let f32_const = |m: &mut Maker, body: usize, v: f32| -> Value {
        m.op(
            body,
            Op::Constant(Literal { bytes: v.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[]),
        )
    };
    let build_layernorm_tail = |m: &mut Maker, body: usize, inp: Value, r: u64, c: u64| -> Value {
        let rc = [r, c];
        let s_rc = (Element::F32, &rc[..]);
        let s_r = (Element::F32, &[r][..]);
        let c_inv = f32_const(m, body, 1.0 / c as f32);
        let inv = m.op(body, Op::Broadcast { dims: Vec::new() }, &[c_inv], s_r);
        let s0 = m.reduce(body, inp, &[1], Binary::Add, 0);
        let mu = m.op(body, Op::Binary(Binary::Multiply), &[s0, inv], s_r);
        let mu_b = m.op(body, Op::Broadcast { dims: vec![0] }, &[mu], s_rc);
        let cen = m.op(body, Op::Binary(Binary::Subtract), &[inp, mu_b], s_rc);
        let cen2 = m.op(body, Op::Binary(Binary::Multiply), &[cen, cen], s_rc);
        let s1 = m.reduce(body, cen2, &[1], Binary::Add, 0);
        let v0 = m.op(body, Op::Binary(Binary::Multiply), &[s1, inv], s_r);
        let c_ep = f32_const(m, body, 1e-5);
        let ep = m.op(body, Op::Broadcast { dims: Vec::new() }, &[c_ep], s_r);
        let v_ep = m.op(body, Op::Binary(Binary::Add), &[v0, ep], s_r);
        let den = m.op(body, Op::Unary(Unary::Rsqrt), &[v_ep], s_r);
        let den_b = m.op(body, Op::Broadcast { dims: vec![0] }, &[den], s_rc);
        m.op(body, Op::Binary(Binary::Multiply), &[cen, den_b], s_rc)
    };

    // 1. Unified MILP: wider Stage 6 `TileLoop` (`x * scale + bias -> LayerNorm -> tanh`) beats
    //    greedy `rime.row_norm_fwd` pre-commit, collapsing to 1 single `loops` launch with 0 ws.
    {
        let (rows, cols) = (4u64, 256u64);
        let mut m = Maker::new(207501);
        let x = m.param(Element::F32, &[rows, cols]);
        let scale = m.param(Element::F32, &[rows, cols]);
        let bias = m.param(Element::F32, &[rows, cols]);
        let scaled = m.op(0, Op::Binary(Binary::Multiply), &[x, scale], (Element::F32, &[rows, cols]));
        let pre = m.op(0, Op::Binary(Binary::Add), &[scaled, bias], (Element::F32, &[rows, cols]));
        let norm = build_layernorm_tail(&mut m, 0, pre, rows, cols);
        let out = m.op(0, Op::Unary(Unary::Tanh), &[norm], (Element::F32, &[rows, cols]));
        let prog = m.returns(&[out]);
        let (compiled, got, want) = both_on(&prog, &mut Random(207502), B200);
        assert_eq!(
            launch_names(&compiled),
            vec!["loops"],
            "unified MILP must let wider Stage 6 TileLoop beat greedy rime.row_norm_fwd"
        );
        assert_eq!(compiled.workspace, 0);
        near(&got, &want, &compiled);
    }

    // 2. Unified MILP tie-break: plain standalone LayerNorm with no surrounding fusible ops still
    //    routes to specialized Stage 4 `rime.row_norm_fwd` template.
    {
        let (rows, cols) = (4u64, 256u64);
        let mut m = Maker::new(207503);
        let x = m.param(Element::F32, &[rows, cols]);
        let norm = build_layernorm_tail(&mut m, 0, x, rows, cols);
        let prog = m.returns(&[norm]);
        let (compiled, got, want) = both_on(&prog, &mut Random(207504), B200);
        assert_eq!(
            launch_names(&compiled),
            vec!["rime.row_norm_fwd"],
            "plain standalone LayerNorm must still select specialized rime.row_norm_fwd on exact tie"
        );
        near(&got, &want, &compiled);
    }

    // 3. Harvested `xla_dots._batch_summed` (`fold_batch_summed_dots`): `sum_b (A[b, K, M]^T @ B[b, K, N])`
    //    folds batch axis 0 directly into contracting dims on fast default (`deterministic = false`),
    //    compiling to 1 tensor-core launch with 0 workspace, while `deterministic = true` preserves
    //    the explicit batched reduction.
    {
        let (b, k, m_dim, n_dim) = (4u64, 32u64, 64u64, 64u64);
        let make_batch_sum_dot = |seed: u64| -> Program {
            let mut m = Maker::new(seed);
            let a = m.param(Element::Bf16, &[b, k, m_dim]);
            let rhs = m.param(Element::Bf16, &[b, k, n_dim]);
            let dot = Dot {
                batch: vec![(0, 0)],
                contract: vec![(1, 1)],
                accumulator: Some(Element::F32),
                tf32: false,
            };
            let prod = m.op(0, Op::Dot(dot), &[a, rhs], (Element::F32, &[b, m_dim, n_dim]));
            let summed = m.reduce(0, prod, &[0], Binary::Add, 0);
            m.returns(&[summed])
        };
        let prog_fast = make_batch_sum_dot(207505);
        let (c_fast, got_fast, want_fast) = both_on(&prog_fast, &mut Random(207506), B200);
        assert_eq!(
            launch_names(&c_fast).len(),
            1,
            "batch-summed Dot must fold batch axis into contracting dims (1 launch, no reduce): {:?}",
            launch_names(&c_fast)
        );
        assert_eq!(c_fast.workspace, 0);
        near(&got_fast, &want_fast, &c_fast);

        let prog_det = make_batch_sum_dot(207507);
        let det_opts = Options { deterministic: true, ..Options::default() };
        let b200_target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let c_det = compile(prog_det, &det_opts, &b200_target).expect("compile deterministic batch dot");
        assert!(
            launch_names(&c_det).len() >= 2,
            "deterministic mode must not reorder floating batch sum into Dot contraction: {:?}",
            launch_names(&c_det)
        );

        // Negative witness: F16 batch-summed Dot (`[256, -256] × [256, 256]`, K=1, 2 batches) has
        // an intermediate F16 overflow rounding boundary (`[+inf, -inf] -> NaN`) and must NOT fold
        // into an FP32-accumulating contraction that would produce `0.0`.
        let mut mf16 = Maker::new(207512);
        let fa = mf16.param(Element::F16, &[2, 1, 1]);
        let fb = mf16.param(Element::F16, &[2, 1, 1]);
        let fdot = Dot {
            batch: vec![(0, 0)],
            contract: vec![(1, 1)],
            accumulator: None,
            tf32: false,
        };
        let fprod = mf16.op(0, Op::Dot(fdot), &[fa, fb], (Element::F16, &[2, 1, 1]));
        let fsum = mf16.reduce(0, fprod, &[0], Binary::Add, 0);
        let fprog = mf16.returns(&[fsum]);
        let f16_256 = rime_ptx::codegen::semantics::convert(
            rime_ptx::codegen::semantics::F32,
            rime_ptx::codegen::semantics::F16,
            rime_ptx::codegen::semantics::Rounding::Nearest,
            false,
            256.0f32.to_bits() as u64,
        ) as u16;
        let f16_neg256 = f16_256 ^ 0x8000;
        let fa_bytes: Vec<u8> = [f16_256, f16_neg256].iter().flat_map(|v| v.to_le_bytes()).collect();
        let fb_bytes: Vec<u8> = [f16_256, f16_256].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c_f16 = compile(fprog, &Options::default(), &b200_target).expect("compile F16 batch dot");
        let got_f16 = run(&c_f16, &vec![vec![fa_bytes, fb_bytes]]);
        let got_bits = u16::from_le_bytes([got_f16[0][0][0], got_f16[0][0][1]]);
        assert_eq!(got_bits & 0x7c00, 0x7c00, "F16 [+inf, -inf] batch sum must overflow to NaN, got {got_bits:#06x}");
        assert_ne!(got_bits & 0x03ff, 0, "F16 [+inf, -inf] batch sum must be NaN (not inf), got {got_bits:#06x}");
    }

    // 4. End-to-end Stage 6 `TiledProgram` lowering via `LoopTarget::loops` -> `LoopsTiledLowerer`:
    //    hooked elementwise (`silu(x) + bias`) and cooperative row reduction (`sum(x)`) execute
    //    with 0 workspace and parity.
    {
        let mut m = Maker::new(207508);
        let x = m.param(Element::F32, &[16, 64]);
        let bias = m.param(Element::F32, &[64]);
        let bias_b = m.op(0, Op::Broadcast { dims: vec![1] }, &[bias], (Element::F32, &[16, 64]));
        let sig = m.op(0, Op::Unary(Unary::Logistic), &[x], (Element::F32, &[16, 64]));
        let silu = m.op(0, Op::Binary(Binary::Multiply), &[x, sig], (Element::F32, &[16, 64]));
        let y = m.op(0, Op::Binary(Binary::Add), &[silu, bias_b], (Element::F32, &[16, 64]));
        let (c_ew, got_ew, want_ew) = both_on(&m.returns(&[y]), &mut Random(207509), B200);
        assert_eq!(launch_names(&c_ew), vec!["loops"]);
        assert_eq!(c_ew.workspace, 0);
        near(&got_ew, &want_ew, &c_ew);

        let mut mr = Maker::new(207510);
        let rx = mr.param(Element::F32, &[4, 64]);
        let rs = mr.reduce(0, rx, &[1], Binary::Add, 0);
        let (c_red, got_red, want_red) = both_on(&mr.returns(&[rs]), &mut Random(207511), B200);
        assert_eq!(launch_names(&c_red), vec!["loops"]);
        assert_eq!(c_red.workspace, 0);
        near(&got_red, &want_red, &c_red);
    }

    // 5. Mixed winning batch through unified MILP, Round 1+ `materialize_graph`, `for_kernels`,
    //    `simplify_preserving`, `Fuser`, and final `Compiled` launches:
    //    - Branch A (`x * scale + bias -> LayerNorm -> tanh`) wins as a wider Stage 6 `TileLoop`
    //      over `rime.row_norm_fwd` and materializes as `loops`, while
    //    - Branch B (`silu(g) * u` + `[128, 128] × [128, 128]` BF16 Dot) wins as templates
    //      (`rime.swiglu` + `rime.gemm`) in the exact same body, executing with full parity.
    {
        let (rows, cols) = (4u64, 256u64);
        let mut mm = Maker::new(207513);
        let x = mm.param(Element::F32, &[rows, cols]);
        let sc = mm.param(Element::F32, &[rows, cols]);
        let bi = mm.param(Element::F32, &[rows, cols]);
        let g_in = mm.param(Element::F32, &[rows, cols]);
        let u_in = mm.param(Element::F32, &[rows, cols]);
        let a_mat = mm.param(Element::Bf16, &[128, 128]);
        let b_mat = mm.param(Element::Bf16, &[128, 128]);
        let scaled = mm.op(0, Op::Binary(Binary::Multiply), &[x, sc], (Element::F32, &[rows, cols]));
        let pre = mm.op(0, Op::Binary(Binary::Add), &[scaled, bi], (Element::F32, &[rows, cols]));
        let norm = build_layernorm_tail(&mut mm, 0, pre, rows, cols);
        let out_tile = mm.op(0, Op::Unary(Unary::Tanh), &[norm], (Element::F32, &[rows, cols]));
        let sig = mm.op(0, Op::Unary(Unary::Logistic), &[g_in], (Element::F32, &[rows, cols]));
        let silu = mm.op(0, Op::Binary(Binary::Multiply), &[g_in, sig], (Element::F32, &[rows, cols]));
        let out_swiglu = mm.op(0, Op::Binary(Binary::Multiply), &[silu, u_in], (Element::F32, &[rows, cols]));
        let dot = Dot { batch: vec![], contract: vec![(1, 0)], accumulator: Some(Element::F32), tf32: false };
        let out_gemm = mm.op(0, Op::Dot(dot), &[a_mat, b_mat], (Element::Bf16, &[128, 128]));
        let prog_mix = mm.returns(&[out_tile, out_swiglu, out_gemm]);
        let (c_mix, got_mix, want_mix) = both_on(&prog_mix, &mut Random(207514), B200);
        let names = launch_names(&c_mix);
        assert_eq!(
            names.iter().filter(|n| **n == "loops").count(),
            1,
            "mixed batch must materialize Branch A as ONE single loops launch (not split): {names:?}"
        );
        assert!(
            !names.contains(&"rime.row_norm_fwd"),
            "mixed batch must not pre-commit rime.row_norm_fwd over wider TileLoop: {names:?}"
        );
        assert!(
            names.contains(&"rime.swiglu"),
            "mixed batch must preserve independent rime.swiglu template: {names:?}"
        );
        assert!(
            names.contains(&"rime.gemm"),
            "mixed batch must preserve independent rime.gemm template: {names:?}"
        );
        let tile_step = c_mix
            .steps
            .iter()
            .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "loops"))
            .expect("single winning TileLoop launch step");
        assert!(
            tile_step.writes.contains(&c_mix.outputs[0]),
            "winning TileLoop launch must write out_tile directly: writes={:?}, out={}",
            tile_step.writes,
            c_mix.outputs[0]
        );
        for (inp_idx, input) in c_mix.inputs.iter().enumerate().take(3) {
            assert!(
                tile_step.reads.contains(input),
                "winning TileLoop launch must read Branch A input {inp_idx} directly: reads={:?}",
                tile_step.reads
            );
        }
        near(&got_mix, &want_mix, &c_mix);
    }

    // 6. Alias-sensitive `Op::While` loop body: `partition_unified` shares `loop_aliases_of` with
    //    `Fuser::frame_in`, letting a wider Stage 6 `TileLoop` inside a 3-turn carried-state loop
    //    beat `rime.row_norm_fwd` and materialize cleanly as a single fused `loops` launch per turn.
    {
        fn collect_launch_names<'a>(steps: &'a [Step], out: &mut Vec<&'a str>) {
            for s in steps {
                match &s.action {
                    Action::Launch(k) => out.extend(std::iter::repeat_n(k.name.as_str(), k.launches.len())),
                    Action::Loop { steps: inner, .. } => collect_launch_names(inner, out),
                    _ => {}
                }
            }
        }
        let (rows, cols) = (4u64, 256u64);
        let mut mw = Maker::new(207515);
        let x0 = mw.param(Element::F32, &[rows, cols]);
        let sc = mw.param(Element::F32, &[rows, cols]);
        let bi = mw.param(Element::F32, &[rows, cols]);
        let zero_i = mw.splat(0, Element::S32, &[], 0);
        let cond_b = mw.body(&[zero_i, x0]);
        let c_i = mw.program.bodies[cond_b].args[0];
        let lim = mw.splat(cond_b, Element::S32, &[], 3);
        let keep = mw.op(cond_b, Op::Compare(Compare::Lt), &[c_i, lim], (Element::Pred, &[]));
        mw.program.bodies[cond_b].results = vec![keep];
        let loop_b = mw.body(&[zero_i, x0]);
        let (l_i, l_x) = (mw.program.bodies[loop_b].args[0], mw.program.bodies[loop_b].args[1]);
        let one = mw.splat(loop_b, Element::S32, &[], 1);
        let next_i = mw.op(loop_b, Op::Binary(Binary::Add), &[l_i, one], (Element::S32, &[]));
        let scaled = mw.op(loop_b, Op::Binary(Binary::Multiply), &[l_x, sc], (Element::F32, &[rows, cols]));
        let pre = mw.op(loop_b, Op::Binary(Binary::Add), &[scaled, bi], (Element::F32, &[rows, cols]));
        let norm = build_layernorm_tail(&mut mw, loop_b, pre, rows, cols);
        let next_x = mw.op(loop_b, Op::Unary(Unary::Tanh), &[norm], (Element::F32, &[rows, cols]));
        mw.program.bodies[loop_b].results = vec![next_i, next_x];
        let r_i = mw.value(Element::S32, &[]);
        let r_x = mw.value(Element::F32, &[rows, cols]);
        mw.node(0, Op::While { condition: cond_b, body: loop_b }, &[zero_i, x0], vec![r_i, r_x]);
        mw.program.bodies[0].nodes.last_mut().unwrap().captures.extend([sc, bi]);
        let prog_w = mw.returns(&[r_x]);
        let (c_w, got_w, want_w) = both_on(&prog_w, &mut Random(207516), B200);
        let mut w_names = Vec::new();
        collect_launch_names(&c_w.steps, &mut w_names);
        assert!(
            !w_names.contains(&"rime.row_norm_fwd"),
            "While body TileLoop must beat rime.row_norm_fwd recursively: {w_names:?}"
        );
        assert!(
            w_names.contains(&"loops"),
            "While body must materialize fused loops launch recursively: {w_names:?}"
        );
        near(&got_w, &want_w, &c_w);
    }

    // 7. Shared `Constant -> Broadcast` feeding multiple distinct loop branches: fixed-point
    //    private-node pruning in `propose_tile_loops` must transitively exclude BOTH the shared
    //    `Broadcast` AND its private `Constant` ancestor from every branch's `TileLoop` cover so
    //    sibling groups remain pairwise node-disjoint and strictly convex (never linking unrelated
    //    layers into a shared-constant conflict clique or non-convex self-cycle).
    {
        let (rows, cols) = (4u64, 128u64);
        let mut ms = Maker::new(207517);
        let x = ms.param(Element::F32, &[rows, cols]);
        let scalar_c = ms.splat(0, Element::F32, &[], 2);
        let shared_bcast = ms.op(
            0,
            Op::Broadcast { dims: vec![] },
            &[scalar_c],
            (Element::F32, &[rows, cols]),
        );
        let mut outs = Vec::new();
        for branch in 0..8i64 {
            let b_scale = ms.splat(0, Element::F32, &[], branch + 3);
            let b_bcast = ms.op(0, Op::Broadcast { dims: vec![] }, &[b_scale], (Element::F32, &[rows, cols]));
            let a = ms.op(0, Op::Binary(Binary::Multiply), &[x, b_bcast], (Element::F32, &[rows, cols]));
            let b = ms.op(0, Op::Binary(Binary::Add), &[a, shared_bcast], (Element::F32, &[rows, cols]));
            let out = ms.op(0, Op::Unary(Unary::Tanh), &[b], (Element::F32, &[rows, cols]));
            outs.push(out);
        }
        let mut prog_s = ms.returns(&outs);
        let parallel = rime_xla::loops::LoopTarget::new(&B200, None).unwrap().parallelism();
        let proposals = propose_tile_loops(
            &mut prog_s,
            0,
            parallel,
            &HashSet::new(),
            &HashSet::new(),
            &[],
            &HashMap::new(),
        );
        assert_eq!(
            proposals.len(),
            8,
            "all 8 distinct branches must propose independent TileLoop clusters"
        );
        // Node 0 is `scalar_c`, Node 1 is `shared_bcast`: NEITHER may appear in any proposal, and
        // all 8 proposals must be strictly pairwise node-disjoint.
        let mut seen_nodes: HashSet<usize> = HashSet::new();
        for (pi, prop) in proposals.iter().enumerate() {
            assert!(
                !prop.nodes.contains(&0) && !prop.nodes.contains(&1),
                "proposal {pi} leaked shared constant/broadcast into TileLoop cover: {:?}",
                prop.nodes
            );
            for &nth in &prop.nodes {
                assert!(
                    seen_nodes.insert(nth),
                    "node {nth} overlapped across sibling TileLoop proposals"
                );
            }
        }
        let (c_s, got_s, want_s) = both_on(&prog_s, &mut Random(207518), B200);
        near(&got_s, &want_s, &c_s);
    }
}

/// On Hopper/Blackwell (`sm_90+`), BF16 `Op::Scatter(Add)` stays strictly in native BF16 via
/// 16-byte `red.global.add.noftz.v4.bf16x2` (1 launch, 0 workspace bytes, 0 F32 widening/narrowing
/// copies), while Ampere (`sm_80`) continues widening cleanly through F32 atomics.
#[test]
fn sm90_plus_bf16_scatter_add_stays_native_without_f32_widening_or_workspace() {
    let mut m = Maker::new(207519);
    let rows = 32u64;
    let cols = 32u64;
    let updates_n = 48u64;
    let into = m.param(Element::Bf16, &[rows, cols]);
    let idx = m.param(Element::S32, &[updates_n, 1]);
    let upd = m.param(Element::Bf16, &[updates_n, cols]);
    m.program.functions[0].params[0].alias = Some(0);
    let scatter_op = Op::Scatter(Scatter {
        unique: false,
        to: vec![
            Along { start: Some(0), at: None, size: 1 },
            Along { start: None, at: Some(1), size: cols },
        ],
        starts: vec![Some(0), None],
        by: Some(Binary::Add),
    });
    let out = m.op(0, scatter_op, &[into, idx, upd], (Element::Bf16, &[rows, cols]));
    let prog = m.returns(&[out]);

    let b200_t = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let a100 = DeviceTarget {
        sm_major: 8,
        sm_minor: 0,
        arch_suffix: ArchSuffix::Base,
        smem_per_block_optin: 163 * 1024,
        ..B200
    };
    let a100_t = Target { device: Some(a100), devices: vec![0], ..Target::default() };

    let c_b200 = compile(prog.clone(), &Options::default(), &b200_t).expect("compile B200 BF16 scatter-add");
    let c_a100 = compile(prog.clone(), &Options::default(), &a100_t).expect("compile A100 BF16 scatter-add");
    let c_host = compile(prog, &Options::default(), &Target::default()).expect("compile Host BF16 scatter-add");

    assert_eq!(launch_names(&c_b200), vec!["loops"], "B200 BF16 scatter-add must compile to 1 native launch");
    assert_eq!(c_b200.workspace, 0, "B200 native BF16 scatter-add must use 0 workspace bytes (no F32 widening buffer)");
    let repeatable_b200 = c_b200
        .steps
        .iter()
        .find_map(|s| match &s.action {
            Action::Launch(k) if k.name == "loops" => Some(k.launches[0].code.repeatable),
            _ => None,
        })
        .expect("B200 loops launch");
    assert!(!repeatable_b200, "B200 BF16 red.global.add.noftz must be classified non-repeatable");

    // Dyadic BF16 inputs + colliding and OOB indices verify exact parity on both B200 and A100.
    let enc_bf16 = |v: f32| -> [u8; 2] { ((v.to_bits() >> 16) as u16).to_le_bytes() };
    let into_b: Vec<u8> = (0..rows * cols).flat_map(|i| enc_bf16(((i % 5) as f32 - 2.0) * 0.25)).collect();
    let idx_b: Vec<u8> = (0..updates_n)
        .flat_map(|i| {
            let r: i32 = if i % 9 == 0 { -1 } else if i % 11 == 0 { rows as i32 } else { (i % 7) as i32 };
            r.to_le_bytes()
        })
        .collect();
    let upd_b: Vec<u8> = (0..updates_n * cols).flat_map(|i| enc_bf16(((i % 3) as f32 - 1.0) * 0.25)).collect();
    let inputs = vec![vec![into_b, idx_b, upd_b]];
    let want = run(&c_host, &inputs);
    assert_eq!(run(&c_b200, &inputs), want, "B200 native BF16 scatter-add must match Host");
    assert_eq!(run(&c_a100, &inputs), want, "A100 widened BF16 scatter-add must match Host");
}

#[test]
fn bounded_dynamic_end_to_end_masked_reduce_dot_gated_loops_and_serial_v27() {
    // Bounded-dynamic input `x: tensor<?x4xf32, #stablehlo.bounds<16, ?>>` and weight `w: tensor<4x3xf32>`:
    // returns (scaled: [?<=16, 4], col_sum: [4], dot_t: [4, 3], dyn_iota: [?<=16, 4], dyn_bcast: [?<=16, 4])
    // where `col_sum` reduces along dynamic dim 0 and `dot_t` contracts along dynamic dim 0.
    let mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>,
          tensor<?x3xf32, #stablehlo.type_extensions<bounds = [16, ?]>>
        ) -> (
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>,
          tensor<4xf32>,
          tensor<4x3xf32>,
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>,
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>
        ),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?x4xf32, #stablehlo.bounds<16, ?>>, %y: tensor<?x3xf32, #stablehlo.type_extensions<bounds = [16, ?]>>):
        %two_s = "stablehlo.constant"() <{value = dense<2.0> : tensor<f32>}> : () -> tensor<f32>
        %zero_s = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %c4_v = "stablehlo.constant"() <{value = dense<[4]> : tensor<1xi32>}> : () -> tensor<1xi32>
        %n = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?x4xf32, #stablehlo.bounds<16, ?>>) -> tensor<i32>
        %n1 = "stablehlo.reshape"(%n) : (tensor<i32>) -> tensor<1xi32>
        %shape = "stablehlo.concatenate"(%n1, %c4_v) <{dimension = 0 : i64}> : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
        %two_b = "stablehlo.dynamic_broadcast_in_dim"(%two_s, %shape) <{broadcast_dimensions = array<i64>}> : (tensor<f32>, tensor<2xi32>) -> tensor<?x4xf32, #stablehlo.bounds<16, ?>>
        %scaled = "stablehlo.multiply"(%x, %two_b) : (tensor<?x4xf32, #stablehlo.bounds<16, ?>>, tensor<?x4xf32, #stablehlo.bounds<16, ?>>) -> tensor<?x4xf32, #stablehlo.bounds<16, ?>>
        %sum = "stablehlo.reduce"(%x, %zero_s) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?x4xf32, #stablehlo.bounds<16, ?>>, tensor<f32>) -> tensor<4xf32>
        %dot = "stablehlo.dot_general"(%x, %y) <{
          dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>
        }> : (tensor<?x4xf32, #stablehlo.bounds<16, ?>>, tensor<?x3xf32, #stablehlo.type_extensions<bounds = [16, ?]>>) -> tensor<4x3xf32>
        %iota = "stablehlo.dynamic_iota"(%shape) <{iota_dimension = 0 : i64}> : (tensor<2xi32>) -> tensor<?x4xf32, #stablehlo.bounds<16, ?>>
        "func.return"(%scaled, %sum, %dot, %iota, %two_b) : (
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>,
          tensor<4xf32>,
          tensor<4x3xf32>,
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>,
          tensor<?x4xf32, #stablehlo.bounds<16, ?>>
        ) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;

    let prog = Program::read(mlir.as_bytes()).expect("parse bounded-dynamic StableHLO");
    assert_eq!(prog.dynamic_inputs.len(), 2);
    assert_eq!(prog.dynamic_inputs[0].bound, 16);
    assert_eq!(prog.dynamic_inputs[1].bound, 16);

    // Verify B200 device compilation emits device-side `p_dyn_extent` gating (0 `StageTilesPlan`
    // entries for direct dynamic inputs) and round-trips through `serial` v27, and verify derived
    // `DimExpr` stages emit + round-trip `StageTilesPlan` through `serial` v27 as well.
    let b200_t = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let c_b200 = compile(prog.clone(), &Options::default(), &b200_t).expect("compile bounded-dynamic on B200");
    assert!(
        c_b200.stage_tiles.is_empty(),
        "direct dynamic-dim loops must derive CTAs on device with 0 StageTilesPlan entries"
    );
    let has_linear_gate = c_b200
        .steps
        .iter()
        .filter_map(|s| match &s.action {
            Action::Launch(k) => Some(k),
            _ => None,
        })
        .flat_map(|k| &k.launches)
        .any(|l| l.code.ptx.contains("p_dyn_extent"));
    assert!(has_linear_gate, "bounded-dynamic dim-0 elementwise loops must emit p_dyn_extent CTA gates on B200");
    let bytes = crate::serial::write(&c_b200, (mlir.as_bytes(), &[]), &[0], Some(&B200)).expect("serialize v27");
    let (reloaded, _) = crate::serial::read(&bytes, Some(&B200)).expect("deserialize v27");
    assert_eq!(reloaded.stage_tiles, c_b200.stage_tiles);
    assert_eq!(reloaded.program.dynamic_inputs, c_b200.program.dynamic_inputs);
    assert_eq!(reloaded.program.output_dims, c_b200.program.output_dims);

    // Derived DimExpr (`min(n, 8)`) uses `StageTilesPlan` + `p_dyn_limit` and round-trips via `serial` v27.
    let derived_mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<16, ?>>,
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?x64xf32, #stablehlo.bounds<16, ?>>):
        %n = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> tensor<i32>
        %cap = "stablehlo.constant"() <{value = dense<8> : tensor<i32>}> : () -> tensor<i32>
        %m = "stablehlo.minimum"(%n, %cap) : (tensor<i32>, tensor<i32>) -> tensor<i32>
        %d = "stablehlo.set_dimension_size"(%x, %m) <{dimension = 0 : i64}> : (tensor<?x64xf32, #stablehlo.bounds<16, ?>>, tensor<i32>) -> tensor<?x64xf32, #stablehlo.bounds<16, ?>>
        %y = "stablehlo.add"(%d, %d) : (tensor<?x64xf32, #stablehlo.bounds<16, ?>>, tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<16, ?>>
        "func.return"(%y) : (tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let c_derived = compile(
        Program::read(derived_mlir.as_bytes()).expect("parse derived"),
        &Options::default(),
        &b200_t,
    )
    .expect("compile derived DimExpr on B200");
    assert_eq!(c_derived.stage_tiles.len(), 1);
    assert_eq!(c_derived.stage_tiles[0].eval(&[0]), 0);
    assert_eq!(c_derived.stage_tiles[0].eval(&[8]), c_derived.stage_tiles[0].eval(&[16]));
    let d_bytes = crate::serial::write(&c_derived, (derived_mlir.as_bytes(), &[]), &[0], Some(&B200)).expect("ser");
    let (d_reloaded, _) = crate::serial::read(&d_bytes, Some(&B200)).expect("deser");
    assert_eq!(d_reloaded.stage_tiles, c_derived.stage_tiles);

    // Execute ONCE-compiled Host executable across multiple runtime shapes with poisoned padding.
    let client = crate::client::Client::new(Box::new(crate::host::Host::new(1)));
    let exec = client.compile(mlir.as_bytes(), &[]).expect("compile on host");
    let f32_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let read_f32s = |buf: &crate::client::Buffer| -> Vec<f32> {
        let mut raw = vec![0u8; buf.shape().bytes()];
        buf.read(0, &mut raw).unwrap();
        raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    };

    for actual in [0u64, 1, 3, 7, 16] {
        let mut x_data = vec![999.0f32; 16 * 4]; // poison padding rows `actual..16`
        let mut y_data = vec![-777.0f32; 16 * 3];
        for r in 0..actual as usize {
            for c in 0..4 {
                x_data[r * 4 + c] = (r as f32) * 1.5 + (c as f32) * 0.25 + 1.0;
            }
            for c in 0..3 {
                y_data[r * 3 + c] = (r as f32) * 0.5 - (c as f32) + 2.0;
            }
        }
        let bx = client
            .buffer_with_dynamic_dims(
                0,
                Space::Device,
                Shape { element: Element::F32, dims: vec![16, 4] },
                vec![actual, 4],
                vec![0],
                &f32_bytes(&x_data),
            )
            .unwrap();
        let by = client
            .buffer_with_dynamic_dims(
                0,
                Space::Device,
                Shape { element: Element::F32, dims: vec![16, 3] },
                vec![actual, 3],
                vec![0],
                &f32_bytes(&y_data),
            )
            .unwrap();
        let (outs, ev) = exec.execute(&[&bx, &by], &[], &[]).unwrap().pop().unwrap();
        ev.wait().unwrap();
        assert_eq!(outs[0].unpadded_dims(), &[actual, 4]);
        assert_eq!(outs[0].dynamic_dim_indices(), &[0]);
        assert_eq!(outs[1].unpadded_dims(), &[4]);
        assert!(outs[1].dynamic_dim_indices().is_empty());
        assert_eq!(outs[2].unpadded_dims(), &[4, 3]);
        assert_eq!(outs[3].unpadded_dims(), &[actual, 4]);
        assert_eq!(outs[4].unpadded_dims(), &[actual, 4]);

        let scaled = read_f32s(&outs[0]);
        let col_sum = read_f32s(&outs[1]);
        let dot_out = read_f32s(&outs[2]);
        let iota_out = read_f32s(&outs[3]);
        let bcast_out = read_f32s(&outs[4]);
        for r in 0..actual as usize {
            for c in 0..4 {
                assert_eq!(scaled[r * 4 + c], x_data[r * 4 + c] * 2.0);
                assert_eq!(iota_out[r * 4 + c], r as f32);
                assert_eq!(bcast_out[r * 4 + c], 2.0);
            }
        }
        for c in 0..4 {
            let want_sum: f32 = (0..actual as usize).map(|r| x_data[r * 4 + c]).sum();
            assert!((col_sum[c] - want_sum).abs() < 1e-4, "actual={actual} col={c}: got={} want={want_sum}", col_sum[c]);
        }
        for i in 0..4 {
            for j in 0..3 {
                let want_dot: f32 = (0..actual as usize).map(|r| x_data[r * 4 + i] * y_data[r * 3 + j]).sum();
                assert!(
                    (dot_out[i * 3 + j] - want_dot).abs() < 1e-3,
                    "actual={actual} ({i},{j}): got={} want={want_dot}",
                    dot_out[i * 3 + j]
                );
            }
        }
    }
}

#[test]
fn stage6_xla_parity_ops_end_to_end() {
    // Tests `broadcast`, `dot`, `torch_index_select`, `dynamic_gather`, `dynamic_pad`, `dynamic_conv`,
    // `SPMDFullToShardShape`/`SPMDShardToFullShape` on P=1, and no-op `scatter` combiner returning arg 0.
    let mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<2x3xf32>, tensor<3x2xf32>, tensor<2xi32>, tensor<1x1x4xf32>, tensor<1x1x2xf32>)
          -> (tensor<2x2x3xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<1x3xf32>, tensor<2x5xf32>, tensor<1x1x5xf32>, tensor<2x3xf32>),
        sym_name = "main"
      }> ({
      ^bb0(%a: tensor<2x3xf32>, %b: tensor<3x2xf32>, %idx: tensor<2xi32>, %cx: tensor<1x1x4xf32>, %ck: tensor<1x1x2xf32>):
        %spmd = "stablehlo.custom_call"(%a) <{call_target_name = "SPMDFullToShardShape"}> : (tensor<2x3xf32>) -> tensor<2x3xf32>
        %a0 = "stablehlo.custom_call"(%spmd) <{call_target_name = "SPMDShardToFullShape"}> : (tensor<2x3xf32>) -> tensor<2x3xf32>
        %bc = "stablehlo.broadcast"(%a0) <{broadcast_sizes = array<i64: 2>}> : (tensor<2x3xf32>) -> tensor<2x2x3xf32>
        %d = "stablehlo.dot"(%a0, %b) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
        %tis = "stablehlo.torch_index_select"(%a0, %idx) <{batch_dims = 0 : i64, dim = 1 : i64}> : (tensor<2x3xf32>, tensor<2xi32>) -> tensor<2x2xf32>
        %g_starts = "stablehlo.constant"() <{value = dense<[1]> : tensor<1xi32>}> : () -> tensor<1xi32>
        %g_sizes = "stablehlo.constant"() <{value = dense<[1, 3]> : tensor<2xi32>}> : () -> tensor<2xi32>
        %dg = "stablehlo.dynamic_gather"(%a0, %g_starts, %g_sizes) <{
          dimension_numbers = #stablehlo.gather<offset_dims = [0, 1], start_index_map = [0], index_vector_dim = 0>
        }> : (tensor<2x3xf32>, tensor<1xi32>, tensor<2xi32>) -> tensor<1x3xf32>
        %pad_val = "stablehlo.constant"() <{value = dense<5.0> : tensor<f32>}> : () -> tensor<f32>
        %pad_lo = "stablehlo.constant"() <{value = dense<[0, 1]> : tensor<2xi32>}> : () -> tensor<2xi32>
        %pad_hi = "stablehlo.constant"() <{value = dense<[0, 1]> : tensor<2xi32>}> : () -> tensor<2xi32>
        %pad_in = "stablehlo.constant"() <{value = dense<[0, 0]> : tensor<2xi32>}> : () -> tensor<2xi32>
        %dp = "stablehlo.dynamic_pad"(%a0, %pad_val, %pad_lo, %pad_hi, %pad_in) : (tensor<2x3xf32>, tensor<f32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) -> tensor<2x5xf32>
        %conv_pad = "stablehlo.constant"() <{value = dense<[[1, 1]]> : tensor<1x2xi64>}> : () -> tensor<1x2xi64>
        %dc = "stablehlo.dynamic_conv"(%cx, %ck, %conv_pad) <{
          batch_group_count = 1 : i64,
          feature_group_count = 1 : i64,
          input_batch_dimension = 0 : i64,
          input_feature_dimension = 1 : i64,
          input_spatial_dimensions = array<i64: 2>,
          kernel_input_feature_dimension = 1 : i64,
          kernel_output_feature_dimension = 0 : i64,
          kernel_spatial_dimensions = array<i64: 2>,
          output_batch_dimension = 0 : i64,
          output_feature_dimension = 1 : i64,
          output_spatial_dimensions = array<i64: 2>,
          window_strides = array<i64: 1>,
          lhs_dilation = array<i64: 1>,
          rhs_dilation = array<i64: 1>
        }> : (tensor<1x1x4xf32>, tensor<1x1x2xf32>, tensor<1x2xi64>) -> tensor<1x1x5xf32>
        %sc_idx = "stablehlo.constant"() <{value = dense<[[0]]> : tensor<1x1xi32>}> : () -> tensor<1x1xi32>
        %sc_upd = "stablehlo.constant"() <{value = dense<[[99.0, 99.0, 99.0]]> : tensor<1x3xf32>}> : () -> tensor<1x3xf32>
        %sc_noop = "stablehlo.scatter"(%a0, %sc_idx, %sc_upd) <{
          scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
        }> ({
        ^bb1(%old: tensor<f32>, %new: tensor<f32>):
          "stablehlo.return"(%old) : (tensor<f32>) -> ()
        }) : (tensor<2x3xf32>, tensor<1x1xi32>, tensor<1x3xf32>) -> tensor<2x3xf32>
        "func.return"(%bc, %d, %tis, %dg, %dp, %dc, %sc_noop) : (
          tensor<2x2x3xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<1x3xf32>, tensor<2x5xf32>, tensor<1x1x5xf32>, tensor<2x3xf32>
        ) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;

    let prog = Program::read(mlir.as_bytes()).expect("parse stage6 parity ops");
    assert!(prog.unknown().is_empty(), "unexpected unknown ops: {:?}", prog.unknown());
    let (c, got, want) = both_on(&prog, &mut Random(207520), B200);
    near(&got, &want, &c);

    // Multi-device `stablehlo.collective_broadcast` on 4 devices with non-monotonic groups
    // `[[2, 0], [3, 1]]`:
    //   - v1 (no `has_dynamic_root`): group-relative root 0 -> rank 2 for [2,0], rank 3 for [3,1]
    //   - v2 (`has_dynamic_root` UnitAttr + rank-1 `tensor<2xi32>` `roots = [0, 1]`):
    //     operand 0 receives group[0] (rank 2 / rank 3), operand 1 receives group[1] (rank 0 / rank 1)
    //   - VHLO-style `has_dynamic_root = true` BoolAttr also decoded identically.
    let cb_mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<4xf32>, tensor<4xf32>, tensor<2xi32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>),
        sym_name = "main"
      }> ({
      ^bb0(%x0: tensor<4xf32>, %x1: tensor<4xf32>, %roots: tensor<2xi32>):
        %s = "stablehlo.collective_broadcast"(%x0) <{
          replica_groups = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
        }> : (tensor<4xf32>) -> tensor<4xf32>
        %d:2 = "stablehlo.collective_broadcast"(%x0, %x1, %roots) <{
          replica_groups = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>,
          has_dynamic_root
        }> : (tensor<4xf32>, tensor<4xf32>, tensor<2xi32>) -> (tensor<4xf32>, tensor<4xf32>)
        %b:2 = "stablehlo.collective_broadcast"(%x0, %x1, %roots) <{
          replica_groups = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>,
          has_dynamic_root = true
        }> : (tensor<4xf32>, tensor<4xf32>, tensor<2xi32>) -> (tensor<4xf32>, tensor<4xf32>)
        "func.return"(%s, %d#0, %d#1, %b#0, %b#1) : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} : () -> ()"#;

    let cb_prog = Program::read(cb_mlir.as_bytes()).expect("parse collective_broadcast");
    assert!(cb_prog.unknown().is_empty(), "collective_broadcast unknown: {:?}", cb_prog.unknown());
    let client4 = crate::client::Client::new(Box::new(crate::host::Host::new(4)));
    let opts = crate::options::Options { replicas: 4, partitions: 1, ..Default::default() };
    let compiled4 = compile(cb_prog, &opts, client4.backend().target()).expect("compile collective_broadcast");
    let f4 = |base: f32| -> Vec<u8> { [base, base + 1.0, base + 2.0, base + 3.0].iter().flat_map(|v| v.to_le_bytes()).collect() };
    let x0_by_rank = [f4(10.0), f4(20.0), f4(30.0), f4(40.0)];
    let x1_by_rank = [f4(100.0), f4(200.0), f4(300.0), f4(400.0)];
    let roots_01: Vec<u8> = [0i32, 1i32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let per_rank: Vec<Vec<Vec<u8>>> = (0..4)
        .map(|r| vec![x0_by_rank[r].clone(), x1_by_rank[r].clone(), roots_01.clone()])
        .collect();
    let out4 = run(&compiled4, &per_rank);
    // Group [2, 0]: group[0] = rank 2, group[1] = rank 0.
    for r in [2usize, 0] {
        assert_eq!(out4[r][0], x0_by_rank[2], "rank {r} v1 static root must be group[0]=rank 2");
        assert_eq!(out4[r][1], x0_by_rank[2], "rank {r} v2 op0 root=0 must be rank 2");
        assert_eq!(out4[r][2], x1_by_rank[0], "rank {r} v2 op1 root=1 must be rank 0");
        assert_eq!(out4[r][3], x0_by_rank[2], "rank {r} vhlo bool op0 root=0 must be rank 2");
        assert_eq!(out4[r][4], x1_by_rank[0], "rank {r} vhlo bool op1 root=1 must be rank 0");
    }
    // Group [3, 1]: group[0] = rank 3, group[1] = rank 1.
    for r in [3usize, 1] {
        assert_eq!(out4[r][0], x0_by_rank[3], "rank {r} v1 static root must be group[0]=rank 3");
        assert_eq!(out4[r][1], x0_by_rank[3], "rank {r} v2 op0 root=0 must be rank 3");
        assert_eq!(out4[r][2], x1_by_rank[1], "rank {r} v2 op1 root=1 must be rank 1");
        assert_eq!(out4[r][3], x0_by_rank[3], "rank {r} vhlo bool op0 root=0 must be rank 3");
        assert_eq!(out4[r][4], x1_by_rank[1], "rank {r} vhlo bool op1 root=1 must be rank 1");
    }
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_buf_f32s(buf: &crate::client::Buffer) -> Vec<f32> {
    let mut raw = vec![0u8; buf.shape().bytes()];
    buf.read(0, &mut raw).unwrap();
    raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn read_buf_i32(buf: &crate::client::Buffer) -> i32 {
    let mut raw = [0u8; 4];
    buf.read(0, &mut raw).unwrap();
    i32::from_le_bytes(raw)
}

#[test]
fn bounded_dynamic_semantics_regression_suite() {
    let client = crate::client::Client::new(Box::new(crate::host::Host::new(1)));
    let (f32_bytes, read_f32s, read_i32) = (f32_le_bytes, read_buf_f32s, read_buf_i32);

    // 1. Constant shape `[3]` to `dynamic_iota` (bound 8) -> `reduce` sums `0+1+2 = 3`, NOT `0..7 = 28`;
    //    `dynamic_broadcast_in_dim` of logical `[1]` -> `[3]` (both padded to 8 with poison in 1..8)
    //    broadcasts `x[0]` without indexing padding; `dynamic_reshape` `[?<=8, 2]` -> `[?<=16]`.
    let mlir_shapes = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?x2xf32, #stablehlo.bounds<8, ?>>,
          tensor<i32>
        ) -> (tensor<f32>, tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>, tensor<f32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>, %m: tensor<?x2xf32, #stablehlo.bounds<8, ?>>, %target_n: tensor<i32>):
        %zero = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %c3_v = "stablehlo.constant"() <{value = dense<[3]> : tensor<1xi32>}> : () -> tensor<1xi32>
        %iota3 = "stablehlo.dynamic_iota"(%c3_v) <{iota_dimension = 0 : i64}> : (tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %iota_sum = "stablehlo.reduce"(%iota3, %zero) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        %tn1 = "stablehlo.reshape"(%target_n) : (tensor<i32>) -> tensor<1xi32>
        %bcast = "stablehlo.dynamic_broadcast_in_dim"(%x, %tn1) <{
          broadcast_dimensions = array<i64: 0>
        }> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %bcast_sum = "stablehlo.reduce"(%bcast, %zero) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        %mn = "stablehlo.get_dimension_size"(%m) <{dimension = 0 : i64}> : (tensor<?x2xf32, #stablehlo.bounds<8, ?>>) -> tensor<i32>
        %c2 = "stablehlo.constant"() <{value = dense<2> : tensor<i32>}> : () -> tensor<i32>
        %flat_n = "stablehlo.multiply"(%mn, %c2) : (tensor<i32>, tensor<i32>) -> tensor<i32>
        %flat_n1 = "stablehlo.reshape"(%flat_n) : (tensor<i32>) -> tensor<1xi32>
        %flat = "stablehlo.dynamic_reshape"(%m, %flat_n1) : (tensor<?x2xf32, #stablehlo.bounds<8, ?>>, tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<16>>
        %flat_sum = "stablehlo.reduce"(%flat, %zero) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<16>>, tensor<f32>) -> tensor<f32>
        %bcast_out = "stablehlo.set_dimension_size"(%bcast, %mn) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        "func.return"(%iota_sum, %bcast_out, %bcast_sum, %flat_sum) : (tensor<f32>, tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>, tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_shapes = client.compile(mlir_shapes.as_bytes(), &[]).expect("compile dynamic_iota/bcast/reshape");
    let mut x_data = vec![999.0f32; 8];
    x_data[0] = 7.0; // logical [1] padded to 8 with poison in 1..8
    let mut m_data = vec![-888.0f32; 16];
    for (i, slot) in m_data.iter_mut().enumerate().take(6) {
        *slot = (i + 1) as f32; // logical [3, 2]: 1+2+3+4+5+6 = 21
    }
    let bx = client
        .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![1], vec![0], &f32_bytes(&x_data))
        .unwrap();
    let bm = client
        .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![8, 2] }, vec![3, 2], vec![0], &f32_bytes(&m_data))
        .unwrap();
    let bt = client.buffer(0, Space::Device, Shape { element: Element::S32, dims: Vec::new() }, &3i32.to_le_bytes()).unwrap();
    let (outs, ev) = exec_shapes.execute(&[&bx, &bm, &bt], &[], &[]).unwrap().pop().unwrap();
    ev.wait().unwrap();
    assert_eq!(read_f32s(&outs[0])[0], 3.0, "dynamic_iota([3]) sum must be 0+1+2=3");
    assert_eq!(read_f32s(&outs[1])[..3], [7.0, 7.0, 7.0], "logical [1]->[3] dynamic broadcast must replicate x[0]");
    assert_eq!(read_f32s(&outs[2])[0], 21.0, "logical [1]->[3] broadcast sum must be 7*3=21 without poison");
    assert_eq!(read_f32s(&outs[3])[0], 21.0, "dynamic_reshape [3,2]->[6] sum must be 21 without poison");

    // 2. `optimization_barrier(x, y)`, `if` selecting distinct lengths (3 vs 5), `while` mutating
    //    length via `set_dimension_size` (1 -> 4), and multi-site `func.call` with differing lengths.
    let mlir_cf = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<f32>, tensor<i32>),
        sym_name = "sum_and_len"
      }> ({
      ^bb0(%v: tensor<?xf32, #stablehlo.bounds<8>>):
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %s = "stablehlo.reduce"(%v, %z) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %r = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%r) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        %l = "stablehlo.get_dimension_size"(%v) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        "func.return"(%s, %l) : (tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
      "func.func"() <{
        function_type = (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<i1>
        ) -> (tensor<i32>, tensor<i32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<f32>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>, %y: tensor<?xf32, #stablehlo.bounds<8>>, %pred: tensor<i1>):
        %b:2 = "stablehlo.optimization_barrier"(%x, %y) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<8>>)
        %bx_len = "stablehlo.get_dimension_size"(%b#0) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        %by_len = "stablehlo.get_dimension_size"(%b#1) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        %picked = "stablehlo.if"(%pred) ({
          "stablehlo.return"(%b#0) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
        }, {
          "stablehlo.return"(%b#1) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
        }) : (tensor<i1>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %picked_len = "stablehlo.get_dimension_size"(%picked) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        %call_picked:2 = "func.call"(%picked) <{callee = @sum_and_len}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<f32>, tensor<i32>)
        %c1 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
        %c4 = "stablehlo.constant"() <{value = dense<4> : tensor<i32>}> : () -> tensor<i32>
        %w_init = "stablehlo.set_dimension_size"(%y, %c1) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %w_out = "stablehlo.while"(%w_init) ({
        ^cond(%cur: tensor<?xf32, #stablehlo.bounds<8>>):
          %cur_l = "stablehlo.get_dimension_size"(%cur) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
          %go = "stablehlo.compare"(%cur_l, %c4) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
          "stablehlo.return"(%go) : (tensor<i1>) -> ()
        }, {
        ^body(%cur: tensor<?xf32, #stablehlo.bounds<8>>):
          %cur_l = "stablehlo.get_dimension_size"(%cur) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
          %next_l = "stablehlo.add"(%cur_l, %c1) : (tensor<i32>, tensor<i32>) -> tensor<i32>
          %next_t = "stablehlo.set_dimension_size"(%cur, %next_l) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
          "stablehlo.return"(%next_t) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %w_len = "stablehlo.get_dimension_size"(%w_out) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        %call_w:2 = "func.call"(%w_out) <{callee = @sum_and_len}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<f32>, tensor<i32>)
        "func.return"(%bx_len, %by_len, %picked_len, %call_picked#0, %w_len, %call_w#0, %call_picked#0, %call_w#1) : (
          tensor<i32>, tensor<i32>, tensor<i32>, tensor<f32>, tensor<i32>, tensor<f32>, tensor<f32>, tensor<i32>
        ) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_cf = client.compile(mlir_cf.as_bytes(), &[]).expect("compile barrier/if/while/call dynamic");
    let x_vals = [1.0f32, 2.0, 999.0, 999.0, 999.0, 999.0, 999.0, 999.0]; // len 2: sum=3
    let y_vals = [10.0f32, 20.0, 30.0, 40.0, 50.0, 999.0, 999.0, 999.0]; // len 5: sum=150; first 4: sum=100
    for pred in [true, false] {
        let bx = client
            .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![2], vec![0], &f32_bytes(&x_vals))
            .unwrap();
        let by = client
            .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![5], vec![0], &f32_bytes(&y_vals))
            .unwrap();
        let bp = client.buffer(0, Space::Device, Shape { element: Element::Pred, dims: Vec::new() }, &[u8::from(pred)]).unwrap();
        let (outs, ev) = exec_cf.execute(&[&bx, &by, &bp], &[], &[]).unwrap().pop().unwrap();
        ev.wait().unwrap();
        assert_eq!(read_i32(&outs[0]), 2, "barrier must preserve x len=2");
        assert_eq!(read_i32(&outs[1]), 5, "barrier must preserve y len=5");
        assert_eq!(read_i32(&outs[2]), if pred { 2 } else { 5 }, "if must return selected runtime len");
        assert_eq!(read_f32s(&outs[3])[0], if pred { 3.0 } else { 150.0 }, "call on if result must sum selected len");
        assert_eq!(read_i32(&outs[4]), 4, "while mutating set_dimension_size 1->4 must return len=4");
        assert_eq!(read_f32s(&outs[5])[0], 100.0, "call on while result must sum first 4 elems=100");
        assert_eq!(read_i32(&outs[7]), 4, "callee get_dimension_size on while result must be 4");
    }

    // 3. CSE aliasing of two `dynamic_broadcast_in_dim` of the same scalar (`2.0`) to lengths
    //    `n0 = 0` and `n1 = 5` (plus a static `[16]` broadcast): `ExtentMax`/static union must
    //    NEVER allow `n0 = 0` to gate the `n1 = 5` or static `[16]` output to zero!
    let mlir_cse = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<?xf32, #stablehlo.bounds<16>>,
          tensor<?xf32, #stablehlo.bounds<16>>
        ) -> (tensor<?xf32, #stablehlo.bounds<16>>, tensor<?xf32, #stablehlo.bounds<16>>, tensor<16xf32>),
        sym_name = "main"
      }> ({
      ^bb0(%a: tensor<?xf32, #stablehlo.bounds<16>>, %b: tensor<?xf32, #stablehlo.bounds<16>>):
        %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<f32>}> : () -> tensor<f32>
        %na = "stablehlo.get_dimension_size"(%a) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<16>>) -> tensor<i32>
        %nb = "stablehlo.get_dimension_size"(%b) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<16>>) -> tensor<i32>
        %na1 = "stablehlo.reshape"(%na) : (tensor<i32>) -> tensor<1xi32>
        %nb1 = "stablehlo.reshape"(%nb) : (tensor<i32>) -> tensor<1xi32>
        %ba = "stablehlo.dynamic_broadcast_in_dim"(%two, %na1) <{broadcast_dimensions = array<i64>}> : (tensor<f32>, tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<16>>
        %bb = "stablehlo.dynamic_broadcast_in_dim"(%two, %nb1) <{broadcast_dimensions = array<i64>}> : (tensor<f32>, tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<16>>
        %bs = "stablehlo.broadcast_in_dim"(%two) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<16xf32>
        "func.return"(%ba, %bb, %bs) : (tensor<?xf32, #stablehlo.bounds<16>>, tensor<?xf32, #stablehlo.bounds<16>>, tensor<16xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let prog_cse = Program::read(mlir_cse.as_bytes()).expect("parse cse dynamic bcast");
    let b200_t = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let c_cse = compile(prog_cse, &Options::default(), &b200_t).expect("compile cse dynamic bcast on B200");
    // Every stage gate (if any) must evaluate >= 1 when `n0 = 0, n1 = 5`, and static alias must clear gating.
    for st in &c_cse.stage_tiles {
        assert!(st.eval(&[0, 5]) > 0, "n0=0 must never gate n1=5 / static broadcast to 0 CTAs");
    }
    // Also check pure two-dynamic CSE (without static broadcast): `ExtentMax(0, 5) == 5`!
    let mlir_cse2 = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<?xf32, #stablehlo.bounds<64>>,
          tensor<?xf32, #stablehlo.bounds<64>>
        ) -> (tensor<?xf32, #stablehlo.bounds<64>>, tensor<?xf32, #stablehlo.bounds<64>>),
        sym_name = "main"
      }> ({
      ^bb0(%a: tensor<?xf32, #stablehlo.bounds<64>>, %b: tensor<?xf32, #stablehlo.bounds<64>>):
        %na = "stablehlo.get_dimension_size"(%a) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<64>>) -> tensor<i32>
        %nb = "stablehlo.get_dimension_size"(%b) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<64>>) -> tensor<i32>
        %na1 = "stablehlo.reshape"(%na) : (tensor<i32>) -> tensor<1xi32>
        %nb1 = "stablehlo.reshape"(%nb) : (tensor<i32>) -> tensor<1xi32>
        %ia = "stablehlo.dynamic_iota"(%na1) <{iota_dimension = 0 : i64}> : (tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<64>>
        %ib = "stablehlo.dynamic_iota"(%nb1) <{iota_dimension = 0 : i64}> : (tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<64>>
        "func.return"(%ia, %ib) : (tensor<?xf32, #stablehlo.bounds<64>>, tensor<?xf32, #stablehlo.bounds<64>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let prog_cse2 = Program::read(mlir_cse2.as_bytes()).expect("parse cse2 dynamic iota");
    let c_cse2 = compile(prog_cse2, &Options::default(), &b200_t).expect("compile cse2 on B200");
    assert_eq!(c_cse2.stage_tiles.len(), 1, "CSE-merged dynamic_iota shares 1 StageTilesPlan");
    assert_eq!(c_cse2.stage_tiles[0].eval(&[0, 0]), 0);
    assert!(c_cse2.stage_tiles[0].eval(&[0, 5]) > 0, "ExtentMax(0, 5) must gate on 5, not 0");
    assert_eq!(c_cse2.stage_tiles[0].eval(&[0, 5]), c_cse2.stage_tiles[0].eval(&[5, 0]));

    // 4. Typed S32 arithmetic `n = 1, (n - 2) + 2 == 1` (NOT saturating `0 + 2 = 2`) + DAG sharing!
    let mlir_arith = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %n = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        %c2 = "stablehlo.constant"() <{value = dense<2> : tensor<i32>}> : () -> tensor<i32>
        %sub = "stablehlo.subtract"(%n, %c2) : (tensor<i32>, tensor<i32>) -> tensor<i32>
        %back = "stablehlo.add"(%sub, %c2) : (tensor<i32>, tensor<i32>) -> tensor<i32>
        %y = "stablehlo.set_dimension_size"(%x, %back) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        "func.return"(%y, %back) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_arith = client.compile(mlir_arith.as_bytes(), &[]).expect("compile typed s32 dim arith");
    let bx1 = client
        .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![1], vec![0], &f32_bytes(&[1.0; 8]))
        .unwrap();
    let (outs_a, ev_a) = exec_arith.execute(&[&bx1], &[], &[]).unwrap().pop().unwrap();
    ev_a.wait().unwrap();
    assert_eq!(read_i32(&outs_a[1]), 1, "device (1 - 2) + 2 must be 1");
    assert_eq!(outs_a[0].unpadded_dims(), &[1], "host DimExpr (1 - 2) + 2 must match device = 1");

    // 5. Chaining `bound=8, actual=3` (with poison `999.0` in 3..8) into `bound=16` executable:
    //    must preserve `actual = 3` (NEVER promote to 8!) and ignore all poison!
    let mlir_b16 = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<16>>) -> (tensor<f32>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<16>>):
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %s = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %r = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%r) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<16>>, tensor<f32>) -> tensor<f32>
        %l = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<16>>) -> tensor<i32>
        "func.return"(%s, %l) : (tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_b16 = client.compile(mlir_b16.as_bytes(), &[]).expect("compile bound-16 consumer");
    let chained_in = client
        .buffer_with_dynamic_dims(
            0,
            Space::Device,
            Shape { element: Element::F32, dims: vec![8] },
            vec![3],
            vec![0],
            &f32_bytes(&[2.0, 4.0, 6.0, 999.0, 999.0, 999.0, 999.0, 999.0]),
        )
        .unwrap();
    let (outs_c, ev_c) = exec_b16.execute(&[&chained_in], &[], &[]).unwrap().pop().unwrap();
    ev_c.wait().unwrap();
    assert_eq!(read_i32(&outs_c[1]), 3, "chaining bound 8/actual 3 into bound 16 must keep actual=3");
    assert_eq!(read_f32s(&outs_c[0])[0], 12.0, "chained reduce must sum 2+4+6=12 with zero poison");
}

#[test]
fn stage6_fusion_traffic_multi_consumer_sum_tree_concat_flatten_and_shared_beside() {
    // 1. 8-leaf residual sum tree feeding 4 distinct consumer branches (with non-fusible outputs)
    //    must materialize the sum once instead of re-reading all 8 leaves 4 times.
    let mut m = Maker::new(207521);
    let shape = (Element::F32, &[64u64, 64u64][..]);
    let leaves: Vec<Value> = (0..8).map(|_| m.param(Element::F32, &[64, 64])).collect();
    let mut acc = leaves[0];
    for &leaf in &leaves[1..] {
        acc = m.op(0, Op::Binary(Binary::Add), &[acc, leaf], shape);
    }
    // 4 distinct reductions along different axes / operations consuming `acc` so `beside` cannot
    // collapse them into one group and `can_join` must decide whether to duplicate the 8-leaf sum.
    let mut outs = Vec::new();
    for k in 0..4 {
        let c = m.splat(0, Element::F32, &[64, 64], (k + 1) as i64);
        let scaled = m.op(0, Op::Binary(Binary::Multiply), &[acc, c], shape);
        let red = m.reduce(0, scaled, &[k % 2], Binary::Add, 0);
        outs.push(red);
    }
    let prog = m.returns(&outs);
    let (c, got, want) = both_on(&prog, &mut Random(207521), B200);
    near(&got, &want, &c);
    let leaf_tensor_ids: HashSet<usize> = c.inputs.iter().copied().collect();
    let leaf_reads: usize = c
        .steps
        .iter()
        .filter(|s| matches!(s.action, Action::Launch(_)))
        .map(|s| s.reads.iter().filter(|t| leaf_tensor_ids.contains(t)).count())
        .sum();
    assert!(
        leaf_reads <= 12,
        "8-leaf sum tree feeding 4 reductions must read each leaf once (<=12 total leaf reads), got {leaf_reads}"
    );

    // 2. Single-use nested same-axis `Concatenate` flattens into one flat `Concatenate` launch
    //    with 0 intermediate workspace bytes.
    let mut mc = Maker::new(207522);
    let parts: Vec<Value> = (0..4).map(|_| mc.param(Element::F32, &[4, 16])).collect();
    let c1 = mc.op(0, Op::Concatenate { dim: 0 }, &parts[0..2], (Element::F32, &[8, 16]));
    let c2 = mc.op(0, Op::Concatenate { dim: 0 }, &[c1, parts[2]], (Element::F32, &[12, 16]));
    let c3 = mc.op(0, Op::Concatenate { dim: 0 }, &[c2, parts[3]], (Element::F32, &[16, 16]));
    let prog_c = mc.returns(&[c3]);
    let (cc, got_c, want_c) = both_on(&prog_c, &mut Random(207522), B200);
    near(&got_c, &want_c, &cc);
    assert_eq!(launch_names(&cc).len(), 1, "nested same-axis Concatenate must flatten to 1 launch");
    assert_eq!(cc.workspace, 0, "flattened Concatenate must use 0 workspace bytes");
}

#[test]
fn bounded_dynamic_device_side_gating_ptx_execution() {
    // Compile 2 sequential distinct-grid bounded-dynamic stages for B200 (`[?<=64, 32]` and
    // `[?<=64, 32, 3]`), proving `DynamicWorkGate::Linear` uses 0 `StageTilesPlan` slots and executes
    // bit-exact on the PTX interpreter across `actual = 0, 1, 3, 8, 32, 64` with poison in padding.
    let mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?x32xf32, #stablehlo.bounds<64, ?>>) -> (tensor<?x32x3xf32, #stablehlo.bounds<64, ?, ?>>, tensor<32xf32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?x32xf32, #stablehlo.bounds<64, ?>>):
        %zero = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %five = "stablehlo.constant"() <{value = dense<5.0> : tensor<f32>}> : () -> tensor<f32>
        %five_b = "stablehlo.broadcast_in_dim"(%five) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<64x32x3xf32>
        %y = "stablehlo.add"(%x, %x) : (tensor<?x32xf32, #stablehlo.bounds<64, ?>>, tensor<?x32xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x32xf32, #stablehlo.bounds<64, ?>>
        %b = "stablehlo.optimization_barrier"(%y) : (tensor<?x32xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x32xf32, #stablehlo.bounds<64, ?>>
        %wide = "stablehlo.broadcast_in_dim"(%b) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<?x32xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x32x3xf32, #stablehlo.bounds<64, ?, ?>>
        %z = "stablehlo.multiply"(%wide, %five_b) : (tensor<?x32x3xf32, #stablehlo.bounds<64, ?, ?>>, tensor<64x32x3xf32>) -> tensor<?x32x3xf32, #stablehlo.bounds<64, ?, ?>>
        %s = "stablehlo.reduce"(%x, %zero) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %c: tensor<f32>):
          %r = "stablehlo.add"(%a, %c) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%r) : (tensor<f32>) -> ()
        }) : (tensor<?x32xf32, #stablehlo.bounds<64, ?>>, tensor<f32>) -> tensor<32xf32>
        "func.return"(%z, %s) : (tensor<?x32x3xf32, #stablehlo.bounds<64, ?, ?>>, tensor<32xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;

    let prog = Program::read(mlir.as_bytes()).expect("parse mlir");
    let target = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(prog, &Options::default(), &target).expect("compile B200 linear-gated");
    assert!(
        compiled.stage_tiles.is_empty(),
        "direct dynamic-dim stages must use device-side Linear gating with 0 StageTilesPlan slots"
    );
    let gated_kernels = compiled
        .steps
        .iter()
        .filter_map(|s| match &s.action {
            Action::Launch(k) => Some(k),
            _ => None,
        })
        .flat_map(|k| &k.launches)
        .filter(|l| l.code.ptx.contains("p_dyn_extent") && l.code.ptx.contains("griddepcontrol.launch_dependents"))
        .count();
    assert!(gated_kernels >= 2, "expected >=2 linear-gated PDL kernels, got {gated_kernels}");

    for (round, actual) in [0usize, 1, 3, 8, 32, 64].into_iter().enumerate() {
        let mut x = vec![999.0f32; 64 * 32];
        for r in 0..actual {
            for c in 0..32 {
                x[r * 32 + c] = ((r * 7 + c + round + 1) % 29) as f32 * 0.5;
            }
        }
        let in_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let held_in = vec![vec![in_bytes]];
        let outs = run_with_dynamic_extents(&compiled, &held_in, &[actual as u32], None)
            .expect("PTX execute linear-gated");
        let z: Vec<f32> = outs[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let s: Vec<f32> = outs[0][1].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        for r in 0..actual {
            for c in 0..32 {
                let want = x[r * 32 + c] * 10.0;
                for k in 0..3 {
                    assert_eq!(z[(r * 32 + c) * 3 + k], want, "actual={actual} ({r},{c},{k})");
                }
            }
        }
        // Inactive tail CTAs strictly past the last active row must not compute `999.0 * 10.0 = 9990.0`.
        if actual <= 32 {
            for r in 48..64 {
                assert_ne!(
                    z[r * 96],
                    9990.0,
                    "actual={actual} row {r} should have been skipped by device-side CTA gate"
                );
            }
        }
        for c in 0..32 {
            let want_sum: f32 = (0..actual).map(|r| x[r * 32 + c]).sum();
            assert!((s[c] - want_sum).abs() < 1e-4, "actual={actual} reduce col {c}: got {}, want {want_sum}", s[c]);
        }
    }
}

#[test]
fn bounded_dynamic_round2_witnesses_reshape_bcast_control_and_sharded() {
    let client = crate::client::Client::new(Box::new(crate::host::Host::new(1)));
    let (f32_bytes, read_f32s, read_i32) = (f32_le_bytes, read_buf_f32s, read_buf_i32);

    // Witness 1: `dynamic_reshape` bounds `[8, 8]`, actual `[2, 4]` (values 1..=8 + poison 999.0)
    // reshaped to runtime `[dim1, dim0] = [4, 2]` with bounds `[8, 8]` must reindex logically
    // via logical strides to `[[1,2],[3,4],[5,6],[7,8]]` (zero poison).
    let mlir_reshape = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?x?xf32, #stablehlo.bounds<8, 8>>) -> (tensor<?x?xf32, #stablehlo.bounds<8, 8>>, tensor<f32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?x?xf32, #stablehlo.bounds<8, 8>>):
        %d0 = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?x?xf32, #stablehlo.bounds<8, 8>>) -> tensor<i32>
        %d1 = "stablehlo.get_dimension_size"(%x) <{dimension = 1 : i64}> : (tensor<?x?xf32, #stablehlo.bounds<8, 8>>) -> tensor<i32>
        %d0v = "stablehlo.reshape"(%d0) : (tensor<i32>) -> tensor<1xi32>
        %d1v = "stablehlo.reshape"(%d1) : (tensor<i32>) -> tensor<1xi32>
        %swapped = "stablehlo.concatenate"(%d1v, %d0v) <{dimension = 0 : i64}> : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
        %r = "stablehlo.dynamic_reshape"(%x, %swapped) : (tensor<?x?xf32, #stablehlo.bounds<8, 8>>, tensor<2xi32>) -> tensor<?x?xf32, #stablehlo.bounds<8, 8>>
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %s = "stablehlo.reduce"(%r, %z) <{dimensions = array<i64: 0, 1>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %sum = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%sum) : (tensor<f32>) -> ()
        }) : (tensor<?x?xf32, #stablehlo.bounds<8, 8>>, tensor<f32>) -> tensor<f32>
        "func.return"(%r, %s) : (tensor<?x?xf32, #stablehlo.bounds<8, 8>>, tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_r = client.compile(mlir_reshape.as_bytes(), &[]).expect("compile [8,8] dynamic_reshape");
    let mut x24 = vec![999.0f32; 8 * 8];
    for r in 0..2 {
        for c in 0..4 {
            x24[r * 8 + c] = (r * 4 + c + 1) as f32;
        }
    }
    let bx = client
        .buffer_with_dynamic_dims(
            0,
            Space::Device,
            Shape { element: Element::F32, dims: vec![8, 8] },
            vec![2, 4],
            vec![0, 1],
            &f32_bytes(&x24),
        )
        .unwrap();
    let (outs_r, ev_r) = exec_r.execute(&[&bx], &[], &[]).unwrap().pop().unwrap();
    ev_r.wait().unwrap();
    assert_eq!(outs_r[0].unpadded_dims(), &[4, 2]);
    let got_r = read_f32s(&outs_r[0]);
    for r in 0..4 {
        for c in 0..2 {
            assert_eq!(got_r[r * 8 + c], (r * 2 + c + 1) as f32, "reindexed ({r},{c})");
        }
    }
    assert_eq!(read_f32s(&outs_r[1])[0], 36.0, "sum of 1..=8 must be 36 with zero poison");
    // Also verify the compiled Gather reindexing runs bit-exact on the B200 PTX interpreter!
    let c_r_gpu = compile(
        Program::read(mlir_reshape.as_bytes()).expect("parse reshape"),
        &Options::default(),
        &Target { device: Some(B200), devices: vec![0], ..Target::default() },
    )
    .expect("compile reshape on B200");
    let held_x = vec![vec![f32_bytes(&x24)]];
    let gpu_r = run_with_dynamic_extents(&c_r_gpu, &held_x, &[2, 4], None).expect("PTX exec reshape");
    let gpu_vals: Vec<f32> = gpu_r[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let gpu_sum = f32::from_le_bytes(gpu_r[0][1][..4].try_into().unwrap());
    for r in 0..4 {
        for c in 0..2 {
            assert_eq!(gpu_vals[r * 8 + c], (r * 2 + c + 1) as f32, "B200 PTX reindexed ({r},{c})");
        }
    }
    assert_eq!(gpu_sum, 36.0);

    // Witness 2: logical `[1]` value `7.0` bound `8`, `dynamic_broadcast_in_dim` with constant
    // shape `[8]` onto STATIC `tensor<8xf32>` -> `reduce(add)` must be `56.0` (NOT `7.0`!).
    let mlir_bcast_static = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<8xf32>, tensor<f32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %c8 = "stablehlo.constant"() <{value = dense<[8]> : tensor<1xi32>}> : () -> tensor<1xi32>
        %b = "stablehlo.dynamic_broadcast_in_dim"(%x, %c8) <{broadcast_dimensions = array<i64: 0>}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<1xi32>) -> tensor<8xf32>
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %s = "stablehlo.reduce"(%b, %z) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %c: tensor<f32>):
          %sum = "stablehlo.add"(%a, %c) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%sum) : (tensor<f32>) -> ()
        }) : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
        "func.return"(%b, %s) : (tensor<8xf32>, tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_bs = client.compile(mlir_bcast_static.as_bytes(), &[]).expect("compile bcast to static [8]");
    let bx1 = client
        .buffer_with_dynamic_dims(
            0,
            Space::Device,
            Shape { element: Element::F32, dims: vec![8] },
            vec![1],
            vec![0],
            &f32_bytes(&[7.0, 999.0, 999.0, 999.0, 999.0, 999.0, 999.0, 999.0]),
        )
        .unwrap();
    let (outs_bs, ev_bs) = exec_bs.execute(&[&bx1], &[], &[]).unwrap().pop().unwrap();
    ev_bs.wait().unwrap();
    assert_eq!(outs_bs[0].unpadded_dims(), &[8]);
    assert!(outs_bs[0].dynamic_dim_indices().is_empty());
    assert_eq!(read_f32s(&outs_bs[0]), vec![7.0; 8]);
    assert_eq!(read_f32s(&outs_bs[1])[0], 56.0, "broadcast [1] val 7 to static [8] must sum 56");

    // Witness 3: Returning data-dependent dynamic results from `If` and `While` DIRECTLY from
    // `main` (carried via hidden `S32` outputs + `OutputDim::DeviceResult` + `DynDims::Pending`),
    // then chaining the returned `If` buffer directly into a downstream bounded-dynamic reduce.
    let mlir_if_ret = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i1>) -> tensor<?xf32, #stablehlo.bounds<8>>,
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>, %pred: tensor<i1>):
        %c2 = "stablehlo.constant"() <{value = dense<2> : tensor<i32>}> : () -> tensor<i32>
        %c5 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<i32>
        %picked = "stablehlo.if"(%pred) ({
          %t = "stablehlo.set_dimension_size"(%x, %c2) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
          "stablehlo.return"(%t) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
        }, {
          %f = "stablehlo.set_dimension_size"(%x, %c5) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
          "stablehlo.return"(%f) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
        }) : (tensor<i1>) -> tensor<?xf32, #stablehlo.bounds<8>>
        "func.return"(%picked) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let mlir_while_ret = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<8>>,
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %step2 = "stablehlo.constant"() <{value = dense<2> : tensor<i32>}> : () -> tensor<i32>
        %lim6 = "stablehlo.constant"() <{value = dense<6> : tensor<i32>}> : () -> tensor<i32>
        %start = "stablehlo.set_dimension_size"(%x, %step2) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %w_out = "stablehlo.while"(%start) ({
        ^cond(%v: tensor<?xf32, #stablehlo.bounds<8>>):
          %cur = "stablehlo.get_dimension_size"(%v) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
          %ok = "stablehlo.compare"(%cur, %lim6) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
          "stablehlo.return"(%ok) : (tensor<i1>) -> ()
        }, {
        ^body(%v: tensor<?xf32, #stablehlo.bounds<8>>):
          %cur = "stablehlo.get_dimension_size"(%v) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
          %upd = "stablehlo.add"(%cur, %step2) : (tensor<i32>, tensor<i32>) -> tensor<i32>
          %res = "stablehlo.set_dimension_size"(%v, %upd) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
          "stablehlo.return"(%res) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        "func.return"(%w_out) : (tensor<?xf32, #stablehlo.bounds<8>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let mlir_sum_dyn = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<f32>,
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %s = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %sum = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%sum) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        "func.return"(%s) : (tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_if = client.compile(mlir_if_ret.as_bytes(), &[]).expect("compile direct If dynamic return");
    let exec_while = client.compile(mlir_while_ret.as_bytes(), &[]).expect("compile direct While dynamic return");
    let exec_sum = client.compile(mlir_sum_dyn.as_bytes(), &[]).expect("compile downstream dyn sum");
    assert_eq!(exec_if.outputs().len(), 1, "hidden S32 dim output must not leak into user outputs()");
    assert_eq!(exec_while.outputs().len(), 1);
    let bvals = client
        .buffer_with_dynamic_dims(
            0,
            Space::Device,
            Shape { element: Element::F32, dims: vec![8] },
            vec![8],
            vec![0],
            &f32_bytes(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 999.0, 999.0]),
        )
        .unwrap();
    for (pred, want_len, want_sum) in [(true, 2u64, 30.0f32), (false, 5, 150.0)] {
        let bp = client.buffer(0, Space::Device, Shape { element: Element::Pred, dims: Vec::new() }, &[u8::from(pred)]).unwrap();
        let (outs_i, ev_i) = exec_if.execute(&[&bvals, &bp], &[], &[]).unwrap().pop().unwrap();
        assert_eq!(outs_i.len(), 1);
        assert_eq!(outs_i[0].unpadded_dims_result().unwrap(), &[want_len]);
        ev_i.wait().unwrap();
        let (outs_s, ev_s) = exec_sum.execute(&[&outs_i[0]], &[], &[]).unwrap().pop().unwrap();
        ev_s.wait().unwrap();
        assert_eq!(read_f32s(&outs_s[0])[0], want_sum, "chained direct If output pred={pred}");
    }
    let (outs_w, ev_w) = exec_while.execute(&[&bvals], &[], &[]).unwrap().pop().unwrap();
    assert_eq!(outs_w.len(), 1);
    assert_eq!(outs_w[0].unpadded_dims_result().unwrap(), &[6]);
    ev_w.wait().unwrap();
    let (outs_ws, ev_ws) = exec_sum.execute(&[&outs_w[0]], &[], &[]).unwrap().pop().unwrap();
    ev_ws.wait().unwrap();
    assert_eq!(read_f32s(&outs_ws[0])[0], 210.0, "chained direct While output must sum 10..60=210 with zero poison");

    // Witness 4: 2-device sharded bounded-dynamic tensor (global bound 8 split across 2 devices,
    // local bound 4, logical counts `[4, 2]` with poison on rank 1): verifies global vs local
    // extent separation, global-iota masking without dropping rank 1, local output `unpadded_dims`
    // `[4]` / `[2]`, tight rank-1 `[2]` repack without overflow, and rejection of `local > 4`.
    let client2 = crate::client::Client::new(Box::new(crate::host::Host::new(2)));
    let mlir_sharded = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["x"=2]>, sym_name = "mesh"}> : () -> ()
      "func.func"() <{
        arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}],
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>, tensor<i32>),
        res_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, {}, {}],
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %y = "stablehlo.add"(%x, %x) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %s = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
        ^bb1(%a: tensor<f32>, %b: tensor<f32>):
          %sum = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%sum) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        %len = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        "func.return"(%y, %s, %len) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let mut build_opts = Vec::new();
    crate::options::write_varint_field(&mut build_opts, 5, 2);
    let mut opts_2p = Vec::new();
    crate::options::write_bytes_field(&mut opts_2p, 3, &build_opts);
    let exec_sh = client2.compile(mlir_sharded.as_bytes(), &opts_2p).expect("compile 2-device sharded dynamic");
    let r0 = client2
        .buffer_with_dynamic_dims(
            0,
            Space::Device,
            Shape { element: Element::F32, dims: vec![4] },
            vec![4],
            vec![0],
            &f32_bytes(&[10.0, 20.0, 30.0, 40.0]),
        )
        .unwrap();
    let r1 = client2
        .buffer_with_dynamic_dims(
            1,
            Space::Device,
            Shape { element: Element::F32, dims: vec![4] },
            vec![2],
            vec![0],
            &f32_bytes(&[50.0, 60.0, 999.0, 999.0]),
        )
        .unwrap();
    let per_dev = exec_sh.execute(&[&r0, &r1], &[], &[]).expect("execute 2-device sharded [4, 2]");
    for (_, ev) in &per_dev {
        ev.wait().unwrap();
    }
    assert_eq!(per_dev[0].0[0].unpadded_dims(), &[4], "rank 0 local output unpadded must be [4]");
    assert_eq!(per_dev[1].0[0].unpadded_dims(), &[2], "rank 1 local output unpadded must be [2]");
    assert_eq!(read_f32s(&per_dev[0].0[1])[0], 210.0, "sharded reduce must include rank 1 (10+20+30+40+50+60=210)");
    assert_eq!(read_f32s(&per_dev[1].0[1])[0], 210.0);
    assert_eq!(read_i32(&per_dev[0].0[2]), 6, "get_dimension_size must report global length 6");
    assert_eq!(read_i32(&per_dev[1].0[2]), 6);
    assert_eq!(read_f32s(&per_dev[0].0[0]), vec![20.0, 40.0, 60.0, 80.0]);
    assert_eq!(&read_f32s(&per_dev[1].0[0])[..2], &[100.0, 120.0]);

    // Tightly-packed rank-1 shard `[2]` repacks cleanly into local `[4]` without exceeding local_bound.
    let r1_tight = client2
        .buffer(1, Space::Device, Shape { element: Element::F32, dims: vec![2] }, &f32_bytes(&[50.0, 60.0]))
        .unwrap();
    let per_dev_t = exec_sh.execute(&[&r0, &r1_tight], &[], &[]).expect("execute tight rank-1 [2]");
    for (_, ev) in &per_dev_t {
        ev.wait().unwrap();
    }
    assert_eq!(read_f32s(&per_dev_t[0].0[1])[0], 210.0);
    assert_eq!(per_dev_t[1].0[0].unpadded_dims(), &[2]);

    // Reject a shard whose local logical extent exceeds local_bound (`5 > 4`, even though `5 <= global_bound 8`).
    let r1_bad = client2
        .buffer_with_dynamic_dims(
            1,
            Space::Device,
            Shape { element: Element::F32, dims: vec![5] },
            vec![5],
            vec![0],
            &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        )
        .unwrap();
    assert!(
        exec_sh.execute(&[&r0, &r1_bad], &[], &[]).is_err(),
        "local shard extent 5 exceeding local_bound 4 must be rejected"
    );
}

#[test]
fn bounded_dynamic_phase2_ops_end_to_end() {
    let client = crate::client::Client::new(Box::new(crate::host::Host::new(1)));
    let (f32_bytes, read_f32s, read_i32) = (f32_le_bytes, read_buf_f32s, read_buf_i32);

    // 1. Dynamic Concatenate + Dynamic Reverse + Dynamic Slice (start=1, stride=2) + Dynamic Pad
    //    (low=1, high=1, interior=0 with dynamic pad value) over poisoned padding!
    let mlir_seq = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<f32>) -> (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?xf32, #stablehlo.bounds<6>>
        ),
        sym_name = "main"
      }> ({
      ^bb0(%a: tensor<?xf32, #stablehlo.bounds<4>>, %b: tensor<?xf32, #stablehlo.bounds<4>>, %pv: tensor<f32>):
        %cat = "stablehlo.concatenate"(%a, %b) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %rev = "stablehlo.reverse"(%cat) <{dimensions = array<i64: 0>}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %sl = "stablehlo.slice"(%cat) <{limit_indices = array<i64: 8>, start_indices = array<i64: 1>, strides = array<i64: 2>}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<4>>
        %pd = "stablehlo.pad"(%a, %pv) <{edge_padding_high = array<i64: 1>, edge_padding_low = array<i64: 1>, interior_padding = array<i64: 0>}> : (tensor<?xf32, #stablehlo.bounds<4>>, tensor<f32>) -> tensor<?xf32, #stablehlo.bounds<6>>
        "func.return"(%cat, %rev, %sl, %pd) : (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?xf32, #stablehlo.bounds<6>>
        ) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_seq = client.compile(mlir_seq.as_bytes(), &[]).expect("compile dyn concat/rev/slice/pad");
    let ba = client
        .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![2], vec![0], &f32_bytes(&[10.0, 20.0, 999.0, 999.0]))
        .unwrap();
    let bb = client
        .buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![3], vec![0], &f32_bytes(&[30.0, 40.0, 50.0, -999.0]))
        .unwrap();
    let bpv = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: Vec::new() }, &7.0f32.to_le_bytes()).unwrap();
    let (outs_seq, ev_seq) = exec_seq.execute(&[&ba, &bb, &bpv], &[], &[]).unwrap().pop().unwrap();
    ev_seq.wait().unwrap();
    assert_eq!(outs_seq[0].unpadded_dims(), &[5]);
    assert_eq!(&read_f32s(&outs_seq[0])[..5], &[10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(outs_seq[1].unpadded_dims(), &[5]);
    assert_eq!(&read_f32s(&outs_seq[1])[..5], &[50.0, 40.0, 30.0, 20.0, 10.0]);
    assert_eq!(outs_seq[2].unpadded_dims(), &[2]); // indices 1, 3 from len 5 -> [20.0, 40.0]
    assert_eq!(&read_f32s(&outs_seq[2])[..2], &[20.0, 40.0]);
    assert_eq!(outs_seq[3].unpadded_dims(), &[4]); // low=1 + len=2 + high=1 = 4 -> [7, 10, 20, 7]
    assert_eq!(&read_f32s(&outs_seq[3])[..4], &[7.0, 10.0, 20.0, 7.0]);
    // Verify B200 PTX execution of dynamic concat/reverse/slice/pad matches bit-exact!
    let c_seq_gpu = compile(
        Program::read(mlir_seq.as_bytes()).expect("parse seq"),
        &Options::default(),
        &Target { device: Some(B200), devices: vec![0], ..Target::default() },
    )
    .expect("compile seq on B200");
    let held_seq = vec![vec![
        f32_bytes(&[10.0, 20.0, 999.0, 999.0]),
        f32_bytes(&[30.0, 40.0, 50.0, -999.0]),
        7.0f32.to_le_bytes().to_vec(),
    ]];
    let gpu_seq = run_with_dynamic_extents(&c_seq_gpu, &held_seq, &[2, 3], None).expect("PTX exec seq");
    let gpu_cat: Vec<f32> = gpu_seq[0][0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let gpu_rev: Vec<f32> = gpu_seq[0][1].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let gpu_pad: Vec<f32> = gpu_seq[0][3].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    assert_eq!(&gpu_cat[..5], &[10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(&gpu_rev[..5], &[50.0, 40.0, 30.0, 20.0, 10.0]);
    assert_eq!(&gpu_pad[..4], &[7.0, 10.0, 20.0, 7.0]);

    // 2. Dynamic Sort (descending key+value with huge poison `-1e9`/`+1e9` in padding) +
    //    Dynamic multi-operand `argmax` Reduce (non-monoid combiner!) with huge `+1e9` poison in padding!
    let mlir_sort_argmax = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<8>>) -> (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xi32, #stablehlo.bounds<8>>,
          tensor<f32>,
          tensor<i32>
        ),
        sym_name = "main"
      }> ({
      ^bb0(%vals: tensor<?xf32, #stablehlo.bounds<8>>, %ids: tensor<?xi32, #stablehlo.bounds<8>>):
        %s:2 = "stablehlo.sort"(%vals, %ids) <{dimension = 0 : i64, is_stable = true}> ({
        ^cmp(%a0: tensor<f32>, %b0: tensor<f32>, %a1: tensor<i32>, %b1: tensor<i32>):
          %gt = "stablehlo.compare"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<f32>, tensor<f32>) -> tensor<i1>
          "stablehlo.return"(%gt) : (tensor<i1>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<8>>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<8>>)
        %init_v = "stablehlo.constant"() <{value = dense<-1000.0> : tensor<f32>}> : () -> tensor<f32>
        %init_i = "stablehlo.constant"() <{value = dense<-1> : tensor<i32>}> : () -> tensor<i32>
        %m:2 = "stablehlo.reduce"(%vals, %ids, %init_v, %init_i) <{dimensions = array<i64: 0>}> ({
        ^red(%av: tensor<f32>, %ai: tensor<i32>, %ev: tensor<f32>, %ei: tensor<i32>):
          %better = "stablehlo.compare"(%ev, %av) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<f32>, tensor<f32>) -> tensor<i1>
          %nv = "stablehlo.select"(%better, %ev, %av) : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
          %ni = "stablehlo.select"(%better, %ei, %ai) : (tensor<i1>, tensor<i32>, tensor<i32>) -> tensor<i32>
          "stablehlo.return"(%nv, %ni) : (tensor<f32>, tensor<i32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<8>>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
        "func.return"(%s#0, %s#1, %m#0, %m#1) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<8>>, tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_sa = client.compile(mlir_sort_argmax.as_bytes(), &[]).expect("compile dyn sort+argmax");
    let i32_bytes = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let bvals = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![4], vec![0],
            &f32_bytes(&[3.0, 9.0, 1.0, 5.0, 1e9, 1e9, -1e9, 1e9]),
        )
        .unwrap();
    let bids = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::S32, dims: vec![8] }, vec![4], vec![0],
            &i32_bytes(&[100, 101, 102, 103, 999, 999, 999, 999]),
        )
        .unwrap();
    let (outs_sa, ev_sa) = exec_sa.execute(&[&bvals, &bids], &[], &[]).unwrap().pop().unwrap();
    ev_sa.wait().unwrap();
    assert_eq!(outs_sa[0].unpadded_dims(), &[4]);
    assert_eq!(&read_f32s(&outs_sa[0])[..4], &[9.0, 5.0, 3.0, 1.0], "descending sort must keep padding after active 0..4");
    let mut raw_ids = vec![0u8; outs_sa[1].shape().bytes()];
    outs_sa[1].read(0, &mut raw_ids).unwrap();
    let got_ids: Vec<i32> = raw_ids.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
    assert_eq!(&got_ids[..4], &[101, 103, 100, 102]);
    assert_eq!(read_f32s(&outs_sa[2])[0], 9.0, "argmax max val must ignore 1e9 poison in 4..8");
    assert_eq!(read_i32(&outs_sa[3]), 101, "argmax index must be 101");

    // Also test empty `actual = 0` on multi-operand `argmax` -> must return exact `(-1000.0, -1)` init!
    let bvals0 = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![0], vec![0],
            &f32_bytes(&[1e9; 8]),
        )
        .unwrap();
    let bids0 = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::S32, dims: vec![8] }, vec![0], vec![0],
            &i32_bytes(&[999; 8]),
        )
        .unwrap();
    let (outs_sa0, ev_sa0) = exec_sa.execute(&[&bvals0, &bids0], &[], &[]).unwrap().pop().unwrap();
    ev_sa0.wait().unwrap();
    assert_eq!(read_f32s(&outs_sa0[2])[0], -1000.0, "actual=0 argmax must return user init");
    assert_eq!(read_i32(&outs_sa0[3]), -1);

    // 3. Dynamic `DynamicSlice`, `DynamicUpdateSlice`, `Gather`, and `Scatter` with clamped/masked dynamic extents!
    let mlir_idx_ops = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?xi32, #stablehlo.bounds<4>>
        ) -> (tensor<2xf32>, tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<8>>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>, %upd: tensor<?xf32, #stablehlo.bounds<4>>, %idx: tensor<?xi32, #stablehlo.bounds<4>>):
        %c6 = "stablehlo.constant"() <{value = dense<6> : tensor<i32>}> : () -> tensor<i32>
        %c1 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
        // Start 6 clamps to `actual(4) - 2 = 2` -> reads `[30.0, 40.0]` instead of poison `[999, 999]`!
        %ds = "stablehlo.dynamic_slice"(%x, %c6) <{slice_sizes = array<i64: 2>}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<2xf32>
        // DUS writes ONLY active 2 elements of `%upd` at offset 1 -> leaves index 3 untouched (40.0, NOT poison 888.0)!
        %dus = "stablehlo.dynamic_update_slice"(%x, %upd, %c1) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        // Gather clamps index 7 -> `actual(4) - 1 = 3` (`40.0`, NOT poison `999.0`)!
        %g = "stablehlo.gather"(%x, %idx) <{
          dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], index_vector_dim = 1, start_index_map = [0]>,
          slice_sizes = array<i64: 1>
        }> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<4>>) -> tensor<?xf32, #stablehlo.bounds<4>>
        // Scatter adds `%upd` at `%idx` (only active 2 updates; padding update at index 0 with poison 888.0 is dropped!).
        %sc = "stablehlo.scatter"(%x, %idx, %upd) <{
          scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
        }> ({
        ^add(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xi32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        "func.return"(%ds, %dus, %g, %sc) : (tensor<2xf32>, tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<8>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_io = client.compile(mlir_idx_ops.as_bytes(), &[]).expect("compile dyn ds/dus/gather/scatter");
    let bx = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![4], vec![0],
            &f32_bytes(&[10.0, 20.0, 30.0, 40.0, 999.0, 999.0, 999.0, 999.0]),
        )
        .unwrap();
    let bupd = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![2], vec![0],
            &f32_bytes(&[1.0, 2.0, 888.0, 888.0]),
        )
        .unwrap();
    let bidx = client
        .buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::S32, dims: vec![4] }, vec![2], vec![0],
            &i32_bytes(&[7, 1, 0, 0]), // idx 0=7 (clamps to 3 for gather, OOB dropped for scatter), idx 1=1; padding idx 2,3=0 dropped!
        )
        .unwrap();
    let (outs_io, ev_io) = exec_io.execute(&[&bx, &bupd, &bidx], &[], &[]).unwrap().pop().unwrap();
    ev_io.wait().unwrap();
    assert_eq!(read_f32s(&outs_io[0]), vec![30.0, 40.0], "dynamic_slice start must clamp to logical end");
    assert_eq!(outs_io[1].unpadded_dims(), &[4]);
    assert_eq!(&read_f32s(&outs_io[1])[..4], &[10.0, 1.0, 2.0, 40.0], "DUS must not overwrite index 3 with upd poison");
    assert_eq!(outs_io[2].unpadded_dims(), &[2]);
    assert_eq!(&read_f32s(&outs_io[2])[..2], &[40.0, 20.0], "gather index 7 must clamp to logical last 3");
    assert_eq!(outs_io[3].unpadded_dims(), &[4]);
    assert_eq!(&read_f32s(&outs_io[3])[..4], &[10.0, 22.0, 30.0, 40.0], "scatter must drop OOB index 7 and padding updates");

    // 4. Witness: dynamic `from` DUS at `start = 4` into `into[6]` (`from` padded bound 4, actual 2)
    //    must update `into[4..6]` rather than clamping `start` to `6 - 4 = 2`, plus unsigned scatter
    //    when `into_sz == 0` must drop every update instead of wrapping `lim_s32 = -1` to `u32::MAX`!
    let mlir_edge = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<6xf32>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<2xui32>,
          tensor<2xf32>
        ) -> (tensor<6xf32>, tensor<?xf32, #stablehlo.bounds<4>>),
        sym_name = "main"
      }> ({
      ^bb0(%into: tensor<6xf32>, %from: tensor<?xf32, #stablehlo.bounds<4>>, %empty: tensor<?xf32, #stablehlo.bounds<4>>, %uidx: tensor<2xui32>, %uupd: tensor<2xf32>):
        %c4 = "stablehlo.constant"() <{value = dense<4> : tensor<i32>}> : () -> tensor<i32>
        %dus = "stablehlo.dynamic_update_slice"(%into, %from, %c4) : (tensor<6xf32>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<6xf32>
        %sc = "stablehlo.scatter"(%empty, %uidx, %uupd) <{
          scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
        }> ({
        ^add(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<4>>, tensor<2xui32>, tensor<2xf32>) -> tensor<?xf32, #stablehlo.bounds<4>>
        "func.return"(%dus, %sc) : (tensor<6xf32>, tensor<?xf32, #stablehlo.bounds<4>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_edge = client.compile(mlir_edge.as_bytes(), &[]).expect("compile edge dus/scatter");
    let binto = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![6] }, &f32_bytes(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0])).unwrap();
    let bfrom = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![2], vec![0], &f32_bytes(&[99.0, 88.0, 777.0, 777.0])).unwrap();
    let bempty = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![0], vec![0], &f32_bytes(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    let buidx = client.buffer(0, Space::Device, Shape { element: Element::U32, dims: vec![2] }, &[0u32, 1u32].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let buupd = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![2] }, &f32_bytes(&[500.0, 600.0])).unwrap();
    let (outs_edge, ev_edge) = exec_edge.execute(&[&binto, &bfrom, &bempty, &buidx, &buupd], &[], &[]).unwrap().pop().unwrap();
    ev_edge.wait().unwrap();
    assert_eq!(read_f32s(&outs_edge[0]), vec![10.0, 20.0, 30.0, 40.0, 99.0, 88.0], "DUS near end must write into[4..6] without clamping to padded from_bound");
    assert_eq!(outs_edge[1].unpadded_dims(), &[0]);
    assert_eq!(read_f32s(&outs_edge[1]), vec![1.0, 2.0, 3.0, 4.0], "unsigned scatter into actual=0 must drop every update");

    // 5. Witness: large-bound (`512`, triggers parallel warp/SplitFold GPU reduction on B200)
    //    custom multi-operand reduction with NON-NEUTRAL init `(100.0, 7)` must apply `init`
    //    EXACTLY ONCE on both `actual = 5` and `actual = 0`!
    let mlir_big_red = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<512>>, tensor<?xi32, #stablehlo.bounds<512>>) -> (tensor<f32>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%v: tensor<?xf32, #stablehlo.bounds<512>>, %c: tensor<?xi32, #stablehlo.bounds<512>>):
        %iv = "stablehlo.constant"() <{value = dense<100.0> : tensor<f32>}> : () -> tensor<f32>
        %ic = "stablehlo.constant"() <{value = dense<7> : tensor<i32>}> : () -> tensor<i32>
        %r:2 = "stablehlo.reduce"(%v, %c, %iv, %ic) <{dimensions = array<i64: 0>}> ({
        ^comb(%av: tensor<f32>, %ac: tensor<i32>, %ev: tensor<f32>, %ec: tensor<i32>):
          %sv = "stablehlo.add"(%av, %ev) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          %sc = "stablehlo.add"(%ac, %ec) : (tensor<i32>, tensor<i32>) -> tensor<i32>
          "stablehlo.return"(%sv, %sc) : (tensor<f32>, tensor<i32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<512>>, tensor<?xi32, #stablehlo.bounds<512>>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
        "func.return"(%r#0, %r#1) : (tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let c_big_gpu = compile(
        Program::read(mlir_big_red.as_bytes()).expect("parse big custom reduce"),
        &Options::default(),
        &Target { device: Some(B200), devices: vec![0], ..Target::default() },
    )
    .expect("compile big custom reduce on B200");
    let mut vals512 = vec![9999.0f32; 512];
    let mut cnts512 = vec![9999i32; 512];
    for i in 0..5 {
        vals512[i] = (i + 1) as f32; // sum = 15.0 -> +100.0 = 115.0
        cnts512[i] = 1; // sum = 5 -> +7 = 12
    }
    let held_big = vec![vec![f32_bytes(&vals512), i32_bytes(&cnts512)]];
    let gpu_big5 = run_with_dynamic_extents(&c_big_gpu, &held_big, &[5, 5], None).expect("PTX exec big reduce actual=5");
    assert_eq!(f32::from_le_bytes(gpu_big5[0][0][..4].try_into().unwrap()), 115.0, "parallel GPU reduce must apply non-neutral float init exactly once");
    assert_eq!(i32::from_le_bytes(gpu_big5[0][1][..4].try_into().unwrap()), 12, "parallel GPU reduce must apply non-neutral int init exactly once");
    let gpu_big0 = run_with_dynamic_extents(&c_big_gpu, &held_big, &[0, 0], None).expect("PTX exec big reduce actual=0");
    assert_eq!(f32::from_le_bytes(gpu_big0[0][0][..4].try_into().unwrap()), 100.0, "parallel GPU reduce actual=0 must return init float");
    assert_eq!(i32::from_le_bytes(gpu_big0[0][1][..4].try_into().unwrap()), 7, "parallel GPU reduce actual=0 must return init int");

    // 6. Round-1 witnesses:
    //    (a) `ui32::MAX` starts on DynamicSlice & dynamic-`from` DUS must clamp to logical end (not wrap to -1 -> 0);
    //    (b) `ui8` index 100 on actual=300 (bound 304) must not truncate `hi`/`lim` (`299->43`, `300->44`);
    //    (c) `ui8` padded scatter into `[256]` must not write real row 255 (`0xff`);
    //    (d) empty index vectors `[B, 0]` scattering `[B]` into scalar `into` (both `add` and overwrite at `actual=0`);
    //    (e) paired batch axes `[B, 8]` with `[B, 1]` indices on axis 0 (`actual B=3, bound 4`) for Gather & Scatter;
    //    (f) 2D `[2, ?]` reduce along axis 1 via scalar `func.call @add` (vectorized post-init lifting).
    let mlir_r1_wide = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?xf32, #stablehlo.bounds<304>>,
          tensor<1xui8>,
          tensor<256xf32>,
          tensor<?xui8, #stablehlo.bounds<4>>,
          tensor<?xf32, #stablehlo.bounds<4>>
        ) -> (
          tensor<2xf32>,
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<1xf32>,
          tensor<?xf32, #stablehlo.bounds<304>>,
          tensor<256xf32>
        ),
        sym_name = "main"
      }> ({
      ^bb0(
        %x: tensor<?xf32, #stablehlo.bounds<8>>,
        %from: tensor<?xf32, #stablehlo.bounds<4>>,
        %big: tensor<?xf32, #stablehlo.bounds<304>>,
        %idx100: tensor<1xui8>,
        %t256: tensor<256xf32>,
        %u8idx: tensor<?xui8, #stablehlo.bounds<4>>,
        %u8upd: tensor<?xf32, #stablehlo.bounds<4>>
      ):
        %umax = "stablehlo.constant"() <{value = dense<4294967295> : tensor<ui32>}> : () -> tensor<ui32>
        %ds = "stablehlo.dynamic_slice"(%x, %umax) <{slice_sizes = array<i64: 2>}> : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<ui32>) -> tensor<2xf32>
        %dus = "stablehlo.dynamic_update_slice"(%x, %from, %umax) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<?xf32, #stablehlo.bounds<4>>, tensor<ui32>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %g300 = "stablehlo.gather"(%big, %idx100) <{
          dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], index_vector_dim = 1, start_index_map = [0]>,
          slice_sizes = array<i64: 1>
        }> : (tensor<?xf32, #stablehlo.bounds<304>>, tensor<1xui8>) -> tensor<1xf32>
        %one = "stablehlo.constant"() <{value = dense<[5.0]> : tensor<1xf32>}> : () -> tensor<1xf32>
        %sc300 = "stablehlo.scatter"(%big, %idx100, %one) <{
          scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
        }> ({
        ^add1(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<304>>, tensor<1xui8>, tensor<1xf32>) -> tensor<?xf32, #stablehlo.bounds<304>>
        %sc256 = "stablehlo.scatter"(%t256, %u8idx, %u8upd) <{
          scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
        }> ({
        ^add2(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<256xf32>, tensor<?xui8, #stablehlo.bounds<4>>, tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<256xf32>
        "func.return"(%ds, %dus, %g300, %sc300, %sc256) : (
          tensor<2xf32>,
          tensor<?xf32, #stablehlo.bounds<8>>,
          tensor<1xf32>,
          tensor<?xf32, #stablehlo.bounds<304>>,
          tensor<256xf32>
        ) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_r1w = client.compile(mlir_r1_wide.as_bytes(), &[]).expect("compile r1 wide indices");
    let big_vals: Vec<f32> = (0..304).map(|i| i as f32).collect();
    let b_x = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![8] }, vec![4], vec![0], &f32_bytes(&[10.0, 20.0, 30.0, 40.0, 999.0, 999.0, 999.0, 999.0])).unwrap();
    let b_fr = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![2], vec![0], &f32_bytes(&[77.0, 88.0, 555.0, 555.0])).unwrap();
    let b_big = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![304] }, vec![300], vec![0], &f32_bytes(&big_vals)).unwrap();
    let b_i100 = client.buffer(0, Space::Device, Shape { element: Element::U8, dims: vec![1] }, &[100u8]).unwrap();
    let b_t256 = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![256] }, &f32_bytes(&vec![0.0; 256])).unwrap();
    let b_u8i = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::U8, dims: vec![4] }, vec![2], vec![0], &[1u8, 2u8, 255u8, 255u8]).unwrap();
    let b_u8u = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![2], vec![0], &f32_bytes(&[11.0, 22.0, 999.0, 999.0])).unwrap();
    let (outs_r1w, ev_r1w) = exec_r1w.execute(&[&b_x, &b_fr, &b_big, &b_i100, &b_t256, &b_u8i, &b_u8u], &[], &[]).unwrap().pop().unwrap();
    ev_r1w.wait().unwrap();
    assert_eq!(read_f32s(&outs_r1w[0]), vec![30.0, 40.0], "ui32::MAX dynamic_slice must clamp to end [30,40], not 0");
    assert_eq!(&read_f32s(&outs_r1w[1])[..4], &[10.0, 20.0, 77.0, 88.0], "ui32::MAX dynamic-from DUS must clamp to end");
    assert_eq!(read_f32s(&outs_r1w[2]), vec![100.0], "ui8 gather index 100 on actual=300 must not truncate 299->43");
    assert_eq!(read_f32s(&outs_r1w[3])[100], 105.0, "ui8 scatter index 100 on actual=300 must not truncate 300->44");
    let got256 = read_f32s(&outs_r1w[4]);
    assert_eq!(got256[1], 11.0);
    assert_eq!(got256[2], 22.0);
    assert_eq!(got256[255], 0.0, "padded ui8 scatter into [256] must not corrupt real row 255");

    // Empty index vector `[B, 0]` scatter into scalar (add + overwrite at actual=0),
    // paired batch axes `[B, 8]` + `[B, 1]` Gather & Scatter, and `[2, ?]` reduce via scalar `func.call @add`.
    let mlir_r1_batch_call = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<f32>, tensor<f32>) -> tensor<f32>,
        sym_name = "scalar_add",
        sym_visibility = "private"
      }> ({
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
        "func.return"(%s) : (tensor<f32>) -> ()
      }) : () -> ()
      "func.func"() <{
        function_type = (
          tensor<f32>,
          tensor<?x0xi32, #stablehlo.bounds<4, ?>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?x8xf32, #stablehlo.bounds<4, ?>>,
          tensor<?x1xi32, #stablehlo.bounds<4, ?>>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<2x?xf32, #stablehlo.bounds<?, 8>>
        ) -> (
          tensor<f32>,
          tensor<f32>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?x8xf32, #stablehlo.bounds<4, ?>>,
          tensor<2xf32>
        ),
        sym_name = "main"
      }> ({
      ^bb0(
        %sc_in: tensor<f32>,
        %empty_idx: tensor<?x0xi32, #stablehlo.bounds<4, ?>>,
        %empty_upd: tensor<?xf32, #stablehlo.bounds<4>>,
        %bat_src: tensor<?x8xf32, #stablehlo.bounds<4, ?>>,
        %bat_idx: tensor<?x1xi32, #stablehlo.bounds<4, ?>>,
        %bat_upd: tensor<?xf32, #stablehlo.bounds<4>>,
        %mat: tensor<2x?xf32, #stablehlo.bounds<?, 8>>
      ):
        %sc_add = "stablehlo.scatter"(%sc_in, %empty_idx, %empty_upd) <{
          scatter_dimension_numbers = #stablehlo.scatter<index_vector_dim = 1>
        }> ({
        ^add(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<f32>, tensor<?x0xi32, #stablehlo.bounds<4, ?>>, tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<f32>
        %sc_ow = "stablehlo.scatter"(%sc_in, %empty_idx, %empty_upd) <{
          scatter_dimension_numbers = #stablehlo.scatter<index_vector_dim = 1>
        }> ({
        ^rep(%a: tensor<f32>, %b: tensor<f32>):
          "stablehlo.return"(%b) : (tensor<f32>) -> ()
        }) : (tensor<f32>, tensor<?x0xi32, #stablehlo.bounds<4, ?>>, tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<f32>
        %bg = "stablehlo.gather"(%bat_src, %bat_idx) <{
          dimension_numbers = #stablehlo.gather<
            collapsed_slice_dims = [1],
            operand_batching_dims = [0],
            start_indices_batching_dims = [0],
            start_index_map = [1],
            index_vector_dim = 1
          >,
          slice_sizes = array<i64: 1, 1>
        }> : (tensor<?x8xf32, #stablehlo.bounds<4, ?>>, tensor<?x1xi32, #stablehlo.bounds<4, ?>>) -> tensor<?xf32, #stablehlo.bounds<4>>
        %bs = "stablehlo.scatter"(%bat_src, %bat_idx, %bat_upd) <{
          scatter_dimension_numbers = #stablehlo.scatter<
            inserted_window_dims = [1],
            input_batching_dims = [0],
            scatter_indices_batching_dims = [0],
            scatter_dims_to_operand_dims = [1],
            index_vector_dim = 1
          >
        }> ({
        ^addb(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?x8xf32, #stablehlo.bounds<4, ?>>, tensor<?x1xi32, #stablehlo.bounds<4, ?>>, tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<?x8xf32, #stablehlo.bounds<4, ?>>
        %c10 = "stablehlo.constant"() <{value = dense<10.0> : tensor<f32>}> : () -> tensor<f32>
        %red = "stablehlo.reduce"(%mat, %c10) <{dimensions = array<i64: 1>}> ({
        ^rcomb(%a: tensor<f32>, %b: tensor<f32>):
          %s = "func.call"(%a, %b) <{callee = @scalar_add}> : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<2x?xf32, #stablehlo.bounds<?, 8>>, tensor<f32>) -> tensor<2xf32>
        "func.return"(%sc_add, %sc_ow, %bg, %bs, %red) : (
          tensor<f32>,
          tensor<f32>,
          tensor<?xf32, #stablehlo.bounds<4>>,
          tensor<?x8xf32, #stablehlo.bounds<4, ?>>,
          tensor<2xf32>
        ) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_r1b = client.compile(mlir_r1_batch_call.as_bytes(), &[]).expect("compile r1 empty-idx + paired-batch + call-reduce");
    let b_sc = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: Vec::new() }, &5.0f32.to_le_bytes()).unwrap();
    let b_eidx2 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::S32, dims: vec![4, 0] }, vec![2, 0], vec![0], &[]).unwrap();
    let b_eupd2 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![2], vec![0], &f32_bytes(&[10.0, 20.0, 999.0, 999.0])).unwrap();
    let bat_src_vals: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let b_bsrc = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4, 8] }, vec![3, 8], vec![0], &f32_bytes(&bat_src_vals)).unwrap();
    let b_bidx = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::S32, dims: vec![4, 1] }, vec![3, 1], vec![0], &i32_bytes(&[2, 5, 7, 0])).unwrap();
    let b_bupd = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![3], vec![0], &f32_bytes(&[100.0, 200.0, 300.0, 999.0])).unwrap();
    let mat_vals = [
        1.0f32, 2.0, 3.0, 999.0, 999.0, 999.0, 999.0, 999.0,
        4.0, 5.0, 6.0, 999.0, 999.0, 999.0, 999.0, 999.0,
    ];
    let b_mat = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![2, 8] }, vec![2, 3], vec![1], &f32_bytes(&mat_vals)).unwrap();
    let (outs_r1b, ev_r1b) = exec_r1b.execute(&[&b_sc, &b_eidx2, &b_eupd2, &b_bsrc, &b_bidx, &b_bupd, &b_mat], &[], &[]).unwrap().pop().unwrap();
    ev_r1b.wait().unwrap();
    assert_eq!(read_f32s(&outs_r1b[0]), vec![35.0], "[B,0] scatter add must mask padded updates (5 + 10 + 20 = 35)");
    assert_eq!(read_f32s(&outs_r1b[1]), vec![10.0], "[B,0] scatter overwrite at actual=2 takes valid slice");
    assert_eq!(outs_r1b[2].unpadded_dims(), &[3], "paired batch Gather must preserve B=3, not min(B,1)=1");
    assert_eq!(&read_f32s(&outs_r1b[2])[..3], &[2.0, 13.0, 23.0]);
    assert_eq!(outs_r1b[3].unpadded_dims(), &[3, 8]);
    let got_bs = read_f32s(&outs_r1b[3]);
    assert_eq!(got_bs[2], 102.0);
    assert_eq!(got_bs[8 + 5], 213.0);
    assert_eq!(got_bs[16 + 7], 323.0);
    assert_eq!(got_bs[24], 24.0, "padded batch row 3 must stay untouched by scatter");
    assert_eq!(read_f32s(&outs_r1b[4]), vec![16.0, 25.0], "2D reduce via scalar func.call @add must lift post-init onto vector");

    // Empty `[0, 0]` overwrite + `actual=0` for `func.call @add` reduce:
    let b_eidx0 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::S32, dims: vec![4, 0] }, vec![0, 0], vec![0], &[]).unwrap();
    let b_eupd0 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, vec![0], vec![0], &f32_bytes(&[999.0; 4])).unwrap();
    let b_mat0 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![2, 8] }, vec![2, 0], vec![1], &f32_bytes(&mat_vals)).unwrap();
    let (outs_r1b0, ev_r1b0) = exec_r1b.execute(&[&b_sc, &b_eidx0, &b_eupd0, &b_bsrc, &b_bidx, &b_bupd, &b_mat0], &[], &[]).unwrap().pop().unwrap();
    ev_r1b0.wait().unwrap();
    assert_eq!(read_f32s(&outs_r1b0[0]), vec![5.0], "[B,0] scatter add at actual=0 keeps scalar");
    assert_eq!(read_f32s(&outs_r1b0[1]), vec![5.0], "[B,0] scatter overwrite at actual=0 keeps scalar");
    assert_eq!(read_f32s(&outs_r1b0[4]), vec![10.0, 10.0], "reduce via func.call @add at actual=0 returns init");

    // Malformed dynamic sort/reduce comparator arity must return Error::Invalid, not panic!
    let bad_sort_mlir = r#""builtin.module"() ({
      "func.func"() <{function_type = (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<?xf32, #stablehlo.bounds<4>>, sym_name = "main"}> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<4>>):
        %s = "stablehlo.sort"(%x) <{dimension = 0 : i64}> ({
        ^cmp(%a: tensor<f32>):
          %c = "stablehlo.constant"() <{value = dense<false> : tensor<i1>}> : () -> tensor<i1>
          "stablehlo.return"(%c) : (tensor<i1>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<?xf32, #stablehlo.bounds<4>>
        "func.return"(%s) : (tensor<?xf32, #stablehlo.bounds<4>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    assert!(Program::read(bad_sort_mlir.as_bytes()).is_err(), "malformed dynamic sort arity must return Err, not panic");

    // 7. Round-2 scatter witnesses (both Host PJRT and B200 PTX):
    //    (a) Empty-index overwrite: into=[1,2,3,4], starts=[B,0], updates=[B,2] (B=1 bound 2,
    //        active [7,8], padded [99,99]) -> [7,8,3,4] preserving untouched suffix [3,4], and B=0 -> [1,2,3,4];
    //    (b) Dynamic update window scatter-add & scatter-overwrite: updates=[1,W] (W=2 bound 4)
    //        into length 6 at start=4 writes BOTH in-range lanes (not dropped by padded along.size=4),
    //        while start=5 (5+2=7>6) drops the entire window per StableHLO C4!
    let mlir_r2_scatter = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (
          tensor<4xf32>,
          tensor<?x0xi32, #stablehlo.bounds<2, ?>>,
          tensor<?x2xf32, #stablehlo.bounds<2, ?>>,
          tensor<6xf32>,
          tensor<1x1xi32>,
          tensor<1x?xf32, #stablehlo.bounds<?, 4>>
        ) -> (tensor<4xf32>, tensor<6xf32>, tensor<6xf32>),
        sym_name = "main"
      }> ({
      ^bb0(
        %into4: tensor<4xf32>,
        %eidx: tensor<?x0xi32, #stablehlo.bounds<2, ?>>,
        %eupd: tensor<?x2xf32, #stablehlo.bounds<2, ?>>,
        %into6: tensor<6xf32>,
        %st: tensor<1x1xi32>,
        %wupd: tensor<1x?xf32, #stablehlo.bounds<?, 4>>
      ):
        %sc_empty_ow = "stablehlo.scatter"(%into4, %eidx, %eupd) <{
          scatter_dimension_numbers = #stablehlo.scatter<
            update_window_dims = [1],
            index_vector_dim = 1
          >
        }> ({
        ^rep1(%a: tensor<f32>, %b: tensor<f32>):
          "stablehlo.return"(%b) : (tensor<f32>) -> ()
        }) : (tensor<4xf32>, tensor<?x0xi32, #stablehlo.bounds<2, ?>>, tensor<?x2xf32, #stablehlo.bounds<2, ?>>) -> tensor<4xf32>
        %sc_win_add = "stablehlo.scatter"(%into6, %st, %wupd) <{
          scatter_dimension_numbers = #stablehlo.scatter<
            update_window_dims = [1],
            scatter_dims_to_operand_dims = [0],
            index_vector_dim = 1
          >
        }> ({
        ^addw(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<6xf32>, tensor<1x1xi32>, tensor<1x?xf32, #stablehlo.bounds<?, 4>>) -> tensor<6xf32>
        %sc_win_ow = "stablehlo.scatter"(%into6, %st, %wupd) <{
          scatter_dimension_numbers = #stablehlo.scatter<
            update_window_dims = [1],
            scatter_dims_to_operand_dims = [0],
            index_vector_dim = 1
          >
        }> ({
        ^rep2(%a: tensor<f32>, %b: tensor<f32>):
          "stablehlo.return"(%b) : (tensor<f32>) -> ()
        }) : (tensor<6xf32>, tensor<1x1xi32>, tensor<1x?xf32, #stablehlo.bounds<?, 4>>) -> tensor<6xf32>
        "func.return"(%sc_empty_ow, %sc_win_add, %sc_win_ow) : (tensor<4xf32>, tensor<6xf32>, tensor<6xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let exec_r2s = client.compile(mlir_r2_scatter.as_bytes(), &[]).expect("compile r2 scatter witnesses");
    let b_i4 = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, &f32_bytes(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    let b_ei1 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::S32, dims: vec![2, 0] }, vec![1, 0], vec![0], &[]).unwrap();
    let b_eu1 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![2, 2] }, vec![1, 2], vec![0], &f32_bytes(&[7.0, 8.0, 99.0, 99.0])).unwrap();
    let b_i6 = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![6] }, &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
    let b_st4 = client.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![1, 1] }, &i32_bytes(&[4])).unwrap();
    let b_wu2 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![1, 4] }, vec![1, 2], vec![1], &f32_bytes(&[10.0, 20.0, 999.0, 999.0])).unwrap();
    let (outs_r2s, ev_r2s) = exec_r2s.execute(&[&b_i4, &b_ei1, &b_eu1, &b_i6, &b_st4, &b_wu2], &[], &[]).unwrap().pop().unwrap();
    ev_r2s.wait().unwrap();
    assert_eq!(read_f32s(&outs_r2s[0]), vec![7.0, 8.0, 3.0, 4.0], "empty-index overwrite must preserve untouched suffix [3, 4]");
    assert_eq!(read_f32s(&outs_r2s[1]), vec![1.0, 2.0, 3.0, 4.0, 15.0, 26.0], "dynamic window scatter-add at start=4 (4+2<=6) must apply both active lanes");
    assert_eq!(read_f32s(&outs_r2s[2]), vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0], "dynamic window scatter-overwrite at start=4 must apply both active lanes");

    // B=0 empty-index overwrite preserves [1,2,3,4], and OOB partial window start=5 (5+2=7>6) drops entire slice!
    let b_ei0 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::S32, dims: vec![2, 0] }, vec![0, 0], vec![0], &[]).unwrap();
    let b_eu0 = client.buffer_with_dynamic_dims(0, Space::Device, Shape { element: Element::F32, dims: vec![2, 2] }, vec![0, 2], vec![0], &f32_bytes(&[99.0; 4])).unwrap();
    let b_st5 = client.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![1, 1] }, &i32_bytes(&[5])).unwrap();
    let (outs_r2s0, ev_r2s0) = exec_r2s.execute(&[&b_i4, &b_ei0, &b_eu0, &b_i6, &b_st5, &b_wu2], &[], &[]).unwrap().pop().unwrap();
    ev_r2s0.wait().unwrap();
    assert_eq!(read_f32s(&outs_r2s0[0]), vec![1.0, 2.0, 3.0, 4.0], "B=0 empty-index overwrite must preserve into");
    assert_eq!(read_f32s(&outs_r2s0[1]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "start=5 with W=2 into len 6 (5+2>6) must drop entire window on add");
    assert_eq!(read_f32s(&outs_r2s0[2]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "start=5 with W=2 into len 6 (5+2>6) must drop entire window on overwrite");

    // Verify B200 PTX execution of all three point-scatter paths matches bit-exact!
    let c_r2s_gpu = compile(
        Program::read(mlir_r2_scatter.as_bytes()).expect("parse r2 scatter"),
        &Options::default(),
        &Target { device: Some(B200), devices: vec![0], ..Target::default() },
    )
    .expect("compile r2 scatter on B200");
    let held_r2s = vec![vec![
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        Vec::new(),
        f32_bytes(&[7.0, 8.0, 99.0, 99.0]),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        i32_bytes(&[4]),
        f32_bytes(&[10.0, 20.0, 999.0, 999.0]),
    ]];
    let gpu_r2s = run_with_dynamic_extents(&c_r2s_gpu, &held_r2s, &[1, 1, 2], None).expect("PTX exec r2 scatter");
    let to_f32s = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect::<Vec<f32>>();
    assert_eq!(to_f32s(&gpu_r2s[0][0]), vec![7.0, 8.0, 3.0, 4.0]);
    assert_eq!(to_f32s(&gpu_r2s[0][1]), vec![1.0, 2.0, 3.0, 4.0, 15.0, 26.0]);
    assert_eq!(to_f32s(&gpu_r2s[0][2]), vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0]);
}

#[test]
fn phase2_loops_fusion_320buf_cross_fence_and_concat_reshape() {
    // 1. 160-input + 160-output = 320-buffer horizontal fusion (> old 255 cap) compiles into ONE
    //    loops launch on B200, executes bit-exact on PTX interpreter, and round-trips via `serial`.
    let mut m1 = Maker::new(207601);
    let vec_sh = (Element::F32, &[16u64][..]);
    let lr = m1.param(Element::F32, &[16]);
    let mut outs1 = Vec::with_capacity(160);
    for _ in 0..159 {
        let p = m1.param(Element::F32, &[16]);
        outs1.push(m1.op(0, Op::Binary(Binary::Add), &[p, lr], vec_sh));
    }
    outs1.push(m1.op(0, Op::Unary(Unary::Negate), &[lr], vec_sh));
    let prog1 = m1.returns(&outs1);
    let (c1, got1, want1) = both_on(&prog1, &mut Random(207601), B200);
    near(&got1, &want1, &c1);
    assert_eq!(launch_names(&c1), vec!["loops"], "320-buffer horizontal fusion must pack into 1 launch");
    let ser1 = crate::serial::write(&c1, (b"", &[]), &[0], Some(&B200)).expect("serialize 320-buffer AOT");
    let (re1, _) = crate::serial::read(&ser1, Some(&B200)).expect("deserialize 320-buffer AOT");
    assert_eq!(launch_names(&re1), vec!["loops"]);

    // 2. Cross-fence shared-read horizontal fusion: two independent heavy loops sharing `[64, 64]`
    //    inputs across an unrelated `Op::Barrier` fence fuse into ONE launch reading each shared
    //    input once, while a loop whose output feeds the barrier stays unfused.
    let mut m2 = Maker::new(207602);
    let big_sh = (Element::F32, &[64u64, 64u64][..]);
    let shared_a = m2.param(Element::F32, &[64, 64]);
    let shared_b = m2.param(Element::F32, &[64, 64]);
    let unrelated = m2.param(Element::F32, &[64]);
    let o_before = m2.op(0, Op::Binary(Binary::Add), &[shared_a, shared_b], big_sh);
    let bar = m2.op(0, Op::Barrier, &[unrelated], (Element::F32, &[64]));
    let u_out = m2.op(0, Op::Unary(Unary::Exp), &[bar], (Element::F32, &[64]));
    let o_after = m2.op(0, Op::Binary(Binary::Subtract), &[shared_a, shared_b], big_sh);
    let prog2 = m2.returns(&[o_before, u_out, o_after]);
    let (c2, got2, want2) = both_on(&prog2, &mut Random(207602), B200);
    near(&got2, &want2, &c2);
    let big_reads: usize = c2
        .steps
        .iter()
        .filter(|s| matches!(s.action, Action::Launch(_)))
        .map(|s| s.reads.iter().filter(|&&t| t == c2.inputs[0] || t == c2.inputs[1]).count())
        .sum();
    assert_eq!(big_reads, 2, "cross-fence shared-read fusion must read shared_a and shared_b once each, got {big_reads}");

    // 3. Nested `Concatenate` through leading-1 `Reshape` flattens into 1 launch with 0 workspace.
    let mut m3 = Maker::new(207603);
    let p: Vec<Value> = (0..4).map(|_| m3.param(Element::F32, &[4, 16])).collect();
    let cl = m3.op(0, Op::Concatenate { dim: 0 }, &p[0..2], (Element::F32, &[8, 16]));
    let cr = m3.op(0, Op::Concatenate { dim: 0 }, &p[2..4], (Element::F32, &[8, 16]));
    let rl = m3.op(0, Op::Reshape, &[cl], (Element::F32, &[1, 8, 16]));
    let rr = m3.op(0, Op::Reshape, &[cr], (Element::F32, &[1, 8, 16]));
    let cout = m3.op(0, Op::Concatenate { dim: 1 }, &[rl, rr], (Element::F32, &[1, 16, 16]));
    let prog3 = m3.returns(&[cout]);
    let (c3, got3, want3) = both_on(&prog3, &mut Random(207603), B200);
    near(&got3, &want3, &c3);
    assert_eq!(launch_names(&c3), vec!["loops"], "nested concat-through-reshape must flatten to 1 launch");
    assert_eq!(c3.workspace, 0, "flattened concat-through-reshape must use 0 workspace bytes");

    // 4. 255-input Concatenate fits in ONE single `loops` kernel under lifted `fits_buffer_abi`
    //    (255 inputs + 1 output = 256 params <= 512, no split at 254).
    let mut m4 = Maker::new(207604);
    let parts255: Vec<Value> = (0..255).map(|_| m4.param(Element::F32, &[4])).collect();
    let cat255 = m4.op(0, Op::Concatenate { dim: 0 }, &parts255, (Element::F32, &[255 * 4]));
    let prog4 = m4.returns(&[cat255]);
    let (c4, got4, want4) = both_on(&prog4, &mut Random(207604), B200);
    near(&got4, &want4, &c4);
    assert_eq!(launch_names(&c4), vec!["loops"], "255-input concat must emit 1 loops launch without splitting at 254");
    assert_eq!(c4.workspace, 0);
}
