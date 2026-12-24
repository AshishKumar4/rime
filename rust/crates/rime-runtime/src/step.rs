use std::sync::atomic::{AtomicU64, Ordering};

use rime_graph::{Access, AccessKind, Kind};
use rime_ptx::codegen::abi::CertifiedLaunch;
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::tensor::contract;
use crate::{Communicator, Kernel, RuntimeError, Scalar, Tensor, nccl};

/// Work to run as one CUDA graph, written down in an order that is correct one operation at a time.
///
/// [`Gpu::compile`](crate::Gpu::compile) finds which operations really need that order, from what each
/// reads and writes, and leaves CUDA free to run the others at once.
///
/// An operation works on [`Value`]s: tensors that exist already ([`tensor`](Self::tensor)), or
/// workspace the step only needs while it runs ([`workspace`](Self::workspace)), which shares memory
/// where that costs no waiting. Tensors that are others each time are its arguments
/// ([`argument`](Self::argument)).
///
/// ```no_run
/// use rime_runtime::{BufferDType, Gpu, Kernel, RuntimeError, Scalar, Step, Stream, Tensor};
///
/// # fn run(gpu: &Gpu, stream: &mut Stream, norm: &Kernel, gemm: &Kernel, x: &Tensor, w: &Tensor, y: &Tensor)
/// # -> Result<(), RuntimeError> {
/// let mut step = Step::new();
/// let (x, w, y) = (step.tensor(x), step.tensor(w), step.tensor(y));
/// let normed = step.workspace(BufferDType::Bf16, &[128, 1024])?;
/// let scale = step.workspace(BufferDType::F32, &[128])?;
/// step.launch(norm, &[x], &[normed, scale], &[Scalar::F32(1e-6)])?;
/// step.launch(gemm, &[normed, w], &[y], &[])?;
/// let mut graph = gpu.compile(stream, step)?;
/// stream.replay(&mut graph)?;
/// # Ok(())
/// # }
/// ```
pub struct Step {
    pub(crate) slots: Vec<Slot>,
    /// What every collective writes, which keeps them in order: see [`rime_graph::Schedule`]. No memory.
    network: Option<usize>,
    /// The step's own operations, then those of each loop now being written, outermost first.
    frames: Vec<Frame>,
}

/// A tensor of a [`Step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    step: u64,
    slot: usize,
    /// What its memory is seen as.
    contract: BufferContract,
}

/// A buffer of a launch.
#[derive(Clone, Copy)]
pub(crate) struct Operand {
    pub(crate) slot: usize,
    pub(crate) contract: BufferContract,
}

/// Memory the step names.
pub(crate) struct Slot {
    pub(crate) bytes: u64,
    /// The least `bytes` could be: see [`rime_graph::Memory::Workspace`].
    pub(crate) least: u64,
    /// The tensor it is, or none where the plan places it.
    pub(crate) tensor: Option<Tensor>,
    /// What each run has to give for it, if it is an argument. They are numbered in the order of the slots.
    pub(crate) argument: Option<BufferContract>,
    /// The frame it lives in.
    pub(crate) frame: u64,
}

/// Operations that run in one graph: the step's, or one turn of a loop's.
pub(crate) struct Frame {
    /// No other frame has it, of this step or another.
    pub(crate) id: u64,
    pub(crate) nodes: Vec<Node>,
}

impl Frame {
    fn new() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        Self {
            id: MADE.fetch_add(1, Ordering::Relaxed),
            nodes: Vec::new(),
        }
    }
}

pub(crate) struct Node {
    /// What it does with each slot.
    pub(crate) accesses: Vec<Access>,
    pub(crate) action: Action,
}

pub(crate) enum Action {
    Launch {
        kernel: Kernel,
        certified: CertifiedLaunch,
        args: Vec<Operand>,
        rets: Vec<Operand>,
        /// The memory of each of its scratch parameters.
        scratch: Vec<ScratchView>,
    },
    /// Sets every byte of `slot`, or of the bytes `span` says, by the first and how many.
    Fill {
        slot: usize,
        byte: u8,
        span: Option<(u64, u64)>,
    },
    Copy {
        from: usize,
        to: usize,
    },
    /// Runs `body` again and again while `condition` is not zero, looking before each turn. An operation
    /// before it must set `condition`: CUDA's defaults hold for a graph's launch, not for each turn of a
    /// loop around this one.
    Loop {
        condition: usize,
        until: Until,
        /// Where the workspace of one turn is.
        workspace: usize,
        body: Frame,
    },
    Collective {
        among: Communicator,
        /// Which permutation of the ranks' schedule a [`Kind::Permute`] is turns out when that is written.
        kind: Kind,
        /// Whom each rank gets from, for a permutation: see [`rime_graph::Schedule::permutations`].
        from: Vec<usize>,
        pairs: Vec<Pair>,
    },
    /// Adds one to `counter`, and sets `condition` to whether it is still below `limit`.
    Count {
        condition: usize,
        counter: usize,
        limit: u32,
    },
    /// Sets `condition` to the word in `flag`.
    Test {
        condition: usize,
        flag: usize,
    },
}

/// How long a loop goes on.
#[derive(Clone, Copy)]
pub(crate) enum Until {
    Turns(u32),
    /// Until the word in this slot is zero.
    Zero(usize),
}

/// The buffers of a collective, as slots, with the element type and count to ask NCCL for.
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) element: i32,
    pub(crate) count: u64,
    /// What it is taken from, as the step sees it.
    pub(crate) shape: BufferContract,
}

/// The memory a launch's scratch parameter is: `span` bytes of a slot from byte `first`, which it writes or only reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScratchView {
    pub(crate) slot: usize,
    pub(crate) first: u64,
    pub(crate) span: u64,
    pub(crate) writes: bool,
}

impl ScratchView {
    /// Whether it shares bytes with `other`'s, where either writes them.
    fn collides(&self, other: &Self) -> bool {
        (self.writes || other.writes) && self.slot == other.slot
            && self.first < other.first + other.span && other.first < self.first + self.span
    }
}

/// What a launch does with the memory of its scratch `views`, each with whether it needs what is there: reads a slot
/// where a view does, and writes all of it where the views it writes from nothing cover it, which the views of a
/// composite's launches in turn do.
fn scratch_accesses(views: &[(ScratchView, bool)], slots: &[Slot]) -> Vec<Access> {
    let mut held: Vec<usize> = views.iter().map(|(view, _)| view.slot).collect();
    held.sort_unstable();
    held.dedup();
    let mut accesses = Vec::with_capacity(held.len());
    for slot in held {
        let of = || views.iter().filter(move |(view, _)| view.slot == slot);
        let reads = of().any(|(_, needs)| *needs);
        if !of().any(|(view, _)| view.writes) {
            accesses.extend(reads.then(|| read(slot)));
            continue;
        }
        let written = of().filter(|(view, needs)| view.writes && !needs);
        let mut whole: Vec<(u64, u64)> = written.map(|(view, _)| (view.first, view.first + view.span)).collect();
        whole.sort_unstable();
        let reached = whole.iter().try_fold(0, |end, &(first, last)| (first <= end).then_some(end.max(last)));
        let all = reached.is_some_and(|end| end >= slots[slot].bytes);
        accesses.push(Access { tensor: slot, kind: AccessKind::Write { reads, all } });
    }
    accesses
}

fn read(tensor: usize) -> Access {
    Access {
        tensor,
        kind: AccessKind::Read,
    }
}

fn write(tensor: usize) -> Access {
    Access {
        tensor,
        kind: AccessKind::Write {
            reads: false,
            all: true,
        },
    }
}

fn update(tensor: usize) -> Access {
    Access {
        tensor,
        kind: AccessKind::Write {
            reads: true,
            all: true,
        },
    }
}

impl Default for Step {
    fn default() -> Self {
        Self::new()
    }
}

impl Step {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            network: None,
            frames: vec![Frame::new()],
        }
    }

    /// The step's own frame outlives every loop's, so its id is the step's.
    fn id(&self) -> u64 {
        self.frames[0].id
    }

    /// `tensor`, for operations to read and write. The graph holds it.
    pub fn tensor(&mut self, tensor: &Tensor) -> Value {
        let bytes = tensor.storage().len_bytes() as u64;
        self.slots.push(Slot {
            bytes,
            least: bytes,
            tensor: Some(tensor.clone()),
            argument: None,
            // Usable everywhere, loops included.
            frame: self.id(),
        });
        self.last_value(tensor.contract())
    }

    /// A tensor that is named each time the step runs, in [`Stream::replay_with`](crate::Stream::replay_with), which
    /// takes them in the order of these calls.
    ///
    /// Loops can use one, but none can be added in a loop. Neither a collective nor the flag of
    /// [`repeat_while`](Self::repeat_while) can be one: copy it to workspace for them.
    pub fn argument(&mut self, dtype: BufferDType, dims: &[u64]) -> Result<Value, RuntimeError> {
        if self.frames.len() > 1 {
            return Err(RuntimeError::ArgumentOfLoop);
        }
        let (contract, bytes) = contract(dtype, dims)?;
        self.slots.push(Slot {
            bytes: bytes as u64,
            least: bytes as u64,
            tensor: None,
            argument: Some(contract),
            frame: self.id(),
        });
        Ok(self.last_value(contract))
    }

    /// The memory of `value` as a `dtype` array of `dims`, which must be exactly its size and aligned to `dtype`. An
    /// argument's is looked at once it is given.
    pub fn view(
        &self,
        value: Value,
        dtype: BufferDType,
        dims: &[u64],
    ) -> Result<Value, RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        let (contract, expected) = contract(dtype, dims)?;
        let slot = &self.slots[slots[0]];
        let got = slot.bytes as usize;
        if got != expected {
            return Err(RuntimeError::Bytes {
                dtype,
                dims: dims.to_vec(),
                expected,
                got,
            });
        }
        // Workspace is aligned to any type.
        if let Some(tensor) = &slot.tensor {
            let address = tensor.storage().cu_deviceptr();
            if !address.is_multiple_of(dtype.element_bytes()) {
                return Err(RuntimeError::Misaligned { dtype, address });
            }
        }
        Ok(Value { contract, ..value })
    }

    /// A tensor only the step sees. All of it must be written before anything reads it, and a loop that
    /// may take no turns does not count as writing it. One made while a loop is being written lasts one
    /// turn of it.
    pub fn workspace(&mut self, dtype: BufferDType, dims: &[u64]) -> Result<Value, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        self.place(bytes as u64);
        Ok(self.last_value(contract))
    }

    /// Launches `kernel` as [`Kernel::launch`] does.
    pub fn launch(
        &mut self,
        kernel: &Kernel,
        args: &[Value],
        rets: &[Value],
        scalars: &[Scalar],
    ) -> Result<(), RuntimeError> {
        self.launch_with_scratch(kernel, args, rets, &[], scalars)
    }

    /// Launches `kernel` as [`Self::launch`] does, its scratch parameters `scratch` in order: each the memory of a
    /// value from the byte it says on, which the kernel reads only where something before it wrote.
    pub fn launch_with_scratch(
        &mut self,
        kernel: &Kernel,
        args: &[Value],
        rets: &[Value],
        scratch: &[(Value, u64)],
        scalars: &[Scalar],
    ) -> Result<(), RuntimeError> {
        let (_, scratch_slots) = self.operands(&scratch.iter().map(|(value, _)| *value).collect::<Vec<_>>())?;
        let scratch: Vec<(usize, u64)> = scratch_slots.into_iter().zip(scratch.iter().map(|(_, offset)| *offset)).collect();
        let (arg_contracts, args) = self.operands(args)?;
        let (ret_contracts, rets) = self.operands(rets)?;
        let certified = kernel.certify(&arg_contracts, &ret_contracts, scalars)?;
        // Each scratch parameter's view lies in its memory, from a byte its ABI aligns.
        let specs = &kernel.abi().scratch_specs;
        if specs.len() != scratch.len() {
            return Err(RuntimeError::Buffers(format!("{} scratch views for a kernel of {}", scratch.len(), specs.len())));
        }
        let mut views: Vec<(ScratchView, bool)> = Vec::with_capacity(scratch.len());
        for (spec, &(slot, first)) in specs.iter().zip(&scratch) {
            let span = spec.eval_size_bytes(&arg_contracts, &ret_contracts, certified.grid());
            let span = span.map_err(RuntimeError::Buffers)?;
            let bytes = self.slots[slot].bytes;
            if !first.is_multiple_of(u64::from(spec.min_align)) || first.checked_add(span).is_none_or(|end| end > bytes) {
                let align = spec.min_align;
                return Err(RuntimeError::Buffers(format!(
                    "a scratch view of {span} bytes aligned to {align} from byte {first} of {bytes}"
                )));
            }
            let view = ScratchView { slot, first, span, writes: spec.writes_output };
            // Its memory is none of the launch's tensors', nor another view's that either writes.
            if args.contains(&slot) || rets.contains(&slot) || views.iter().any(|(other, _)| view.collides(other)) {
                return Err(RuntimeError::Buffers(format!(
                    "a scratch view of {span} bytes from byte {first} shares memory with another of the launch's buffers"
                )));
            }
            views.push((view, spec.needs_initialized));
        }
        let zeroed: Vec<usize> = kernel.zeroed().map(|index| rets[index]).collect();
        for &slot in &zeroed {
            self.push(vec![write(slot)], Action::Fill { slot, byte: 0, span: None });
        }
        let results = rets.iter().map(|&slot| {
            // One the kernel adds into, or that is also an argument, holds something it reads.
            if zeroed.contains(&slot) || args.contains(&slot) {
                update(slot)
            } else {
                write(slot)
            }
        });
        let inputs = args
            .iter()
            .filter(|slot| !rets.contains(slot))
            .map(|&slot| read(slot));
        let accesses = inputs.chain(results).chain(scratch_accesses(&views, &self.slots)).collect();
        let kernel = kernel.clone();
        let operands = |slots: Vec<usize>, contracts: Vec<BufferContract>| -> Vec<Operand> {
            let pairs = slots.into_iter().zip(contracts);
            pairs
                .map(|(slot, contract)| Operand { slot, contract })
                .collect()
        };
        self.push(
            accesses,
            Action::Launch {
                kernel,
                certified,
                args: operands(args, arg_contracts),
                rets: operands(rets, ret_contracts),
                scratch: views.into_iter().map(|(view, _)| view).collect(),
            },
        );
        Ok(())
    }

    /// Fills `bytes` bytes of `value` from its byte `offset` on with zeros, as a kernel that adds into part of its
    /// scratch may need.
    pub fn zero_part(&mut self, value: Value, offset: u64, bytes: u64) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        let whole = self.slots[slots[0]].bytes;
        if offset.checked_add(bytes).is_none_or(|end| end > whole) {
            return Err(RuntimeError::Buffers(format!("{bytes} bytes from byte {offset} of {whole}")));
        }
        // All of it is written; a part, which holds what nothing wrote around it, is not.
        let access = Access { tensor: slots[0], kind: AccessKind::Write { reads: false, all: offset == 0 && bytes == whole } };
        self.push(vec![access], Action::Fill { slot: slots[0], byte: 0, span: Some((offset, bytes)) });
        Ok(())
    }

    /// Fills `value` with zeros, as a kernel that adds into one of its arguments may need.
    pub fn zero(&mut self, value: Value) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        self.push(
            vec![write(slots[0])],
            Action::Fill {
                slot: slots[0],
                byte: 0,
                span: None,
            },
        );
        Ok(())
    }

    /// Copies `from` over `to`, which must be of the same type and shape.
    pub fn copy(&mut self, from: Value, to: Value) -> Result<(), RuntimeError> {
        let (contracts, slots) = self.operands(&[from, to])?;
        if contracts[0] != contracts[1] {
            return Err(RuntimeError::Copy {
                from: contracts[0],
                to: contracts[1],
            });
        }
        let (from, to) = (slots[0], slots[1]);
        if from != to {
            self.push(vec![read(from), write(to)], Action::Copy { from, to });
        }
        Ok(())
    }

    /// Runs a collective among the ranks of `among`, from the first tensor of each pair to the second. All of
    /// them must run it, on tensors of the same types and sizes. Several pairs are run as one, which costs
    /// less than one after another.
    ///
    /// Of `n` ranks, an all-reduce keeps the number of elements, an all-gather makes `n` times as many, a
    /// reduce-scatter leaves an `n`th, and an all-to-all keeps them, in `n` parts. Only an all-reduce can have
    /// the same tensor as both.
    ///
    /// The collectives of a step run one at a time, in the order they are added, whichever ranks they are
    /// among: NCCL can hang otherwise. Other operations run beside them where nothing makes them wait.
    ///
    /// In a loop, the ranks must be of one machine: see [`RuntimeError::Loop`].
    pub fn collective(
        &mut self,
        among: &Communicator,
        kind: Kind,
        pairs: &[(Value, Value)],
    ) -> Result<(), RuntimeError> {
        if matches!(kind, Kind::Permute(_)) {
            let what = "a permutation says who gets from whom: see `Step::permute`";
            return Err(RuntimeError::Collective(what.into()));
        }
        self.exchange(among, kind, Vec::new(), pairs)
    }

    /// Has each rank of `among` get a tensor of another: the one at place `i` gets what the one at place `from[i]` has,
    /// which may be itself, or zeros where that is `None`. No rank gives to two.
    ///
    /// For each pair, a rank's first tensor is what it gives and the second where it gets the other's. All else is as
    /// for [`collective`](Self::collective): every rank of `among` must run it, those too that neither give nor get.
    pub fn permute(
        &mut self,
        among: &Communicator,
        from: &[Option<usize>],
        pairs: &[(Value, Value)],
    ) -> Result<(), RuntimeError> {
        let ranks = among.ranks().len();
        let mut givers: Vec<usize> = from.iter().copied().flatten().collect();
        givers.sort_unstable();
        let once = givers.windows(2).all(|pair| pair[0] != pair[1]);
        if from.len() != ranks || givers.last().is_some_and(|&last| last >= ranks) || !once {
            let what = format!("{from:?} does not say whom each of {ranks} ranks gets from");
            return Err(RuntimeError::Collective(what));
        }
        let places = from.iter().map(|from| from.unwrap_or(ranks)).collect();
        self.exchange(among, Kind::Permute(0), places, pairs)?;
        if from[among.own()].is_none() {
            for &(_, to) in pairs {
                self.zero(to)?;
            }
        }
        Ok(())
    }

    fn exchange(
        &mut self,
        among: &Communicator,
        kind: Kind,
        from: Vec<usize>,
        pairs: &[(Value, Value)],
    ) -> Result<(), RuntimeError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let ranks = among.ranks().len() as u64;
        let own = among.own();
        // A rank of a permutation may have nothing to give, or nothing to get.
        let gives = from.is_empty() || from.contains(&own);
        let gets = from.get(own).is_none_or(|&giver| giver < from.len());
        let mut accesses = Vec::new();
        let mut exchanged: Vec<Pair> = Vec::new();
        for &(given, got) in pairs {
            let (contracts, slots) = self.operands(&[given, got])?;
            let (from, to) = (slots[0], slots[1]);
            if self.is_argument(from) || self.is_argument(to) {
                // NCCL is given their addresses when the graph is made.
                return Err(RuntimeError::ArgumentIn("a tensor of a collective"));
            }
            let (element, count) = elements(kind, ranks, contracts[0], contracts[1])?;
            let in_place = from == to && matches!(kind, Kind::AllReduce(_));
            // Whether this rank uses them or not, so that all ranks refuse the same.
            let used = |slot| (exchanged.iter()).any(|pair| pair.from == slot || pair.to == slot);
            if used(from) || used(to) || (from == to && !in_place) {
                let what = "its tensors must all be different, but for an all-reduce's own two";
                return Err(RuntimeError::Collective(what.into()));
            }
            if in_place {
                accesses.push(update(to));
            } else {
                accesses.extend(gives.then(|| read(from)));
                accesses.extend(gets.then(|| write(to)));
            }
            exchanged.push(Pair {
                from,
                to,
                element,
                count,
                shape: contracts[0],
            });
        }
        let network = match self.network {
            Some(network) => network,
            None => {
                self.slots.push(Slot {
                    bytes: 0,
                    least: 0,
                    tensor: None,
                    argument: None,
                    frame: self.id(),
                });
                *self.network.insert(self.slots.len() - 1)
            }
        };
        accesses.push(write(network));
        let among = among.clone();
        self.push(
            accesses,
            Action::Collective {
                among,
                kind,
                from,
                pairs: exchanged,
            },
        );
        Ok(())
    }

    /// Runs what `body` adds `count` times over, without the host.
    pub fn repeat(
        &mut self,
        count: u32,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        if count == 0 {
            return Ok(());
        }
        let condition = self.place(0);
        let counter = self.place(size_of::<u32>() as u64);
        let advance = |step: &mut Self| {
            let action = Action::Count {
                condition,
                counter,
                limit: count,
            };
            step.push(vec![write(condition), update(counter)], action);
        };
        let start = |step: &mut Self| {
            // One below zero, so that the first count makes it no turns taken, and more to take.
            let action = Action::Fill {
                slot: counter,
                byte: 0xff,
                span: None,
            };
            step.push(vec![write(counter)], action);
            advance(step);
        };
        self.add_loop(condition, Until::Turns(count), start, body, advance)
    }

    /// Runs what `body` adds while `flag`, a `U32[1]`, is not zero, without the host. It is looked at
    /// before each turn, the first included, so `body` may run no times.
    pub fn repeat_while(
        &mut self,
        flag: Value,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let (contracts, slots) = self.operands(&[flag])?;
        let (word, _) = contract(BufferDType::U32, &[1])?;
        if contracts[0] != word {
            return Err(RuntimeError::Copy {
                from: contracts[0],
                to: word,
            });
        }
        let flag = slots[0];
        if self.is_argument(flag) {
            return Err(RuntimeError::ArgumentIn("the flag of a loop"));
        }
        let condition = self.place(0);
        let test = |step: &mut Self| {
            step.push(
                vec![read(flag), write(condition)],
                Action::Test { condition, flag },
            );
        };
        self.add_loop(condition, Until::Zero(flag), test, body, test)
    }

    /// Adds what `start` adds, then a loop of what `body` and `decide` add. `start` and `decide` set
    /// `condition`. Where `body` fails or panics, nothing is added.
    fn add_loop(
        &mut self,
        condition: usize,
        until: Until,
        start: impl FnOnce(&mut Self),
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
        decide: impl FnOnce(&mut Self),
    ) -> Result<(), RuntimeError> {
        let frame = Frame::new();
        let open = OpenLoop {
            frame: frame.id,
            depth: self.frames.len(),
            step: self,
        };
        open.step.frames.push(frame);
        body(open.step)?;
        // Not so where `body` has put another step in this one's place, or put this one back with a loop
        // inside this one still open.
        if open.step.frames.last().map(|last| last.id) != Some(open.frame) {
            return Err(RuntimeError::OutOfScope);
        }
        decide(open.step);
        let body = open
            .step
            .frames
            .pop()
            .expect("the loop is open until `open` is dropped");
        drop(open);
        // Its size is one turn's plan, which `Graph::compile` makes.
        let workspace = self.place(0);
        // A counted loop takes at least one turn.
        let runs = matches!(until, Until::Turns(_));
        let mut accesses = outside(&body, &self.slots, runs);
        accesses.push(write(workspace));
        start(self);
        self.push(
            accesses,
            Action::Loop {
                condition,
                until,
                workspace,
                body,
            },
        );
        Ok(())
    }

    /// The tensors, the one that stands for the network, and the operations, once no loop is being written.
    pub(crate) fn finish(self) -> Result<(Vec<Slot>, Option<usize>, Frame), RuntimeError> {
        let Self {
            slots,
            network,
            mut frames,
        } = self;
        match (frames.pop(), frames.is_empty()) {
            (Some(frame), true) => Ok((slots, network, frame)),
            _ => Err(RuntimeError::UnfinishedLoop),
        }
    }

    /// Memory of the innermost frame for the plan to place.
    fn place(&mut self, bytes: u64) -> usize {
        let frame = self.innermost().id;
        self.slots.push(Slot {
            bytes,
            least: bytes,
            tensor: None,
            argument: None,
            frame,
        });
        self.slots.len() - 1
    }

    fn last_value(&self, contract: BufferContract) -> Value {
        Value {
            step: self.id(),
            slot: self.slots.len() - 1,
            contract,
        }
    }

    fn is_argument(&self, slot: usize) -> bool {
        self.slots[slot].argument.is_some()
    }

    fn innermost(&mut self) -> &mut Frame {
        self.frames
            .last_mut()
            .expect("a step's own frame is never taken")
    }

    fn push(&mut self, accesses: Vec<Access>, action: Action) {
        self.innermost().nodes.push(Node { accesses, action });
    }

    /// The shapes and slots of `values`, each of which must be of this step and still in scope.
    fn operands(
        &self,
        values: &[Value],
    ) -> Result<(Vec<BufferContract>, Vec<usize>), RuntimeError> {
        let operand = |value: &Value| {
            let slot = self
                .slots
                .get(value.slot)
                .filter(|_| value.step == self.id());
            let open = |slot: &&Slot| self.frames.iter().any(|frame| frame.id == slot.frame);
            if slot.filter(open).is_none() {
                return Err(RuntimeError::OutOfScope);
            }
            Ok((value.contract, value.slot))
        };
        values.iter().map(operand).collect()
    }
}

/// A loop being written in `step`. Dropping this closes it, whether its body returned or panicked.
struct OpenLoop<'a> {
    step: &'a mut Step,
    /// Its frame, and how many are around it.
    frame: u64,
    depth: usize,
}

impl Drop for OpenLoop<'_> {
    fn drop(&mut self) {
        if self.step.frames.get(self.depth).map(|frame| frame.id) == Some(self.frame) {
            self.step.frames.truncate(self.depth);
        }
    }
}

/// What a loop does with the slots outside it, over all its turns.
///
/// It uses what a slot held before where a turn reads the slot before it has surely written all of it. One
/// that may take no turns (`runs` false) may write what a turn writes, but surely writes nothing.
fn outside(body: &Frame, slots: &[Slot], runs: bool) -> Vec<Access> {
    let mut found: Vec<Access> = Vec::new();
    for node in &body.nodes {
        for access in &node.accesses {
            if slots[access.tensor].frame == body.id && slots[access.tensor].tensor.is_none() {
                continue;
            }
            let Some(other) = found.iter_mut().find(|other| other.tensor == access.tensor) else {
                found.push(*access);
                continue;
            };
            if other.writes() || access.writes() {
                other.kind = AccessKind::Write {
                    reads: other.reads() || (access.reads() && !other.writes_all()),
                    all: other.writes_all() || access.writes_all(),
                };
            }
        }
    }
    if !runs {
        for access in &mut found {
            if let AccessKind::Write { all, .. } = &mut access.kind {
                *all = false;
            }
        }
    }
    found
}

/// The element type and count to ask NCCL for, to run `kind` among `ranks` ranks from one tensor to another.
fn elements(
    kind: Kind,
    ranks: u64,
    from: BufferContract,
    to: BufferContract,
) -> Result<(i32, u64), RuntimeError> {
    let size = |contract: BufferContract| -> u64 {
        contract.dims[..contract.rank as usize].iter().product()
    };
    let (dtype, had, got) = (from.dtype, size(from), size(to));
    let (fits, count) = match kind {
        Kind::AllReduce(_) | Kind::Permute(_) => (had == got, had),
        Kind::AllGather => (had.checked_mul(ranks) == Some(got), had),
        Kind::ReduceScatter(_) => (got.checked_mul(ranks) == Some(had), got),
        Kind::AllToAll => (had == got && had.is_multiple_of(ranks), had / ranks),
    };
    if dtype != to.dtype || !fits {
        let what = format!("{kind:?} among {ranks} ranks does not make {to:?} of {from:?}");
        return Err(RuntimeError::Collective(what));
    }
    match (nccl::element(dtype), kind) {
        (Some(element), _) => Ok((element, count)),
        // What is only moved can be moved as bytes, if each rank's part is whole bytes: some types have two
        // elements in one.
        (None, Kind::AllGather | Kind::AllToAll | Kind::Permute(_)) => {
            let part = contract(dtype, &[count]).map(|(_, bytes)| bytes as u64);
            let whole = if had < got { to } else { from };
            let ranks = if matches!(kind, Kind::Permute(_)) {
                1
            } else {
                ranks
            };
            part.ok()
                .filter(|part| part.checked_mul(ranks) == whole.checked_byte_len())
                .map(|part| (nccl::BYTE, part))
                .ok_or_else(|| {
                    let what = format!("{count} elements of {dtype:?} are not whole bytes");
                    RuntimeError::Collective(what)
                })
        }
        (None, _) => Err(RuntimeError::Collective(format!(
            "NCCL cannot reduce {dtype:?}"
        ))),
    }
}
