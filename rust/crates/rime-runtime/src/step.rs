use std::sync::atomic::{AtomicU64, Ordering};

use rime_graph::{Access, AccessKind};
use rime_ptx::codegen::abi::CertifiedLaunch;
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::tensor::contract;
use crate::{Kernel, RuntimeError, Scalar, Tensor};

/// Work to run as one CUDA graph, written down in an order that is correct one operation at a time.
///
/// [`Gpu::compile`](crate::Gpu::compile) finds which operations really need that order, from what each
/// reads and writes, and leaves CUDA free to run the others at once.
///
/// An operation works on [`Value`]s: tensors that exist already ([`tensor`](Self::tensor)), or
/// workspace the step only needs while it runs ([`workspace`](Self::workspace)), which shares memory
/// where that costs no waiting.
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
    /// The step's own operations, then those of each loop now being written, outermost first.
    frames: Vec<Frame>,
}

/// A tensor of a [`Step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    step: u64,
    slot: usize,
}

/// Memory the step names.
pub(crate) struct Slot {
    /// Its type and shape, where an operation can be given it.
    pub(crate) contract: Option<BufferContract>,
    pub(crate) bytes: u64,
    /// The least `bytes` could be: see [`rime_graph::Memory::Workspace`].
    pub(crate) least: u64,
    /// The tensor it is, or none where the plan places it.
    pub(crate) tensor: Option<Tensor>,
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
        args: Vec<usize>,
        rets: Vec<usize>,
    },
    /// Sets every byte of `slot`.
    Fill {
        slot: usize,
        byte: u8,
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
        /// Where the workspace of one turn is.
        workspace: usize,
        body: Frame,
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
            contract: Some(tensor.contract()),
            bytes,
            least: bytes,
            tensor: Some(tensor.clone()),
            // Usable everywhere, loops included.
            frame: self.id(),
        });
        self.last_value()
    }

    /// A tensor only the step sees. All of it must be written before anything reads it, and a loop that
    /// may take no turns does not count as writing it. One made while a loop is being written lasts one
    /// turn of it.
    pub fn workspace(&mut self, dtype: BufferDType, dims: &[u64]) -> Result<Value, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        self.place(Some(contract), bytes as u64);
        Ok(self.last_value())
    }

    /// Launches `kernel` as [`Kernel::launch`] does.
    pub fn launch(
        &mut self,
        kernel: &Kernel,
        args: &[Value],
        rets: &[Value],
        scalars: &[Scalar],
    ) -> Result<(), RuntimeError> {
        let (arg_contracts, args) = self.operands(args)?;
        let (ret_contracts, rets) = self.operands(rets)?;
        let certified = kernel.certify(&arg_contracts, &ret_contracts, scalars)?;
        let zeroed: Vec<usize> = kernel.zeroed().map(|index| rets[index]).collect();
        for &slot in &zeroed {
            self.push(vec![write(slot)], Action::Fill { slot, byte: 0 });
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
        let accesses = inputs.chain(results).collect();
        let kernel = kernel.clone();
        self.push(
            accesses,
            Action::Launch {
                kernel,
                certified,
                args,
                rets,
            },
        );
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

    /// Runs what `body` adds `count` times over, without the host.
    pub fn repeat(
        &mut self,
        count: u32,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        if count == 0 {
            return Ok(());
        }
        let condition = self.place(None, 0);
        let counter = self.place(None, size_of::<u32>() as u64);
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
            };
            step.push(vec![write(counter)], action);
            advance(step);
        };
        self.add_loop(condition, true, start, body, advance)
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
        let condition = self.place(None, 0);
        let test = |step: &mut Self| {
            step.push(
                vec![read(flag), write(condition)],
                Action::Test { condition, flag },
            );
        };
        self.add_loop(condition, false, test, body, test)
    }

    /// Adds what `start` adds, then a loop of what `body` and `decide` add. `start` and `decide` set
    /// `condition`. `runs` says the loop takes at least one turn. Where `body` fails or panics, nothing is
    /// added.
    fn add_loop(
        &mut self,
        condition: usize,
        runs: bool,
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
        let workspace = self.place(None, 0);
        let mut accesses = outside(&body, &self.slots, runs);
        accesses.push(write(workspace));
        start(self);
        self.push(
            accesses,
            Action::Loop {
                condition,
                workspace,
                body,
            },
        );
        Ok(())
    }

    /// The operations, once no loop is being written.
    pub(crate) fn finish(self) -> Result<(Vec<Slot>, Frame), RuntimeError> {
        let Self {
            slots, mut frames, ..
        } = self;
        match (frames.pop(), frames.is_empty()) {
            (Some(frame), true) => Ok((slots, frame)),
            _ => Err(RuntimeError::UnfinishedLoop),
        }
    }

    /// Memory of the innermost frame for the plan to place.
    fn place(&mut self, contract: Option<BufferContract>, bytes: u64) -> usize {
        let frame = self.innermost().id;
        self.slots.push(Slot {
            contract,
            bytes,
            least: bytes,
            tensor: None,
            frame,
        });
        self.slots.len() - 1
    }

    fn last_value(&self) -> Value {
        Value {
            step: self.id(),
            slot: self.slots.len() - 1,
        }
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
            let contract = slot.filter(open).and_then(|slot| slot.contract);
            contract
                .map(|contract| (contract, value.slot))
                .ok_or(RuntimeError::OutOfScope)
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
