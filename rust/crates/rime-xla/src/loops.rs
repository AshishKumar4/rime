//! Kernels for whatever has none of its own: loops over the elements of tensors, with every operation on an element in
//! them, and passes that sort.

use rime_ptx::codegen::certify::EmitError;
pub use rime_ptx::codegen::loops::{
    BLOCK, Binary, Buffer, Compare, Fold, Index, Loops, LoopsError, LoopsTiledLowerer, Node, Part, Pass, Phases,
    Sort, Store, Ty, Unary, has_binary, has_reduction, has_unary, loops_to_tiled_program, parameterize_loops,
    parameterize_phases, tiled_program_to_loops,
};
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::loops::{DynamicWorkGate, LinearDim0Gate, LoopsLaunch, Parallelism};
use rime_schedule::dynamic_work::ResultExtent;

use crate::XlaError;
use crate::compile::EmittedKernel;
use crate::plan::driver_ptx_supports_target;
use crate::stage4_bridge::device_facts;
use crate::wire::DeviceTarget;

/// One device's resolved hardware and memory issue model, shared from
/// partitioned loop fusion through emission.
pub struct LoopTarget {
    facts: NvidiaTargetFacts,
    parallel: Parallelism,
}

impl LoopTarget {
    pub fn new(device: &DeviceTarget, sku: Option<&str>) -> Result<Self, XlaError> {
        let facts = facts(device)?;
        let cache = (device.l2_bytes > 0).then_some(device.l2_bytes);
        let parallel = Parallelism::for_device(&facts, sku, cache)
            .map_err(|why| refused(LoopsError::Target(why).into()))?;
        Ok(Self { facts, parallel })
    }

    pub fn parallelism(&self) -> Parallelism { self.parallel }

    pub fn loops(&self, loops: &Loops) -> Result<EmittedKernel, XlaError> {
        self.emit(loops, LoopsLaunch::default())
    }

    /// PJRT binds one table word directly. Its users observe only the
    /// active prefix, including when the logical input is empty.
    pub fn bounded(&self, loops: &Loops, projection: Option<LinearDim0Gate>) -> Result<EmittedKernel, XlaError> {
        let launch = LoopsLaunch {
            dynamic_work: Some(DynamicWorkGate::Bound { projection, results: ResultExtent::Active }),
            uses_pdl: rime_ptx::codegen::abi::target_supports_pdl(self.facts.target_sm),
        };
        self.emit(loops, launch)
    }

    fn emit(&self, loops: &Loops, launch: LoopsLaunch) -> Result<EmittedKernel, XlaError> {
        let tiled = loops_to_tiled_program(loops, &self.facts)
            .map_err(|why| XlaError::Verification(format!("Stage 6 TiledProgram lift failed: {why}")))?;
        let kernel = match tiled.as_ref().and_then(|program| {
            LoopsTiledLowerer::emit_planned_tiled_with_launch(program, self.facts, self.parallel, launch).transpose()
        }) {
            Some(kernel) => kernel,
            None => rime_ptx::codegen::loops::emit_planned_with_launch(loops, self.facts, self.parallel, launch),
        };
        let mut code = emitted(kernel, &loops.inputs, &loops.outputs)?;
        if let Some(DynamicWorkGate::Bound { .. }) = launch.dynamic_work {
            code.operands.push(code.args.len() as u32);
            code.args.push(rime_ptx::codegen::tma::BufferContract {
                dtype: rime_ptx::codegen::tma::BufferDType::U32,
                rank: 1, dims: [1, 0, 0, 0, 0],
            });
        }
        Ok(code)
    }

    pub fn phases(&self, phases: &Phases) -> Result<EmittedKernel, XlaError> {
        let [inputs, outputs] = phases.buffers();
        emitted(rime_ptx::codegen::loops::emit_phases_planned(phases, self.facts, self.parallel), &inputs, &outputs)
    }

    pub fn sort(&self, sort: &Sort) -> Result<EmittedKernel, XlaError> {
        let [inputs, outputs] = sort.buffers().map_err(|why| refused(why.into()))?;
        emitted(rime_ptx::codegen::loops::emit_sort(sort, &self.facts), &inputs, &outputs)
    }

    fn representative(device: &DeviceTarget) -> Result<Self, XlaError> {
        Self::new(device, device.to_target_sm().and_then(rime_facts::quote::sku_of))
    }
}

/// Compiles `loops` for `target`, whose driver assembles it. Where it is too large for one kernel, that is
/// [`XlaError::UnsupportedLoops`].
pub fn compile_loops(loops: &Loops, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    LoopTarget::representative(target)?.loops(loops)
}

/// Compiles `phases` for `target`, as [`compile_loops`] does loops.
pub fn compile_phases(phases: &Phases, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    LoopTarget::representative(target)?.phases(phases)
}

/// Compiles `sort` for `target`, as [`compile_loops`] does loops.
pub fn compile_sort(sort: &Sort, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    LoopTarget::representative(target)?.sort(sort)
}

/// The passes that leave the first `wanted` elements of a line of `length` in order, or somewhat more, where those at one
/// place take `bytes` bytes. None where `target` has not the memory to sort any of that size.
pub fn sort_passes(length: u64, wanted: u64, bytes: u64, target: &DeviceTarget) -> Result<Option<Vec<Pass>>, XlaError> {
    Ok(rime_ptx::codegen::loops::passes(length, wanted, bytes, &facts(target)?).ok())
}

/// Comparator-aware pass planning sharing `rime-ptx`'s radix-key recognition: allows eligible
/// single-key `<= 32`-bit sorts to take zero-SMEM passes even when wide payloads exceed legacy
/// shared-memory tiles, while keeping non-radix comparators conservative.
pub fn sort_passes_for(
    length: u64,
    wanted: u64,
    of: &[Ty],
    before: &Loops,
    target: &DeviceTarget,
) -> Result<Option<Vec<Pass>>, XlaError> {
    Ok(rime_ptx::codegen::loops::passes_for(length, wanted, of, before, &facts(target)?).ok())
}

/// Hardware facts for planning and emitting loops on this particular device.
pub fn facts(target: &DeviceTarget) -> Result<NvidiaTargetFacts, XlaError> {
    let known = target.to_target_sm();
    let known = known.filter(|sm| driver_ptx_supports_target(*sm, target.driver_ptx_major, target.driver_ptx_minor));
    let sm = known.ok_or_else(|| XlaError::Verification(format!("no kernel can be compiled for {target:?}")))?;
    device_facts(sm, target.smem_per_block_optin, target.sm_count).map_err(XlaError::Verification)
}

fn refused(why: EmitError<LoopsError>) -> XlaError {
    match why {
        EmitError::Plan(why @ (LoopsError::TooLarge | LoopsError::Target(_))) => XlaError::UnsupportedLoops(why),
        why => XlaError::Verification(format!("{why:?}")),
    }
}

fn emitted(
    kernel: Result<GeneratedKernel, EmitError<LoopsError>>,
    inputs: &[Buffer],
    outputs: &[Buffer],
) -> Result<EmittedKernel, XlaError> {
    let kernel = kernel.map_err(refused)?;
    let contracts = |buffers: &[Buffer]| buffers.iter().map(Buffer::contract).collect();
    let all = |buffers: &[Buffer]| (0..buffers.len() as u32).collect();
    Ok(EmittedKernel {
        kernel,
        args: contracts(inputs),
        rets: contracts(outputs),
        scalars: Vec::new(),
        operands: all(inputs),
        results: all(outputs),
        scratch: Vec::new(),
        zeroed_scratch: Vec::new(),
    })
}
