//! Kernels for whatever has none of its own: loops over the elements of tensors, with every operation on an element in
//! them, and passes that sort.

use rime_ptx::codegen::certify::EmitError;
pub use rime_ptx::codegen::loops::{
    BLOCK, Binary, Buffer, Compare, Fold, Index, Loops, LoopsError, MOST_BUFFERS, Node, Part, Pass, Phases, Sort, Store, Ty,
    Unary, has_binary, has_reduction, has_unary,
};
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;

use crate::XlaError;
use crate::compile::EmittedKernel;
use crate::plan::driver_ptx_supports_target;
use crate::stage4_bridge::device_facts;
use crate::wire::DeviceTarget;

/// Compiles `loops` for `target`, whose driver assembles it. Where it is too large for one kernel, that is
/// [`XlaError::UnsupportedLoops`].
pub fn compile_loops(loops: &Loops, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    emitted(rime_ptx::codegen::loops::emit_with_facts(loops, facts(target)?), &loops.inputs, &loops.outputs)
}

/// Compiles `phases` for `target`, as [`compile_loops`] does loops.
pub fn compile_phases(phases: &Phases, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    let [inputs, outputs] = phases.buffers();
    emitted(rime_ptx::codegen::loops::emit_phases_with_facts(phases, facts(target)?), &inputs, &outputs)
}

/// Compiles `sort` for `target`, as [`compile_loops`] does loops.
pub fn compile_sort(sort: &Sort, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    let [inputs, outputs] = sort.buffers().map_err(|why| refused(why.into()))?;
    emitted(rime_ptx::codegen::loops::emit_sort(sort, &facts(target)?), &inputs, &outputs)
}

/// The passes that leave the first `wanted` elements of a line of `length` in order, or somewhat more, where those at one
/// place take `bytes` bytes. None where `target` has not the memory to sort any of that size.
pub fn sort_passes(length: u64, wanted: u64, bytes: u64, target: &DeviceTarget) -> Result<Option<Vec<Pass>>, XlaError> {
    Ok(rime_ptx::codegen::loops::passes(length, wanted, bytes, &facts(target)?).ok())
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
