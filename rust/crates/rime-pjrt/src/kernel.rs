//! Kernels for the operations Rime has them for.

use rime_xla::compile::{EmittedKernel, compile_kernel_with_abi};
use rime_xla::plan::{PlanOutcome, plan_region};
use rime_xla::stage4_gemm::COMPOSITE_STAGE4_GEMM;
use rime_xla::wire::{AttrValue, CompileKernelRequest, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc};

use crate::Error;
use crate::number::Element;
use crate::program::{Composite, Dot, Node, Op, Program, Setting, Shape};

/// A kernel that computes one operation, with all a launch of it needs.
#[derive(Debug)]
pub struct Kernel {
    /// The composite it computes.
    pub name: String,
    pub code: EmittedKernel,
    /// Results that it adds into, each with the operand that holds what it adds to.
    pub updates: Vec<(usize, usize)>,
}

const fn dtype(element: Element) -> Option<Dtype> {
    Some(match element {
        Element::Bf16 => Dtype::Bf16,
        Element::F16 => Dtype::F16,
        Element::F32 => Dtype::F32,
        Element::F64 => Dtype::F64,
        Element::F8E4M3FN => Dtype::F8E4M3Fn,
        Element::F8E5M2 => Dtype::F8E5M2,
        Element::S32 => Dtype::S32,
        Element::U32 => Dtype::U32,
        Element::S64 => Dtype::S64,
        Element::U64 => Dtype::U64,
        Element::Pred => Dtype::Pred,
        Element::U8 => Dtype::U8,
        _ => return None,
    })
}

/// The layout every tensor here has: rows one after the other.
fn row_major(rank: usize) -> Vec<u32> {
    (0..rank as u32).rev().collect()
}

/// `shapes` as the kernel planner takes them; `None` where it has no such type.
fn tensors<'s>(shapes: impl Iterator<Item = &'s Shape>) -> Option<Vec<TensorDesc>> {
    let tensor = |shape: &Shape| {
        let (dims, minor_to_major) = (shape.dims.clone(), row_major(shape.dims.len()));
        dtype(shape.element).map(|dtype| TensorDesc { dtype, dims, minor_to_major })
    };
    shapes.map(tensor).collect()
}

/// A composite by its name, version and attributes.
type Wanted = (String, u32, Vec<(String, AttrValue)>);

/// The composite that `node` is, or that computes the same.
fn wanted(program: &Program, node: &Node) -> Option<Wanted> {
    match &node.op {
        Op::Composite(Composite { name, version, attrs, .. }) => {
            let attr = |(name, setting): &(String, Setting)| {
                let value = match setting.clone() {
                    Setting::Bool(val) => AttrValue::Bool(val),
                    Setting::Integer(val) => AttrValue::I64(val),
                    Setting::Float(val) => AttrValue::F64(val),
                    Setting::Text(val) => AttrValue::Str(val),
                    Setting::Integers(val) => AttrValue::I64List(val),
                };
                (name.clone(), value)
            };
            Some((name.clone(), *version, attrs.iter().map(attr).collect()))
        }
        Op::Dot(Dot { batch, contract }) => {
            let mut matrices = node.operands.iter().map(|value| &program.values[*value]);
            // The rows of the first by the columns of the second, or by its rows.
            let layout = match contract[..] {
                [(1, 0)] => "kn",
                [(1, 1)] => "nk",
                _ => return None,
            };
            let plain = batch.is_empty() && matrices.all(|shape| shape.element == Element::Bf16 && shape.dims.len() == 2);
            let attrs = vec![("b_layout".to_owned(), AttrValue::Str(layout.into()))];
            plain.then(|| (COMPOSITE_STAGE4_GEMM.into(), 1, attrs))
        }
        _ => None,
    }
}

/// What Rime has for an operation.
pub(crate) enum Found {
    Kernel(Box<Kernel>),
    /// No kernel, and why, where the operation is one Rime has kernels for.
    Nothing(Option<String>),
}

impl Kernel {
    /// The kernel for `node` on `target`, where Rime has one.
    pub(crate) fn for_node(
        program: &Program,
        node: &Node,
        target: &DeviceTarget,
    ) -> Result<Found, Error> {
        let Some((name, version, attrs)) = wanted(program, node) else {
            return Ok(Found::Nothing(None));
        };
        let shapes = |values: &[usize]| tensors(values.iter().map(|value| &program.values[*value]));
        let because = |why: &str| Ok(Found::Nothing(Some(format!("{name}, {why}"))));
        let (Some(operands), Some(results)) = (shapes(&node.operands), shapes(&node.results)) else {
            return because("of types no kernel takes");
        };
        let request = RegionPlanRequest {
            composite_name: name.clone(),
            composite_version: version,
            target: *target,
            operands: operands.clone(),
            results: results.clone(),
            attrs,
            has_inplace_accumulator: false,
        };
        let plan = match plan_region(&request).map_err(|why| Error::invalid(why.to_string()))? {
            PlanOutcome::Accepted(plan) => plan,
            PlanOutcome::Declined(why) => return because(&why),
        };
        let as_they_are = |layouts: &[Vec<u32>], tensors: &[TensorDesc]| {
            layouts.iter().zip(tensors).all(|(layout, tensor)| *layout == tensor.minor_to_major)
        };
        if !as_they_are(&plan.operand_layouts, &operands) || !as_they_are(&plan.result_layouts, &results) {
            return because("not stored by rows");
        }
        let updates = plan.output_aliases.iter();
        let updates = updates.map(|alias| (alias.result_index as usize, alias.operand_index as usize)).collect();
        let request = CompileKernelRequest {
            backend_config: plan.backend_config,
            target: *target,
            operands,
            results,
            output_aliases: plan.output_aliases,
            // The driver assembles kernels for the device it finds.
            ptxas_path: None,
            scratch_dir: None,
        };
        let compiled = compile_kernel_with_abi(&request).map_err(|why| Error::internal(format!("{name}: {why}")))?;
        Ok(match compiled.emitted {
            Some(code) => Found::Kernel(Box::new(Self { name, code, updates })),
            None => Found::Nothing(Some(format!("{name}, whose kernel has no ABI"))),
        })
    }
}
