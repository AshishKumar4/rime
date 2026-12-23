//! A GEMM's element program (`codegen::hooks`) as its kernels take it (`#![forbid(unsafe_code)]`): its side
//! operands among the kernel's arguments and its further outputs among its results, each a formal buffer over
//! the product's extents, their addresses loaded once, and the program run at each element the epilogue
//! holds, its first output the element the kernel stores as its own output, every further one stored here.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, ScalarParamRule, dtype_bit,
};
use crate::codegen::hooks::emit::{Site, defect, emit};
use crate::codegen::hooks::{Dtype, Extent, Program};
use crate::codegen::ir::{PtxParam, PtxParamKind, PtxType};

/// A kernel's parameters and formal buffers as its builder lays them, which `Hooked::declare` extends.
pub struct Declared<'a> {
    pub params: &'a mut Vec<PtxParam>,
    pub param_roles: &'a mut Vec<FormalParamRole>,
    pub scalar_rules: &'a mut Vec<ScalarParamRule>,
    pub arg_specs: &'a mut Vec<FormalBufferSpec>,
    pub ret_specs: &'a mut Vec<FormalBufferSpec>,
}

/// Where a GEMM's extents lie among its own buffers: its output's rows and columns (`hooks::Extent`), its
/// groups' count as a constraint (a grouped product's, `offsets[G + 1]`'s; `AnyPos` for a dense one).
#[derive(Debug, Clone, Copy)]
pub struct Extents {
    pub rows: Extent,
    pub cols: Extent,
    pub groups: DimConstraint,
}

/// The registers a GEMM epilogue holds at an element: its row and column, its group's where grouped, and
/// the extents the program's sides are laid over (`.u32` registers or immediates).
#[derive(Debug, Clone, Copy)]
pub struct Element<'a> {
    pub row: &'a str,
    pub col: &'a str,
    pub group: Option<&'a str>,
    pub rows: &'a str,
    pub cols: &'a str,
}

/// A GEMM's element program and the names its kernel gives its sides' and further outputs' addresses.
#[derive(Debug, Clone)]
pub struct Hooked<'a> {
    pub program: &'a Program,
}

const SIDE: &str = "%hks";
const OUTPUT: &str = "%hko";

impl<'a> Hooked<'a> {
    pub fn new(program: &'a Program) -> Self {
        Self { program }
    }

    /// The program's sides as the kernel's next arguments (`p_hook_s{i}`) and its outputs past the first as
    /// its next results (`p_hook_o{j}`), each over `extents` (`Program::side_specs`; an output the product's
    /// shape, of its own type).
    pub fn declare(&self, declared: &mut Declared<'_>, extents: Extents) {
        for (side, spec) in self
            .program
            .side_specs(extents.rows, extents.cols, extents.groups)
            .into_iter()
            .enumerate()
        {
            declared.params.push(PtxParam {
                name: format!("p_hook_s{side}"),
                kind: PtxParamKind::Scalar(PtxType::U64),
            });
            declared
                .param_roles
                .push(FormalParamRole::DeviceArg(declared.arg_specs.len() as u8));
            declared.arg_specs.push(spec);
            declared.scalar_rules.push(ScalarParamRule::Any);
        }
        let (rows, cols) = (extents.rows, extents.cols);
        for (output, made) in self.program.outputs().iter().enumerate().skip(1) {
            declared.params.push(PtxParam {
                name: format!("p_hook_o{output}"),
                kind: PtxParamKind::Scalar(PtxType::U64),
            });
            declared
                .param_roles
                .push(FormalParamRole::DeviceRet(declared.ret_specs.len() as u8));
            let mut dims = [DimConstraint::AnyPos; 5];
            dims[0] = rows.whole();
            dims[1] = cols.whole();
            declared.ret_specs.push(FormalBufferSpec {
                dtype_mask: dtype_bit(made.dtype.buffer()),
                rank: Some(2),
                dims,
                same_dtype_as_arg: None,
            });
            declared.scalar_rules.push(ScalarParamRule::Any);
        }
    }

    /// Each side's and further output's address, loaded once where the kernel loads its own.
    pub fn loads(&self, body: &mut Vec<String>) {
        for side in 0..self.program.sides().len() {
            body.push(format!("ld.param.u64 {SIDE}{side}, [p_hook_s{side}];"));
            body.push(format!("cvta.to.global.u64 {SIDE}{side}, {SIDE}{side};"));
        }
        for output in 1..self.program.outputs().len() {
            body.push(format!(
                "ld.param.u64 {OUTPUT}{output}, [p_hook_o{output}];"
            ));
            body.push(format!(
                "cvta.to.global.u64 {OUTPUT}{output}, {OUTPUT}{output};"
            ));
        }
    }

    /// The program at `element`, its lanes the accumulators `lanes` (one, or a gated pair's two): every
    /// output past the first stored at the element (rows `element.cols` apart), the first's FP32 register
    /// returned for the kernel's own store. A program the element cannot run is the kernel's defect.
    pub fn element(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
    ) -> String {
        let sides: Vec<String> = (0..self.program.sides().len())
            .map(|side| format!("{SIDE}{side}"))
            .collect();
        let sides: Vec<&str> = sides.iter().map(String::as_str).collect();
        let site = Site {
            lanes,
            row: element.row,
            col: element.col,
            group: element.group,
            rows: element.rows,
            cols: element.cols,
            sides: &sides,
            accurate,
        };
        let outputs = match emit(body, self.program, &site) {
            Ok(outputs) => outputs,
            Err(error) => {
                defect(body, &error.to_string());
                return lanes
                    .first()
                    .map_or_else(String::new, |lane| (*lane).to_string());
            }
        };
        for (output, made) in self.program.outputs().iter().enumerate().skip(1) {
            store(
                body,
                &outputs[output],
                made.dtype,
                &format!("{OUTPUT}{output}"),
                element,
            );
        }
        outputs[0].clone()
    }
}

/// `value` stored as `dtype` at `element`'s place in a `[rows, cols]` buffer at `base`.
fn store(body: &mut Vec<String>, value: &str, dtype: Dtype, base: &str, element: Element<'_>) {
    body.push(format!("mov.u32 %hkr0, {};", element.cols));
    body.push(format!(
        "mad.lo.u32 %hkr0, {}, %hkr0, {};",
        element.row, element.col
    ));
    body.push(format!("mul.wide.u32 %hkd0, %hkr0, {};", dtype.bytes()));
    body.push(format!("add.u64 %hkd0, %hkd0, {base};"));
    match dtype {
        Dtype::F32 | Dtype::Pred => body.push(format!("st.global.f32 [%hkd0], {value};")),
        Dtype::Bf16 => {
            body.push(format!("cvt.rn.bf16.f32 %hkh0, {value};"));
            body.push("st.global.b16 [%hkd0], %hkh0;".into());
        }
        Dtype::F16 => {
            body.push(format!("cvt.rn.f16.f32 %hkh0, {value};"));
            body.push("st.global.b16 [%hkd0], %hkh0;".into());
        }
        Dtype::F8E4M3 | Dtype::F8E5M2 => {
            let pair = if dtype == Dtype::F8E4M3 {
                "e4m3x2"
            } else {
                "e5m2x2"
            };
            body.push(format!(
                "cvt.rn.satfinite.{pair}.f32 %hkh0, 0f00000000, {value};"
            ));
            body.push("cvt.u32.u16 %hkr3, %hkh0;".into());
            body.push("st.global.u8 [%hkd0], %hkr3;".into());
        }
    }
}
