//! PyO3 bindings for Rime's element programs (`rime_ptx::codegen::hooks`): the one `Builder` a caller's traced
//! hook and Stage 5's HLO alike build a program through, each value it makes an index, the finished program its
//! canonical text (`Program::canonical`), which a GEMM composite's `hook`/`prologue_a`/`prologue_b` attribute
//! carries.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use rime_ptx::codegen::block_scales;
use rime_ptx::codegen::gemm::{Packing, Plane};
use rime_ptx::codegen::hooks::{
    Axis, Binary, Bits, Builder, Compare, Convert, Coordinate, Dtype, HookError, Index, Kind,
    Logic, Node, Program, Unary, Value,
};
use rime_ptx::codegen::rows::{RowChainOp, parse_row_chain_ops};

use crate::errors::val_err;

pyo3::create_exception!(_rime, HookRefused, PyValueError);

fn hook_err(error: HookError) -> PyErr {
    HookRefused::new_err(error.to_string())
}

fn dtype(tag: &str) -> PyResult<Dtype> {
    Dtype::parse(tag).map_err(|_| val_err(format!("unknown hook dtype {tag:?}")))
}

/// A side operand's dtype and layout as `side` and `declare` name them.
fn laid(dtype_tag: &str, group: bool, row: &str, col: &str) -> PyResult<(Dtype, Index)> {
    let index = Index {
        group,
        row: Axis::parse(row).map_err(hook_err)?,
        col: Axis::parse(col).map_err(hook_err)?,
    };
    Ok((dtype(dtype_tag)?, index))
}

/// Builds one element program; each method returns the index of the value it makes.
#[pyclass(name = "HookBuilder")]
struct HookBuilder {
    builder: Option<Builder>,
    values: Vec<Value>,
}

impl HookBuilder {
    fn building(&mut self) -> PyResult<&mut Builder> {
        self.builder
            .as_mut()
            .ok_or_else(|| val_err("a finished hook program builds no further"))
    }

    fn value(&self, at: usize) -> PyResult<Value> {
        self.values
            .get(at)
            .copied()
            .ok_or_else(|| hook_err(HookError::NoSuchValue))
    }

    fn made(&mut self, made: Result<Value, HookError>) -> PyResult<usize> {
        self.values.push(made.map_err(hook_err)?);
        Ok(self.values.len() - 1)
    }
}

#[pymethods]
impl HookBuilder {
    /// A program of `lanes` lanes (an epilogue's accumulators, an operand's element), those `unsigned` names
    /// unsigned values (a packed operand's codes), the rest FP32.
    #[new]
    #[pyo3(signature = (lanes, unsigned = Vec::new()))]
    fn new(lanes: u8, unsigned: Vec<u8>) -> PyResult<Self> {
        let mut kinds = vec![Kind::F32; usize::from(lanes)];
        for lane in unsigned {
            *kinds.get_mut(usize::from(lane)).ok_or_else(|| hook_err(HookError::NoSuchLane))? = Kind::U32;
        }
        Ok(Self {
            builder: Some(Builder::with_lanes(&kinds).map_err(hook_err)?),
            values: Vec::new(),
        })
    }

    fn lane(&mut self, lane: u8) -> PyResult<usize> {
        let made = self.building()?.lane(lane);
        self.made(made)
    }

    /// A side operand of `dtype`, by the group where `group`, its rows and columns spanned as `row` and `col`
    /// say (`-` broadcast, `*` each, `/span` a block's, `%period` a period's, `@span.at.count` the `at`-th of
    /// each block's `count` values).
    fn side(&mut self, dtype_tag: &str, group: bool, row: &str, col: &str) -> PyResult<usize> {
        let (dtype, index) = laid(dtype_tag, group, row, col)?;
        let made = self.building()?.side(dtype, index);
        self.made(made)
    }

    /// A side operand held whole declared as `side` lays it (one axis `#*/count` or `+*/count`, every slot or
    /// part of its `count` entries), read entry by entry (`entry`): its place among the program's sides.
    fn declare(&mut self, dtype_tag: &str, group: bool, row: &str, col: &str) -> PyResult<u8> {
        let (dtype, index) = laid(dtype_tag, group, row, col)?;
        self.building()?.declare(dtype, index).map_err(hook_err)
    }

    /// Entry `at` of the side held whole `declare` made `side`, at the element.
    fn entry(&mut self, side: u8, at: u16) -> PyResult<usize> {
        let made = self.building()?.entry(side, at);
        self.made(made)
    }

    /// The element's `"row"`, `"col"` or `"group"`, an FP32 value, or an unsigned one where `unsigned`.
    #[pyo3(signature = (name, unsigned = false))]
    fn coordinate(&mut self, name: &str, unsigned: bool) -> PyResult<usize> {
        let coordinate = match name {
            "row" => Coordinate::Row,
            "col" => Coordinate::Col,
            "group" => Coordinate::Group,
            other => return Err(val_err(format!("unknown hook coordinate {other:?}"))),
        };
        let builder = self.building()?;
        let made = if unsigned { builder.index(coordinate) } else { builder.coordinate(coordinate) };
        self.made(made)
    }

    fn constant(&mut self, value: f32) -> PyResult<usize> {
        let made = self.building()?.constant(value);
        self.made(made)
    }

    /// An unsigned constant.
    fn integer(&mut self, value: u32) -> PyResult<usize> {
        let made = self.building()?.integer(value);
        self.made(made)
    }

    /// A conversion (`to_f32`, `to_u32`, `from_bits`, `to_bits`) of one value.
    fn convert(&mut self, op: &str, a: usize) -> PyResult<usize> {
        let op = Convert::named(op).ok_or_else(|| val_err(format!("unknown hook conversion {op:?}")))?;
        let a = self.value(a)?;
        let made = self.building()?.convert(op, a);
        self.made(made)
    }

    fn unary(&mut self, op: &str, a: usize) -> PyResult<usize> {
        let op = Unary::named(op).ok_or_else(|| val_err(format!("unknown hook unary {op:?}")))?;
        let a = self.value(a)?;
        let made = self.building()?.unary(op, a);
        self.made(made)
    }

    /// A binary operation (`add` ... `max`), an unsigned one (`band` ... `imul`), a comparison (`lt` ... `ne`,
    /// a predicate) or a logic one (`and`, `or`) of two values, by the name its canonical text gives it.
    fn binary(&mut self, op: &str, a: usize, b: usize) -> PyResult<usize> {
        let (a, b) = (self.value(a)?, self.value(b)?);
        let builder = self.building()?;
        let made = if let Some(op) = Binary::named(op) {
            builder.binary(op, a, b)
        } else if let Some(op) = Bits::named(op) {
            builder.bits(op, a, b)
        } else if let Some(op) = Compare::named(op) {
            builder.compare(op, a, b)
        } else if let Some(op) = Logic::named(op) {
            builder.logic(op, a, b)
        } else {
            return Err(val_err(format!("unknown hook binary {op:?}")));
        };
        self.made(made)
    }

    fn not_(&mut self, a: usize) -> PyResult<usize> {
        let a = self.value(a)?;
        let made = self.building()?.not(a);
        self.made(made)
    }

    fn select(&mut self, predicate: usize, a: usize, b: usize) -> PyResult<usize> {
        let (predicate, a, b) = (self.value(predicate)?, self.value(a)?, self.value(b)?);
        let made = self.building()?.select(predicate, a, b);
        self.made(made)
    }

    /// `a` rounded to `dtype` and widened back.
    fn round(&mut self, dtype_tag: &str, a: usize) -> PyResult<usize> {
        let (dtype, a) = (dtype(dtype_tag)?, self.value(a)?);
        let made = self.building()?.round(dtype, a);
        self.made(made)
    }

    /// `a` as the program's next output, stored as `dtype`.
    fn output(&mut self, a: usize, dtype_tag: &str) -> PyResult<()> {
        let (dtype, a) = (dtype(dtype_tag)?, self.value(a)?);
        self.building()?.output(a, dtype).map_err(hook_err)
    }

    /// `a` summed over each run of `span` columns of a row as the program's next output, in FP32 at `[col / span,
    /// row]` (`hooks::Output::summed`).
    fn output_summed(&mut self, a: usize, span: u16) -> PyResult<()> {
        let a = self.value(a)?;
        self.building()?.output_summed(a, span).map_err(hook_err)
    }

    /// The finished program's canonical text.
    fn finish(&mut self) -> PyResult<String> {
        let builder = self
            .builder
            .take()
            .ok_or_else(|| val_err("a hook program is finished once"))?;
        Ok(builder.finish().map_err(hook_err)?.canonical())
    }
}

type HookAxisTuple = (&'static str, u16, u16, u16);

fn axis_tuple(axis: Axis) -> HookAxisTuple {
    match axis {
        Axis::Broadcast => ("broadcast", 0, 0, 0),
        Axis::Block(span) => ("block", span, 0, 0),
        Axis::Periodic(period) => ("periodic", period, 0, 0),
        Axis::Member { span, at, count } => ("member", span, at, count),
        Axis::Slot { at, count } => ("slot", 0, at, count),
        Axis::Part { at, count } => ("part", 0, at, count),
        Axis::Slots(count) => ("slots", 0, 0, count),
        Axis::Parts(count) => ("parts", 0, 0, count),
    }
}

/// Decodes a canonical Rime element program once into typed metadata (`lanes`, `unsigned`,
/// `sides`, `nodes`, `outputs`), eliminating duplicate text parsers in Python callers.
#[pyfunction]
fn hook_program_info<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let program = Program::parse(text).map_err(hook_err)?;
    let lanes = program.lanes();
    let unsigned: Vec<u32> = (0..lanes)
        .filter(|&lane| program.lane_kind(lane) == Kind::U32)
        .map(u32::from)
        .collect();
    let sides: Vec<(&'static str, bool, HookAxisTuple, HookAxisTuple)> =
        program
            .sides()
            .iter()
            .map(|side| {
                (
                    side.dtype.tag(),
                    side.index.group,
                    axis_tuple(side.index.row),
                    axis_tuple(side.index.col),
                )
            })
            .collect();
    let mut nodes: Vec<(&'static str, Py<PyTuple>, Option<&'static str>)> =
        Vec::with_capacity(program.nodes().len());
    for node in program.nodes() {
        let (op, args, tag): (&'static str, Vec<u64>, Option<&'static str>) = match *node {
            Node::Lane(lane) => ("lane", vec![u64::from(lane)], None),
            Node::Side(side) => ("side", vec![u64::from(side)], None),
            Node::Entry(side, at) => ("entry", vec![u64::from(side), u64::from(at)], None),
            Node::Coordinate(coord) => ("coord", Vec::new(), Some(coord.tag())),
            Node::Index(coord) => ("at", Vec::new(), Some(coord.tag())),
            Node::Constant(bits) => ("const", vec![u64::from(bits)], None),
            Node::Integer(value) => ("int", vec![u64::from(value)], None),
            Node::Bits(op, a, b) => (op.tag(), vec![a.index() as u64, b.index() as u64], None),
            Node::Convert(op, a) => (op.tag(), vec![a.index() as u64], None),
            Node::Unary(op, a) => (op.tag(), vec![a.index() as u64], None),
            Node::Binary(op, a, b) => (op.tag(), vec![a.index() as u64, b.index() as u64], None),
            Node::Compare(op, a, b) => (op.tag(), vec![a.index() as u64, b.index() as u64], None),
            Node::Logic(op, a, b) => (op.tag(), vec![a.index() as u64, b.index() as u64], None),
            Node::Not(a) => ("not", vec![a.index() as u64], None),
            Node::Select(p, a, b) => (
                "select",
                vec![p.index() as u64, a.index() as u64, b.index() as u64],
                None,
            ),
            Node::Round(dt, a) => ("round", vec![a.index() as u64], Some(dt.tag())),
        };
        let py_args = PyTuple::new(py, args)?.unbind();
        nodes.push((op, py_args, tag));
    }
    let outputs: Vec<(usize, &'static str, Option<u16>)> = program
        .outputs()
        .iter()
        .map(|out| (out.value.index(), out.dtype.tag(), out.summed))
        .collect();
    let d = PyDict::new(py);
    d.set_item("lanes", lanes)?;
    d.set_item("unsigned", unsigned)?;
    d.set_item("sides", sides)?;
    d.set_item("nodes", nodes)?;
    d.set_item("outputs", outputs)?;
    Ok(d)
}

/// Parses a `rime.row_chain` `pre_ops`/`post_ops` attribute string through Rime's single
/// authoritative `RowChainOp` parser, returning `[(op_name, args_tuple), ...]`.
#[pyfunction]
fn row_chain_ops<'py>(
    py: Python<'py>,
    ops_spec: &str,
) -> PyResult<Vec<(&'static str, Py<PyTuple>)>> {
    let ops = parse_row_chain_ops(ops_spec).map_err(val_err)?;
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let args: Py<PyTuple> = match op {
            RowChainOp::AddSide(i)
            | RowChainOp::SubSide(i)
            | RowChainOp::MulSide(i)
            | RowChainOp::TeeAuxOut(i) => PyTuple::new(py, [u32::from(i)])?.unbind(),
            RowChainOp::ScaleConst(bits) | RowChainOp::BiasConst(bits) => {
                PyTuple::new(py, [f64::from(f32::from_bits(bits))])?.unbind()
            }
            RowChainOp::Clamp { lo_bits, hi_bits } => PyTuple::new(
                py,
                [
                    f64::from(f32::from_bits(lo_bits)),
                    f64::from(f32::from_bits(hi_bits)),
                ],
            )?
            .unbind(),
            RowChainOp::Silu
            | RowChainOp::Sigmoid
            | RowChainOp::Gelu
            | RowChainOp::Tanh
            | RowChainOp::ReluSq
            | RowChainOp::Neg
            | RowChainOp::Abs
            | RowChainOp::Exp2
            | RowChainOp::CastRoundIo
            | RowChainOp::PreSubRed
            | RowChainOp::PreDivRed => PyTuple::empty(py).unbind(),
        };
        out.push((op.name(), args));
    }
    Ok(out)
}

/// Shared Blackwell 32×128b block-scale tile geometry `(rows, scales_per_row, lanes, permutation)`
/// owned by `rime_ptx::codegen::block_scales`.
#[pyfunction]
fn block_scale_layout() -> (u32, u32, u32, (u32, u32, u32, u32, u32)) {
    let p = block_scales::TILE_PERMUTATION;
    (
        block_scales::ROWS,
        block_scales::BLOCKS,
        block_scales::LINES,
        (p[0], p[1], p[2], p[3], p[4]),
    )
}

/// Validates and formats a packed GEMM operand descriptor (`rime_ptx::codegen::gemm::Packing`)
/// into canonical wire text (`g{group} w{words} p{bits}.{words}.{offset}...`).
#[pyfunction]
fn packing_format(group: u32, words: u32, planes: Vec<(u8, u16, u16)>) -> PyResult<String> {
    let typed: Vec<Plane> = planes
        .into_iter()
        .map(|(bits, words, offset)| Plane { bits, words, offset })
        .collect();
    let packing = Packing::from_planes(group, words, &typed)
        .ok_or_else(|| val_err(format!("invalid GEMM packing: group={group}, words={words}, planes={typed:?}")))?;
    Ok(packing.format())
}

type ParsedPacking = (u32, u32, Vec<(u8, u16, u16)>);

/// Parses and validates canonical wire text into `(group, words, [(bits, words, offset), ...])`
/// via the single `rime_ptx::codegen::gemm::Packing` parser.
#[pyfunction]
fn packing_parse(text: &str) -> PyResult<ParsedPacking> {
    let packing = Packing::parse(text)
        .filter(Packing::is_valid)
        .ok_or_else(|| val_err(format!("invalid GEMM packing text: {text:?}")))?;
    let planes = packing
        .planes()
        .map(|p| (p.bits, p.words, p.offset))
        .collect();
    Ok((packing.group, packing.words, planes))
}

pub(crate) fn register_hooks(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HookRefused", m.py().get_type::<HookRefused>())?;
    m.add_class::<HookBuilder>()?;
    for f in [
        wrap_pyfunction!(hook_program_info, m)?,
        wrap_pyfunction!(row_chain_ops, m)?,
        wrap_pyfunction!(block_scale_layout, m)?,
        wrap_pyfunction!(packing_format, m)?,
        wrap_pyfunction!(packing_parse, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
