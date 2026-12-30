//! What tests launch kernels with: buffers of numbers, and [`numbers::run`] on the text a kernel is printed as
//! (`#[cfg(test)]` only, `#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;

use crate::codegen::inst::{PtxStmt, parse_ptx_body};
use crate::codegen::numbers::{self, Argument, Shape, TensorMap};
use crate::codegen::semantics::{self, BF16, E4M3, F16, F32, Format, Rounding, Swizzle};
use crate::codegen::tma::TmaSwizzle;

fn single(of: Format, bits: u64) -> f32 {
    f32::from_bits(semantics::convert(of, F32, Rounding::Nearest, false, bits) as u32)
}

fn narrow(to: Format, saturates: bool, val: f32) -> u64 {
    semantics::convert(F32, to, Rounding::Nearest, saturates, val.to_bits().into())
}

pub fn f32_to_bf16(x: f32) -> u16 {
    narrow(BF16, false, x) as u16
}

pub fn bf16_to_f32(h: u16) -> f32 {
    single(BF16, h.into())
}

pub fn e4m3fn_to_f32(code: u8) -> f32 {
    single(E4M3, code.into())
}

pub fn f32_to_e4m3fn_satfinite(x: f32) -> u8 {
    narrow(E4M3, true, x) as u8
}

pub fn f32_to_f16(x: f32) -> u16 {
    narrow(F16, false, x) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    single(F16, h.into())
}

#[derive(Debug, Clone)]
pub enum ParamVal {
    Buf(usize),
    /// A buffer without its first bytes, this many, which are not the kernel's to touch.
    BufFrom(usize, usize),
    U32(u32),
    F32(f32),
    Tma2d {
        buf: usize,
        rows: u32,
        cols: u32,
        box_rows: u32,
        box_cols: u32,
        elem_bytes: u32,
    },
    Tma3d {
        buf: usize,
        batches: u32,
        rows: u32,
        cols: u32,
        box_rows: u32,
        box_cols: u32,
        elem_bytes: u32,
    },
    /// Rank-4 `[batches, rows, heads, cols]` tensor map (box `[box_cols, 1, box_rows, 1]`).
    Tma4d {
        buf: usize,
        batches: u32,
        rows: u32,
        heads: u32,
        cols: u32,
        box_rows: u32,
        box_cols: u32,
        elem_bytes: u32,
    },
    /// A tensor map with another swizzle than one as wide as its rows, which the others have.
    Swizzled(Box<ParamVal>, TmaSwizzle),
    /// A rank-4 BSHD tensor map with a packed head box extent (`box_dims[1] = box_heads`).
    BoxHeads(Box<ParamVal>, u32),
    /// A writable output tensor map (e.g. FP32 `tmap_dq` for `cp.reduce.async.bulk.tensor.add`).
    Writable(Box<ParamVal>),
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

pub fn read_bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

pub fn s32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

pub struct EvalResult {
    pub buffers: Vec<Vec<u8>>,
    /// For each barrier, by its byte of shared memory, the threads that ever polled it, in order.
    pub mbar_wait_tids: BTreeMap<u32, Vec<usize>>,
    /// Distinct byte widths of executed `st.global` instructions per destination buffer index.
    pub buffer_store_bytes: BTreeMap<usize, std::collections::BTreeSet<u32>>,
    /// Executed `st.global` `(min_start, max_end)` byte range per `(cluster_origin, destination buffer)`.
    pub block_store_ranges: BTreeMap<([u32; 3], usize), (usize, usize)>,
}

fn argument(val: &ParamVal) -> Argument {
    let map = |buffer, rank, global_dims: [u32; 4], box_dims: [u32; 4], strides_bytes: [u64; 3], element_bytes| {
        let swizzle = match box_dims[0] * element_bytes {
            128 => Swizzle::B128,
            64 => Swizzle::B64,
            32 => Swizzle::B32,
            _ => Swizzle::None,
        };
        let data_type = match element_bytes {
            1 => crate::codegen::tma::TmaDataType::Uint8,
            2 => crate::codegen::tma::TmaDataType::BFloat16,
            4 => crate::codegen::tma::TmaDataType::Float32,
            _ => crate::codegen::tma::TmaDataType::Uint64,
        };
        Argument::Map(TensorMap {
            buffer,
            rank,
            global_dims,
            box_dims,
            strides_bytes,
            element_bytes,
            data_type,
            writable: false,
            swizzle,
        })
    };
    match *val {
        ParamVal::Buf(buffer) => Argument::Buffer { buffer, first: 0 },
        ParamVal::BufFrom(buffer, first) => Argument::Buffer { buffer, first },
        ParamVal::U32(val) => Argument::Word(val.into()),
        ParamVal::F32(val) => Argument::Word(val.to_bits().into()),
        ParamVal::Tma2d { buf, rows, cols, box_rows, box_cols, elem_bytes } => {
            let row_stride = u64::from(cols) * u64::from(elem_bytes);
            map(buf, 2, [cols, rows, 1, 1], [box_cols, box_rows, 1, 1], [row_stride, 0, 0], elem_bytes)
        }
        ParamVal::Tma3d { buf, batches, rows, cols, box_rows, box_cols, elem_bytes } => {
            let row_stride = u64::from(cols) * u64::from(elem_bytes);
            let mat_stride = u64::from(rows) * row_stride;
            map(
                buf,
                3,
                [cols, rows, batches, 1],
                [box_cols, box_rows, 1, 1],
                [row_stride, mat_stride, 0],
                elem_bytes,
            )
        }
        ParamVal::Tma4d { buf, batches, rows, heads, cols, box_rows, box_cols, elem_bytes } => {
            let head_stride = u64::from(cols) * u64::from(elem_bytes);
            let row_stride = u64::from(heads) * head_stride;
            let batch_stride = u64::from(rows) * row_stride;
            map(
                buf,
                4,
                [cols, heads, rows, batches],
                [box_cols, 1, box_rows, 1],
                [head_stride, row_stride, batch_stride],
                elem_bytes,
            )
        }
        ParamVal::Swizzled(ref of, swizzle) => match argument(of) {
            Argument::Map(map) => {
                let swizzle = match swizzle {
                    TmaSwizzle::None => Swizzle::None,
                    TmaSwizzle::B32 => Swizzle::B32,
                    TmaSwizzle::B64 => Swizzle::B64,
                    TmaSwizzle::B128 => Swizzle::B128,
                    other => panic!("{other:?} is not modelled"),
                };
                Argument::Map(TensorMap { swizzle, ..map })
            }
            other => panic!("{other:?} has no swizzle"),
        },
        ParamVal::BoxHeads(ref of, box_heads) => match argument(of) {
            Argument::Map(mut map) => {
                map.box_dims[1] = box_heads;
                Argument::Map(map)
            }
            other => panic!("{other:?} has no head box"),
        },
        ParamVal::Writable(ref of) => match argument(of) {
            Argument::Map(map) => Argument::Map(TensorMap { writable: true, ..map }),
            other => panic!("{other:?} is not a tensor map"),
        },
    }
}

pub fn bind_head_tma_params<'a>(
    kernel: &crate::codegen::ir::GeneratedKernel,
    params: &[(&'a str, ParamVal)],
) -> Vec<(&'a str, ParamVal)> {
    use crate::codegen::abi::{DimConstraint, FormalParamRole};
    let abi = &kernel.formal_abi;
    let kparams = kernel
        .module
        .kernels
        .first()
        .map(|k| k.params.as_slice())
        .unwrap_or(&[]);
    let mut batch = 0u32;
    let mut seq = 0u32;
    for &(name, ref val) in params {
        if let ParamVal::U32(v) = *val {
            if name == "p_batch" {
                batch = v;
            } else if name == "p_seq" {
                seq = v;
            }
        }
    }
    params
        .iter()
        .map(|&(name, ref val)| {
            if let Some(p) = kparams.iter().position(|kp| kp.name == name)
                && let (Some(FormalParamRole::TmaInput(arg_idx)), ParamVal::Buf(buf)) =
                    (abi.param_roles.get(p).copied(), val)
                && let Some(exp) = abi.tma_expectations.iter().find(|e| usize::from(e.param_index) == p)
                && exp.rank == 4
            {
                let spec = abi.arg_specs[usize::from(arg_idx)];
                let DimConstraint::Fixed(heads) = spec.dims[2] else {
                    panic!("expected fixed heads dim for TMA arg {arg_idx}");
                };
                let DimConstraint::Fixed(cols) = spec.dims[3] else {
                    panic!("expected fixed cols dim for TMA arg {arg_idx}");
                };
                let elem_bytes = exp.data_type.element_bytes().expect("TMA elem_bytes") as u32;
                let tma = ParamVal::Tma4d {
                    buf: *buf,
                    batches: batch,
                    rows: seq,
                    heads: heads as u32,
                    cols: cols as u32,
                    box_rows: exp.box_dim[2],
                    box_cols: exp.box_dim[0],
                    elem_bytes,
                };
                return (name, ParamVal::Swizzled(Box::new(tma), exp.swizzle));
            }
            (name, val.clone())
        })
        .collect()
}

/// Runs `ptx_text` across `grid = [gx, gy, 1]` CTAs of `threads` threads with `smem_bytes` of shared memory. Whatever the
/// audit has against it panics, whichever order threads would have to run in for it to go wrong.
pub fn run_ptx_grid(
    ptx_text: &str,
    grid: [u32; 2],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
) -> EvalResult {
    run_ptx_grid_3d(ptx_text, [grid[0], grid[1], 1], threads, smem_bytes, params, buffers)
}

/// Parsed kernel body statements, extern shared symbol name, and cluster dimensions.
pub struct ParsedKernelBody<'a> {
    pub stmts: Vec<PtxStmt>,
    pub shared: Option<&'a str>,
    pub cluster: [u32; 3],
}

/// Parses `ptx_text` into its body statements, extern shared symbol name, and cluster shape.
pub fn parse_ptx_kernel_body(ptx_text: &str) -> Result<ParsedKernelBody<'_>, String> {
    let lines = || ptx_text.lines().map(str::trim);
    // `.extern .shared .align 128 .b8 name[];`
    let shared = lines().find(|line| line.starts_with('.') && line.contains(".shared "));
    let shared = shared.and_then(|line| line.split_once('[')?.0.split_whitespace().last());
    let body = lines().skip_while(|line| *line != "{").skip(1).take_while(|line| *line != "}");
    let body: Vec<&str> = body.filter(|line| !line.starts_with('.')).collect();
    let stmts = parse_ptx_body(&body)?;
    let cluster = lines()
        .take_while(|line| *line != "{")
        .find_map(|line| line.strip_prefix(".reqnctapercluster"))
        .map(|rest| {
            let nums: Vec<u32> = rest
                .split(|c: char| !c.is_ascii_digit())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse().ok())
                .collect();
            [
                nums.first().copied().unwrap_or(1),
                nums.get(1).copied().unwrap_or(1),
                nums.get(2).copied().unwrap_or(1),
            ]
        })
        .unwrap_or([1; 3]);
    Ok(ParsedKernelBody { stmts, shared, cluster })
}

/// Fallible execution of already-parsed PTX statements across a 3D grid (`threads` threads, `smem_bytes`).
#[allow(clippy::too_many_arguments)]
pub fn try_run_ptx_stmts(
    body: &[PtxStmt],
    shared: Option<&str>,
    grid: [u32; 3],
    cluster: [u32; 3],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
) -> Result<EvalResult, String> {
    let shape = Shape { grid, block: [threads, 1, 1], cluster, shared_bytes: smem_bytes, turns: 0 };
    let arguments: Vec<(&str, Argument)> = params.iter().map(|(name, val)| (*name, argument(val))).collect();
    let run = numbers::run(body, shared, shape, &arguments, buffers)?;
    Ok(EvalResult {
        buffers: run.buffers,
        mbar_wait_tids: run.waiters.into_iter().map(|(at, threads)| (at, threads.into_iter().collect())).collect(),
        buffer_store_bytes: run.buffer_store_bytes,
        block_store_ranges: run.block_store_ranges,
    })
}

/// Runs `ptx_text` across a 3D `grid = [gx, gy, gz]` of CTAs (`threads` threads, `smem_bytes`).
pub fn run_ptx_grid_3d(
    ptx_text: &str,
    grid: [u32; 3],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
) -> EvalResult {
    let parsed = parse_ptx_kernel_body(ptx_text).unwrap_or_else(|why| panic!("{why}"));
    try_run_ptx_stmts(&parsed.stmts, parsed.shared, grid, parsed.cluster, threads, smem_bytes, params, buffers)
        .unwrap_or_else(|why| panic!("{why}"))
}

/// Builds a swizzled 2D TMA parameter matching `abi.tma_expectations` for `param_index`.
pub(crate) fn swizzled_tma2d_param(
    abi: &crate::codegen::abi::FormalKernelAbi,
    param_index: usize,
    buf: usize,
    (rows, cols): (u32, u32),
    elem_bytes: u32,
) -> ParamVal {
    let exp = abi
        .tma_expectations
        .iter()
        .find(|e| usize::from(e.param_index) == param_index)
        .unwrap_or_else(|| panic!("missing TMA expectation for param {param_index}"));
    ParamVal::Swizzled(
        Box::new(ParamVal::Tma2d {
            buf,
            rows,
            cols,
            box_rows: exp.box_dim[1],
            box_cols: exp.box_dim[0],
            elem_bytes,
        }),
        exp.swizzle,
    )
}
