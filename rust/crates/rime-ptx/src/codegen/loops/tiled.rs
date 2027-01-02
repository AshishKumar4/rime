//! Certified bidirectional lowering between Stage 6 [`Loops`] and device-agnostic
//! [`rime_schedule::tile_graph::TiledProgram`] (`#![forbid(unsafe_code)]`).
//!
//! Enables Stage 6 tile-loops (1D/2D/3D pure or hooked elementwise regions and 2D row reductions)
//! to be represented, verified (`verify_schedule` + `validate_tiled_program`), and lowered through
//! the shared [`TiledProgram`] IR — emitting 16B-vectorized, `FoldCache`, block-cooperative PTX via
//! [`LoopsTiledLowerer`] with zero performance regression, while delegating TMA/MMA/SMEM/multi-role
//! tiled schedules cleanly to [`crate::codegen::cute::schedule::lower_tiled_schedule`].

use std::collections::{BTreeMap, HashMap};

use rime_facts::TargetSm;
use rime_schedule::dynamic_work::{WorkLaunch, WorkSource};
use rime_schedule::ir::{
    BufferId, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, PrecisionMode,
    ScalarDType, ScheduleOp, TargetCapabilities, TensorView,
};
use rime_schedule::tile_graph::{
    GridAxis, GridRemap, ReduceKind, TileDimMap, TileIndexSource, TileOpAttachment,
    TiledProgram, TiledProgramError, TiledScheduleLowerer, ViewTileMap, validate_tiled_program,
    validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::verify_schedule;

use crate::codegen::abi::CUDA_MAX_GRID_X;
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::{
    LoweredSchedule, ScheduleLowerError, TiledLaunch, lower_tiled_schedule_with,
};
use crate::codegen::hooks::{
    Axis as HookAxis, Binary as HookBinary, Bits as HookBits, Builder as HookBuilder,
    Compare as HookCompare, Convert as HookConvert, Coordinate as HookCoordinate,
    Dtype as HookDtype, Index as HookIndex, Kind as HookKind, Logic as HookLogic, Node as HookNode,
    Program as HookProgram, Unary as HookUnary, Value as HookValue,
};
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::semantics::{self, BF16, F16, F32, Rounding};

use super::{
    BLOCK, Binary, Buffer, Compare, DynamicWorkGate, Fold, Index, Loops, LoopsError, LoopsLaunch,
    Node, Parallelism, Part, Store, Ty, Unary,
};


const fn ty_to_scalar_dtype(ty: Ty) -> Option<ScalarDType> {
    match ty {
        Ty::Bf16 => Some(ScalarDType::Bf16),
        Ty::F16 => Some(ScalarDType::F16),
        Ty::F32 => Some(ScalarDType::F32),
        Ty::F64 => Some(ScalarDType::F64),
        Ty::S32 => Some(ScalarDType::I32),
        Ty::U32 => Some(ScalarDType::U32),
        Ty::Pred => Some(ScalarDType::Bool),
        _ => None,
    }
}

const fn ty_to_hook_dtype(ty: Ty) -> Option<HookDtype> {
    match ty {
        Ty::F32 => Some(HookDtype::F32),
        Ty::Bf16 => Some(HookDtype::Bf16),
        Ty::F16 => Some(HookDtype::F16),
        Ty::Pred => Some(HookDtype::Pred),
        Ty::U32 => Some(HookDtype::U32),
        _ => None,
    }
}

const fn scalar_dtype_to_ty(dtype: ScalarDType) -> Option<Ty> {
    match dtype {
        ScalarDType::Bf16 => Some(Ty::Bf16),
        ScalarDType::F16 => Some(Ty::F16),
        ScalarDType::F32 => Some(Ty::F32),
        ScalarDType::F64 => Some(Ty::F64),
        ScalarDType::I32 => Some(Ty::S32),
        ScalarDType::U32 => Some(Ty::U32),
        ScalarDType::Bool => Some(Ty::Pred),
        _ => None,
    }
}

const fn hook_dtype_to_ty(dtype: HookDtype) -> Option<Ty> {
    match dtype {
        HookDtype::F32 => Some(Ty::F32),
        HookDtype::Bf16 => Some(Ty::Bf16),
        HookDtype::F16 => Some(Ty::F16),
        HookDtype::Pred => Some(Ty::Pred),
        HookDtype::U8 => Some(Ty::U8),
        HookDtype::U32 => Some(Ty::U32),
        _ => None,
    }
}

fn is_tiled_float(ty: Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::Bf16 | Ty::F16)
}

fn canonical_linear_index(dims: &[u64]) -> Index {
    let counters: Vec<Index> = (0..dims.len()).map(Index::dim).collect();
    Index::ravel(&counters, dims).over(dims)
}

/// Classifies a `Node::Load { input, at }` inside a 1D/2D/3D elementwise `Part` of `dims` into
/// its exact `hooks::Index` and global shape (matching `hooks::Program::side_specs`).
fn classify_hook_index(dims: &[u64], at: &Index, count: u64) -> Option<(HookIndex, Vec<u64>)> {
    let at = at.over(dims);
    let zero = Index::constant(0);
    if at == zero && count == 1 {
        return Some((HookIndex::SCALAR, vec![1]));
    }
    match *dims {
        [n] => {
            if at == Index::dim(0).over(dims) && count == n {
                Some((HookIndex::COL, vec![n]))
            } else {
                None
            }
        }
        [m, n] => {
            if at == Index::ravel(&[Index::dim(0), Index::dim(1)], &[m, n]).over(dims)
                && count == m.checked_mul(n)?
            {
                Some((HookIndex::ELEMENT, vec![m, n]))
            } else if at == Index::dim(0).over(dims) && count == m {
                Some((HookIndex::ROW, vec![m]))
            } else if at == Index::dim(1).over(dims) && count == n {
                Some((HookIndex::COL, vec![n]))
            } else {
                None
            }
        }
        [g, m, n] => {
            if at == Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[g, m, n]).over(dims)
                && count == g.checked_mul(m)?.checked_mul(n)?
            {
                Some((HookIndex { group: true, row: HookAxis::EACH, col: HookAxis::EACH }, vec![g, m, n]))
            } else if at == Index::ravel(&[Index::dim(0), Index::dim(1)], &[g, m]).over(dims)
                && count == g.checked_mul(m)?
            {
                Some((HookIndex { group: true, row: HookAxis::EACH, col: HookAxis::Broadcast }, vec![g, m]))
            } else if at == Index::ravel(&[Index::dim(0), Index::dim(2)], &[g, n]).over(dims)
                && count == g.checked_mul(n)?
            {
                Some((HookIndex { group: true, row: HookAxis::Broadcast, col: HookAxis::EACH }, vec![g, n]))
            } else if at == Index::dim(0).over(dims) && count == g {
                Some((HookIndex { group: true, row: HookAxis::Broadcast, col: HookAxis::Broadcast }, vec![g]))
            } else if at == Index::ravel(&[Index::dim(1), Index::dim(2)], &[m, n]).over(dims)
                && count == m.checked_mul(n)?
            {
                Some((HookIndex::ELEMENT, vec![m, n]))
            } else if at == Index::dim(1).over(dims) && count == m {
                Some((HookIndex::ROW, vec![m]))
            } else if at == Index::dim(2).over(dims) && count == n {
                Some((HookIndex::COL, vec![n]))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_primary_hook_index(rank: usize, idx: HookIndex) -> bool {
    match rank {
        1 => idx == HookIndex::COL,
        2 => idx == HookIndex::ELEMENT,
        3 => idx == HookIndex { group: true, row: HookAxis::EACH, col: HookAxis::EACH },
        _ => false,
    }
}

fn choose_elementwise_tiling(loops: &Loops, facts: &NvidiaTargetFacts) -> Option<(Vec<u64>, [u32; 3])> {
    let dims = &loops.parts[0].dims;
    let mut tile = Vec::with_capacity(dims.len());
    let mut grid = [1u32; 3];
    let default_tiles: &[u64] = match dims.len() {
        1 => {
            // Lift the same thread distribution used by the final emitter.
            let parallel = Parallelism::of(facts).ok()?;
            let planned = super::write::distribution(loops, parallel, true);
            let [share] = planned.as_slice() else { return None };
            let block = super::threads(share.threads);
            let width = block * share.lanes;
            if dims[0].div_ceil(width) != share.threads.div_ceil(block) {
                return None;
            }
            return Some((vec![width.min(dims[0])], [u32::try_from(share.threads.div_ceil(block)).ok()?, 1, 1]));
        }
        2 => &[16, 16],
        3 => &[1, 16, 16],
        _ => return None,
    };
    for (axis, (&dim, &base)) in dims.iter().zip(default_tiles).enumerate() {
        if dim == 0 || dim > u64::from(u32::MAX) {
            return None;
        }
        let max_g = u64::from(if axis == 0 { CUDA_MAX_GRID_X } else { crate::codegen::abi::CUDA_MAX_GRID_Y });
        let t = dim.min(base).max(dim.div_ceil(max_g));
        let g = dim.div_ceil(t);
        if g == 0 || g > max_g || t > u64::from(u32::MAX) {
            return None;
        }
        tile.push(t);
        grid[axis] = g as u32;
    }
    let tile_elems: u64 = tile.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if tile_elems > u64::from(u32::MAX) {
        return None;
    }
    Some((tile, grid))
}

fn dim_names_for_rank(rank: usize) -> Vec<&'static str> {
    match rank {
        1 => vec!["c"],
        2 => vec!["r", "c"],
        3 => vec!["g", "r", "c"],
        _ => Vec::new(),
    }
}

fn target_caps_for(facts: &NvidiaTargetFacts) -> Option<TargetCapabilities> {
    let spec = rime_facts::catalog::target_for_sm(facts.target_sm).ok()?;
    let mut caps = TargetCapabilities::from_target_spec(&spec);
    caps.max_smem_bytes = caps.max_smem_bytes.min(u64::from(facts.max_smem_bytes));
    caps.max_threads_per_block = caps.max_threads_per_block.min(facts.max_threads_per_block);
    Some(caps)
}

fn try_lift_elementwise_to_tiled(
    loops: &Loops,
    part: &Part,
    store: &Store,
    facts: &NvidiaTargetFacts,
) -> Result<Option<TiledProgram>, TiledProgramError> {
    let rank = part.dims.len();
    if !(1..=3).contains(&rank) {
        return Ok(None);
    }
    if store.at.over(&part.dims) != canonical_linear_index(&part.dims) {
        return Ok(None);
    }
    let out_ty = loops.outputs[0].ty;
    if !is_tiled_float(out_ty) || !is_tiled_float(loops.inputs[0].ty) {
        return Ok(None);
    }
    let Some(out_hook_dt) = ty_to_hook_dtype(out_ty) else {
        return Ok(None);
    };
    let Some(out_sched_dt) = ty_to_scalar_dtype(out_ty) else {
        return Ok(None);
    };
    let Ok(node_types) = part.types(&loops.inputs, &loops.scalars) else {
        return Ok(None);
    };

    // Inspect all loads so every input maps to one consistent HookIndex + global shape.
    let mut input_layout: Vec<Option<(HookIndex, Vec<u64>)>> = vec![None; loops.inputs.len()];
    for node in &part.nodes {
        if let Node::Load { input, at } = node {
            let Some(buf) = loops.inputs.get(*input) else {
                return Ok(None);
            };
            let Some(info) = classify_hook_index(&part.dims, at, buf.count) else {
                return Ok(None);
            };
            if let Some(prev) = &input_layout[*input] {
                if *prev != info {
                    return Ok(None);
                }
            } else {
                input_layout[*input] = Some(info);
            }
        }
    }
    let Some((prim_idx, _)) = input_layout[0] else {
        return Ok(None);
    };
    if !is_primary_hook_index(rank, prim_idx) {
        return Ok(None);
    }
    // Every declared input must be read and representable in both hooks and TiledProgram views.
    let mut side_specs: Vec<(HookDtype, ScalarDType, HookIndex, Vec<u64>)> =
        Vec::with_capacity(loops.inputs.len().saturating_sub(1));
    for (i, buf) in loops.inputs.iter().enumerate().skip(1) {
        let Some((hidx, shape)) = input_layout[i].clone() else {
            return Ok(None);
        };
        let (Some(hdt), Some(sdt)) = (ty_to_hook_dtype(buf.ty), ty_to_scalar_dtype(buf.ty)) else {
            return Ok(None);
        };
        side_specs.push((hdt, sdt, hidx, shape));
    }

    let mut hb = HookBuilder::new(1);
    let mut side_vals: Vec<HookValue> = Vec::with_capacity(side_specs.len());
    for &(hdt, _, hidx, _) in &side_specs {
        let Ok(sv) = hb.side(hdt, hidx) else {
            return Ok(None);
        };
        side_vals.push(sv);
    }
    let Ok(lane0) = hb.lane(0) else {
        return Ok(None);
    };

    // Translate `Part::nodes` into `HookBuilder` values. Note that `hooks` evaluates float ops in
    // FP32; we preserve explicit narrow float rounding boundaries via `hb.round(...)` and decline
    // ops without exact 1:1 hook semantics (such as `Fma`, `Cosine`, `Sine`, 64-bit, or signed int).
    let mut hvals: Vec<Option<HookValue>> = vec![None; part.nodes.len()];
    let mut build_node = |nth: usize, node: &Node, hvals: &mut [Option<HookValue>]| -> Option<()> {
        let ty = node_types[nth];
        let val = match *node {
            Node::Load { input: 0, .. } => lane0,
            Node::Load { input, .. } => side_vals[input - 1],
            Node::Const(Ty::F32, bits) => hb.constant_bits(bits as u32).ok()?,
            Node::Const(Ty::Bf16, bits) => {
                let f32_bits = semantics::convert(BF16, F32, Rounding::Nearest, false, bits & 0xffff) as u32;
                hb.constant_bits(f32_bits).ok()?
            }
            Node::Const(Ty::F16, bits) => {
                let f32_bits = semantics::convert(F16, F32, Rounding::Nearest, false, bits & 0xffff) as u32;
                hb.constant_bits(f32_bits).ok()?
            }
            Node::Const(Ty::U32, bits) => hb.integer(bits as u32).ok()?,
            Node::Unary(op, a) => {
                let av = hvals[a]?;
                if ty == Ty::Pred && op == Unary::Not {
                    hb.not(av).ok()?
                } else if is_tiled_float(ty) {
                    let hop = match op {
                        Unary::Negate => HookUnary::Neg,
                        Unary::Abs => HookUnary::Abs,
                        Unary::Exp => HookUnary::Exp,
                        Unary::Exp2 => HookUnary::Exp2,
                        Unary::Log => HookUnary::Log,
                        Unary::Log2 => HookUnary::Log2,
                        Unary::Sqrt => HookUnary::Sqrt,
                        Unary::Rsqrt => HookUnary::Rsqrt,
                        Unary::Tanh => HookUnary::Tanh,
                        Unary::Logistic => HookUnary::Sigmoid,
                        Unary::Floor => HookUnary::Floor,
                        Unary::Ceil => HookUnary::Ceil,
                        Unary::RoundEven => HookUnary::RoundEven,
                        _ => return None,
                    };
                    let r = hb.unary(hop, av).ok()?;
                    match ty {
                        Ty::Bf16 => hb.round(HookDtype::Bf16, r).ok()?,
                        Ty::F16 => hb.round(HookDtype::F16, r).ok()?,
                        _ => r,
                    }
                } else {
                    return None;
                }
            }
            Node::Binary(op, a, b) => {
                let (av, bv) = (hvals[a]?, hvals[b]?);
                if ty == Ty::Pred {
                    match op {
                        Binary::And => hb.logic(HookLogic::And, av, bv).ok()?,
                        Binary::Or => hb.logic(HookLogic::Or, av, bv).ok()?,
                        _ => return None,
                    }
                } else if ty == Ty::U32 {
                    let hop = match op {
                        Binary::And => HookBits::And,
                        Binary::Or => HookBits::Or,
                        Binary::Xor => HookBits::Xor,
                        Binary::ShiftLeft => HookBits::Shl,
                        Binary::ShiftRightLogical => HookBits::Shr,
                        Binary::Add => HookBits::Add,
                        Binary::Subtract => HookBits::Sub,
                        Binary::Multiply => HookBits::Mul,
                        _ => return None,
                    };
                    hb.bits(hop, av, bv).ok()?
                } else if is_tiled_float(ty) {
                    let hop = match op {
                        Binary::Add => HookBinary::Add,
                        Binary::Subtract => HookBinary::Sub,
                        Binary::Multiply => HookBinary::Mul,
                        Binary::Divide => HookBinary::Div,
                        Binary::Maximum => HookBinary::Max,
                        Binary::Minimum => HookBinary::Min,
                        _ => return None,
                    };
                    let r = hb.binary(hop, av, bv).ok()?;
                    match ty {
                        Ty::Bf16 => hb.round(HookDtype::Bf16, r).ok()?,
                        Ty::F16 => hb.round(HookDtype::F16, r).ok()?,
                        _ => r,
                    }
                } else {
                    return None;
                }
            }
            Node::Compare(op, a, b) => {
                let aty = node_types[a];
                if !is_tiled_float(aty) && aty != Ty::U32 {
                    return None;
                }
                let (av, bv) = (hvals[a]?, hvals[b]?);
                let hop = match op {
                    Compare::Lt => HookCompare::Lt,
                    Compare::Le => HookCompare::Le,
                    Compare::Gt => HookCompare::Gt,
                    Compare::Ge => HookCompare::Ge,
                    Compare::Eq => HookCompare::Eq,
                    Compare::Ne => HookCompare::Ne,
                };
                hb.compare(hop, av, bv).ok()?
            }
            Node::Select(p, a, b) => {
                let (pv, av, bv) = (hvals[p]?, hvals[a]?, hvals[b]?);
                hb.select(pv, av, bv).ok()?
            }
            Node::Convert(to, a) => {
                let from = node_types[a];
                let av = hvals[a]?;
                match (from, to) {
                    (f, t) if f == t => av,
                    (Ty::Bf16 | Ty::F16, Ty::F32) => av,
                    (Ty::F32 | Ty::F16, Ty::Bf16) => hb.round(HookDtype::Bf16, av).ok()?,
                    (Ty::F32 | Ty::Bf16, Ty::F16) => hb.round(HookDtype::F16, av).ok()?,
                    (Ty::U32, Ty::F32) => hb.convert(HookConvert::ToF32, av).ok()?,
                    (Ty::F32, Ty::U32) => hb.convert(HookConvert::ToU32, av).ok()?,
                    _ => return None,
                }
            }
            Node::Bitcast(to, a) => {
                let from = node_types[a];
                let av = hvals[a]?;
                match (from, to) {
                    (Ty::U32, Ty::F32) => hb.convert(HookConvert::FromBits, av).ok()?,
                    (Ty::F32, Ty::U32) => hb.convert(HookConvert::ToBits, av).ok()?,
                    (f, t) if f == t => av,
                    _ => return None,
                }
            }
            _ => return None,
        };
        hvals[nth] = Some(val);
        Some(())
    };
    for (nth, node) in part.nodes.iter().enumerate() {
        if build_node(nth, node, &mut hvals).is_none() {
            return Ok(None);
        }
    }
    let root_idx = match part.nodes[store.of] {
        Node::Convert(to, inner) if to == out_ty && is_tiled_float(node_types[inner]) => inner,
        _ => store.of,
    };
    let Some(root_val) = hvals[root_idx] else {
        return Ok(None);
    };
    if hb.output(root_val, out_hook_dt).is_err() {
        return Ok(None);
    }
    let Ok(hprog) = hb.finish() else {
        return Ok(None);
    };
    let Some((tile_shape, grid)) = choose_elementwise_tiling(loops, facts) else {
        return Ok(None);
    };
    let Some(prim_sched_dt) = ty_to_scalar_dtype(loops.inputs[0].ty) else {
        return Ok(None);
    };
    let Some(caps) = target_caps_for(facts) else {
        return Ok(None);
    };
    let block_threads = (BLOCK as u32).min(caps.max_threads_per_block).max(32);

    let names = dim_names_for_rank(rank);
    let mut views = Vec::with_capacity(loops.inputs.len() + 1);
    let mut input_ids = Vec::with_capacity(loops.inputs.len());
    views.push(TensorView::row_major(0, prim_sched_dt, tile_shape.clone(), &names, MemorySpace::Gmem, false));
    input_ids.push(0);
    for (idx, (_, sdt, _, shape)) in side_specs.iter().enumerate() {
        let vid = (idx + 1) as BufferId;
        let snames = dim_names_for_rank(shape.len());
        views.push(TensorView::row_major(vid, *sdt, shape.clone(), &snames, MemorySpace::Gmem, false));
        input_ids.push(vid);
    }
    let out_id = loops.inputs.len() as BufferId;
    views.push(TensorView::row_major(out_id, out_sched_dt, tile_shape.clone(), &names, MemorySpace::Gmem, true));

    let mappings: Vec<TileDimMap> = tile_shape
        .iter()
        .enumerate()
        .map(|(axis, &step)| TileDimMap {
            axis,
            source: TileIndexSource::Grid(GridAxis::ALL[axis]),
            step,
        })
        .collect();
    let tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: part.dims.clone(), mappings: mappings.clone() },
        ViewTileMap { view_id: out_id, global_shape: part.dims.clone(), mappings },
    ];
    let mut op_attachments = BTreeMap::new();
    op_attachments.insert(0, TileOpAttachment::Hook { program_canonical: hprog.canonical() });
    let schedule = KernelSchedule::uniform_single_role(
        "stage6_tiled_elementwise",
        KernelFamily::Reduction,
        LaunchVariant::Hooked,
        grid,
        block_threads,
        views,
        vec![ScheduleOp::elementwise(input_ids, out_id, 0)],
    );
    let tp = TiledProgram { schedule, grid_remap: GridRemap::Identity, tile_maps, op_attachments, physical_layout: None };
    if verify_schedule(&tp.schedule, caps).is_err() {
        return Ok(None);
    }
    validate_tiled_program(&tp)?;
    Ok(Some(tp))
}

fn try_lift_row_reduce_to_tiled(
    loops: &Loops,
    part: &Part,
    fold: &Fold,
    store: &Store,
    facts: &NvidiaTargetFacts,
) -> Result<Option<TiledProgram>, TiledProgramError> {
    if loops.inputs.len() != 1
        || part.dims.len() != 1
        || fold.dims.len() != 1
        || !fold.then.is_empty()
        || !fold.stages.is_empty()
        || fold.inits.len() != 1
        || fold.next.len() != 1
        || fold.joined.len() != 1
        || store.at != Index::dim(0)
    {
        return Ok(None);
    }
    let (rows, cols) = (part.dims[0], fold.dims[0]);
    if rows == 0 || cols == 0 || rows > u64::from(u32::MAX) || cols > u64::from(u32::MAX) {
        return Ok(None);
    }
    if loops.inputs[0].count != rows.saturating_mul(cols) || loops.outputs[0].count != rows {
        return Ok(None);
    }
    let (in_ty, out_ty) = (loops.inputs[0].ty, loops.outputs[0].ty);
    if !is_tiled_float(in_ty) || !is_tiled_float(out_ty) {
        return Ok(None);
    }
    let (Some(in_dt), Some(out_dt)) = (ty_to_scalar_dtype(in_ty), ty_to_scalar_dtype(out_ty)) else {
        return Ok(None);
    };
    let extents = [rows, cols];
    let expected_load_at = Index::ravel(&[Index::dim(0), Index::dim(1)], &extents).over(&extents);
    let unwrap_f32_load = |idx: usize| -> bool {
        match &part.nodes[idx] {
            Node::Load { input: 0, at } if at.over(&extents) == expected_load_at => in_ty == Ty::F32,
            Node::Convert(Ty::F32, inner) => {
                matches!(&part.nodes[*inner], Node::Load { input: 0, at } if at.over(&extents) == expected_load_at)
            }
            _ => false,
        }
    };
    let init_node = &part.nodes[fold.inits[0]];
    let red_kind = match (&part.nodes[fold.next[0]], init_node) {
        (&Node::Binary(Binary::Add, a, b), &Node::Const(Ty::F32, bits))
            if bits == 0.0f32.to_bits() as u64
                && ((matches!(part.nodes[a], Node::Held(0)) && unwrap_f32_load(b))
                    || (matches!(part.nodes[b], Node::Held(0)) && unwrap_f32_load(a))) =>
        {
            ReduceKind::Sum
        }
        (&Node::Binary(Binary::Maximum, a, b), &Node::Const(Ty::F32, bits))
            if bits == f32::NEG_INFINITY.to_bits() as u64
                && ((matches!(part.nodes[a], Node::Held(0)) && unwrap_f32_load(b))
                    || (matches!(part.nodes[b], Node::Held(0)) && unwrap_f32_load(a))) =>
        {
            ReduceKind::Max
        }
        _ => return Ok(None),
    };
    let expected_bin = match red_kind {
        ReduceKind::Sum => Binary::Add,
        ReduceKind::Max => Binary::Maximum,
        _ => unreachable!(),
    };
    let join_matches = matches!(
        part.nodes[fold.joined[0]],
        Node::Binary(op, a, b)
            if op == expected_bin
                && ((matches!(part.nodes[a], Node::Held(0)) && matches!(part.nodes[b], Node::Beside(0)))
                    || (matches!(part.nodes[b], Node::Held(0)) && matches!(part.nodes[a], Node::Beside(0))))
    );
    if !join_matches {
        return Ok(None);
    }
    let store_matches = match &part.nodes[store.of] {
        Node::Held(0) => out_ty == Ty::F32,
        Node::Convert(ty, inner) if *ty == out_ty => matches!(part.nodes[*inner], Node::Held(0)),
        _ => false,
    };
    if !store_matches {
        return Ok(None);
    }
    let Some(caps) = target_caps_for(facts) else {
        return Ok(None);
    };
    let max_g = u64::from(CUDA_MAX_GRID_X);
    let tile_rows = rows.min(32).max(rows.div_ceil(max_g));
    let gx = rows.div_ceil(tile_rows);
    if gx == 0 || gx > max_g || tile_rows > u64::from(u32::MAX) {
        return Ok(None);
    }
    let block_threads = (BLOCK as u32).min(caps.max_threads_per_block).max(32);
    let views = vec![
        TensorView::row_major(0, in_dt, vec![tile_rows, cols], &["r", "c"], MemorySpace::Gmem, false),
        TensorView::row_major(1, out_dt, vec![tile_rows], &["r"], MemorySpace::Gmem, true),
    ];
    let tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![rows, cols],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tile_rows }],
        },
        ViewTileMap {
            view_id: 1,
            global_shape: vec![rows],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tile_rows }],
        },
    ];
    let mut op_attachments = BTreeMap::new();
    op_attachments.insert(0, TileOpAttachment::Reduce(red_kind));
    let schedule = KernelSchedule::uniform_single_role(
        "stage6_tiled_row_reduce",
        KernelFamily::Reduction,
        LaunchVariant::Main,
        [gx as u32, 1, 1],
        block_threads,
        views,
        vec![ScheduleOp::Reduce { src: 0, dst: 1, axis: 1, role: 0 }],
    );
    let tp = TiledProgram { schedule, grid_remap: GridRemap::Identity, tile_maps, op_attachments, physical_layout: None };
    if verify_schedule(&tp.schedule, caps).is_err() {
        return Ok(None);
    }
    validate_tiled_program(&tp)?;
    Ok(Some(tp))
}

/// Lifts an eligible Stage 6 [`Loops`] (1D/2D/3D pure or hooked elementwise loop, or 2D row
/// `Sum`/`Max` reduction) into a verified device-agnostic [`TiledProgram`]. Returns `Ok(None)` for
/// constructs outside the current `TiledProgram` vocabulary (`Gather`/`Scatter`/tiled transpose/
/// multi-stage folds/64-bit/in-place updates) so callers lower those directly via `loops::emit_planned`.
pub fn loops_to_tiled_program(
    loops: &Loops,
    facts: &NvidiaTargetFacts,
) -> Result<Option<TiledProgram>, TiledProgramError> {
    if super::check(loops).is_err() {
        return Ok(None);
    }
    if loops.parts.len() != 1
        || !loops.in_place.is_empty()
        || !loops.scalars.is_empty()
        || loops.inputs.is_empty()
        || loops.outputs.len() != 1
    {
        return Ok(None);
    }
    let part = &loops.parts[0];
    if part.stores.len() != 1 {
        return Ok(None);
    }
    let store = &part.stores[0];
    if store.output != 0 || store.when.is_some() || store.by.is_some() {
        return Ok(None);
    }
    let Some(out_elems) = part.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)) else {
        return Ok(None);
    };
    if out_elems == 0 || loops.outputs[0].count != out_elems {
        return Ok(None);
    }
    match &part.fold {
        None => try_lift_elementwise_to_tiled(loops, part, store, facts),
        Some(fold) => try_lift_row_reduce_to_tiled(loops, part, fold, store, facts),
    }
}

fn hook_side_load_index(global_dims: &[u64], side_idx: HookIndex, side_shape: &[u64]) -> Option<Index> {
    let rank = global_dims.len();
    let mut coords = Vec::with_capacity(3);
    let mut expected_shape = Vec::with_capacity(3);
    if side_idx.group {
        if rank != 3 {
            return None;
        }
        coords.push(Index::dim(0));
        expected_shape.push(global_dims[0]);
    }
    let (row_dim, row_ext, col_dim, col_ext) = match rank {
        1 => (None, 1u64, 0usize, global_dims[0]),
        2 => (Some(0usize), global_dims[0], 1usize, global_dims[1]),
        3 => (Some(1usize), global_dims[1], 2usize, global_dims[2]),
        _ => return None,
    };
    match side_idx.row {
        HookAxis::Broadcast => {}
        HookAxis::Block(1) => {
            coords.push(row_dim.map_or_else(|| Index::constant(0), Index::dim));
            expected_shape.push(row_ext);
        }
        _ => return None,
    }
    match side_idx.col {
        HookAxis::Broadcast => {}
        HookAxis::Block(1) => {
            coords.push(Index::dim(col_dim));
            expected_shape.push(col_ext);
        }
        _ => return None,
    }
    if coords.is_empty() {
        return (side_shape == [1]).then(|| Index::constant(0));
    }
    if side_shape != expected_shape.as_slice() {
        return None;
    }
    Some(Index::ravel(&coords, side_shape))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DenseTileSignature {
    global_shape: Vec<u64>,
    local_shape: Vec<u64>,
    axes: Vec<Option<GridAxis>>,
}

/// Verifies that `view` (with optional `ViewTileMap`) densely partitions its global tensor across
/// `sched.grid` using distinct grid axes with exact `step == view.shape[axis]` and no loop terms,
/// returning `(global_shape, local_shape, per_axis_grid_axis)`. Including `local_shape` guarantees
/// callers never confuse mismatched tile shapes (e.g. `[3, 4]` vs `[4, 3]` over `[5, 5]` on a
/// `2×2` grid) that have different flat local element layouts in `cute::schedule`.
fn dense_tile_signature(
    sched: &KernelSchedule,
    view: &TensorView,
    tm: Option<&ViewTileMap>,
) -> Option<DenseTileSignature> {
    let rank = view.shape.len();
    let Some(tm) = tm else {
        return (sched.grid == [1, 1, 1]).then(|| DenseTileSignature {
            global_shape: view.shape.clone(),
            local_shape: view.shape.clone(),
            axes: vec![None; rank],
        });
    };
    if tm.global_shape.len() != rank {
        return None;
    }
    let mut axes: Vec<Option<GridAxis>> = vec![None; rank];
    let mut used_grid = [false; 3];
    for m in &tm.mappings {
        if m.axis >= rank || axes[m.axis].is_some() {
            return None;
        }
        let TileIndexSource::Grid(ga) = m.source else {
            return None;
        };
        let gi = ga.index();
        if used_grid[gi] || m.step == 0 || m.step != view.shape[m.axis] {
            return None;
        }
        if u64::from(sched.grid[gi]) != tm.global_shape[m.axis].div_ceil(m.step) {
            return None;
        }
        used_grid[gi] = true;
        axes[m.axis] = Some(ga);
    }
    for (axis, &ga) in axes.iter().enumerate() {
        if ga.is_none() && view.shape[axis] != tm.global_shape[axis] {
            return None;
        }
    }
    for (gi, &used) in used_grid.iter().enumerate() {
        if !used && sched.grid[gi] != 1 {
            return None;
        }
    }
    Some(DenseTileSignature {
        global_shape: tm.global_shape.clone(),
        local_shape: view.shape.clone(),
        axes,
    })
}

fn lower_hook_program_to_loops(
    hprog: &HookProgram,
    global_dims: &[u64],
    in_tys: &[Ty],
    in_shapes: &[Vec<u64>],
    out_ty: Ty,
) -> Option<Loops> {
    if hprog.lanes() != 1
        || hprog.lane_kind(0) != HookKind::F32
        || hprog.outputs().len() != 1
        || hprog.outputs()[0].summed.is_some()
        || in_tys.len() != 1 + hprog.sides().len()
    {
        return None;
    }
    let rank = global_dims.len();
    if !(1..=3).contains(&rank) || global_dims.iter().any(|&d| d > u64::from(u32::MAX)) {
        return None;
    }
    let out_elems: u64 = global_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let mut inputs = Vec::with_capacity(in_tys.len());
    for (&ty, sh) in in_tys.iter().zip(in_shapes) {
        let count: u64 = sh.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
        inputs.push(Buffer { ty, count });
    }
    let outputs = vec![Buffer { ty: out_ty, count: out_elems }];
    let mut nodes: Vec<Node> = Vec::new();
    let linear = canonical_linear_index(global_dims);
    let mut push = |node: Node| -> usize {
        nodes.push(node);
        nodes.len() - 1
    };

    let mut lane0_node: Option<usize> = None;
    let mut side_nodes: HashMap<u8, usize> = HashMap::new();
    let mut mapped: Vec<usize> = Vec::with_capacity(hprog.nodes().len());

    let coord_dim = |c: HookCoordinate| -> Option<Index> {
        match (rank, c) {
            (1, HookCoordinate::Row) => Some(Index::constant(0)),
            (1, HookCoordinate::Col) => Some(Index::dim(0)),
            (2, HookCoordinate::Row) => Some(Index::dim(0)),
            (2, HookCoordinate::Col) => Some(Index::dim(1)),
            (3, HookCoordinate::Group) => Some(Index::dim(0)),
            (3, HookCoordinate::Row) => Some(Index::dim(1)),
            (3, HookCoordinate::Col) => Some(Index::dim(2)),
            (_, HookCoordinate::Group) => Some(Index::constant(0)),
            _ => None,
        }
    };

    for hnode in hprog.nodes() {
        let id = match *hnode {
            HookNode::Lane(0) => {
                if let Some(id) = lane0_node {
                    id
                } else {
                    let ld = push(Node::Load { input: 0, at: linear.clone() });
                    let f32_id = if in_tys[0] == Ty::F32 { ld } else { push(Node::Convert(Ty::F32, ld)) };
                    lane0_node = Some(f32_id);
                    f32_id
                }
            }
            HookNode::Side(s) => {
                if let Some(&id) = side_nodes.get(&s) {
                    id
                } else {
                    let side = hprog.sides().get(usize::from(s))?;
                    let inp_idx = 1 + usize::from(s);
                    if hook_dtype_to_ty(side.dtype) != Some(in_tys[inp_idx]) {
                        return None;
                    }
                    let at = hook_side_load_index(global_dims, side.index, &in_shapes[inp_idx])?;
                    let ld = push(Node::Load { input: inp_idx, at });
                    let val_id = match in_tys[inp_idx] {
                        Ty::F32 | Ty::Pred | Ty::U32 => ld,
                        Ty::Bf16 | Ty::F16 => push(Node::Convert(Ty::F32, ld)),
                        Ty::U8 => push(Node::Convert(Ty::U32, ld)),
                        _ => return None,
                    };
                    side_nodes.insert(s, val_id);
                    val_id
                }
            }
            HookNode::Coordinate(c) => {
                let cnt = push(Node::Count(coord_dim(c)?));
                push(Node::Convert(Ty::F32, cnt))
            }
            HookNode::Index(c) => {
                let cnt = push(Node::Count(coord_dim(c)?));
                push(Node::Convert(Ty::U32, cnt))
            }
            HookNode::Constant(bits) => push(Node::Const(Ty::F32, u64::from(bits))),
            HookNode::Integer(bits) => push(Node::Const(Ty::U32, u64::from(bits))),
            HookNode::Unary(op, a) => {
                let av = mapped[a.index()];
                match op {
                    HookUnary::Neg => push(Node::Unary(Unary::Negate, av)),
                    HookUnary::Abs => push(Node::Unary(Unary::Abs, av)),
                    HookUnary::Exp => push(Node::Unary(Unary::Exp, av)),
                    HookUnary::Exp2 => push(Node::Unary(Unary::Exp2, av)),
                    HookUnary::Log => push(Node::Unary(Unary::Log, av)),
                    HookUnary::Log2 => push(Node::Unary(Unary::Log2, av)),
                    HookUnary::Sqrt => push(Node::Unary(Unary::Sqrt, av)),
                    HookUnary::Rsqrt => push(Node::Unary(Unary::Rsqrt, av)),
                    HookUnary::Recip => {
                        let one = push(Node::Const(Ty::F32, 1.0f32.to_bits() as u64));
                        push(Node::Binary(Binary::Divide, one, av))
                    }
                    HookUnary::Tanh => push(Node::Unary(Unary::Tanh, av)),
                    HookUnary::Sigmoid => push(Node::Unary(Unary::Logistic, av)),
                    HookUnary::Silu => {
                        let sig = push(Node::Unary(Unary::Logistic, av));
                        push(Node::Binary(Binary::Multiply, av, sig))
                    }
                    HookUnary::Floor => push(Node::Unary(Unary::Floor, av)),
                    HookUnary::Ceil => push(Node::Unary(Unary::Ceil, av)),
                    HookUnary::RoundEven => push(Node::Unary(Unary::RoundEven, av)),
                    HookUnary::GeluTanh | HookUnary::Erf | HookUnary::Trunc => return None,
                }
            }
            HookNode::Binary(op, a, b) => {
                let (av, bv) = (mapped[a.index()], mapped[b.index()]);
                let lop = match op {
                    HookBinary::Add => Binary::Add,
                    HookBinary::Sub => Binary::Subtract,
                    HookBinary::Mul => Binary::Multiply,
                    HookBinary::Div => Binary::Divide,
                    HookBinary::Max => Binary::Maximum,
                    HookBinary::Min => Binary::Minimum,
                };
                push(Node::Binary(lop, av, bv))
            }
            HookNode::Bits(op, a, b) => {
                let (av, bv) = (mapped[a.index()], mapped[b.index()]);
                let lop = match op {
                    HookBits::And => Binary::And,
                    HookBits::Or => Binary::Or,
                    HookBits::Xor => Binary::Xor,
                    HookBits::Shl => Binary::ShiftLeft,
                    HookBits::Shr => Binary::ShiftRightLogical,
                    HookBits::Add => Binary::Add,
                    HookBits::Sub => Binary::Subtract,
                    HookBits::Mul => Binary::Multiply,
                };
                push(Node::Binary(lop, av, bv))
            }
            HookNode::Convert(op, a) => {
                let av = mapped[a.index()];
                match op {
                    HookConvert::ToF32 => push(Node::Convert(Ty::F32, av)),
                    HookConvert::ToU32 => push(Node::Convert(Ty::U32, av)),
                    HookConvert::FromBits => push(Node::Bitcast(Ty::F32, av)),
                    HookConvert::ToBits => push(Node::Bitcast(Ty::U32, av)),
                }
            }
            HookNode::Compare(op, a, b) => {
                let (av, bv) = (mapped[a.index()], mapped[b.index()]);
                let lop = match op {
                    HookCompare::Lt => Compare::Lt,
                    HookCompare::Le => Compare::Le,
                    HookCompare::Gt => Compare::Gt,
                    HookCompare::Ge => Compare::Ge,
                    HookCompare::Eq => Compare::Eq,
                    HookCompare::Ne => Compare::Ne,
                };
                push(Node::Compare(lop, av, bv))
            }
            HookNode::Logic(op, a, b) => {
                let (av, bv) = (mapped[a.index()], mapped[b.index()]);
                let lop = match op {
                    HookLogic::And => Binary::And,
                    HookLogic::Or => Binary::Or,
                };
                push(Node::Binary(lop, av, bv))
            }
            HookNode::Not(a) => push(Node::Unary(Unary::Not, mapped[a.index()])),
            HookNode::Select(p, a, b) => push(Node::Select(mapped[p.index()], mapped[a.index()], mapped[b.index()])),
            HookNode::Round(dt, a) => {
                let av = mapped[a.index()];
                match dt {
                    HookDtype::F32 => av,
                    HookDtype::Bf16 => {
                        let n = push(Node::Convert(Ty::Bf16, av));
                        push(Node::Convert(Ty::F32, n))
                    }
                    HookDtype::F16 => {
                        let n = push(Node::Convert(Ty::F16, av));
                        push(Node::Convert(Ty::F32, n))
                    }
                    _ => return None,
                }
            }
            HookNode::Lane(_) | HookNode::Entry(_, _) => return None,
        };
        mapped.push(id);
    }

    let out_spec = hprog.outputs()[0];
    if hook_dtype_to_ty(out_spec.dtype) != Some(out_ty) {
        return None;
    }
    let root = match hprog.nodes()[out_spec.value.index()] {
        HookNode::Round(dt, inner) if dt == out_spec.dtype => mapped[inner.index()],
        _ => mapped[out_spec.value.index()],
    };
    let stored = if out_ty == Ty::F32 { root } else { push(Node::Convert(out_ty, root)) };
    let part = Part {
        dims: global_dims.to_vec(),
        nodes,
        fold: None,
        stores: vec![Store::new(0, linear, stored)],
    };
    Some(Loops {
        inputs,
        outputs,
        parts: vec![part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    })
}

/// Lowers a validated single-role GMEM [`TiledProgram`] (`ScheduleOp::Elementwise` with/without
/// `TileOpAttachment::Hook`, or `ScheduleOp::Reduce` with `ReduceKind::{Sum, Max, RmsNorm}`) into
/// vectorized Stage 6 [`Loops`], preserving exact global tensor contracts while unlocking 16B
/// vector loads/stores, warp/block-cooperative reductions, and `FoldCache`.
pub fn tiled_program_to_loops(program: &TiledProgram) -> Result<Option<Loops>, TiledProgramError> {
    let _report = validate_tiled_program(program)?;
    let sched = &program.schedule;
    if sched.roles.len() > 1
        || !sched.rings.is_empty()
        || !sched.barriers.is_empty()
        || sched.ops.len() != 1
        || sched.precision == PrecisionMode::Accurate
    {
        return Ok(None);
    }
    if sched.views.iter().any(|v| {
        v.space != MemorySpace::Gmem
            || v.aliased_input.is_some()
            || !v.major_to_minor.iter().copied().eq(0..v.shape.len() as u32)
    }) {
        return Ok(None);
    }
    let view_map: BTreeMap<BufferId, &TensorView> = sched.views.iter().map(|v| (v.id, v)).collect();
    let tile_map_by_id: BTreeMap<BufferId, &ViewTileMap> =
        program.tile_maps.iter().map(|tm| (tm.view_id, tm)).collect();
    let expected_inputs: Vec<BufferId> = sched.views.iter().filter(|v| !v.is_output).map(|v| v.id).collect();
    let expected_outputs: Vec<BufferId> = sched.views.iter().filter(|v| v.is_output).map(|v| v.id).collect();

    match &sched.ops[0] {
        ScheduleOp::Elementwise { inputs, output, .. } => {
            if inputs.is_empty() || *inputs != expected_inputs || expected_outputs != [*output] {
                return Ok(None);
            }
            let Some(out_sig) =
                dense_tile_signature(sched, view_map[output], tile_map_by_id.get(output).copied())
            else {
                return Ok(None);
            };
            let Some(prim_sig) =
                dense_tile_signature(sched, view_map[&inputs[0]], tile_map_by_id.get(&inputs[0]).copied())
            else {
                return Ok(None);
            };
            if prim_sig != out_sig {
                return Ok(None);
            }
            let Some(out_ty) = scalar_dtype_to_ty(view_map[output].dtype) else {
                return Ok(None);
            };
            let Some(in_tys) = inputs
                .iter()
                .map(|id| scalar_dtype_to_ty(view_map[id].dtype))
                .collect::<Option<Vec<_>>>()
            else {
                return Ok(None);
            };
            if let Some(TileOpAttachment::Hook { program_canonical }) = program.op_attachments.get(&0) {
                // Hook sides in `cute/schedule.rs` are unmapped global tensors indexed by `(group, row, col)`.
                if inputs[1..].iter().any(|id| tile_map_by_id.contains_key(id)) {
                    return Ok(None);
                }
                let Ok(hprog) = HookProgram::parse(program_canonical) else {
                    return Ok(None);
                };
                let mut in_shapes = Vec::with_capacity(inputs.len());
                in_shapes.push(prim_sig.global_shape);
                for id in &inputs[1..] {
                    in_shapes.push(view_map[id].shape.clone());
                }
                return Ok(lower_hook_program_to_loops(&hprog, &out_sig.global_shape, &in_tys, &in_shapes, out_ty));
            }
            if program.op_attachments.contains_key(&0) {
                return Ok(None);
            }
            // Plain Elementwise without Hook attachment sums all inputs sharing the exact same
            // dense placement signature (global shape, local tile shape/steps, and grid axes).
            for id in &inputs[1..] {
                let Some(sig) = dense_tile_signature(sched, view_map[id], tile_map_by_id.get(id).copied()) else {
                    return Ok(None);
                };
                if sig != out_sig {
                    return Ok(None);
                }
            }
            if !is_tiled_float(out_ty) || !in_tys.iter().all(|&t| is_tiled_float(t)) {
                return Ok(None);
            }
            let out_shape = out_sig.global_shape;
            let Some(out_elems) = out_shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)) else {
                return Ok(None);
            };
            let linear = canonical_linear_index(&out_shape);
            let mut nodes = Vec::new();
            let mut acc = None;
            for (i, &ty) in in_tys.iter().enumerate() {
                nodes.push(Node::Load { input: i, at: linear.clone() });
                let mut cur = nodes.len() - 1;
                if ty != Ty::F32 {
                    nodes.push(Node::Convert(Ty::F32, cur));
                    cur = nodes.len() - 1;
                }
                acc = Some(match acc {
                    None => cur,
                    Some(prev) => {
                        nodes.push(Node::Binary(Binary::Add, prev, cur));
                        nodes.len() - 1
                    }
                });
            }
            let Some(mut root) = acc else {
                return Ok(None);
            };
            if out_ty != Ty::F32 {
                nodes.push(Node::Convert(out_ty, root));
                root = nodes.len() - 1;
            }
            let part = Part {
                dims: out_shape,
                nodes,
                fold: None,
                stores: vec![Store::new(0, linear, root)],
            };
            let buf_ins = in_tys.into_iter().map(|ty| Buffer { ty, count: out_elems }).collect();
            Ok(Some(Loops {
                inputs: buf_ins,
                outputs: vec![Buffer { ty: out_ty, count: out_elems }],
                parts: vec![part],
                in_place: Vec::new(),
                scalars: Vec::new(),
            }))
        }
        ScheduleOp::Reduce { src, dst, axis: 1, .. } => {
            let red_kind = match program.op_attachments.get(&0) {
                Some(TileOpAttachment::Reduce(k)) => *k,
                None => ReduceKind::Sum,
                _ => return Ok(None),
            };
            let Some(src_sig) =
                dense_tile_signature(sched, view_map[src], tile_map_by_id.get(src).copied())
            else {
                return Ok(None);
            };
            if src_sig.global_shape.len() != 2 || src_sig.axes[1].is_some() {
                return Ok(None);
            }
            let Some(dst_sig) =
                dense_tile_signature(sched, view_map[dst], tile_map_by_id.get(dst).copied())
            else {
                return Ok(None);
            };
            let (rows, cols) = (src_sig.global_shape[0], src_sig.global_shape[1]);
            let row_out_sig = DenseTileSignature {
                global_shape: vec![rows],
                local_shape: vec![src_sig.local_shape[0]],
                axes: vec![src_sig.axes[0]],
            };
            let (Some(in_ty), Some(out_ty)) = (
                scalar_dtype_to_ty(view_map[src].dtype),
                scalar_dtype_to_ty(view_map[dst].dtype),
            ) else {
                return Ok(None);
            };
            if !is_tiled_float(in_ty) || !is_tiled_float(out_ty) {
                return Ok(None);
            }
            match red_kind {
                ReduceKind::Sum | ReduceKind::Max => {
                    if expected_inputs != [*src] || expected_outputs != [*dst] || dst_sig != row_out_sig {
                        return Ok(None);
                    }
                    let (init_bits, bin_op) = match red_kind {
                        ReduceKind::Sum => (0.0f32.to_bits() as u64, Binary::Add),
                        ReduceKind::Max => (f32::NEG_INFINITY.to_bits() as u64, Binary::Maximum),
                        _ => unreachable!(),
                    };
                    let mut nodes = vec![
                        Node::Const(Ty::F32, init_bits),
                        Node::Held(0),
                        Node::Load { input: 0, at: Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]) },
                    ];
                    let elem = if in_ty == Ty::F32 {
                        2
                    } else {
                        nodes.push(Node::Convert(Ty::F32, 2));
                        nodes.len() - 1
                    };
                    nodes.push(Node::Binary(bin_op, 1, elem));
                    let next = nodes.len() - 1;
                    nodes.push(Node::Beside(0));
                    let beside = nodes.len() - 1;
                    nodes.push(Node::Binary(bin_op, 1, beside));
                    let joined = nodes.len() - 1;
                    let stored = if out_ty == Ty::F32 {
                        1
                    } else {
                        nodes.push(Node::Convert(out_ty, 1));
                        nodes.len() - 1
                    };
                    Ok(Some(single_part_fold_loops(
                        rows,
                        cols,
                        nodes,
                        next,
                        joined,
                        Vec::new(),
                        vec![Store::new(0, Index::dim(0), stored)],
                        vec![Buffer { ty: in_ty, count: rows * cols }],
                        vec![Buffer { ty: out_ty, count: rows }],
                    )))
                }
                ReduceKind::RmsNorm { weight_view, inv_view, eps_bits } => {
                    let mut want_in = vec![*src];
                    if let Some(w) = weight_view {
                        want_in.push(w);
                    }
                    let mut want_out = vec![*dst];
                    if let Some(inv) = inv_view {
                        want_out.push(inv);
                    }
                    if expected_inputs != want_in || expected_outputs != want_out || dst_sig != src_sig {
                        return Ok(None);
                    }
                    if let Some(w) = weight_view
                        && (tile_map_by_id.contains_key(&w) || view_map[&w].shape != [cols])
                    {
                        return Ok(None);
                    }
                    if let Some(inv) = inv_view
                        && dense_tile_signature(sched, view_map[&inv], tile_map_by_id.get(&inv).copied()).as_ref()
                            != Some(&row_out_sig)
                    {
                        return Ok(None);
                    }
                    let w_ty = match weight_view {
                        Some(w) => {
                            let Some(t) = scalar_dtype_to_ty(view_map[&w].dtype) else {
                                return Ok(None);
                            };
                            if !is_tiled_float(t) {
                                return Ok(None);
                            }
                            Some(t)
                        }
                        None => None,
                    };
                    let inv_ty = match inv_view {
                        Some(inv) => {
                            let Some(t) = scalar_dtype_to_ty(view_map[&inv].dtype) else {
                                return Ok(None);
                            };
                            if t != Ty::F32 {
                                return Ok(None);
                            }
                            Some(t)
                        }
                        None => None,
                    };
                    // 1-pass cooperative RMSNorm (`FoldCache` keeps `x` in registers up to D=8192 BF16).
                    let fold_at = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
                    let then_at = Index::ravel(&[Index::dim(0), Index::dim(2)], &[rows, cols]);
                    let mut nodes = vec![
                        Node::Const(Ty::F32, 0.0f32.to_bits() as u64),
                        Node::Const(Ty::F32, (1.0f32 / (cols as f32)).to_bits() as u64),
                        Node::Const(Ty::F32, u64::from(eps_bits)),
                        Node::Held(0),
                        Node::Load { input: 0, at: fold_at },
                    ];
                    let xf_fold = if in_ty == Ty::F32 {
                        4
                    } else {
                        nodes.push(Node::Convert(Ty::F32, 4));
                        nodes.len() - 1
                    };
                    nodes.push(Node::Binary(Binary::Multiply, xf_fold, xf_fold));
                    let xsq = nodes.len() - 1;
                    nodes.push(Node::Binary(Binary::Add, 3, xsq));
                    let next = nodes.len() - 1;
                    nodes.push(Node::Beside(0));
                    let beside = nodes.len() - 1;
                    nodes.push(Node::Binary(Binary::Add, 3, beside));
                    let joined = nodes.len() - 1;
                    nodes.push(Node::Binary(Binary::Multiply, 3, 1));
                    let msq = nodes.len() - 1;
                    nodes.push(Node::Binary(Binary::Add, msq, 2));
                    let veps = nodes.len() - 1;
                    nodes.push(Node::Unary(Unary::Rsqrt, veps));
                    let inv_node = nodes.len() - 1;
                    nodes.push(Node::Load { input: 0, at: then_at.clone() });
                    let x_then = nodes.len() - 1;
                    let xf_then = if in_ty == Ty::F32 {
                        x_then
                    } else {
                        nodes.push(Node::Convert(Ty::F32, x_then));
                        nodes.len() - 1
                    };
                    nodes.push(Node::Binary(Binary::Multiply, xf_then, inv_node));
                    let mut y_f = nodes.len() - 1;
                    if let Some(wt) = w_ty {
                        nodes.push(Node::Load { input: 1, at: Index::dim(2) });
                        let w_ld = nodes.len() - 1;
                        let wf = if wt == Ty::F32 {
                            w_ld
                        } else {
                            nodes.push(Node::Convert(Ty::F32, w_ld));
                            nodes.len() - 1
                        };
                        nodes.push(Node::Binary(Binary::Multiply, y_f, wf));
                        y_f = nodes.len() - 1;
                    }
                    let y_out = if out_ty == Ty::F32 {
                        y_f
                    } else {
                        nodes.push(Node::Convert(out_ty, y_f));
                        nodes.len() - 1
                    };
                    let mut stores = vec![Store::new(0, then_at, y_out)];
                    if inv_ty.is_some() {
                        stores.push(Store::new(1, Index::dim(0), inv_node));
                    }
                    let mut inputs = vec![Buffer { ty: in_ty, count: rows * cols }];
                    if let Some(wt) = w_ty {
                        inputs.push(Buffer { ty: wt, count: cols });
                    }
                    let mut outputs = vec![Buffer { ty: out_ty, count: rows * cols }];
                    if let Some(it) = inv_ty {
                        outputs.push(Buffer { ty: it, count: rows });
                    }
                    Ok(Some(single_part_fold_loops(
                        rows,
                        cols,
                        nodes,
                        next,
                        joined,
                        vec![cols],
                        stores,
                        inputs,
                        outputs,
                    )))
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn single_part_fold_loops(
    rows: u64,
    cols: u64,
    nodes: Vec<Node>,
    next: usize,
    joined: usize,
    then: Vec<u64>,
    stores: Vec<Store>,
    inputs: Vec<Buffer>,
    outputs: Vec<Buffer>,
) -> Loops {
    let fold = Fold {
        dims: vec![cols],
        inits: vec![0],
        next: vec![next],
        joined: vec![joined],
        then,
        stages: Vec::new(),
    };
    Loops {
        inputs,
        outputs,
        parts: vec![Part { dims: vec![rows], nodes, fold: Some(fold), stores }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    }
}

/// Source logical x coordinate of a schedule lowered onto a flat grid.
#[derive(Clone, Copy)]
pub(super) struct TileX {
    pub axis: usize,
    pub step: u64,
}

fn prepared(
    active: &mut std::borrow::Cow<'_, TiledProgram>, caps: TargetCapabilities,
) -> Result<(rime_schedule::verify::VerifiedReport, Option<Loops>), ScheduleLowerError> {
    let (report, plan) = TiledProgram::prepare_access(
        active, caps, ScheduleLowerError::Verify, ScheduleLowerError::OpContract,
    )?;
    validate_tiled_program_with_access_plan(active.as_ref(), Some(&plan))?;
    Ok((report, tiled_program_to_loops(active.as_ref())?))
}

fn emit_schedule(
    program: &TiledProgram, loops: &Loops, facts: NvidiaTargetFacts, parallel: Parallelism, launch: LoopsLaunch,
) -> Result<Option<GeneratedKernel>, EmitError<LoopsError>> {
    let mut tile = None;
    if let Some(DynamicWorkGate::Header(work)) = launch.dynamic_work {
        if work.axis != GridAxis::X { return Ok(None); }
        let schedule = &program.schedule;
        if program.grid_remap != GridRemap::Identity || schedule.cluster != [1, 1, 1] {
            // Remapped/clustered x uses the native schedule's physical prologue.
            return Ok(None);
        }
        let primary = match &schedule.ops[0] {
            ScheduleOp::Elementwise { inputs, .. } => inputs[0],
            ScheduleOp::Reduce { src, .. } => *src,
            _ => return Ok(None),
        };
        let mapping = program.tile_maps.iter().find(|map| map.view_id == primary)
            .and_then(|map| map.mappings.iter().find(|m| m.source == TileIndexSource::Grid(GridAxis::X)));
        tile = Some(match mapping {
            Some(m) => TileX { axis: m.axis, step: m.step },
            None => TileX { axis: 0, step: loops.parts[0].dims.first().copied().unwrap_or(1) },
        });
    }
    super::emit_grid(loops, facts, parallel, launch, tile).map(Some)
}

/// Vectorized NVIDIA `TiledScheduleLowerer` for Stage 6 tile-loops: certifies every [`TiledProgram`]
/// through `verify_schedule` + `validate_tiled_program_with_access_plan`, lowers eligible GMEM
/// elementwise/reduction tile-loops to 16B-vectorized `FoldCache`/block-cooperative PTX via
/// [`emit_planned`], and delegates TMA/MMA/SMEM/OnlineSoftmax/multi-role schedules to
/// [`lower_tiled_schedule`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LoopsTiledLowerer;

impl LoopsTiledLowerer {
    /// Emits a certified vectorized [`GeneratedKernel`] for a validated GMEM [`TiledProgram`]
    /// using caller-provided hardware `facts` and `parallel`, or returns `Ok(None)` when the
    /// program uses staged/MMA/multi-role ops outside the `Loops` fast path.
    pub fn emit_planned_tiled(
        program: &TiledProgram,
        facts: NvidiaTargetFacts,
        parallel: Parallelism,
    ) -> Result<Option<GeneratedKernel>, EmitError<LoopsError>> {
        Self::emit_planned_tiled_with_launch(program, facts, parallel, LoopsLaunch::default())
    }

    /// [`Self::emit_planned_tiled`], with optional [`LoopsLaunch`] dynamic-work gating and PDL.
    pub fn emit_planned_tiled_with_launch(
        program: &TiledProgram,
        facts: NvidiaTargetFacts,
        parallel: Parallelism,
        launch: LoopsLaunch,
    ) -> Result<Option<GeneratedKernel>, EmitError<LoopsError>> {
        let Some(caps) = target_caps_for(&facts) else { return Ok(None) };
        let mut active = program.normalize_zero_trip_loops().map_err(ScheduleLowerError::Verify)
            .map_err(|e| LoopsError::Malformed(e.to_string()))?;
        let (_, loops) = prepared(&mut active, caps).map_err(|e| LoopsError::Malformed(e.to_string()))?;
        let Some(loops) = loops else { return Ok(None) };
        emit_schedule(active.as_ref(), &loops, facts, parallel, launch)
    }

    /// Lowers `program` for `target` with explicit [`TiledLaunch`] dynamic-work gating and PDL
    /// roles, taking the vectorized `Loops` fast path where eligible and delegating staged/MMA
    /// schedules to `lower_tiled_schedule_with`.
    pub fn lower_tiled_with_launch(
        &self,
        program: &TiledProgram,
        target: TargetSm,
        launch: TiledLaunch,
    ) -> Result<LoweredSchedule, ScheduleLowerError> {
        let spec = rime_facts::catalog::target_for_sm(target)
            .map_err(|e| ScheduleLowerError::TargetLookup(e.to_string()))?;
        let caps = TargetCapabilities::from_target_spec(&spec);
        let mut active = program
            .normalize_zero_trip_loops()
            .map_err(ScheduleLowerError::Verify)?;
        let (report, loops) = prepared(&mut active, caps)?;
        if let Some(loops) = loops {
            let facts = NvidiaTargetFacts::for_sm(target)
                .map_err(|e| ScheduleLowerError::Emit(format!("{e:?}")))?;
            let parallel = Parallelism::of(&facts)
                .map_err(|e| ScheduleLowerError::Emit(format!("{e:?}")))?;
            let loops_launch = LoopsLaunch {
                dynamic_work: launch.dynamic_work.map(|binding| DynamicWorkGate::Header(WorkLaunch::tiles(WorkSource::Header(binding)))),
                uses_pdl: launch.uses_pdl,
            };
            if let Some(generated) = emit_schedule(active.as_ref(), &loops, facts, parallel, loops_launch)
                .map_err(|e| ScheduleLowerError::Emit(format!("{e:?}")))?
            {
                return Ok(LoweredSchedule::from_generated(generated, report));
            }
        }
        lower_tiled_schedule_with(program, target, launch)
    }
}

impl TiledScheduleLowerer for LoopsTiledLowerer {
    type Artifact = LoweredSchedule;
    type Error = ScheduleLowerError;
    type Target = TargetSm;

    fn lower_tiled(&self, program: &TiledProgram, target: &TargetSm) -> Result<LoweredSchedule, ScheduleLowerError> {
        self.lower_tiled_with_launch(program, *target, TiledLaunch::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::abi::GridDimRule;
    use crate::codegen::cute::schedule::NvidiaPtxLowerer;
    use crate::codegen::machine::launch::{ParamVal, try_run_ptx_stmts};

    fn run_lowered(lowered: &LoweredSchedule, bufs: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        let stmts = lowered.kernel.body.stmts().expect("parse lowered PTX");
        let gx = match lowered.abi.grid_rules[0] {
            GridDimRule::Fixed(g) => g,
            other => panic!("expected fixed grid_x, got {other:?}"),
        };
        let gy = match lowered.abi.grid_rules[1] {
            GridDimRule::Fixed(g) => g,
            other => panic!("expected fixed grid_y, got {other:?}"),
        };
        let gz = match lowered.abi.grid_rules[2] {
            GridDimRule::Fixed(g) => g,
            other => panic!("expected fixed grid_z, got {other:?}"),
        };
        let args: Vec<(&str, ParamVal)> = lowered
            .kernel
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), ParamVal::Buf(i)))
            .collect();
        let threads = lowered.abi.required_block[0]
            * lowered.abi.required_block[1]
            * lowered.abi.required_block[2];
        try_run_ptx_stmts(stmts, None, [gx, gy, gz], [1, 1, 1], threads, lowered.smem_bytes, &args, bufs)
            .expect("run lowered PTX")
            .buffers
    }

    fn to_f32_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn from_f32_bytes(bs: &[u8]) -> Vec<f32> {
        bs.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    }

    #[test]
    fn stage6_loops_roundtrip_through_tiled_program_matches_nvidia_ptx_lowerer() {
        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).expect("sm103a facts");

        // 1. Multi-tile odd-tail 2D hooked elementwise (`sigmoid(x) * x + col_bias[c]`, `[23, 21]`
        //    over `16×16` tiles -> `grid = [2, 2, 1]`): assert BOTH `tiled_program_to_loops` returns
        //    `Some` (no silent fallback) AND `LoopsTiledLowerer` == `NvidiaPtxLowerer` on asymmetric data.
        let (rows, cols) = (23u64, 21u64);
        let at_rc = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
        let ew_loops = Loops {
            inputs: vec![
                Buffer { ty: Ty::F32, count: rows * cols },
                Buffer { ty: Ty::F32, count: cols },
            ],
            outputs: vec![Buffer { ty: Ty::F32, count: rows * cols }],
            parts: vec![Part {
                dims: vec![rows, cols],
                nodes: vec![
                    Node::Load { input: 0, at: at_rc.clone() },
                    Node::Load { input: 1, at: Index::dim(1) },
                    Node::Unary(Unary::Logistic, 0),
                    Node::Binary(Binary::Multiply, 0, 2),
                    Node::Binary(Binary::Add, 3, 1),
                ],
                fold: None,
                stores: vec![Store::new(0, at_rc, 4)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let tp = loops_to_tiled_program(&ew_loops, &facts)
            .expect("lift elementwise loops")
            .expect("eligible elementwise TiledProgram");
        assert_eq!(tp.schedule.grid, [2, 2, 1], "23x21 over 16x16 must exercise multi-tile odd tail");
        assert!(
            tiled_program_to_loops(&tp).expect("fast-path check ew").is_some(),
            "23x21 hooked elementwise TiledProgram must take vectorized Loops fast path"
        );
        let lowered_loops = LoopsTiledLowerer.lower_tiled(&tp, &sm).expect("LoopsTiledLowerer ew");
        let lowered_cute = NvidiaPtxLowerer.lower_tiled(&tp, &sm).expect("NvidiaPtxLowerer ew");

        let x: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i / cols as usize) as f32) * 0.17 - ((i % cols as usize) as f32) * 0.11 + 0.25)
            .collect();
        let b: Vec<f32> = (0..cols as usize).map(|c| (c as f32) * 0.13 - 0.5).collect();
        let out_loops = from_f32_bytes(&run_lowered(&lowered_loops, vec![to_f32_bytes(&x), to_f32_bytes(&b), vec![0u8; x.len() * 4]])[2]);
        let out_cute = from_f32_bytes(&run_lowered(&lowered_cute, vec![to_f32_bytes(&x), to_f32_bytes(&b), vec![0u8; x.len() * 4]])[2]);
        for i in 0..x.len() {
            let want = x[i] / (1.0 + (-x[i]).exp()) + b[i % cols as usize];
            assert!((out_loops[i] - want).abs() < 1e-5, "loops ew[{i}]: {} vs {want}", out_loops[i]);
            assert!((out_loops[i] - out_cute[i]).abs() < 1e-5, "loops vs cute ew[{i}]: {} vs {}", out_loops[i], out_cute[i]);
        }

        // 2. Multi-tile odd-tail 2D row `Sum` and `Max` reductions (`[35, 64] -> [35]`, `grid = [2, 1, 1]`):
        //    Loops -> TiledProgram -> BOTH fast-path `LoopsTiledLowerer` AND `NvidiaPtxLowerer` agree.
        let (r_rows, r_cols) = (35u64, 64u64);
        let at_red = Index::ravel(&[Index::dim(0), Index::dim(1)], &[r_rows, r_cols]);
        for (bin, init) in [(Binary::Add, 0.0f32), (Binary::Maximum, f32::NEG_INFINITY)] {
            let red_loops = single_part_fold_loops(
                r_rows,
                r_cols,
                vec![
                    Node::Const(Ty::F32, init.to_bits() as u64),
                    Node::Held(0),
                    Node::Load { input: 0, at: at_red.clone() },
                    Node::Binary(bin, 1, 2),
                    Node::Beside(0),
                    Node::Binary(bin, 1, 4),
                ],
                3,
                5,
                Vec::new(),
                vec![Store::new(0, Index::dim(0), 1)],
                vec![Buffer { ty: Ty::F32, count: r_rows * r_cols }],
                vec![Buffer { ty: Ty::F32, count: r_rows }],
            );
            let tp_red = loops_to_tiled_program(&red_loops, &facts)
                .expect("lift row reduce")
                .expect("eligible row reduce TiledProgram");
            assert_eq!(tp_red.schedule.grid, [2, 1, 1], "35 rows over tile_rows=32 must span 2 CTAs");
            assert!(
                tiled_program_to_loops(&tp_red).expect("fast-path check red").is_some(),
                "35x64 row reduce TiledProgram must take vectorized Loops fast path"
            );
            let l_loops = LoopsTiledLowerer.lower_tiled(&tp_red, &sm).expect("LoopsTiledLowerer red");
            let l_cute = NvidiaPtxLowerer.lower_tiled(&tp_red, &sm).expect("NvidiaPtxLowerer red");
            let rx: Vec<f32> = (0..(r_rows * r_cols) as usize)
                .map(|i| ((i * 7 + (i / r_cols as usize) * 3) % 23) as f32 * 0.25 - 2.5)
                .collect();
            let o_loops = from_f32_bytes(&run_lowered(&l_loops, vec![to_f32_bytes(&rx), vec![0u8; r_rows as usize * 4]])[1]);
            let o_cute = from_f32_bytes(&run_lowered(&l_cute, vec![to_f32_bytes(&rx), vec![0u8; r_rows as usize * 4]])[1]);
            let mut header = DynamicWorkHeader::new();
            header.num_tiles_x = 1;
            let gated = LoopsTiledLowerer.lower_tiled_with_launch(&tp_red, sm, TiledLaunch {
                dynamic_work: Some(DynamicWorkBinding::global_tiles()), uses_pdl: false,
            }).unwrap();
            let active = run_lowered(&gated, vec![to_f32_bytes(&rx), vec![0; r_rows as usize * 4],
                header.to_le_bytes().to_vec()]);
            assert_eq!(&from_f32_bytes(&active[1])[..32], &o_loops[..32]);
            assert!(active[1][32 * 4..].iter().all(|&v| v == 0));
            for r in 0..r_rows as usize {
                assert!(
                    (o_loops[r] - o_cute[r]).abs() < 1e-4,
                    "reduce {bin:?} row {r}: loops={} vs cute={}",
                    o_loops[r],
                    o_cute[r]
                );
            }
        }

        // 3. Direct GMEM `ReduceKind::RmsNorm` TiledProgram lowers to vectorized 1-pass `FoldCache`
        //    Loops PTX via `LoopsTiledLowerer` and matches `NvidiaPtxLowerer`.
        let (n_rows, n_cols) = (2u64, 64u64);
        let eps = 1e-5f32;
        let mut rn_att = BTreeMap::new();
        rn_att.insert(
            0,
            TileOpAttachment::Reduce(ReduceKind::RmsNorm {
                weight_view: Some(1),
                inv_view: Some(3),
                eps_bits: eps.to_bits(),
            }),
        );
        let rn_prog = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "tiled_gmem_rmsnorm",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [1, 1, 1],
                256,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![n_rows, n_cols], &["r", "c"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![n_cols], &["c"], MemorySpace::Gmem, false),
                    TensorView::row_major(2, ScalarDType::F32, vec![n_rows, n_cols], &["r", "c"], MemorySpace::Gmem, true),
                    TensorView::row_major(3, ScalarDType::F32, vec![n_rows], &["r"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::Reduce { src: 0, dst: 2, axis: 1, role: 0 }],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: Vec::new(),
            op_attachments: rn_att,
            physical_layout: None,
        };
        assert!(
            tiled_program_to_loops(&rn_prog).expect("fast-path check rmsnorm").is_some(),
            "GMEM RmsNorm TiledProgram must take vectorized Loops fast path"
        );
        let rn_loops = LoopsTiledLowerer.lower_tiled(&rn_prog, &sm).expect("LoopsTiledLowerer rmsnorm");
        let rn_cute = NvidiaPtxLowerer.lower_tiled(&rn_prog, &sm).expect("NvidiaPtxLowerer rmsnorm");
        let nx: Vec<f32> = (0..(n_rows * n_cols) as usize).map(|i| (i as f32) * 0.05 - 1.5).collect();
        let nw: Vec<f32> = (0..n_cols as usize).map(|c| 0.5 + (c as f32) * 0.02).collect();
        let res_l = run_lowered(&rn_loops, vec![to_f32_bytes(&nx), to_f32_bytes(&nw), vec![0u8; nx.len() * 4], vec![0u8; n_rows as usize * 4]]);
        let res_c = run_lowered(&rn_cute, vec![to_f32_bytes(&nx), to_f32_bytes(&nw), vec![0u8; nx.len() * 4], vec![0u8; n_rows as usize * 4]]);
        let (yl, yc) = (from_f32_bytes(&res_l[2]), from_f32_bytes(&res_c[2]));
        let (il, ic) = (from_f32_bytes(&res_l[3]), from_f32_bytes(&res_c[3]));
        for i in 0..yl.len() {
            assert!((yl[i] - yc[i]).abs() < 1e-4, "rmsnorm y[{i}]: {} vs {}", yl[i], yc[i]);
        }
        for r in 0..il.len() {
            assert!((il[r] - ic[r]).abs() < 1e-4, "rmsnorm inv[{r}]: {} vs {}", il[r], ic[r]);
        }

        // 4. Non-eligible Loops (`in_place` update, mismatched fold join, malformed index) cleanly
        //    return `Ok(None)` without panicking.
        let mut ip_loops = ew_loops.clone();
        ip_loops.in_place.push((0, 0));
        assert!(loops_to_tiled_program(&ip_loops, &facts).expect("in_place check").is_none());

        let mut malformed_loops = ew_loops;
        malformed_loops.parts[0].stores[0].of = 999;
        assert!(loops_to_tiled_program(&malformed_loops, &facts).expect("malformed check").is_none());

        let bad_join_loops = single_part_fold_loops(
            r_rows,
            r_cols,
            vec![
                Node::Const(Ty::F32, 0.0f32.to_bits() as u64),
                Node::Held(0),
                Node::Load { input: 0, at: at_red },
                Node::Binary(Binary::Add, 1, 2),
                Node::Beside(0),
                Node::Binary(Binary::Maximum, 1, 4),
            ],
            3,
            5,
            Vec::new(),
            vec![Store::new(0, Index::dim(0), 1)],
            vec![Buffer { ty: Ty::F32, count: r_rows * r_cols }],
            vec![Buffer { ty: Ty::F32, count: r_rows }],
        );
        assert!(
            loops_to_tiled_program(&bad_join_loops, &facts).expect("mismatched join").is_none(),
            "Add fold joined by Maximum must decline TiledProgram lifting"
        );

        // 5. Subnormal FP16 constant (`0x0003` = `3 * 2^-24`) lifts bit-exact via `semantics::convert`
        //    and executes identically through `LoopsTiledLowerer` and `NvidiaPtxLowerer`.
        let sub_loops = Loops {
            inputs: vec![Buffer { ty: Ty::F32, count: 4 }],
            outputs: vec![Buffer { ty: Ty::F32, count: 4 }],
            parts: vec![Part {
                dims: vec![4],
                nodes: vec![
                    Node::Load { input: 0, at: Index::dim(0) },
                    Node::Const(Ty::F16, 0x0003),
                    Node::Convert(Ty::F32, 1),
                    Node::Binary(Binary::Add, 0, 2),
                ],
                fold: None,
                stores: vec![Store::new(0, Index::dim(0), 3)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let tp_sub = loops_to_tiled_program(&sub_loops, &facts)
            .expect("lift subnormal FP16 const")
            .expect("eligible FP16 subnormal TiledProgram");
        let sub_l = LoopsTiledLowerer.lower_tiled(&tp_sub, &sm).expect("LoopsTiledLowerer subnormal");
        let sub_c = NvidiaPtxLowerer.lower_tiled(&tp_sub, &sm).expect("NvidiaPtxLowerer subnormal");
        let zeros = to_f32_bytes(&[0.0, 1.0, -1.0, 2.0]);
        let want_sub = 3.0f32 * (-24.0f32).exp2();
        let got_sl = from_f32_bytes(&run_lowered(&sub_l, vec![zeros.clone(), vec![0u8; 16]])[1]);
        let got_sc = from_f32_bytes(&run_lowered(&sub_c, vec![zeros, vec![0u8; 16]])[1]);
        assert_eq!(got_sl[0].to_bits(), want_sub.to_bits(), "subnormal 0x0003 must equal exact 3*2^-24");
        assert_eq!(got_sl, got_sc);

        let make_elem_tiled = |name: &str,
                               grid: [u32; 3],
                               views: Vec<TensorView>,
                               inputs: Vec<u32>,
                               output: u32,
                               tile_maps: Vec<ViewTileMap>,
                               op_attachments: BTreeMap<usize, TileOpAttachment>| {
            TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    name,
                    KernelFamily::Reduction,
                    LaunchVariant::Main,
                    grid,
                    32,
                    views,
                    vec![ScheduleOp::elementwise(inputs, output, 0)],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps,
                op_attachments,
                physical_layout: None,
            }
        };
        let make_2d_map = |view_id: u32, global_shape: Vec<u64>, a0: GridAxis, s0: u64, a1: GridAxis, s1: u64| {
            ViewTileMap {
                view_id,
                global_shape,
                mappings: vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(a0), step: s0 },
                    TileDimMap { axis: 1, source: TileIndexSource::Grid(a1), step: s1 },
                ],
            }
        };

        // 6. Asymmetric transposed `ViewTileMap`s (`input` driven `(Y, X)` vs `output` `(X, Y)` on
        //    2×2 grid, 1×1 tile, 2×2 global): `tiled_program_to_loops` declines and `LoopsTiledLowerer`
        //    delegates cleanly to `NvidiaPtxLowerer`, producing exact transpose `[[1,3],[2,4]]`.
        let transpose_prog = make_elem_tiled(
            "tiled_transposed_2x2",
            [2, 2, 1],
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![1, 1], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![1, 1], &["r", "c"], MemorySpace::Gmem, true),
            ],
            vec![0],
            1,
            vec![
                make_2d_map(0, vec![2, 2], GridAxis::Y, 1, GridAxis::X, 1),
                make_2d_map(1, vec![2, 2], GridAxis::X, 1, GridAxis::Y, 1),
            ],
            BTreeMap::new(),
        );
        assert!(
            tiled_program_to_loops(&transpose_prog).expect("transpose check").is_none(),
            "transposed ViewTileMaps must not take the identity loops fast path"
        );
        let tr_l = LoopsTiledLowerer.lower_tiled(&transpose_prog, &sm).expect("delegate transpose");
        let tr_out = from_f32_bytes(
            &run_lowered(&tr_l, vec![to_f32_bytes(&[1.0, 2.0, 3.0, 4.0]), vec![0u8; 16]])[1],
        );
        assert_eq!(tr_out, vec![1.0, 3.0, 2.0, 4.0]);

        // 7. Mismatched local tile shapes (`[3, 4]` input vs `[4, 3]` output over `[5, 5]` global
        //    on `[2, 2, 1]` grid, both axes `(X, Y)`): `tiled_program_to_loops` must decline and
        //    delegate so CTA 0 local flat 3 stores `input[0, 3]` into `out[1, 0]` matching CuTe.
        let rect_prog = make_elem_tiled(
            "tiled_rect_5x5",
            [2, 2, 1],
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![3, 4], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![4, 3], &["r", "c"], MemorySpace::Gmem, true),
            ],
            vec![0],
            1,
            vec![
                make_2d_map(0, vec![5, 5], GridAxis::X, 3, GridAxis::Y, 4),
                make_2d_map(1, vec![5, 5], GridAxis::X, 4, GridAxis::Y, 3),
            ],
            BTreeMap::new(),
        );
        assert!(
            tiled_program_to_loops(&rect_prog).expect("rect check").is_none(),
            "mismatched local tile shapes [3,4] vs [4,3] must decline Loops fast path"
        );
        let rect_in: Vec<f32> = (0..25).map(|i| i as f32).collect();
        let rect_l = LoopsTiledLowerer.lower_tiled(&rect_prog, &sm).expect("delegate rect");
        let rect_c = NvidiaPtxLowerer.lower_tiled(&rect_prog, &sm).expect("cute rect");
        let rect_ol = from_f32_bytes(&run_lowered(&rect_l, vec![to_f32_bytes(&rect_in), vec![0u8; 100]])[1]);
        let rect_oc = from_f32_bytes(&run_lowered(&rect_c, vec![to_f32_bytes(&rect_in), vec![0u8; 100]])[1]);
        assert_eq!(rect_ol, rect_oc);
        assert_eq!(rect_ol[5], rect_in[3], "CTA 0 flat 3 must store input[0,3] into out[1,0]");

        // 8. Hook side exact dtype contract: an F16 side buffer for a BF16 hook side must decline
        //    the Loops fast path and fail in `LoopsTiledLowerer` just like `NvidiaPtxLowerer`.
        let mut hb = HookBuilder::new(1);
        let hl = hb.lane(0).unwrap();
        let hs = hb.side(HookDtype::Bf16, HookIndex::ELEMENT).unwrap();
        let ha = hb.binary(HookBinary::Add, hl, hs).unwrap();
        hb.output(ha, HookDtype::F32).unwrap();
        let hp = hb.finish().unwrap();
        let mut bad_att = BTreeMap::new();
        bad_att.insert(0, TileOpAttachment::Hook { program_canonical: hp.canonical() });
        let bad_side_prog = make_elem_tiled(
            "tiled_bad_side_dtype",
            [1, 1, 1],
            vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F16, vec![4, 4], &["r", "c"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["r", "c"], MemorySpace::Gmem, true),
            ],
            vec![0, 1],
            2,
            Vec::new(),
            bad_att,
        );
        assert!(tiled_program_to_loops(&bad_side_prog).expect("bad side check").is_none());
        assert!(LoopsTiledLowerer.lower_tiled(&bad_side_prog, &sm).is_err());

        // 9. DynamicWorkHeader gating + PDL on BOTH `LoopsTiledLowerer::lower_tiled_with_launch`
        //    (`p_dyn_hdr` ABI) and `emit_planned_with_launch` (bound stage word, unlimited
        //    per-stage limits): active CTAs compute exact results while gated-off CTAs leave zeroed
        //    tail tiles untouched, and `griddepcontrol` PDL producer/consumer roles verify cleanly.
        use rime_schedule::dynamic_work::{DynamicWorkBinding, DynamicWorkHeader};
        let n_big = 4 * 1024u64; // 4096 f32 = 1024 vec4 = 4 CTAs of 256 threads
        let big_loops = Loops {
            inputs: vec![Buffer { ty: Ty::F32, count: n_big }],
            outputs: vec![Buffer { ty: Ty::F32, count: n_big }],
            parts: vec![Part {
                dims: vec![n_big],
                nodes: vec![
                    Node::Load { input: 0, at: Index::dim(0) },
                    Node::Const(Ty::F32, 1.0f32.to_bits() as u64),
                    Node::Binary(Binary::Add, 0, 1),
                ],
                fold: None,
                stores: vec![Store::new(0, Index::dim(0), 2)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let parallel = Parallelism::of(&facts).expect("parallelism");
        let gated_word = super::super::emit_planned_with_launch(
            &big_loops,
            facts,
            parallel,
            LoopsLaunch { dynamic_work: Some(DynamicWorkGate::Bound { projection: None, results: rime_schedule::dynamic_work::ResultExtent::Full }), uses_pdl: true },
        )
        .expect("emit gated Word loops with PDL");
        gated_word.verify_emission().unwrap();
        let mut changed = gated_word.clone();
        changed.formal_abi.zeroed_ret_indices.clear();
        assert!(changed.verify_emission().is_err());
        assert!(changed.with_mma_throughput().is_err());
        let roles = crate::codegen::abi::ptx_entry_pdl_roles(&gated_word.ptx_text, &gated_word.symbol);
        assert!(roles.producer && roles.consumer, "loops PDL roles: {roles:?}");
        assert_eq!(gated_word.formal_abi.zeroed_ret_indices, vec![0]);
        assert_eq!(gated_word.formal_abi.arg_specs.len(), 2);
        let gx = match gated_word.formal_abi.grid_rules[0] {
            GridDimRule::Fixed(g) => g,
            other => panic!("expected fixed grid_x, got {other:?}"),
        };
        assert_eq!(gx, 4, "4096 f32 vec4 must launch 4 CTAs");
        let kernel = &gated_word.module.kernels[0];
        let stmts = kernel.body.stmts().expect("parse gated loops PTX");
        let x_big: Vec<f32> = (0..n_big as usize).map(|i| (i as f32) * 0.25 + 1.0).collect();
        for active_ctas in [0u32, 1, 2, 4] {
            let params: Vec<(&str, ParamVal)> = kernel
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| (p.name.as_str(), ParamVal::Buf(i)))
                .collect();
            let out = try_run_ptx_stmts(
                stmts,
                None,
                [gx, 1, 1],
                [1, 1, 1],
                gated_word.formal_abi.required_block[0],
                gated_word.smem_bytes,
                &params,
                vec![
                    to_f32_bytes(&x_big),
                    vec![0u8; n_big as usize * 4],
                    active_ctas.to_le_bytes().to_vec(),
                ],
            )
            .expect("run gated Word loops");
            let got = from_f32_bytes(&out.buffers[1]);
            let cutoff = (active_ctas as usize) * 1024;
            for (i, &v) in got.iter().enumerate() {
                let want = if i < cutoff { x_big[i] + 1.0 } else { 0.0 };
                assert_eq!(v, want, "Word gate active_ctas={active_ctas} elem {i}");
            }
        }

        // `LoopsTiledLowerer::lower_tiled_with_launch` with `DynamicWorkBinding::global_tiles()`
        // (`p_dyn_hdr` ABI) matches `DynamicWorkHeader::num_tiles_x` and gates tail CTAs cleanly.
        for dims in [vec![32, 1024], vec![3, 24, 32]] {
            let n = dims.iter().product::<u64>();
            let axes = (0..dims.len()).map(Index::dim).collect::<Vec<_>>();
            let at = Index::ravel(&axes, &dims);
            let mut source = big_loops.clone();
            source.inputs[0].count = n;
            source.outputs[0].count = n;
            source.parts[0].nodes[0] = Node::Load { input: 0, at: at.clone() };
            source.parts[0].stores[0] = Store::new(0, at, 2);
            source.parts[0].dims.clone_from(&dims);
            let tiled = loops_to_tiled_program(&source, &facts).unwrap().unwrap();
            let binding = DynamicWorkBinding::global_tiles();
            let generated = LoopsTiledLowerer::emit_planned_tiled_with_launch(
                &tiled, facts, parallel, LoopsLaunch {
                    dynamic_work: Some(DynamicWorkGate::Header(WorkLaunch::tiles(WorkSource::Header(binding)))), ..Default::default()
                }
            ).unwrap().unwrap();
            let lowered = LoopsTiledLowerer.lower_tiled_with_launch(&tiled, sm,
                TiledLaunch { dynamic_work: Some(binding), uses_pdl: false }).unwrap();
            assert_eq!(generated.ptx_text, lowered.ptx_text);
            let mut hdr = DynamicWorkHeader::new();
            hdr.num_tiles_x = 1;
            let result = run_lowered(&lowered, vec![vec![0; n as usize * 4], vec![0; n as usize * 4],
                hdr.to_le_bytes().to_vec()]);
            let active = tiled.schedule.views[0].shape[0] * (n / dims[0]);
            for (i, v) in from_f32_bytes(&result[1]).into_iter().enumerate() {
                assert_eq!(v, if i < active as usize { 1.0 } else { 0.0 });
            }
        }
        let tp_big = loops_to_tiled_program(&big_loops, &facts)
            .expect("lift big loops")
            .expect("eligible 1D TiledProgram");
        assert_eq!(tp_big.schedule.grid, [gx, 1, 1]);
        // Replay the same capacity with partial, idle and early-exit
        // prefixes. Active results must never clear inactive storage.
        let work = WorkLaunch::rows(std::num::NonZeroU32::new(1024).unwrap()).active_only();
        let prefix = LoopsTiledLowerer::emit_planned_tiled_with_launch(
            &tp_big, facts, parallel, LoopsLaunch {
                dynamic_work: Some(DynamicWorkGate::Header(work)), uses_pdl: true,
            }
        ).unwrap().unwrap();
        assert!(prefix.formal_abi.zeroed_ret_indices.is_empty());
        let domain = super::super::loop_domain(1, gx).unwrap();
        let entry = &prefix.module.kernels[0];
        let params: Vec<_> = entry.params.iter().enumerate().map(|(i, p)| (p.name.as_str(), ParamVal::Buf(i))).collect();
        for (rows, enabled, early) in [(0, true, false), (1025, true, false), (4096, false, false), (4096, true, true)] {
            let mut hdr = DynamicWorkHeader::new();
            hdr.active_rows = rows;
            if !enabled { hdr.flags = 0; }
            if early {
                hdr.flags |= rime_schedule::dynamic_work::DYN_FLAG_EARLY_EXIT_ENABLED;
                hdr.early_exit_flag = 1;
            }
            let active = domain.replay(work, &hdr, &[], &[], &[]).unwrap();
            let result = try_run_ptx_stmts(
                entry.body.stmts().unwrap(), None, [domain.workers(), 1, 1], [1; 3],
                prefix.formal_abi.required_block[0], prefix.smem_bytes, &params,
                vec![to_f32_bytes(&x_big), vec![0xac; n_big as usize * 4], hdr.to_le_bytes().to_vec()],
            ).unwrap();
            for (i, word) in result.buffers[1].as_chunks::<4>().0.iter().enumerate() {
                let expected = if i < active.tiles() as usize * 1024 { (x_big[i] + 1.).to_le_bytes() } else { [0xac; 4] };
                assert_eq!(*word, expected);
            }
        }
        let lowered_gated = LoopsTiledLowerer
            .lower_tiled_with_launch(
                &tp_big,
                sm,
                TiledLaunch { dynamic_work: Some(DynamicWorkBinding::global_tiles()), uses_pdl: true },
            )
            .expect("lower gated TiledProgram via LoopsTiledLowerer");
        let roles_tp = crate::codegen::abi::ptx_entry_pdl_roles(&lowered_gated.ptx_text, &lowered_gated.kernel.name);
        assert!(roles_tp.producer && roles_tp.consumer, "tiled loops PDL roles: {roles_tp:?}");
        assert_eq!(lowered_gated.abi.zeroed_ret_indices, vec![0]);
        let page = lowered_gated.abi.arg_specs.last().unwrap();
        assert_eq!(page.dtype_mask, super::super::dtype_bit(super::super::BufferDType::U8));
        assert_eq!(page.dims[0], super::super::DimConstraint::Fixed(size_of::<DynamicWorkHeader>() as u64));
        let mut hdr = DynamicWorkHeader::new();
        hdr.num_tiles_x = 2;
        let out_tp = run_lowered(
            &lowered_gated,
            vec![to_f32_bytes(&x_big), vec![0u8; n_big as usize * 4], hdr.to_le_bytes().to_vec()],
        );
        let got_tp = from_f32_bytes(&out_tp[1]);
        for (i, &v) in got_tp.iter().enumerate() {
            let want = if i < 2048 { x_big[i] + 1.0 } else { 0.0 };
            assert_eq!(v, want, "p_dyn_hdr tiled loops elem {i}");
        }
    }
}
