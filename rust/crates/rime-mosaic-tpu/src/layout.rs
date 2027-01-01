//! TPU VMEM tile & Mosaic `BlockSpec` layout derivation backed by `rime-cute`.
//!
//! Derives `(sublanes=8, lanes=128)` VREG tile shapes, MXU padding dimensions (`128x128` on
//! `v5e`/`v5p`, `256x256` on `v6e`/`tpu7x`), Mosaic `#tpu.memory_space<...>` tags, and
//! `dimension_semantics` / `window_params` directly from `KernelSchedule` and `TpuCapabilities`.

use std::collections::BTreeMap;

use rime_cute::{IntTuple, Layout};
use rime_facts::TargetSm;
use rime_schedule::batched_graph::{
    BatchedChunkRecurrenceConfig, RaggedGroupedGemmConfig, build_tiled_batched_chunk_recurrence_bwd,
    build_tiled_batched_chunk_recurrence_fwd,
};
use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleOp, TensorView, TpuCapabilities,
};
use rime_schedule::tile_graph::{
    DrainMode, FlashAttentionConfig, GridRemap, TileOpAttachment, TiledProgram,
    build_tiled_bhsd_flash_attention_bwd, build_tiled_bhsd_flash_attention_fwd,
};

/// Derived TPU VMEM/VREG tile layout for one [`TensorView`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuTileLayout {
    pub view_id: u32,
    pub memory_space_attr: &'static str,
    pub mlir_elem_type: &'static str,
    /// Logical shape padded to `(vreg_sublanes, vreg_lanes)` when staged in VMEM.
    pub tiled_shape: Vec<u64>,
    /// Canonical `rime-cute` hierarchical layout mapping logical coordinates to flat elements.
    pub cute_layout: Layout,
    pub vmem_bytes: u64,
}

/// Mosaic TPU grid & window descriptor derived from [`KernelSchedule`].
///
/// `grid` records the logical tile grid (`[gx, gy, gz]`), while `launch_bounds` &
/// `dimension_semantics` describe the actual Mosaic invocation grid (`[1, 1, 1]` `"arbitrary"`
/// whenever the lowered body owns the grid via in-body `scf.for` loops, preventing double grid
/// execution).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpecDesc {
    pub grid: [u32; 3],
    pub launch_bounds: [u32; 3],
    pub dimension_semantics: Vec<&'static str>,
    pub mxu_tile: (u32, u32),
    pub vreg_tile: (u32, u32),
}

/// JAX passes logical booleans across the Mosaic boundary as int32.
/// Predicate values computed inside a kernel remain i1.
pub const fn storage_dtype(dtype: ScalarDType) -> ScalarDType {
    match dtype {
        ScalarDType::Bool => ScalarDType::I32,
        other => other,
    }
}

/// Maps `ScalarDType` to its canonical MLIR scalar type token.
pub const fn scalar_dtype_to_mlir(dt: ScalarDType) -> &'static str {
    match dt {
        ScalarDType::Bf16 => "bf16",
        ScalarDType::F16 => "f16",
        ScalarDType::F32 => "f32",
        ScalarDType::F64 => "f64",
        ScalarDType::F8E4M3 => "f8E4M3FN",
        ScalarDType::F8E5M2 => "f8E5M2",
        ScalarDType::F4E2M1 => "f4E2M1FN",
        ScalarDType::I32 | ScalarDType::U32 => "i32",
        ScalarDType::I8 => "i8",
        ScalarDType::Bool => "i1",
    }
}

/// Maps `MemorySpace` to its canonical Mosaic TPU `#tpu.memory_space<...>` attribute.
pub const fn memory_space_to_tpu_attr(space: MemorySpace) -> Option<&'static str> {
    match space {
        MemorySpace::Gmem => Some("#tpu.memory_space<hbm>"),
        MemorySpace::Vmem => Some("#tpu.memory_space<vmem>"),
        MemorySpace::Reg => Some("#tpu.memory_space<vreg>"),
        MemorySpace::Smem | MemorySpace::Tmem => None,
    }
}

/// Formats an MLIR `memref<...x{elem}, #tpu.memory_space<...>>` type string for explicit `shape`,
/// `dtype`, and `space`.
pub fn format_tpu_memref_shape(
    shape: &[u64],
    dtype: ScalarDType,
    space: MemorySpace,
    extra_outer: Option<u32>,
) -> Result<String, String> {
    let space_attr = memory_space_to_tpu_attr(space)
        .ok_or_else(|| format!("unsupported TPU memory space {space:?}"))?;
    let elem = scalar_dtype_to_mlir(storage_dtype(dtype));
    let mut dims = Vec::with_capacity(shape.len() + usize::from(extra_outer.is_some()));
    if let Some(outer) = extra_outer {
        dims.push(outer.to_string());
    }
    for &d in shape {
        dims.push(d.to_string());
    }
    Ok(format!("memref<{}x{elem}, {space_attr}>", dims.join("x")))
}

/// Formats an MLIR `memref<...x{elem}, #tpu.memory_space<smem>>` scalar scratch memref type.
pub fn format_tpu_smem_scalar(dtype: ScalarDType) -> String {
    let elem = scalar_dtype_to_mlir(storage_dtype(dtype));
    format!("memref<1x{elem}, #tpu.memory_space<smem>>")
}

/// Formats an MLIR `memref<...x{elem}, #tpu.memory_space<...>>` type string for `view`.
pub fn format_tpu_memref(view: &TensorView, extra_outer: Option<u32>) -> Result<String, String> {
    format_tpu_memref_shape(&view.shape, view.dtype, view.space, extra_outer)
}

/// Formats an MLIR `vector<...x{elem}>` type string for `shape` and `dtype`.
pub fn format_mlir_vector(shape: &[u64], dtype: ScalarDType) -> String {
    let elem = scalar_dtype_to_mlir(storage_dtype(dtype));
    let dims: Vec<String> = shape.iter().map(u64::to_string).collect();
    format!("vector<{}x{elem}>", dims.join("x"))
}

/// Derives a `rime-cute`-backed [`TpuTileLayout`] for `view` on `caps`, rounding VMEM trailing
/// dimensions up to hardware `(vreg_sublanes=8, vreg_lanes=128)` tiling when computing VMEM bytes.
pub fn derive_tpu_tile_layout(
    view: &TensorView,
    caps: TpuCapabilities,
) -> Result<TpuTileLayout, String> {
    let memory_space_attr = memory_space_to_tpu_attr(view.space)
        .ok_or_else(|| format!("view {} uses non-TPU space {:?}", view.id, view.space))?;
    let dtype = storage_dtype(view.dtype);
    let mlir_elem_type = scalar_dtype_to_mlir(dtype);
    let rank = view.shape.len();
    let mut strides = vec![0u64; rank];
    let mut running = 1u64;
    for &axis_u32 in view.major_to_minor.iter().rev() {
        let axis = axis_u32 as usize;
        strides[axis] = running;
        running = running
            .checked_mul(view.shape[axis])
            .ok_or_else(|| format!("view {} stride overflow", view.id))?;
    }
    let shape_tuple = IntTuple::tuple(view.shape.iter().copied().map(IntTuple::leaf).collect());
    let stride_tuple = IntTuple::tuple(strides.into_iter().map(IntTuple::leaf).collect());
    let cute_layout = Layout::new(shape_tuple, stride_tuple)
        .map_err(|e| format!("view {} invalid CuTe layout: {e:?}", view.id))?;

    let mut tiled_shape = view.shape.clone();
    if view.space == MemorySpace::Vmem && !tiled_shape.is_empty() {
        let last = tiled_shape.len() - 1;
        let lanes = u64::from(caps.vreg_lanes);
        tiled_shape[last] = tiled_shape[last].div_ceil(lanes) * lanes;
        if tiled_shape.len() >= 2 {
            let sublanes = u64::from(caps.vreg_sublanes);
            let prev = last - 1;
            tiled_shape[prev] = tiled_shape[prev].div_ceil(sublanes) * sublanes;
        }
    }
    let tiled_elems = tiled_shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("view {} tiled element overflow", view.id))?;
    let vmem_bytes = if view.space == MemorySpace::Vmem {
        dtype
            .checked_byte_size_of(tiled_elems)
            .ok_or_else(|| format!("view {} VMEM byte overflow", view.id))?
    } else {
        0
    };
    Ok(TpuTileLayout {
        view_id: view.id,
        memory_space_attr,
        mlir_elem_type,
        tiled_shape,
        cute_layout,
        vmem_bytes,
    })
}

/// Derives Mosaic TPU [`BlockSpecDesc`] for a bare [`KernelSchedule`].
pub fn derive_tpu_block_spec(schedule: &KernelSchedule, caps: TpuCapabilities) -> BlockSpecDesc {
    BlockSpecDesc {
        grid: schedule.grid,
        launch_bounds: [1, 1, 1],
        dimension_semantics: vec!["arbitrary", "arbitrary", "arbitrary"],
        mxu_tile: (caps.mxu_rows, caps.mxu_cols),
        vreg_tile: (caps.vreg_sublanes, caps.vreg_lanes),
    }
}

/// Derives Mosaic TPU [`BlockSpecDesc`] for a verified [`TiledProgram`]:
/// uses native Mosaic parallel `iteration_bounds = schedule.grid` with
/// `dimension_semantics = ["parallel"; 3]` whenever the program has NO cross-tile
/// `DrainMode::ReduceAdd` (disjoint output ownership proven by `validate_tiled_program`),
/// unlocking dual-TensorCore distribution and pipelined grid dispatch on `v5p`/`v6e`/`tpu7x`.
/// Falls back to `[1, 1, 1]` `"arbitrary"` with in-body `scf.for` grid loops when `ReduceAdd`
/// requires single-program zero-initialization and deterministic read-modify-write ordering.
pub fn derive_tpu_block_spec_for_program(
    prog: &TiledProgram,
    caps: TpuCapabilities,
) -> BlockSpecDesc {
    let has_reduce_add = prog
        .op_attachments
        .values()
        .any(|att| matches!(att, TileOpAttachment::Drain(DrainMode::ReduceAdd)));
    if !has_reduce_add && prog.schedule.grid != [1, 1, 1] {
        BlockSpecDesc {
            grid: prog.schedule.grid,
            launch_bounds: prog.schedule.grid,
            dimension_semantics: vec!["parallel", "parallel", "parallel"],
            mxu_tile: (caps.mxu_rows, caps.mxu_cols),
            vreg_tile: (caps.vreg_sublanes, caps.vreg_lanes),
        }
    } else {
        derive_tpu_block_spec(&prog.schedule, caps)
    }
}

fn pow2_tile_candidates(seq: u64, mxu: u32, pref_min: u32, floor: u32) -> Vec<u32> {
    let start = if seq >= u64::from(mxu) {
        mxu
    } else {
        (seq as u32).next_power_of_two().clamp(pref_min, mxu)
    };
    let mut out = Vec::new();
    let mut t = start;
    while t >= floor {
        out.push(t);
        if t == floor {
            break;
        }
        t /= 2;
    }
    if out.is_empty() {
        out.push(floor);
    }
    out
}

/// Whether `dst_shape` equals `src_shape` with one or more unit (`1`) dimensions removed.
pub(crate) fn is_unit_squeeze(src_shape: &[u64], dst_shape: &[u64]) -> bool {
    let mut di = 0usize;
    for &sd in src_shape {
        if di < dst_shape.len() && sd == dst_shape[di] {
            di += 1;
        } else if sd != 1 {
            return false;
        }
    }
    di == dst_shape.len()
}

/// Per-op `DrainMode::ReduceAdd` VMEM scratch descriptor `(ssa, memref_ty, scratch_shape)`.
pub(crate) type ReduceAddScratch = (String, String, Vec<u64>);

/// Planned `DrainMode::ReduceAdd` scratch map and total extra VMEM bytes.
pub(crate) type ReduceAddScratchPlan = (BTreeMap<usize, ReduceAddScratch>, u64);

/// Shared scratch VMEM/SMEM planner for every `DrainMode::ReduceAdd` op targeting HBM, returning
/// `(op_idx -> (ssa, memref_ty, scratch_shape), total_extra_vmem_bytes)`. Used by BOTH
/// `mlir.rs` (buffer allocation) and [`plan_tpu_bhsd_flash_attention_tiles`] (VMEM budget).
pub(crate) fn plan_tpu_reduce_add_scratches(
    prog: &TiledProgram,
    view_by_id: &BTreeMap<BufferId, &TensorView>,
    caps: TpuCapabilities,
) -> Result<ReduceAddScratchPlan, String> {
    let mut scratches = BTreeMap::new();
    let mut extra_vmem = 0u64;
    for (&op_idx, att) in &prog.op_attachments {
        if *att == TileOpAttachment::Drain(DrainMode::ReduceAdd)
            && let Some(ScheduleOp::AsyncCopy { src, dst, .. }) = prog.schedule.ops.get(op_idx)
        {
            let sv = view_by_id[src];
            let dv = view_by_id[dst];
            let scratch_shape =
                if sv.shape != dv.shape && dv.rank() > sv.rank() && is_unit_squeeze(&dv.shape, &sv.shape) {
                    sv.shape.clone()
                } else {
                    dv.shape.clone()
                };
            let ssa = format!("%radd_{op_idx}");
            let is_smem = scratch_shape == [1];
            let ty = if is_smem {
                format_tpu_smem_scalar(dv.dtype)
            } else {
                let mut scratch_view = dv.clone();
                scratch_view.shape = scratch_shape.clone();
                scratch_view.major_to_minor = (0..scratch_shape.len() as u32).collect();
                scratch_view.space = MemorySpace::Vmem;
                let tl = derive_tpu_tile_layout(&scratch_view, caps)?;
                extra_vmem = extra_vmem
                    .checked_add(tl.vmem_bytes)
                    .ok_or_else(|| "ReduceAdd scratch VMEM byte overflow".to_string())?;
                format_tpu_memref_shape(&scratch_shape, dv.dtype, MemorySpace::Vmem, None)?
            };
            scratches.insert(op_idx, (ssa, ty, scratch_shape));
        }
    }
    Ok((scratches, extra_vmem))
}

fn scheduled_tpu_vmem_bytes(prog: &TiledProgram, caps: TpuCapabilities) -> Result<u64, String> {
    let schedule = &prog.schedule;
    let raw = schedule
        .checked_total_vmem_bytes()
        .ok_or_else(|| "VMEM byte overflow".to_string())?;
    let mut view_by_id: BTreeMap<BufferId, &TensorView> = BTreeMap::new();
    let mut tiled = 0u64;
    for view in &schedule.views {
        view_by_id.insert(view.id, view);
        if view.space != MemorySpace::Vmem {
            continue;
        }
        // Rank-1 single-element scalar views live in TPU SMEM (`is_smem_scalar_view`), not VMEM.
        if view.shape.len() == 1 && view.shape[0] == 1 {
            continue;
        }
        let tl = derive_tpu_tile_layout(view, caps)?;
        tiled = tiled
            .checked_add(tl.vmem_bytes)
            .ok_or_else(|| "tiled VMEM byte overflow".to_string())?;
    }
    // Account for actual multi-stage VMEM rings (matching `mlir.rs` ring allocation).
    let mut ring_view_id: BTreeMap<u32, BufferId> = BTreeMap::new();
    for op in &schedule.ops {
        if let ScheduleOp::AsyncCopy { dst, ring: Some(rid), .. } = op {
            ring_view_id.entry(*rid).or_insert(*dst);
        }
    }
    for ring in &schedule.rings {
        let stage_bytes = match ring_view_id.get(&ring.id) {
            Some(&vid) => derive_tpu_tile_layout(view_by_id[&vid], caps)?.vmem_bytes,
            None => ring.bytes_per_stage,
        };
        tiled = tiled
            .checked_add(stage_bytes.saturating_mul(u64::from(ring.stages)))
            .ok_or_else(|| "tiled ring VMEM overflow".to_string())?;
    }
    // Account for ReduceAdd scratches and rank-2 `[B, S]` batch sublane scratches (`mlir.rs`).
    let (_, radd_vmem) = plan_tpu_reduce_add_scratches(prog, &view_by_id, caps)?;
    let mut extra = radd_vmem;
    let tiled_report = rime_schedule::tile_graph::validate_tiled_program(prog)
        .map_err(|e| e.to_string())?;
    for op in &schedule.ops {
        if let ScheduleOp::AsyncCopy { src, dst, ring: None, .. } = op {
            let sv = view_by_id[src];
            let dv = view_by_id[dst];
            if sv.space == MemorySpace::Gmem
                && dv.space == MemorySpace::Vmem
                && sv.rank() == 2
                && sv.shape[0] == 1
                && dv.rank() == 1
            {
                let gshape = tiled_report
                    .global_shapes
                    .get(src)
                    .map_or(sv.shape.as_slice(), Vec::as_slice);
                if gshape[0] > 1 {
                    let sub_b = gshape[0].min(u64::from(caps.vreg_sublanes));
                    let tv = TensorView::row_major(0, sv.dtype, vec![sub_b, dv.shape[0]], &["b", "s"], MemorySpace::Vmem, false);
                    extra = extra
                        .checked_add(derive_tpu_tile_layout(&tv, caps)?.vmem_bytes)
                        .ok_or_else(|| "batch2d scratch VMEM overflow".to_string())?;
                }
            }
        }
    }
    let total = tiled
        .checked_add(extra)
        .ok_or_else(|| "tiled VMEM + scratches overflow".to_string())?;
    Ok(raw.max(total))
}

/// Derives hardware-legal `(tile_q, tile_kv)` for BHSD FlashAttention forward or backward on
/// `target` whenever `cfg.tile_q == 0` or `cfg.tile_kv == 0`, honoring any caller-pinned nonzero
/// axis. Derives candidate tiles from `TpuCapabilities` MXU dimensions (`128x128` on `v5e`/`v5p`,
/// `256x256` on `v6e`/`tpu7x`), VREG lane geometry `(8, 128)`, and `scoped_vmem_bytes` (preferring
/// `<= scoped_vmem_bytes / 2` for compiler double-buffering headroom, falling back up to
/// `scoped_vmem_bytes`), sharing exact VMEM view sizing with [`build_tiled_bhsd_flash_attention_fwd`]
/// / [`build_tiled_bhsd_flash_attention_bwd`] and [`derive_tpu_tile_layout`].
pub fn plan_tpu_bhsd_flash_attention_tiles(
    cfg: FlashAttentionConfig,
    backward: bool,
    target: TargetSm,
) -> Result<(u32, u32), String> {
    if cfg.tile_q > 0 && cfg.tile_kv > 0 {
        return Ok((cfg.tile_q, cfg.tile_kv));
    }
    if cfg.batch == 0
        || cfg.num_q_heads == 0
        || cfg.num_kv_heads == 0
        || cfg.seq_q == 0
        || cfg.seq_kv == 0
        || cfg.head_dim == 0
    {
        return Err("BHSD FlashAttention dimensions must be positive".into());
    }
    let spec = rime_facts::catalog::target_for_sm(target).map_err(|e| e.to_string())?;
    let caps = TpuCapabilities::from_target_spec(target, &spec).map_err(str::to_owned)?;
    let sub = caps.vreg_sublanes.max(8);
    let lanes = caps.vreg_lanes.max(sub);
    let mxu_q = caps.mxu_rows.max(sub);
    let mxu_kv = caps.mxu_cols.max(lanes);

    let q_cands = if cfg.tile_q > 0 {
        vec![cfg.tile_q]
    } else {
        pow2_tile_candidates(cfg.seq_q, mxu_q, sub, sub)
    };
    let kv_cands = if cfg.tile_kv > 0 {
        vec![cfg.tile_kv]
    } else {
        pow2_tile_candidates(cfg.seq_kv, mxu_kv, lanes, sub)
    };

    let mut pairs = Vec::with_capacity(q_cands.len() * kv_cands.len());
    for &tq in &q_cands {
        for &tk in &kv_cands {
            pairs.push((tq, tk));
        }
    }
    pairs.sort_by(|&(qa, ka), &(qb, kb)| {
        let lane_ok_a = ka >= lanes;
        let lane_ok_b = kb >= lanes;
        lane_ok_b
            .cmp(&lane_ok_a)
            .then_with(|| (u64::from(qb) * u64::from(kb)).cmp(&(u64::from(qa) * u64::from(ka))))
            .then_with(|| qa.abs_diff(ka).cmp(&qb.abs_diff(kb)))
            .then_with(|| qb.cmp(&qa))
    });

    let preferred_budget = caps.scoped_vmem_bytes / 2;
    let mut fallback: Option<(u32, u32)> = None;
    for &(tq, tk) in &pairs {
        let cand = FlashAttentionConfig { tile_q: tq, tile_kv: tk, ..cfg };
        let prog = if backward {
            build_tiled_bhsd_flash_attention_bwd("plan", cand, MemorySpace::Vmem, 1, GridRemap::Identity)
        } else {
            build_tiled_bhsd_flash_attention_fwd("plan", cand, MemorySpace::Vmem, 1, GridRemap::Identity)
        }
        .map_err(|e| e.to_string())?;
        let vmem = scheduled_tpu_vmem_bytes(&prog, caps)?;
        if vmem <= preferred_budget {
            return Ok((tq, tk));
        }
        if fallback.is_none() && vmem <= caps.scoped_vmem_bytes {
            fallback = Some((tq, tk));
        }
    }
    fallback.ok_or_else(|| {
        format!(
            "no BHSD FlashAttention tile pair fits {target} scoped VMEM limit {} B (head_dim={})",
            caps.scoped_vmem_bytes, cfg.head_dim
        )
    })
}

/// Derives hardware-optimal `(chunk_size, ring_stages)` for batched chunked GDN/KDA/SSD
/// recurrences on `target` from `rime-facts` `TpuCapabilities` (`mxu_rows`, `vreg_lanes`,
/// `scoped_vmem_bytes`), preferring `128` on 256×256 MXU (`v6e`/`tpu7x`) and `64` on 128×128 MXU
/// (`v5e`/`v5p`) with 2-stage VMEM DMA double-buffering whenever it fits `scoped_vmem_bytes / 2`.
pub fn plan_tpu_chunk_recurrence_tiles(
    cfg: BatchedChunkRecurrenceConfig,
    backward: bool,
    target: TargetSm,
) -> Result<(u32, u32), String> {
    if cfg.input_is_cumsum && cfg.chunk_size == 0 {
        return Err(
            "input_is_cumsum=true requires an explicit chunk_size matching the pre-cumulated decay chunks"
                .into(),
        );
    }
    if cfg.chunk_size > 0 && cfg.ring_stages > 0 {
        return Ok((cfg.chunk_size, cfg.ring_stages));
    }
    let spec = rime_facts::catalog::target_for_sm(target).map_err(|e| e.to_string())?;
    let caps = TpuCapabilities::from_target_spec(target, &spec).map_err(str::to_owned)?;
    // Derive preferred chunk ceiling from `rime-facts` MXU row height and VREG lane width (`128`),
    // ensuring 32-bit `f32`/`i32` minor-axis slices (`g`/`beta`/`starts`) meet 4096-bit HBM word
    // alignment on `v5e`/`v5p` while double-buffering cleanly inside scoped VMEM on all SKUs.
    let pref_max = caps.mxu_rows.max(caps.vreg_lanes).min(128);
    let min_chunk = (caps.vreg_sublanes * 2).min(pref_max);
    let cands: Vec<u32> = if cfg.chunk_size > 0 {
        vec![cfg.chunk_size]
    } else {
        // Prefer exact divisors of seq_len first (enabling 2-stage DMA rings), then power-of-two fallback.
        let mut all = Vec::new();
        let mut c = pref_max.min((cfg.seq_len as u32).next_power_of_two()).max(min_chunk);
        while c >= min_chunk {
            all.push(c);
            c /= 2;
        }
        all.sort_by_key(|&c| (!cfg.seq_len.is_multiple_of(u64::from(c)), std::cmp::Reverse(c)));
        all
    };
    // When forward emits `H_chunks` tape (`emit_chunk_states=true`) or planning backward, price
    // BOTH forward and backward against VMEM so training fwd+bwd ALWAYS agree on one shared `C`.
    let share_tape_budget = backward || cfg.emit_chunk_states;
    let preferred_budget = caps.scoped_vmem_bytes / 2;
    let mut fallback = None;
    for &c in &cands {
        let c64 = u64::from(c);
        let can_ring2 = cfg.seq_len >= c64 * 2 && cfg.seq_len.is_multiple_of(c64);
        let stage_cands: Vec<u32> = if cfg.ring_stages > 0 {
            // Skip auto candidates incompatible with an explicit `ring_stages == 2` pin (e.g. T=128
            // skips C=128 and selects valid C=64 rather than aborting on the first candidate).
            if cfg.ring_stages == 2 && !can_ring2 && cfg.chunk_size == 0 {
                continue;
            }
            vec![cfg.ring_stages]
        } else if can_ring2 {
            vec![2, 1]
        } else {
            vec![1]
        };
        for &stages in &stage_cands {
            let cand = BatchedChunkRecurrenceConfig { chunk_size: c, ring_stages: stages, ..cfg };
            let fwd_vmem = if !backward || share_tape_budget {
                let fwd_cfg = BatchedChunkRecurrenceConfig {
                    emit_chunk_states: share_tape_budget,
                    ..cand
                };
                let fp = build_tiled_batched_chunk_recurrence_fwd("plan", fwd_cfg, MemorySpace::Vmem, 1)
                    .map_err(|e| e.to_string())?;
                scheduled_tpu_vmem_bytes(&fp, caps)?
            } else {
                0
            };
            let bwd_vmem = if backward || share_tape_budget {
                let bwd_cfg = BatchedChunkRecurrenceConfig {
                    epilogue_norm: None,
                    prologue_qknorm_rope: None,
                    ..cand
                };
                let bp = build_tiled_batched_chunk_recurrence_bwd("plan", bwd_cfg, MemorySpace::Vmem, 1)
                    .map_err(|e| e.to_string())?;
                scheduled_tpu_vmem_bytes(&bp, caps)?
            } else {
                0
            };
            let vmem = fwd_vmem.max(bwd_vmem);
            if vmem <= preferred_budget {
                return Ok((c, stages));
            }
            if fallback.is_none() && vmem <= caps.scoped_vmem_bytes {
                fallback = Some((c, stages));
            }
        }
    }
    fallback.ok_or_else(|| {
        format!(
            "no chunk recurrence tile fits {target} scoped VMEM limit {} B (dk={}, dv={})",
            caps.scoped_vmem_bytes, cfg.key_dim, cfg.value_dim
        )
    })
}

/// Derives hardware-optimal `(tile_m, tile_n, tile_k)` for ragged grouped MoE `GMM`/`TGMM` on
/// `target` from `rime-facts` `TpuCapabilities` (`mxu_rows`, `mxu_cols`, `vreg_lanes`,
/// `scoped_vmem_bytes`), preferring MXU-full exact divisors first and falling back cleanly to
/// power-of-two tiles with bounded tail DMA for ragged `M`/`N`/`K` (e.g. `M=257`).
pub fn plan_tpu_ragged_grouped_gemm_tiles(
    cfg: &RaggedGroupedGemmConfig,
    target: TargetSm,
) -> Result<(u32, u32, u32), String> {
    if cfg.tile_m > 0 && cfg.tile_n > 0 && cfg.tile_k > 0 {
        return Ok((cfg.tile_m, cfg.tile_n, cfg.tile_k));
    }
    let spec = rime_facts::catalog::target_for_sm(target).map_err(|e| e.to_string())?;
    let caps = TpuCapabilities::from_target_spec(target, &spec).map_err(str::to_owned)?;
    let mxu_r = caps.mxu_rows;
    let mxu_c = caps.mxu_cols;
    let sub = caps.vreg_sublanes;

    let pick_tiles = |dim: u64, req: u32, max_tile: u32| -> Vec<u32> {
        if req > 0 {
            return vec![req];
        }
        let mut all = pow2_tile_candidates(dim, max_tile, sub, sub);
        // Prefer exact divisors first (zero tail overhead), then largest power-of-two tile.
        all.sort_by_key(|&t| (!dim.is_multiple_of(u64::from(t)), std::cmp::Reverse(t)));
        all
    };
    let m_cands = pick_tiles(cfg.total_tokens, cfg.tile_m, mxu_r);
    let n_cands = pick_tiles(cfg.n, cfg.tile_n, mxu_c);
    let k_cands = pick_tiles(cfg.k, cfg.tile_k, mxu_r);
    let preferred_budget = caps.scoped_vmem_bytes / 2;
    let mut fallback = None;
    for &tm in &m_cands {
        for &tn in &n_cands {
            for &tk in &k_cands {
                let cand = RaggedGroupedGemmConfig {
                    tile_m: tm,
                    tile_n: tn,
                    tile_k: tk,
                    ..cfg.clone()
                };
                let prog = rime_schedule::batched_graph::build_tiled_ragged_grouped_gemm_program(
                    "plan", cand, 1,
                )
                .map_err(|e| e.to_string())?;
                let view_by_id: BTreeMap<BufferId, &TensorView> =
                    prog.schedule.views.iter().map(|v| (v.id, v)).collect();
                let Ok((_, vmem)) = crate::moe_emit::plan_ragged_gemm_scratches(&prog, &view_by_id, caps) else {
                    continue;
                };
                if vmem <= preferred_budget {
                    return Ok((tm, tn, tk));
                }
                if fallback.is_none() && vmem <= caps.scoped_vmem_bytes {
                    fallback = Some((tm, tn, tk));
                }
            }
        }
    }
    fallback.ok_or_else(|| {
        format!(
            "no ragged grouped GEMM tile fits {target} (N={}, K={}, scoped_vmem={} B)",
            cfg.n, cfg.k, caps.scoped_vmem_bytes
        )
    })
}

/// Emits a Mosaic TPU `i32` coordinate ramp `0..shape[dim]` with ZERO `vector.step` (rejected by
/// `libtpu`'s `infer-vector-layout`) and ZERO large 1D non-splat constants (rejected by `libtpu`):
/// - Rank >= 2: hardware-native `tpu.iota <{dimensions = array<i32: dim>}> : vector<...xi32>`.
/// - Rank == 1: 2D `tpu.iota <{dimensions = array<i32: 1>}> : vector<1x{len}xi32>` followed by
///   `vector.shape_cast` to `vector<{len}xi32>` (exact Pallas `_1d_iota_helper` lowering).
pub(crate) fn emit_tpu_iota_i32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    shape: &[u64],
    dim: usize,
    prefix: &str,
) -> String {
    use std::fmt::Write as _;
    let i32_vty = format_mlir_vector(shape, ScalarDType::I32);
    let r = next_ssa(prefix);
    if shape.len() >= 2 {
        let _ = writeln!(out, "{indent}{r} = tpu.iota <{{dimensions = array<i32: {dim}>}}> : {i32_vty}");
    } else {
        let len = shape[0];
        let v2_ty = format!("vector<1x{len}xi32>");
        let io2 = next_ssa(&format!("{prefix}_2d"));
        let _ = writeln!(out, "{indent}{io2} = tpu.iota <{{dimensions = array<i32: 1>}}> : {v2_ty}");
        let _ = writeln!(out, "{indent}{r} = vector.shape_cast {io2} : {v2_ty} to {i32_vty}");
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_schedule::tile_graph::SinksKind;

    fn sample_cfg(seq_q: u64, seq_kv: u64, head_dim: u64) -> FlashAttentionConfig {
        FlashAttentionConfig {
            batch: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            seq_q,
            seq_kv,
            head_dim,
            tile_q: 0,
            tile_kv: 0,
            io_dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            scale_bits: 0.08838835f32.to_bits(),
            softcap_bits: 30.0f32.to_bits(),
            causal: true,
            window_left: Some(63),
            window_right: Some(0),
            bias: Some((1, 4, ScalarDType::Bf16)),
            mask: Some((2, 1, ScalarDType::I8)),
            sinks: SinksKind::PerHead,
            has_segment_ids: true,
            has_q_start: true,
            lse_log2: false,
        }
    }

    #[test]
    fn auto_plans_bhsd_flash_attention_tiles_from_tpu_caps() {
        for (target, want_mxu) in [
            (TargetSm::TpuV5e, 128u32),
            (TargetSm::TpuV5p, 128u32),
            (TargetSm::TpuV6e, 256u32),
            (TargetSm::Tpu7x, 256u32),
        ] {
            for backward in [false, true] {
                // Full sequence saturates target MXU dimensions.
                let (tq, tk) = plan_tpu_bhsd_flash_attention_tiles(
                    sample_cfg(1024, 1024, 128), backward, target,
                )
                .unwrap();
                assert_eq!((tq, tk), (want_mxu, want_mxu), "{target} bwd={backward}");

                // Decode `seq_q = 1` keeps compact sublane Q tile (`8`) and full VREG lane KV tile.
                let (dq, dk) = plan_tpu_bhsd_flash_attention_tiles(
                    sample_cfg(1, 512, 128), backward, target,
                )
                .unwrap();
                assert_eq!((dq, dk), (8, want_mxu), "decode {target} bwd={backward}");

                // Caller-pinned single axis stays intact while `0` axis auto-derives.
                let pinned_q = FlashAttentionConfig { tile_q: 64, ..sample_cfg(512, 512, 128) };
                assert_eq!(
                    plan_tpu_bhsd_flash_attention_tiles(pinned_q, backward, target).unwrap(),
                    (64, want_mxu)
                );
                let pinned_kv = FlashAttentionConfig { tile_kv: 128, ..sample_cfg(512, 512, 128) };
                assert_eq!(
                    plan_tpu_bhsd_flash_attention_tiles(pinned_kv, backward, target).unwrap(),
                    (want_mxu, 128)
                );
            }
        }

        // Large head dimension steps down tiles below full MXU to fit `v5e` scoped VMEM headroom
        // and lowers cleanly through `MosaicTpuLowerer`.
        let v5e_spec = rime_facts::catalog::target_for_sm(TargetSm::TpuV5e).unwrap();
        let v5e_caps = TpuCapabilities::from_target_spec(TargetSm::TpuV5e, &v5e_spec).unwrap();
        let wide = sample_cfg(512, 512, 4096);
        let (tq, tk) = plan_tpu_bhsd_flash_attention_tiles(wide, true, TargetSm::TpuV5e).unwrap();
        assert!(tq > 0 && tk > 0 && (tq < 128 || tk < 128), "expected VMEM step-down, got ({tq}, {tk})");
        let resolved = FlashAttentionConfig { tile_q: tq, tile_kv: tk, ..wide };
        let prog = build_tiled_bhsd_flash_attention_bwd(
            "tpu_wide_bwd", resolved, MemorySpace::Vmem, 1, GridRemap::Identity,
        )
        .unwrap();
        let art = crate::mlir::lower_tiled_tpu_schedule(&prog, TargetSm::TpuV5e).unwrap();
        assert!(art.vmem_bytes <= v5e_caps.scoped_vmem_bytes);
    }
}
