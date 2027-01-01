//! PyO3 `abi3-py312` bindings for `rime-schedule` (Stage 3):
//! - Strictly backend-agnostic typed `KernelSchedule` builder + Aeneas-clean `verify_schedule`
//! - Resource budget / register liveness estimate + derived-limit tile splitter + `rime-facts` pricing
//! - Exhaustive pure-Rust async-protocol model checkers (ring wrap/phase, 2-CTA TMEM, masked drain, remat)

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rime_facts::TargetSm;
use rime_facts::catalog::Multiprocessor;
use rime_facts::work::Serial;
use rime_mosaic_tpu::MosaicTpuLowerer;
use rime_schedule::ir::{
    BarrierSpec, GradientBarrierKind, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace,
    PrecisionMode, RingSpec, RoleKind, RoleSpec, ScalarDType, ScheduleOp, Scope, SwizzleMode,
    TargetCapabilities, TensorView,
};
use rime_schedule::tile_graph::{
    AttentionScoreConfig, DrainMode, FlashAttentionConfig, GridAxis, GridRemap, ReduceKind,
    SinksKind, TileDimMap, TileIndexSource, TileOpAttachment, TiledProgram, TiledScheduleLowerer,
    ViewTileMap, validate_tiled_program_with_access_plan,
};
use rime_schedule::plan::{
    address_registers, allocated_smem, checked_tmem_alloc_ncols, copied_rows, derive_fitting_tile,
    dq_strip_width, entry_registers, halved_blocks, live_registers_tiles, moves_registers,
    peak_registers, plan_resources, price_schedule_launch, producers_stepped, program_shared, read_schedule_launch,
    raise_ceiling, raised_registers, register_allocation, register_programs, role_registers,
    role_split_holds, schedule_to_ranker_graph as rs_schedule_to_ranker_graph, select_launch_plan,
    shared_programs, snake_band, staged_address,
    stated_producer, swizzle_columns, swizzle_for, thread_programs, thread_share, wavefronts,
    widest_swizzle_bytes, fragment_swizzle,
};
use rime_schedule::protocol::{
    model_check_2cta_tmem_protocol, model_check_gradient_remat_barrier,
    model_check_masked_participant_drain, model_check_multi_consumer_inflight_ring,
    model_check_ring_protocol,
};
use rime_schedule::verify::verify_schedule;

use crate::facts_py::{PyWork, extract_target};
use crate::errors::val_err;

fn extract_mp(target: &Bound<'_, PyAny>) -> PyResult<Multiprocessor> {
    extract_target(target)?
        .priced
        .spec()
        .architecture()
        .multiprocessor
        .ok_or_else(|| val_err("target has no GPU multiprocessor model"))
}

fn parse_space(s: &str) -> PyResult<MemorySpace> {
    match s {
        "gmem" => Ok(MemorySpace::Gmem),
        "smem" => Ok(MemorySpace::Smem),
        "tmem" => Ok(MemorySpace::Tmem),
        "vmem" => Ok(MemorySpace::Vmem),
        "reg" => Ok(MemorySpace::Reg),
        other => Err(val_err(format!("unknown MemorySpace {other:?}"))),
    }
}

// The long spellings are also NumPy/JAX dtype names used at dispatch.
const SCALAR_DTYPES: &[(ScalarDType, &str, &str)] = &[
    (ScalarDType::Bf16, "bf16", "bfloat16"),
    (ScalarDType::F16, "f16", "float16"),
    (ScalarDType::F32, "f32", "float32"),
    (ScalarDType::F64, "f64", "float64"),
    (ScalarDType::F8E4M3, "f8e4m3", "float8_e4m3fn"),
    (ScalarDType::F8E5M2, "f8e5m2", "float8_e5m2"),
    (ScalarDType::F4E2M1, "f4e2m1", "float4_e2m1fn"),
    (ScalarDType::I32, "i32", "int32"),
    (ScalarDType::U32, "u32", "uint32"),
    (ScalarDType::I8, "i8", "int8"),
    (ScalarDType::Bool, "bool", "bool"),
];

fn parse_dtype(s: &str) -> PyResult<ScalarDType> {
    SCALAR_DTYPES.iter()
        .find_map(|&(dt, tag, name)| (s == tag || s == name).then_some(dt))
        .ok_or_else(|| val_err(format!("unknown ScalarDType {s:?}")))
}

fn parse_scope(s: &str) -> PyResult<Scope> {
    match s {
        "warp" => Ok(Scope::Warp),
        "warpgroup" => Ok(Scope::Warpgroup),
        "cta" => Ok(Scope::Cta),
        "cluster" => Ok(Scope::Cluster),
        "device" => Ok(Scope::Device),
        other => Err(val_err(format!("unknown Scope {other:?}"))),
    }
}

fn parse_family(s: &str) -> PyResult<KernelFamily> {
    match s {
        "gemm" => Ok(KernelFamily::Gemm),
        "attention" => Ok(KernelFamily::Attention),
        "recurrence" => Ok(KernelFamily::Recurrence),
        "reduction" => Ok(KernelFamily::Reduction),
        other => Err(val_err(format!("unknown KernelFamily {other:?}"))),
    }
}

fn parse_variant(s: &str) -> PyResult<LaunchVariant> {
    match s {
        "main" => Ok(LaunchVariant::Main),
        "rewalk" => Ok(LaunchVariant::Rewalk),
        "scaled_rescue" => Ok(LaunchVariant::ScaledRescue),
        "backward" => Ok(LaunchVariant::Backward),
        "hooked" => Ok(LaunchVariant::Hooked),
        other => Err(val_err(format!("unknown LaunchVariant {other:?}"))),
    }
}

fn parse_precision(s: &str) -> PyResult<PrecisionMode> {
    match s {
        "fast_default" | "fast" => Ok(PrecisionMode::FastDefault),
        "accurate" => Ok(PrecisionMode::Accurate),
        other => Err(val_err(format!("unknown PrecisionMode {other:?}"))),
    }
}

fn parse_role_kind(s: &str) -> PyResult<RoleKind> {
    match s {
        "uniform" => Ok(RoleKind::Uniform),
        "producer" => Ok(RoleKind::Producer),
        "consumer" => Ok(RoleKind::Consumer),
        "epilogue" => Ok(RoleKind::Epilogue),
        "collective" => Ok(RoleKind::Collective),
        other => Err(val_err(format!("unknown RoleKind {other:?}"))),
    }
}

fn parse_swizzle(s: &str) -> PyResult<SwizzleMode> {
    match s {
        "none" => Ok(SwizzleMode::None),
        "b32" | "32" => Ok(SwizzleMode::B32),
        "b64" | "64" => Ok(SwizzleMode::B64),
        "b128" | "128" => Ok(SwizzleMode::B128),
        other => Err(val_err(format!("unknown SwizzleMode {other:?}"))),
    }
}

fn parse_grad_barrier(s: &str) -> PyResult<GradientBarrierKind> {
    match s {
        "gradients_formed" => Ok(GradientBarrierKind::GradientsFormed),
        "tangents_formed" => Ok(GradientBarrierKind::TangentsFormed),
        "cotangent_arrived" => Ok(GradientBarrierKind::CotangentArrived),
        other => Err(val_err(format!("unknown GradientBarrierKind {other:?}"))),
    }
}

fn req<'py>(d: &Bound<'py, PyDict>, field: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(field)?
        .ok_or_else(|| val_err(format!("schedule dict missing required field {field:?}")))
}

fn opt_or<'py, T: FromPyObject<'py>>(
    d: &Bound<'py, PyDict>,
    field: &str,
    default: T,
) -> PyResult<T> {
    match d.get_item(field)? {
        Some(v) if !v.is_none() => v.extract(),
        _ => Ok(default),
    }
}

fn parse_op(obj: &Bound<'_, PyDict>) -> PyResult<ScheduleOp> {
    let kind: String = req(obj, "op")?.extract()?;
    match kind.as_str() {
        "barrier_init" => Ok(ScheduleOp::BarrierInit {
            barrier: req(obj, "barrier")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "barrier_arrive" => Ok(ScheduleOp::BarrierArrive {
            barrier: req(obj, "barrier")?.extract()?,
            role: req(obj, "role")?.extract()?,
            scope: parse_scope(&req(obj, "scope")?.extract::<String>()?)?,
            slot: opt_or(obj, "slot", 0)?,
            tx_bytes: opt_or(obj, "tx_bytes", 0)?,
            masked_drain: opt_or(obj, "masked_drain", false)?,
        }),
        "barrier_wait" => Ok(ScheduleOp::BarrierWait {
            barrier: req(obj, "barrier")?.extract()?,
            role: req(obj, "role")?.extract()?,
            scope: parse_scope(&req(obj, "scope")?.extract::<String>()?)?,
            slot: opt_or(obj, "slot", 0)?,
            phase: req(obj, "phase")?.extract()?,
        }),
        "async_copy" => Ok(ScheduleOp::AsyncCopy {
            src: req(obj, "src")?.extract()?,
            dst: req(obj, "dst")?.extract()?,
            ring: opt_or(obj, "ring", None)?,
            slot: opt_or(obj, "slot", 0)?,
            bytes: req(obj, "bytes")?.extract()?,
            role: req(obj, "role")?.extract()?,
            multicast_mask: opt_or(obj, "multicast_mask", 0)?,
        }),
        "generic_store" => Ok(ScheduleOp::GenericStore {
            dst: req(obj, "dst")?.extract()?,
            space: parse_space(&req(obj, "space")?.extract::<String>()?)?,
            role: req(obj, "role")?.extract()?,
        }),
        "proxy_fence" => Ok(ScheduleOp::ProxyFence {
            space: parse_space(&req(obj, "space")?.extract::<String>()?)?,
            scope: parse_scope(&req(obj, "scope")?.extract::<String>()?)?,
            role: req(obj, "role")?.extract()?,
        }),
        "ring_acquire" => Ok(ScheduleOp::RingAcquire {
            ring: req(obj, "ring")?.extract()?,
            slot: req(obj, "slot")?.extract()?,
            phase: req(obj, "phase")?.extract()?,
            for_producer: req(obj, "for_producer")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "ring_release" => Ok(ScheduleOp::RingRelease {
            ring: req(obj, "ring")?.extract()?,
            slot: req(obj, "slot")?.extract()?,
            for_producer: req(obj, "for_producer")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "tmem_alloc" => Ok(ScheduleOp::TmemAlloc {
            alloc_id: req(obj, "alloc_id")?.extract()?,
            columns: req(obj, "columns")?.extract()?,
            cta_group: req(obj, "cta_group")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "cluster_peer_release" => Ok(ScheduleOp::ClusterPeerRelease {
            alloc_id: req(obj, "alloc_id")?.extract()?,
            scope: parse_scope(&req(obj, "scope")?.extract::<String>()?)?,
            role: req(obj, "role")?.extract()?,
        }),
        "tmem_dealloc" => Ok(ScheduleOp::TmemDealloc {
            alloc_id: req(obj, "alloc_id")?.extract()?,
            columns: req(obj, "columns")?.extract()?,
            cta_group: req(obj, "cta_group")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "product" => Ok(ScheduleOp::Product {
            lhs: req(obj, "lhs")?.extract()?,
            rhs: req(obj, "rhs")?.extract()?,
            acc: req(obj, "acc")?.extract()?,
            m: req(obj, "m")?.extract()?,
            n: req(obj, "n")?.extract()?,
            k: req(obj, "k")?.extract()?,
            cta_group: opt_or(obj, "cta_group", 1)?,
            role: req(obj, "role")?.extract()?,
        }),
        "reduce" => Ok(ScheduleOp::Reduce {
            src: req(obj, "src")?.extract()?,
            dst: req(obj, "dst")?.extract()?,
            axis: req(obj, "axis")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "scan_step" => Ok(ScheduleOp::ScanStep {
            state: req(obj, "state")?.extract()?,
            input: req(obj, "input")?.extract()?,
            output: req(obj, "output")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "elementwise" => Ok(ScheduleOp::Elementwise {
            inputs: req(obj, "inputs")?.extract()?,
            output: req(obj, "output")?.extract()?,
            role: req(obj, "role")?.extract()?,
            accurate_subnormal_lift: opt_or(obj, "accurate_subnormal_lift", false)?,
            fast_flush_approx: opt_or(obj, "fast_flush_approx", false)?,
        }),
        "remat_barrier" => Ok(ScheduleOp::RematBarrier {
            kind: parse_grad_barrier(&req(obj, "kind")?.extract::<String>()?)?,
            buffer: req(obj, "buffer")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "masked_start" => Ok(ScheduleOp::MaskedStart {
            role: req(obj, "role")?.extract()?,
        }),
        "masked_end" => Ok(ScheduleOp::MaskedEnd {
            role: req(obj, "role")?.extract()?,
        }),
        "loop_start" => Ok(ScheduleOp::LoopStart {
            trip_count_hint: req(obj, "trip_count_hint")?.extract()?,
            role: req(obj, "role")?.extract()?,
        }),
        "loop_end" => Ok(ScheduleOp::LoopEnd {
            role: req(obj, "role")?.extract()?,
        }),
        other => Err(val_err(format!("unknown ScheduleOp {other:?}"))),
    }
}

fn parse_schedule(d: &Bound<'_, PyDict>) -> PyResult<KernelSchedule> {
    let mut roles = Vec::new();
    if let Some(list) = d.get_item("roles")?.filter(|v| !v.is_none()) {
        for item in list.downcast::<PyList>()?.iter() {
            let rd = item.downcast::<PyDict>()?;
            roles.push(RoleSpec {
                id: req(rd, "id")?.extract()?,
                kind: parse_role_kind(&req(rd, "kind")?.extract::<String>()?)?,
                threads: req(rd, "threads")?.extract()?,
                reg_target: opt_or(rd, "reg_target", None)?,
            });
        }
    }
    let mut views = Vec::new();
    for item in req(d, "views")?.downcast::<PyList>()?.iter() {
        let vd = item.downcast::<PyDict>()?;
        let swizzle_str: String = opt_or(vd, "swizzle", "none".to_string())?;
        views.push(TensorView {
            id: req(vd, "id")?.extract()?,
            dtype: parse_dtype(&req(vd, "dtype")?.extract::<String>()?)?,
            shape: req(vd, "shape")?.extract()?,
            dim_names: req(vd, "dim_names")?.extract()?,
            major_to_minor: req(vd, "major_to_minor")?.extract()?,
            space: parse_space(&req(vd, "space")?.extract::<String>()?)?,
            swizzle: parse_swizzle(&swizzle_str)?,
            is_output: opt_or(vd, "is_output", false)?,
            aliased_input: opt_or(vd, "aliased_input", None)?,
        });
    }
    let mut barriers = Vec::new();
    if let Some(list) = d.get_item("barriers")?.filter(|v| !v.is_none()) {
        for item in list.downcast::<PyList>()?.iter() {
            let bd = item.downcast::<PyDict>()?;
            barriers.push(BarrierSpec {
                id: req(bd, "id")?.extract()?,
                scope: parse_scope(&req(bd, "scope")?.extract::<String>()?)?,
                expected_arrivals: req(bd, "expected_arrivals")?.extract()?,
                track_tx_bytes: opt_or(bd, "track_tx_bytes", false)?,
            });
        }
    }
    let mut rings = Vec::new();
    if let Some(list) = d.get_item("rings")?.filter(|v| !v.is_none()) {
        for item in list.downcast::<PyList>()?.iter() {
            let rd = item.downcast::<PyDict>()?;
            rings.push(RingSpec {
                id: req(rd, "id")?.extract()?,
                space: parse_space(&req(rd, "space")?.extract::<String>()?)?,
                stages: req(rd, "stages")?.extract()?,
                bytes_per_stage: req(rd, "bytes_per_stage")?.extract()?,
                full_barrier: req(rd, "full_barrier")?.extract()?,
                empty_barrier: req(rd, "empty_barrier")?.extract()?,
                producer_role: req(rd, "producer_role")?.extract()?,
                consumer_role: req(rd, "consumer_role")?.extract()?,
            });
        }
    }
    let mut ops = Vec::new();
    if let Some(list) = d.get_item("ops")?.filter(|v| !v.is_none()) {
        for item in list.downcast::<PyList>()?.iter() {
            ops.push(parse_op(item.downcast::<PyDict>()?)?);
        }
    }
    Ok(KernelSchedule {
        name: req(d, "name")?.extract()?,
        family: parse_family(&req(d, "family")?.extract::<String>()?)?,
        variant: parse_variant(&req(d, "variant")?.extract::<String>()?)?,
        precision: parse_precision(&req(d, "precision")?.extract::<String>()?)?,
        grid: req(d, "grid")?.extract()?,
        block: req(d, "block")?.extract()?,
        cluster: opt_or(d, "cluster", [1, 1, 1])?,
        cta_group: opt_or(d, "cta_group", 1)?,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: opt_or(d, "requires_gradient_barrier", false)?,
    })
}

fn parse_tiled_program(schedule: &Bound<'_, PyDict>) -> PyResult<(TiledProgram, bool)> {
    let sched = parse_schedule(schedule)?;
    let has_remap = schedule
        .get_item("grid_remap")?
        .is_some_and(|v| !v.is_none());
    let has_maps = schedule
        .get_item("tile_maps")?
        .is_some_and(|v| !v.is_none());
    let has_atts = schedule
        .get_item("op_attachments")?
        .is_some_and(|v| !v.is_none());
    let grid_remap = match schedule.get_item("grid_remap")? {
        Some(v) => parse_grid_remap(&v)?,
        None => GridRemap::Identity,
    };
    let tile_maps = match schedule.get_item("tile_maps")? {
        Some(v) => parse_tile_maps(&v)?,
        None => Vec::new(),
    };
    let op_attachments = match schedule.get_item("op_attachments")? {
        Some(v) => parse_op_attachments(&v)?,
        None => std::collections::BTreeMap::new(),
    };
    Ok((
        TiledProgram {
            schedule: sched,
            grid_remap,
            tile_maps,
            op_attachments,
            shared_backing: std::collections::BTreeMap::new(),
            physical_layout: None,
        },
        has_remap || has_maps || has_atts,
    ))
}

/// Verifies `schedule` (plain [`KernelSchedule`] or tiled [`TiledProgram`] dict with
/// `grid_remap`/`tile_maps`/`op_attachments`) against `target`'s `TargetCapabilities`, derives
/// backing `operand_dims`/`output_dims` mechanically, and computes resource occupancy budget.
#[pyfunction]
#[pyo3(signature = (schedule, target, per_program_work=None, serial_consumers=None, serial_ahead=0.0, family=None))]
fn schedule_verify_and_plan<'py>(
    py: Python<'py>,
    schedule: &Bound<'_, PyDict>,
    target: &Bound<'_, PyAny>,
    per_program_work: Option<PyRef<'_, PyWork>>,
    serial_consumers: Option<i64>,
    serial_ahead: f64,
    family: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let (prog, has_tiled_meta) = parse_tiled_program(schedule)?;
    let handle = extract_target(target)?;
    let spec = handle.priced.spec();
    let caps = TargetCapabilities::from_target_spec(spec);
    let invalid = |failure| val_err(format!("schedule verification failed: {failure:?}"));
    let mut active = prog.normalize_zero_trip_loops().map_err(invalid)?;
    let (report, global_shapes) = if has_tiled_meta {
        let (report, access_plan) = TiledProgram::prepare_access(
            &mut active, caps, invalid, |e| val_err(format!("schedule op contract invalid: {e}")),
        )?;
        let tiled = validate_tiled_program_with_access_plan(active.as_ref(), Some(&access_plan))
            .map_err(|e| val_err(format!("tiled program invalid: {e}")))?;
        (report, Some(tiled.global_shapes))
    } else {
        (verify_schedule(&active.schedule, caps).map_err(invalid)?, None)
    };
    let sched = &active.schedule;
    let dims = sched.derive_dims();
    let mut operand_shapes = Vec::new();
    let mut output_shapes = Vec::new();
    for v in &sched.views {
        if v.space != MemorySpace::Gmem {
            continue;
        }
        let shape = global_shapes
            .as_ref()
            .and_then(|m| m.get(&v.id))
            .cloned()
            .unwrap_or_else(|| v.shape.clone());
        if v.is_output {
            output_shapes.push(shape);
        } else {
            operand_shapes.push(shape);
        }
    }
    let budget = plan_resources(sched, spec, report.peak_tmem_columns);
    let serial = match serial_consumers {
        Some(c) => {
            if c <= 0 {
                return Err(val_err("serial_consumers must be >= 1"));
            }
            if !serial_ahead.is_finite() || serial_ahead < 0.0 {
                return Err(val_err("serial_ahead must be finite and non-negative"));
            }
            Some(Serial {
                consumers: c,
                ahead: serial_ahead,
            })
        }
        None => None,
    };
    let seconds = per_program_work
        .as_ref()
        .map(|w| price_schedule_launch(&w.inner, sched, &budget, &handle.priced, serial));
    // A kernel family names the calibration's cell: its quote and its rank key beside the analytic price.
    let read = |reading| match (&per_program_work, family) {
        (Some(w), Some(family)) => read_schedule_launch(&w.inner, sched, &budget, &handle.priced, serial, family, reading)
            .transpose()
            .map_err(|e| val_err(format!("{e:?}"))),
        _ => Ok(None),
    };
    let quoted = read(rime_facts::quote::quote)?;
    let rank_key = read(rime_facts::quote::rank_key)?;

    let out = PyDict::new(py);
    out.set_item("smem_bytes", report.smem_bytes)?;
    out.set_item("peak_tmem_columns", report.peak_tmem_columns)?;
    out.set_item("num_outputs", report.num_outputs)?;
    out.set_item("num_operands", report.num_operands)?;
    out.set_item("remat_barriers_seen", report.remat_barriers_seen)?;
    out.set_item("estimated_regs_per_thread", budget.estimated_regs_per_thread)?;
    out.set_item("threads_per_block", budget.threads_per_block)?;
    out.set_item("resident_blocks_per_sm", budget.resident_blocks_per_sm)?;
    out.set_item("wave_size", budget.wave_size)?;
    out.set_item("operand_dims", dims.operand_dims)?;
    out.set_item("output_dims", dims.output_dims)?;
    out.set_item("operand_shapes", operand_shapes)?;
    out.set_item("output_shapes", output_shapes)?;
    out.set_item("launch_seconds", seconds)?;
    out.set_item("quoted_seconds", quoted)?;
    out.set_item("rank_key", rank_key)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (tile_m, tile_n, tile_k, stages, elem_bytes, min_tile, target))]
fn schedule_derive_fitting_tile<'py>(
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u32,
    elem_bytes: u64,
    min_tile: u32,
    target: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = target.py();
    let handle = extract_target(target)?;
    let caps = TargetCapabilities::from_target_spec(handle.priced.spec());
    match derive_fitting_tile(tile_m, tile_n, tile_k, stages, elem_bytes, min_tile, caps) {
        Some(t) => {
            let d = PyDict::new(py);
            d.set_item("tile_m", t.tile_m)?;
            d.set_item("tile_n", t.tile_n)?;
            d.set_item("tile_k", t.tile_k)?;
            d.set_item("stages", t.stages)?;
            d.set_item("smem_bytes", t.smem_bytes)?;
            Ok(Some(d))
        }
        None => Ok(None),
    }
}

#[pyfunction]
#[pyo3(signature = (stages, total_tiles, consumers=2, in_flight=None, masked_tiles=None))]
fn schedule_model_check_protocols<'py>(
    py: Python<'py>,
    stages: u8,
    total_tiles: u64,
    consumers: u8,
    in_flight: Option<u8>,
    masked_tiles: Option<Vec<u64>>,
) -> PyResult<Bound<'py, PyDict>> {
    // Unsaid, tiles 0 and 2 of those the trace has.
    let masked_tiles = masked_tiles.unwrap_or_else(|| [0, 2].into_iter().filter(|tile| *tile < total_tiles).collect());
    let eff_in_flight = in_flight.unwrap_or_else(|| stages.saturating_sub(1).min(1));
    let ring = model_check_ring_protocol(stages, total_tiles).map_err(val_err)?;
    let tmem = model_check_2cta_tmem_protocol().map_err(val_err)?;
    let masked = model_check_masked_participant_drain(stages, total_tiles, &masked_tiles)
        .map_err(val_err)?;
    let remat = model_check_gradient_remat_barrier(stages, total_tiles).map_err(val_err)?;
    let multi = model_check_multi_consumer_inflight_ring(
        stages,
        consumers,
        eff_in_flight,
        total_tiles,
    )
    .map_err(val_err)?;
    let out = PyDict::new(py);
    out.set_item("ring_states", ring)?;
    out.set_item("tmem_2cta_states", tmem)?;
    out.set_item("masked_drain_states", masked)?;
    out.set_item("gradient_remat_states", remat)?;
    out.set_item("multi_consumer_inflight_states", multi)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (target, weights, programs=1, floor=None))]
fn schedule_role_registers(
    target: &Bound<'_, PyAny>,
    weights: Vec<f64>,
    programs: u32,
    floor: Option<u32>,
) -> PyResult<Vec<u32>> {
    let mp = extract_mp(target)?;
    role_registers(&mp, &weights, programs, floor).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (target, weights, programs=1, floor=None))]
fn schedule_role_split_holds(
    target: &Bound<'_, PyAny>,
    weights: Vec<f64>,
    programs: u32,
    floor: Option<u32>,
) -> PyResult<bool> {
    let mp = extract_mp(target)?;
    Ok(role_split_holds(&mp, &weights, programs, floor))
}

#[pyfunction]
#[pyo3(signature = (target, consumers, programs=1, producer=None, joined=vec![]))]
fn schedule_raised_registers(
    target: &Bound<'_, PyAny>,
    consumers: usize,
    programs: u32,
    producer: Option<u32>,
    joined: Vec<(f64, usize)>,
) -> PyResult<u32> {
    let mp = extract_mp(target)?;
    raised_registers(&mp, consumers, programs, producer, &joined).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (target, warpgroups, programs=1))]
fn schedule_entry_registers(
    target: &Bound<'_, PyAny>,
    warpgroups: u32,
    programs: u32,
) -> PyResult<u32> {
    let mp = extract_mp(target)?;
    Ok(entry_registers(&mp, warpgroups, programs))
}

#[pyfunction]
#[pyo3(signature = (target, threads, programs=1))]
fn schedule_thread_share(
    target: &Bound<'_, PyAny>,
    threads: u32,
    programs: u32,
) -> PyResult<u32> {
    let mp = extract_mp(target)?;
    Ok(thread_share(&mp, threads, programs))
}

#[pyfunction]
fn schedule_thread_programs(
    target: &Bound<'_, PyAny>,
    threads: u32,
    registers: u32,
) -> PyResult<u32> {
    let mp = extract_mp(target)?;
    Ok(thread_programs(&mp, threads, registers))
}

#[pyfunction]
fn schedule_raise_ceiling(target: &Bound<'_, PyAny>) -> PyResult<u32> {
    let mp = extract_mp(target)?;
    raise_ceiling(&mp).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (target, registers, warpgroups, consumers, programs=1))]
fn schedule_stated_producer(
    target: &Bound<'_, PyAny>,
    registers: Option<u32>,
    warpgroups: u32,
    consumers: usize,
    programs: u32,
) -> PyResult<Option<u32>> {
    let mp = extract_mp(target)?;
    stated_producer(&mp, registers, warpgroups, consumers, programs).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (target, registers, warpgroups, consumers, programs=1, needs=vec![]))]
fn schedule_moves_registers(
    target: &Bound<'_, PyAny>,
    registers: Option<u32>,
    warpgroups: u32,
    consumers: u32,
    programs: u32,
    needs: Vec<u32>,
) -> PyResult<bool> {
    let mp = extract_mp(target)?;
    Ok(moves_registers(&mp, registers, warpgroups, consumers, programs, &needs))
}

#[pyfunction]
#[pyo3(signature = (block, programs, reserved_shared=1024))]
fn schedule_program_shared(block: u64, programs: u32, reserved_shared: u64) -> u64 {
    program_shared(block, programs, reserved_shared)
}

#[pyfunction]
#[pyo3(signature = (most, shared, block, reserved_shared=1024))]
fn schedule_shared_programs(most: u32, shared: u64, block: u64, reserved_shared: u64) -> u32 {
    shared_programs(most, shared, block, reserved_shared)
}

#[pyfunction]
#[pyo3(signature = (multiprocessors, rows, columns, column_tiles, row_tiles, grouped=false, cluster=1))]
fn schedule_snake_band(
    multiprocessors: u32,
    rows: u32,
    columns: u32,
    column_tiles: u32,
    row_tiles: u32,
    grouped: bool,
    cluster: u32,
) -> u32 {
    snake_band(
        multiprocessors,
        rows,
        columns,
        column_tiles,
        row_tiles,
        grouped,
        cluster,
    )
}

#[pyfunction]
fn schedule_copied_rows(columns: u32, elem_bytes: u32) -> u32 {
    copied_rows(columns, elem_bytes)
}

#[pyfunction]
fn schedule_halved_blocks(width: u32, unit: u32) -> Vec<u32> {
    halved_blocks(width, unit)
}

#[pyfunction]
fn schedule_tmem_alloc_ncols(columns: u32) -> PyResult<u32> {
    checked_tmem_alloc_ncols(columns).map_err(val_err)
}

#[pyfunction]
fn schedule_widest_swizzle_bytes(columns: u32, elem_bits: u32) -> u32 {
    widest_swizzle_bytes(columns, elem_bits)
}

#[pyfunction]
fn schedule_allocated_smem(sizes: Vec<u64>) -> u64 {
    allocated_smem(&sizes)
}

#[pyfunction]
fn schedule_peak_registers(
    carried_words: f64,
    phase_words: Vec<f64>,
    overhead: u32,
) -> PyResult<u32> {
    if !carried_words.is_finite() || carried_words < 0.0 {
        return Err(val_err("carried_words must be finite and non-negative"));
    }
    if phase_words.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(val_err("phase_words entries must be finite and non-negative"));
    }
    Ok(peak_registers(carried_words, &phase_words, overhead))
}

#[pyfunction]
#[pyo3(signature = (registers, consumers, producer, step, joined=vec![]))]
fn schedule_register_allocation(
    registers: u32,
    consumers: u32,
    producer: u32,
    step: u32,
    joined: Vec<(f64, u32)>,
) -> PyResult<u64> {
    if joined.iter().any(|&(w, _)| !w.is_finite() || w < 0.0) {
        return Err(val_err("joined register weights must be finite and non-negative"));
    }
    Ok(register_allocation(registers, consumers, producer, step, &joined))
}

#[pyfunction]
fn schedule_address_registers(tiles: Vec<(usize, u32, u32)>) -> u32 {
    address_registers(&tiles)
}

#[pyfunction]
#[pyo3(signature = (target, current_cap, top, stated_cap=None))]
fn schedule_producers_stepped(
    target: &Bound<'_, PyAny>,
    current_cap: Option<u32>,
    top: u32,
    stated_cap: Option<u32>,
) -> PyResult<Option<u32>> {
    let mp = extract_mp(target)?;
    producers_stepped(&mp, current_cap, top, stated_cap).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (
    target,
    block_shared,
    reserved_shared,
    warpgroups,
    has_separate_producer,
    budgets_registers,
    entry_floor,
    most_programs,
    floor_stages,
    stage_shared_bytes,
    fixed_programs=None,
))]
#[allow(clippy::too_many_arguments)]
fn schedule_select_launch_plan(
    target: &Bound<'_, PyAny>,
    block_shared: u64,
    reserved_shared: u64,
    warpgroups: u32,
    has_separate_producer: bool,
    budgets_registers: bool,
    entry_floor: u32,
    most_programs: u32,
    floor_stages: u32,
    stage_shared_bytes: Vec<u64>,
    fixed_programs: Option<u32>,
) -> PyResult<Option<(u32, u32, u64)>> {
    let mp = extract_mp(target)?;
    Ok(select_launch_plan(
        &mp,
        block_shared,
        reserved_shared,
        warpgroups,
        has_separate_producer,
        budgets_registers,
        entry_floor,
        most_programs,
        fixed_programs,
        floor_stages,
        &stage_shared_bytes,
    )
    .map(|p| (p.stages, p.programs, p.shared_bytes)))
}

#[pyfunction]
fn schedule_live_registers_tiles(
    carried: Vec<(u32, u32, u32)>,
    phases: Vec<Vec<(u32, u32, u32)>>,
    overhead: u32,
) -> u32 {
    live_registers_tiles(&carried, &phases, overhead)
}

#[pyfunction]
fn schedule_dq_strip_width(
    adds_through_shared: bool,
    operands_in_registers: bool,
    width: u32,
    elem_bits: u32,
) -> u32 {
    dq_strip_width(adds_through_shared, operands_in_registers, width, elem_bits)
}

#[pyfunction]
#[pyo3(signature = (
    target,
    budgets_registers,
    groups,
    consumers,
    register_step,
    need,
    producer_regs,
    joined,
    caps_by_residency,
    producer_arg=None,
    joined_needs=vec![],
    moves=None,
))]
#[allow(clippy::too_many_arguments)]
fn schedule_register_programs(
    target: &Bound<'_, PyAny>,
    budgets_registers: bool,
    groups: u32,
    consumers: u32,
    register_step: u32,
    need: u32,
    producer_regs: u32,
    joined: Vec<(f64, u32)>,
    caps_by_residency: Vec<u32>,
    producer_arg: Option<u32>,
    joined_needs: Vec<u32>,
    moves: Option<bool>,
) -> PyResult<u32> {
    if joined.iter().any(|&(w, _)| !w.is_finite() || w < 0.0) {
        return Err(val_err(
            "joined register weights must be finite and non-negative",
        ));
    }
    let mp = extract_mp(target)?;
    Ok(register_programs(
        &mp,
        budgets_registers,
        groups,
        consumers,
        register_step,
        need,
        producer_regs,
        producer_arg,
        &joined,
        &joined_needs,
        moves,
        &caps_by_residency,
    ))
}

#[pyfunction]
fn schedule_swizzle_columns(elem_bits: u32, swizzle: u32) -> u32 {
    swizzle_columns(elem_bits, swizzle)
}

#[pyfunction]
fn schedule_swizzle_for(elem_bits: u32, contractions: Vec<u32>) -> u32 {
    swizzle_for(elem_bits, &contractions)
}

#[pyfunction]
fn schedule_staged_address(row: u64, column_bytes: u64, row_bytes: u64, swizzle: u64) -> PyResult<u64> {
    staged_address(row, column_bytes, row_bytes, swizzle).map_err(val_err)
}

#[pyfunction]
fn schedule_wavefronts(addresses: Vec<u64>, width: u64) -> PyResult<u32> {
    wavefronts(&addresses, width).map_err(val_err)
}

#[pyfunction]
fn schedule_fragment_swizzle(rows: u32, columns: u32, itemsize: u32) -> PyResult<u32> {
    fragment_swizzle(rows, columns, itemsize).map_err(val_err)
}

fn parse_grid_remap(obj: &Bound<'_, PyAny>) -> PyResult<GridRemap> {
    if obj.is_none() {
        return Ok(GridRemap::Identity);
    }
    let d = obj.downcast::<PyDict>()?;
    let kind: String = req(d, "kind")?.extract()?;
    match kind.as_str() {
        "identity" => Ok(GridRemap::Identity),
        "swizzle_group" => Ok(GridRemap::SwizzleGroup {
            group_x: opt_or(d, "group_x", 1u32)?,
        }),
        "causal_band_partition" => Ok(GridRemap::CausalBandPartition {
            group_x: opt_or(d, "group_x", 1u32)?,
            longest_first: opt_or(d, "longest_first", true)?,
        }),
        other => Err(val_err(format!("unknown GridRemap kind {other:?}"))),
    }
}

fn parse_tile_maps(obj: &Bound<'_, PyAny>) -> PyResult<Vec<ViewTileMap>> {
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in obj.downcast::<PyList>()?.iter() {
        let d = item.downcast::<PyDict>()?;
        let mut mappings = Vec::new();
        for m_item in req(d, "mappings")?.downcast::<PyList>()?.iter() {
            let md = m_item.downcast::<PyDict>()?;
            let src_kind: String = req(md, "source")?.extract()?;
            let source = match src_kind.as_str() {
                "grid_x" => TileIndexSource::Grid(GridAxis::X),
                "grid_y" => TileIndexSource::Grid(GridAxis::Y),
                "grid_z" => TileIndexSource::Grid(GridAxis::Z),
                "grid_div" => {
                    let axis_s: String = req(md, "grid_axis")?.extract()?;
                    let axis = match axis_s.as_str() {
                        "x" => GridAxis::X,
                        "y" => GridAxis::Y,
                        "z" => GridAxis::Z,
                        other => return Err(val_err(format!("unknown grid_axis {other:?}"))),
                    };
                    TileIndexSource::GridDiv { axis, div: req(md, "div")?.extract()? }
                }
                "grid_mod" => {
                    let axis_s: String = req(md, "grid_axis")?.extract()?;
                    let axis = match axis_s.as_str() {
                        "x" => GridAxis::X,
                        "y" => GridAxis::Y,
                        "z" => GridAxis::Z,
                        other => return Err(val_err(format!("unknown grid_axis {other:?}"))),
                    };
                    TileIndexSource::GridMod { axis, modulus: req(md, "modulus")?.extract()? }
                }
                "const" => TileIndexSource::Const,
                "loop" => TileIndexSource::Loop(req(md, "depth")?.extract()?),
                "loop_reverse" => TileIndexSource::LoopReverse(req(md, "depth")?.extract()?),
                other => return Err(val_err(format!("unknown TileIndexSource {other:?}"))),
            };
            mappings.push(TileDimMap {
                axis: req(md, "axis")?.extract()?,
                source,
                step: req(md, "step")?.extract()?,
            });
        }
        out.push(ViewTileMap {
            view_id: req(d, "view_id")?.extract()?,
            global_shape: req(d, "global_shape")?.extract()?,
            mappings,
        });
    }
    Ok(out)
}

fn parse_op_attachments(
    obj: &Bound<'_, PyAny>,
) -> PyResult<std::collections::BTreeMap<usize, TileOpAttachment>> {
    let mut out = std::collections::BTreeMap::new();
    if obj.is_none() {
        return Ok(out);
    }
    for (k, v) in obj.downcast::<PyDict>()?.iter() {
        let op_idx: usize = k.extract()?;
        let d = v.downcast::<PyDict>()?;
        let kind: String = req(d, "kind")?.extract()?;
        let att = match kind.as_str() {
            "reduce_sum" => TileOpAttachment::Reduce(ReduceKind::Sum),
            "reduce_max" => TileOpAttachment::Reduce(ReduceKind::Max),
            "online_softmax" => {
                let scale: f32 = req(d, "scale")?.extract()?;
                let acc_view: Option<u32> = opt_or(d, "acc_view", None)?;
                let kv_bounds_view: Option<u32> = opt_or(d, "kv_bounds_view", None)?;
                let kv_bounds_axis: usize = opt_or(d, "kv_bounds_axis", 1usize)?;
                TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
                    p_view: req(d, "p_view")?.extract()?,
                    sum_view: req(d, "sum_view")?.extract()?,
                    acc_view,
                    mask_view: opt_or(d, "mask_view", None)?,
                    bias_view: opt_or(d, "bias_view", None)?,
                    scale_bits: scale.to_bits(),
                    kv_bounds_from: kv_bounds_view.map(|v| (v, kv_bounds_axis)),
                    score_cfg: AttentionScoreConfig::default(),
                })
            }
            "drain_store" => TileOpAttachment::Drain(DrainMode::Store),
            "drain_reduce_add" => TileOpAttachment::Drain(DrainMode::ReduceAdd),
            "drain_release_before_store" => TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore),
            "product" | "product_accum" => {
                let transpose_lhs = opt_or(d, "transpose_lhs", false)?;
                let transpose_rhs = opt_or(d, "transpose_rhs", false)?;
                let accumulate_after_first = opt_or(d, "accumulate_after_first", false)?;
                let defer_wait = opt_or(d, "defer_wait", false)?;
                if kind == "product_accum" || accumulate_after_first || defer_wait {
                    TileOpAttachment::ProductAccum {
                        transpose_lhs,
                        transpose_rhs,
                        accumulate_after_first,
                        defer_wait,
                    }
                } else {
                    TileOpAttachment::Product { transpose_lhs, transpose_rhs }
                }
            }
            "softmax_bwd_accum_d" => {
                let scale: f32 = req(d, "scale")?.extract()?;
                let kv_bounds_view: Option<u32> = opt_or(d, "kv_bounds_view", None)?;
                let kv_bounds_axis: usize = opt_or(d, "kv_bounds_axis", 0usize)?;
                TileOpAttachment::Reduce(ReduceKind::SoftmaxBwdAccumD {
                    dp_view: req(d, "dp_view")?.extract()?,
                    lse_view: req(d, "lse_view")?.extract()?,
                    mask_view: opt_or(d, "mask_view", None)?,
                    bias_view: opt_or(d, "bias_view", None)?,
                    vis_view: opt_or(d, "vis_view", None)?,
                    scale_bits: scale.to_bits(),
                    kv_bounds_from: kv_bounds_view.map(|v| (v, kv_bounds_axis)),
                    score_cfg: AttentionScoreConfig::default(),
                    lse_log2: opt_or(d, "lse_log2", false)?,
                })
            }
            "softmax_bwd_grad" => {
                let scale: f32 = req(d, "scale")?.extract()?;
                let kv_bounds_view: Option<u32> = opt_or(d, "kv_bounds_view", None)?;
                let kv_bounds_axis: usize = opt_or(d, "kv_bounds_axis", 0usize)?;
                TileOpAttachment::Reduce(ReduceKind::SoftmaxBwdGrad {
                    dp_view: req(d, "dp_view")?.extract()?,
                    lse_view: req(d, "lse_view")?.extract()?,
                    d_view: req(d, "d_view")?.extract()?,
                    p_view: req(d, "p_view")?.extract()?,
                    mask_view: opt_or(d, "mask_view", None)?,
                    bias_view: opt_or(d, "bias_view", None)?,
                    vis_view: opt_or(d, "vis_view", None)?,
                    d_out_view: opt_or(d, "d_out_view", None)?,
                    dbias_view: opt_or(d, "dbias_view", None)?,
                    scale_bits: scale.to_bits(),
                    kv_bounds_from: kv_bounds_view.map(|v| (v, kv_bounds_axis)),
                    score_cfg: AttentionScoreConfig::default(),
                    lse_log2: opt_or(d, "lse_log2", false)?,
                })
            }
            "rms_norm" => {
                let eps: f32 = opt_or(d, "eps", 1e-6f32)?;
                TileOpAttachment::Reduce(ReduceKind::RmsNorm {
                    weight_view: opt_or(d, "weight_view", None)?,
                    inv_view: opt_or(d, "inv_view", None)?,
                    eps_bits: eps.to_bits(),
                })
            }
            "rms_norm_bwd" => TileOpAttachment::Reduce(ReduceKind::RmsNormBwd {
                x_view: req(d, "x_view")?.extract()?,
                inv_view: req(d, "inv_view")?.extract()?,
                weight_view: opt_or(d, "weight_view", None)?,
                dw_view: opt_or(d, "dw_view", None)?,
            }),
            "chunk_decay" => {
                let scale: f32 = opt_or(d, "scale", 1.0f32)?;
                let mode_s: String = req(d, "mode")?.extract()?;
                let mode = match mode_s.as_str() {
                    "causal_intra" => rime_schedule::tile_graph::ChunkDecayMode::CausalIntra,
                    "strict_causal_intra" => rime_schedule::tile_graph::ChunkDecayMode::StrictCausalIntra,
                    "row_forward" => rime_schedule::tile_graph::ChunkDecayMode::RowForward,
                    "row_scale" => rime_schedule::tile_graph::ChunkDecayMode::RowScale,
                    "row_to_terminal" => rime_schedule::tile_graph::ChunkDecayMode::RowToTerminal,
                    "tile_terminal" => rime_schedule::tile_graph::ChunkDecayMode::TileTerminal,
                    other => return Err(val_err(format!("unknown chunk_decay mode {other:?}"))),
                };
                TileOpAttachment::Reduce(ReduceKind::ChunkDecay {
                    g_view: opt_or(d, "g_view", None)?,
                    starts_view: opt_or(d, "starts_view", None)?,
                    seq_bounds_from: None,
                    scale_bits: scale.to_bits(),
                    mode,
                    base2: opt_or(d, "base2", false)?,
                })
            }
            "hook" => TileOpAttachment::Hook {
                program_canonical: req(d, "program")?.extract()?,
            },
            "zero_masked_rows" => TileOpAttachment::ZeroMaskedRows,
            other => return Err(val_err(format!("unknown TileOpAttachment kind {other:?}"))),
        };
        out.insert(op_idx, att);
    }
    Ok(out)
}

fn lower_tpu_program_dict<'py>(
    py: Python<'py>,
    prog: &TiledProgram,
    target: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = TargetSm::parse_exact(target).map_err(|e| val_err(e.to_string()))?;
    let lowered = MosaicTpuLowerer
        .lower_tiled(prog, &sm)
        .map_err(|e| val_err(e.to_string()))?;
    let out = PyDict::new(py);
    out.set_item("kernel_name", &prog.schedule.name)?;
    for (key, buffers) in [("inputs", &lowered.inputs), ("outputs", &lowered.outputs)] {
        let entries = PyList::empty(py);
        for buffer in buffers {
            let name = |ty| SCALAR_DTYPES.iter()
                .find_map(|&(dt, _, name)| (dt == ty).then_some(name))
                .ok_or_else(|| val_err(format!("unknown TPU dtype {ty:?}")));
            let physical = rime_mosaic_tpu::layout::storage_dtype(buffer.dtype);
            let entry = PyDict::new(py);
            entry.set_item("view_id", buffer.view_id)?;
            entry.set_item("shape", &buffer.shape)?;
            entry.set_item("dtype", name(physical)?)?;
            entry.set_item("logical_dtype", name(buffer.dtype)?)?;
            entries.append(entry)?;
        }
        out.set_item(key, entries)?;
    }
    out.set_item("input_output_aliases", lowered.input_output_aliases)?;
    out.set_item("mlir_text", lowered.mlir_text)?;
    out.set_item("mlir_blake3_hex", crate::to_hex(&lowered.mlir_blake3))?;
    out.set_item("vmem_bytes", lowered.vmem_bytes)?;
    out.set_item("dma_semaphores", lowered.dma_semaphores)?;
    out.set_item("mxu_tile", lowered.block_spec.mxu_tile)?;
    out.set_item("vreg_tile", lowered.block_spec.vreg_tile)?;
    Ok(out)
}

#[pyfunction]
fn schedule_lower_tpu_mlir<'py>(
    py: Python<'py>,
    schedule: &Bound<'_, PyDict>,
    target: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (prog, _) = parse_tiled_program(schedule)?;
    lower_tpu_program_dict(py, &prog, target)
}

fn make_causal_remap(causal_group_x: u32) -> GridRemap {
    if causal_group_x > 0 {
        GridRemap::CausalBandPartition { group_x: causal_group_x, longest_first: true }
    } else {
        GridRemap::Identity
    }
}

// The two passes have the same shape, remap, mask and bias contract.
macro_rules! tpu_attention_binding {
    ($binding:ident, $builder:ident) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (name, seq_q, seq_kv, head_dim, tile_q, tile_kv, dtype, target, scale, has_mask=false, has_bias=false, causal_group_x=0))]
        fn $binding<'py>(
            py: Python<'py>, name: &str, seq_q: u64, seq_kv: u64, head_dim: u64,
            tile_q: u32, tile_kv: u32, dtype: &str, target: &str, scale: f32,
            has_mask: bool, has_bias: bool, causal_group_x: u32,
        ) -> PyResult<Bound<'py, PyDict>> {
            let prog = rime_schedule::tile_graph::$builder(
                name, (seq_q, seq_kv, head_dim), (tile_q, tile_kv), parse_dtype(dtype)?,
                MemorySpace::Vmem, 1, make_causal_remap(causal_group_x), scale, has_mask, has_bias,
            ).map_err(|e| val_err(e.to_string()))?;
            lower_tpu_program_dict(py, &prog, target)
        }
    };
}

tpu_attention_binding!(schedule_lower_tpu_flash_attention_fwd, build_tiled_flash_attention_masked_program);
tpu_attention_binding!(schedule_lower_tpu_flash_attention_bwd, build_tiled_flash_attention_bwd_program);

struct ParsedBhsdAttrs {
    io_dtype: ScalarDType,
    out_dtype: ScalarDType,
    softcap_bits: u32,
    bias: Option<(u64, u64, ScalarDType)>,
    mask: Option<(u64, u64, ScalarDType)>,
    sinks: SinksKind,
}

fn parse_bhsd_flash_attrs(
    dtype: &str,
    out_dtype: Option<&str>,
    softcap: Option<f32>,
    bias: Option<(u64, u64, String)>,
    mask: Option<(u64, u64, String)>,
    sinks: &str,
) -> PyResult<ParsedBhsdAttrs> {
    let io_dtype = parse_dtype(dtype)?;
    let out_dt = match out_dtype {
        Some(s) => parse_dtype(s)?,
        None => io_dtype,
    };
    let softcap_bits = match softcap {
        Some(c) if c.is_finite() && c > 0.0 => c.to_bits(),
        Some(c) => return Err(val_err(format!("softcap must be finite > 0, got {c}"))),
        None => 0,
    };
    let bias_cfg = match bias {
        Some((bb, bh, ref bdt)) => Some((bb, bh, parse_dtype(bdt)?)),
        None => None,
    };
    let mask_cfg = match mask {
        Some((mb, mh, ref mdt)) => Some((mb, mh, parse_dtype(mdt)?)),
        None => None,
    };
    let sinks_kind = match sinks {
        "none" | "" => SinksKind::None,
        "per_head" => SinksKind::PerHead,
        "per_query" => SinksKind::PerQuery,
        other => return Err(val_err(format!("unknown sinks layout {other:?}"))),
    };
    Ok(ParsedBhsdAttrs {
        io_dtype,
        out_dtype: out_dt,
        softcap_bits,
        bias: bias_cfg,
        mask: mask_cfg,
        sinks: sinks_kind,
    })
}

macro_rules! tpu_bhsd_attention_binding {
    ($binding:ident, $builder:ident, $is_bwd:expr) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (
            name, batch, num_q_heads, num_kv_heads, seq_q, seq_kv, head_dim,
            tile_q, tile_kv, dtype, target, scale,
            out_dtype=None, softcap=None, causal=false, window_left=None, window_right=None,
            bias=None, mask=None, sinks="none", has_segment_ids=false, has_q_start=false,
            causal_group_x=0, lse_log2=false
        ))]
        fn $binding<'py>(
            py: Python<'py>, name: &str, batch: u64, num_q_heads: u64, num_kv_heads: u64,
            seq_q: u64, seq_kv: u64, head_dim: u64, tile_q: u32, tile_kv: u32,
            dtype: &str, target: &str, scale: f32, out_dtype: Option<&str>, softcap: Option<f32>,
            causal: bool, window_left: Option<i32>, window_right: Option<i32>,
            bias: Option<(u64, u64, String)>, mask: Option<(u64, u64, String)>,
            sinks: &str, has_segment_ids: bool, has_q_start: bool, causal_group_x: u32,
            lse_log2: bool,
        ) -> PyResult<Bound<'py, PyDict>> {
            let parsed = parse_bhsd_flash_attrs(dtype, out_dtype, softcap, bias, mask, sinks)?;
            let mut cfg = FlashAttentionConfig {
                batch, num_q_heads, num_kv_heads, seq_q, seq_kv, head_dim, tile_q, tile_kv,
                io_dtype: parsed.io_dtype, out_dtype: parsed.out_dtype,
                scale_bits: scale.to_bits(), softcap_bits: parsed.softcap_bits,
                causal, window_left, window_right,
                bias: parsed.bias, mask: parsed.mask, sinks: parsed.sinks,
                has_segment_ids, has_q_start, lse_log2,
            };
            if cfg.tile_q == 0 || cfg.tile_kv == 0 {
                let sm = TargetSm::parse_exact(target).map_err(|e| val_err(e.to_string()))?;
                let (tq, tk) = rime_mosaic_tpu::plan_tpu_bhsd_flash_attention_tiles(cfg, $is_bwd, sm)
                    .map_err(val_err)?;
                cfg.tile_q = tq;
                cfg.tile_kv = tk;
            }
            let prog = rime_schedule::tile_graph::$builder(
                name, cfg, MemorySpace::Vmem, 1, make_causal_remap(causal_group_x),
            ).map_err(|e| val_err(e.to_string()))?;
            lower_tpu_program_dict(py, &prog, target)
        }
    };
}

tpu_bhsd_attention_binding!(schedule_lower_tpu_bhsd_flash_attention_fwd, build_tiled_bhsd_flash_attention_fwd, false);
tpu_bhsd_attention_binding!(schedule_lower_tpu_bhsd_flash_attention_bwd, build_tiled_bhsd_flash_attention_bwd, true);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (name, rows, cols, tile_rows, dtype, target, eps=1e-6, has_weight=true, has_residual=false, emit_inv_rms=false))]
fn schedule_lower_tpu_row_norm<'py>(
    py: Python<'py>,
    name: &str,
    rows: u64,
    cols: u64,
    tile_rows: u32,
    dtype: &str,
    target: &str,
    eps: f32,
    has_weight: bool,
    has_residual: bool,
    emit_inv_rms: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = parse_dtype(dtype)?;
    let prog = rime_schedule::tile_graph::build_tiled_row_norm_program(
        name,
        (rows, cols),
        tile_rows,
        dt,
        MemorySpace::Vmem,
        1,
        eps,
        has_weight,
        has_residual,
        emit_inv_rms,
    )
    .map_err(|e| val_err(e.to_string()))?;
    lower_tpu_program_dict(py, &prog, target)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (name, rows, cols, tile_rows, dtype, target, has_weight=true))]
fn schedule_lower_tpu_row_norm_bwd<'py>(
    py: Python<'py>,
    name: &str,
    rows: u64,
    cols: u64,
    tile_rows: u32,
    dtype: &str,
    target: &str,
    has_weight: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = parse_dtype(dtype)?;
    let prog = rime_schedule::tile_graph::build_tiled_row_norm_bwd_program(
        name,
        (rows, cols),
        tile_rows,
        dt,
        MemorySpace::Vmem,
        1,
        has_weight,
    )
    .map_err(|e| val_err(e.to_string()))?;
    lower_tpu_program_dict(py, &prog, target)
}

macro_rules! tpu_recurrence_binding {
    ($binding:ident, $builder:ident $(, $option:ident)*) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (name, seq_len, dk, dv, chunk_size, dtype, target, scale=1.0, gated=true $(, $option=false)*))]
        fn $binding<'py>(
            py: Python<'py>,
            name: &str,
            seq_len: u64,
            dk: u64,
            dv: u64,
            chunk_size: u32,
            dtype: &str,
            target: &str,
            scale: f32,
            gated: bool,
            $($option: bool,)*
        ) -> PyResult<Bound<'py, PyDict>> {
            let prog = rime_schedule::tile_graph::$builder(
                name, (seq_len, dk, dv), chunk_size, parse_dtype(dtype)?,
                MemorySpace::Vmem, 1, scale, gated, $($option,)*
            ).map_err(|e| val_err(e.to_string()))?;
            lower_tpu_program_dict(py, &prog, target)
        }
    };
}

tpu_recurrence_binding!(
    schedule_lower_tpu_chunk_recurrence_fwd, build_tiled_chunk_recurrence_fwd_with_options,
    has_initial_state, emit_chunk_states
);
tpu_recurrence_binding!(schedule_lower_tpu_chunk_recurrence_bwd, build_tiled_chunk_recurrence_bwd_program);

#[allow(clippy::too_many_arguments)]
fn build_tpu_batched_chunk_cfg(
    batch: u64,
    num_k_heads: u64,
    num_v_heads: u64,
    seq_len: u64,
    key_dim: u64,
    value_dim: u64,
    chunk_size: u32,
    dtype: &str,
    out_dtype: Option<&str>,
    decay: &str,
    delta_rule: bool,
    bthd: bool,
    scale: f32,
    base2: bool,
    input_is_cumsum: bool,
    has_beta: bool,
    has_initial_state: bool,
    emit_chunk_states: bool,
    has_starts: bool,
    epilogue_norm: Option<&str>,
    epilogue_eps: f32,
    epilogue_has_weight: bool,
    prologue_norm: Option<&str>,
    prologue_eps: f32,
    prologue_has_rope: bool,
    ring_stages: u32,
) -> PyResult<rime_schedule::batched_graph::BatchedChunkRecurrenceConfig> {
    use rime_schedule::batched_graph::{
        BatchedChunkRecurrenceConfig, DecayAxis, GatedRmsNormConfig, QkNormRopeConfig,
    };
    use rime_schedule::tile_graph::GateActivation;
    let io_dt = parse_dtype(dtype)?;
    let out_dt = match out_dtype {
        Some(s) => parse_dtype(s)?,
        None => io_dt,
    };
    let decay_axis = match decay {
        "none" | "" => DecayAxis::None,
        "per_head" => DecayAxis::PerHead,
        "per_key" => DecayAxis::PerKeyDim,
        other => return Err(val_err(format!("unknown decay axis {other:?} (expected none|per_head|per_key)"))),
    };
    let ep_cfg = match epilogue_norm {
        None | Some("") | Some("none") => None,
        Some("silu") => Some(GatedRmsNormConfig {
            eps_bits: epilogue_eps.to_bits(),
            activation: GateActivation::Silu,
            has_weight: epilogue_has_weight,
        }),
        Some("sigmoid") => Some(GatedRmsNormConfig {
            eps_bits: epilogue_eps.to_bits(),
            activation: GateActivation::Sigmoid,
            has_weight: epilogue_has_weight,
        }),
        Some(other) => return Err(val_err(format!("unknown epilogue_norm {other:?}"))),
    };
    let pr_cfg = match prologue_norm {
        None | Some("") | Some("none") => {
            if prologue_has_rope {
                return Err(val_err(
                    "prologue_has_rope=True requires prologue_norm ('l2' or 'rms')",
                ));
            }
            None
        }
        Some("l2") => Some(QkNormRopeConfig {
            eps_bits: prologue_eps.to_bits(),
            l2_norm: true,
            has_rope: prologue_has_rope,
        }),
        Some("rms") => Some(QkNormRopeConfig {
            eps_bits: prologue_eps.to_bits(),
            l2_norm: false,
            has_rope: prologue_has_rope,
        }),
        Some(other) => return Err(val_err(format!("unknown prologue_norm {other:?}"))),
    };
    Ok(BatchedChunkRecurrenceConfig {
        batch,
        num_k_heads,
        num_v_heads,
        seq_len,
        key_dim,
        value_dim,
        chunk_size,
        io_dtype: io_dt,
        out_dtype: out_dt,
        decay: decay_axis,
        delta_rule,
        bthd,
        scale_bits: scale.to_bits(),
        base2,
        input_is_cumsum,
        has_beta,
        has_initial_state,
        emit_chunk_states,
        has_starts,
        epilogue_norm: ep_cfg,
        prologue_qknorm_rope: pr_cfg,
        ring_stages,
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    name, batch, num_k_heads, num_v_heads, seq_len, key_dim, value_dim,
    dtype, target, chunk_size=0, out_dtype=None, decay="per_head", delta_rule=true,
    bthd=false, scale=1.0, base2=true, input_is_cumsum=false, has_beta=true,
    has_initial_state=false, emit_chunk_states=false, has_starts=false,
    epilogue_norm=None, epilogue_eps=1e-6, epilogue_has_weight=true,
    prologue_norm=None, prologue_eps=1e-6, prologue_has_rope=false, ring_stages=0
))]
fn schedule_lower_tpu_chunk_gdn_fwd<'py>(
    py: Python<'py>, name: &str, batch: u64, num_k_heads: u64, num_v_heads: u64,
    seq_len: u64, key_dim: u64, value_dim: u64, dtype: &str, target: &str,
    chunk_size: u32, out_dtype: Option<&str>, decay: &str, delta_rule: bool, bthd: bool,
    scale: f32, base2: bool, input_is_cumsum: bool, has_beta: bool,
    has_initial_state: bool, emit_chunk_states: bool, has_starts: bool,
    epilogue_norm: Option<&str>, epilogue_eps: f32, epilogue_has_weight: bool,
    prologue_norm: Option<&str>, prologue_eps: f32, prologue_has_rope: bool,
    ring_stages: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let mut cfg = build_tpu_batched_chunk_cfg(
        batch, num_k_heads, num_v_heads, seq_len, key_dim, value_dim, chunk_size, dtype,
        out_dtype, decay, delta_rule, bthd, scale, base2, input_is_cumsum, has_beta,
        has_initial_state, emit_chunk_states, has_starts, epilogue_norm, epilogue_eps,
        epilogue_has_weight, prologue_norm, prologue_eps, prologue_has_rope, ring_stages,
    )?;
    if cfg.chunk_size == 0 || cfg.ring_stages == 0 {
        let sm = TargetSm::parse_exact(target).map_err(|e| val_err(e.to_string()))?;
        let (c, st) = rime_mosaic_tpu::plan_tpu_chunk_recurrence_tiles(cfg, false, sm)
            .map_err(val_err)?;
        cfg.chunk_size = c;
        cfg.ring_stages = st;
    }
    let prog = rime_schedule::batched_graph::build_tiled_batched_chunk_recurrence_fwd(
        name, cfg, MemorySpace::Vmem, 1,
    )
    .map_err(|e| val_err(e.to_string()))?;
    lower_tpu_program_dict(py, &prog, target)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    name, batch, num_k_heads, num_v_heads, seq_len, key_dim, value_dim,
    dtype, target, chunk_size=0, out_dtype=None, decay="per_head", delta_rule=true,
    bthd=false, scale=1.0, base2=true, input_is_cumsum=false, has_beta=true,
    has_starts=false, ring_stages=0
))]
fn schedule_lower_tpu_chunk_gdn_bwd<'py>(
    py: Python<'py>, name: &str, batch: u64, num_k_heads: u64, num_v_heads: u64,
    seq_len: u64, key_dim: u64, value_dim: u64, dtype: &str, target: &str,
    chunk_size: u32, out_dtype: Option<&str>, decay: &str, delta_rule: bool, bthd: bool,
    scale: f32, base2: bool, input_is_cumsum: bool, has_beta: bool,
    has_starts: bool, ring_stages: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let mut cfg = build_tpu_batched_chunk_cfg(
        batch, num_k_heads, num_v_heads, seq_len, key_dim, value_dim, chunk_size, dtype,
        out_dtype, decay, delta_rule, bthd, scale, base2, input_is_cumsum, has_beta,
        false, false, has_starts, None, 1e-6, false, None, 1e-6, false, ring_stages,
    )?;
    if cfg.chunk_size == 0 || cfg.ring_stages == 0 {
        let sm = TargetSm::parse_exact(target).map_err(|e| val_err(e.to_string()))?;
        let (c, st) = rime_mosaic_tpu::plan_tpu_chunk_recurrence_tiles(cfg, true, sm)
            .map_err(val_err)?;
        cfg.chunk_size = c;
        cfg.ring_stages = st;
    }
    let prog = rime_schedule::batched_graph::build_tiled_batched_chunk_recurrence_bwd(
        name, cfg, MemorySpace::Vmem, 1,
    )
    .map_err(|e| val_err(e.to_string()))?;
    lower_tpu_program_dict(py, &prog, target)
}

macro_rules! tpu_ragged_moe_binding {
    ($binding:ident, $is_tgmm:expr) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (
            name, num_experts, total_tokens, k, n, dtype, target,
            tile_m=0, tile_n=0, tile_k=0, out_dtype=None, transpose_b=false, epilogue_hook=None
        ))]
        fn $binding<'py>(
            py: Python<'py>, name: &str, num_experts: u32, total_tokens: u64, k: u64, n: u64,
            dtype: &str, target: &str, tile_m: u32, tile_n: u32, tile_k: u32,
            out_dtype: Option<&str>, transpose_b: bool, epilogue_hook: Option<String>,
        ) -> PyResult<Bound<'py, PyDict>> {
            let io_dt = parse_dtype(dtype)?;
            let out_dt = match out_dtype {
                Some(s) => parse_dtype(s)?,
                None if $is_tgmm => ScalarDType::F32,
                None => io_dt,
            };
            let mut cfg = rime_schedule::batched_graph::RaggedGroupedGemmConfig {
                num_experts,
                total_tokens,
                k,
                n,
                tile_m,
                tile_n,
                tile_k,
                io_dtype: io_dt,
                out_dtype: out_dt,
                is_tgmm: $is_tgmm,
                transpose_b,
                epilogue_hook,
                hook_sides: Vec::new(),
            };
            if cfg.tile_m == 0 || cfg.tile_n == 0 || cfg.tile_k == 0 {
                let sm = TargetSm::parse_exact(target).map_err(|e| val_err(e.to_string()))?;
                let (tm, tn, tk) = rime_mosaic_tpu::plan_tpu_ragged_grouped_gemm_tiles(&cfg, sm)
                    .map_err(val_err)?;
                cfg.tile_m = tm;
                cfg.tile_n = tn;
                cfg.tile_k = tk;
            }
            let prog = rime_schedule::batched_graph::build_tiled_ragged_grouped_gemm_program(name, cfg, 1)
                .map_err(|e| val_err(e.to_string()))?;
            lower_tpu_program_dict(py, &prog, target)
        }
    };
}

tpu_ragged_moe_binding!(schedule_lower_tpu_ragged_gmm, false);
tpu_ragged_moe_binding!(schedule_lower_tpu_ragged_tgmm, true);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (name, experts, m, n, k, tile_m, tile_n, tile_k, dtype, target, swizzle_group_x=0, transpose_b=false))]
fn schedule_lower_tpu_grouped_gemm<'py>(
    py: Python<'py>,
    name: &str,
    experts: u32,
    m: u64,
    n: u64,
    k: u64,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    dtype: &str,
    target: &str,
    swizzle_group_x: u32,
    transpose_b: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = parse_dtype(dtype)?;
    let remap = if swizzle_group_x > 1 {
        GridRemap::SwizzleGroup {
            group_x: swizzle_group_x,
        }
    } else {
        GridRemap::Identity
    };
    let prog = rime_schedule::tile_graph::build_tiled_grouped_gemm_program(
        name,
        (experts, m, n, k),
        (tile_m, tile_n, tile_k),
        dt,
        MemorySpace::Vmem,
        1,
        remap,
        transpose_b,
    )
    .map_err(|e| val_err(e.to_string()))?;
    lower_tpu_program_dict(py, &prog, target)
}

#[pyfunction]
fn schedule_to_ranker_graph<'py>(
    py: Python<'py>,
    schedule: &Bound<'_, PyDict>,
    target: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let sched = parse_schedule(schedule)?;
    let handle = extract_target(target)?;
    let caps = TargetCapabilities::from_target_spec(handle.priced.spec());
    let graph = rs_schedule_to_ranker_graph(&sched, caps).map_err(val_err)?;
    let out = PyDict::new(py);
    out.set_item("node_features", graph.node_features)?;
    out.set_item("edges", graph.edges)?;
    out.set_item("global_features", graph.global_features)?;
    Ok(out)
}

pub fn register_schedule(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_pyfunctions!(
        m,
        schedule_verify_and_plan,
        schedule_to_ranker_graph,
        schedule_derive_fitting_tile,
        schedule_model_check_protocols,
        schedule_role_registers,
        schedule_role_split_holds,
        schedule_raised_registers,
        schedule_entry_registers,
        schedule_thread_share,
        schedule_thread_programs,
        schedule_raise_ceiling,
        schedule_stated_producer,
        schedule_moves_registers,
        schedule_program_shared,
        schedule_shared_programs,
        schedule_snake_band,
        schedule_copied_rows,
        schedule_halved_blocks,
        schedule_tmem_alloc_ncols,
        schedule_widest_swizzle_bytes,
        schedule_allocated_smem,
        schedule_peak_registers,
        schedule_live_registers_tiles,
        schedule_dq_strip_width,
        schedule_register_programs,
        schedule_register_allocation,
        schedule_address_registers,
        schedule_producers_stepped,
        schedule_select_launch_plan,
        schedule_swizzle_columns,
        schedule_swizzle_for,
        schedule_staged_address,
        schedule_wavefronts,
        schedule_fragment_swizzle,
        schedule_lower_tpu_mlir,
        schedule_lower_tpu_flash_attention_fwd,
        schedule_lower_tpu_flash_attention_bwd,
        schedule_lower_tpu_bhsd_flash_attention_fwd,
        schedule_lower_tpu_bhsd_flash_attention_bwd,
        schedule_lower_tpu_row_norm,
        schedule_lower_tpu_row_norm_bwd,
        schedule_lower_tpu_chunk_recurrence_fwd,
        schedule_lower_tpu_chunk_recurrence_bwd,
        schedule_lower_tpu_chunk_gdn_fwd,
        schedule_lower_tpu_chunk_gdn_bwd,
        schedule_lower_tpu_grouped_gemm,
        schedule_lower_tpu_ragged_gmm,
        schedule_lower_tpu_ragged_tgmm,
    );
    Ok(())
}
