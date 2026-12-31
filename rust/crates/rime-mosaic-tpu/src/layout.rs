//! TPU VMEM tile & Mosaic `BlockSpec` layout derivation backed by `rime-cute`.
//!
//! Derives `(sublanes=8, lanes=128)` VREG tile shapes, MXU padding dimensions (`128x128` on
//! `v5e`/`v5p`, `256x256` on `v6e`/`tpu7x`), Mosaic `#tpu.memory_space<...>` tags, and
//! `dimension_semantics` / `window_params` directly from `KernelSchedule` and `TpuCapabilities`.

use rime_cute::{IntTuple, Layout};
use rime_schedule::ir::{KernelSchedule, MemorySpace, ScalarDType, TensorView, TpuCapabilities};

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

/// Derives Mosaic TPU [`BlockSpecDesc`] for single-launch in-body `scf.for` lowering:
/// records logical `schedule.grid` while advertising `launch_bounds = [1, 1, 1]` and
/// `dimension_semantics = ["arbitrary"; 3]` so Mosaic launches the body strictly once.
pub fn derive_tpu_block_spec(schedule: &KernelSchedule, caps: TpuCapabilities) -> BlockSpecDesc {
    BlockSpecDesc {
        grid: schedule.grid,
        launch_bounds: [1, 1, 1],
        dimension_semantics: vec!["arbitrary", "arbitrary", "arbitrary"],
        mxu_tile: (caps.mxu_rows, caps.mxu_cols),
        vreg_tile: (caps.vreg_sublanes, caps.vreg_lanes),
    }
}
