//! Stage 4 fused hyper-connection gated read kernel (`rime.gated_read`, forward & backward,
//! contiguous `[R, ways, D]` and `wide.interleaved` run layouts, `sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).
//!
//! Forward:
//!   `out[r, c] = (1 / ways) * sum_{s=0}^{ways-1} (logistic(up[r, up_idx(s, c)]) * streams[r, s*D + c])`
//!
//! Backward (avoids materializing the intermediate FP32 logistic slope tensor):
//!   `d_up[r, up_idx(s, c)] = (d_read[r, c] / ways) * streams[r, s*D + c] * g'(up_s)`
//!   `d_streams[r, s*D + c] = (d_read[r, c] / ways) * g(up_s) (+ other[r, s*D + c])`
//! with optional post-`d_streams` element-program hook (`CollapsedHookOut::Row`/`Parted`).

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_facts::TargetSm;
use rime_schedule::ir::LaunchVariant;
use rime_schedule::tile_graph::{TiledProgram, build_tiled_row_program};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    check_row_facts, emit_tiled_row_program_kernel, hook_dtype_to_scalar, io_to_hook_dtype,
    plan_tiled_row_program, row_map_out_to_kind,
};
use crate::codegen::hooks::{
    Axis, Binary, Builder, Coordinate, Dtype, Extent, HookError, Index, Node, Program, Unary, Value,
};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    CollapsedHookOut, CollapsedHooks, RowAbiTables, RowHookRole, check_param_budget,
    declare_collapsed_cotangent_outputs, declare_sides, emit_load_output_ptrs, emit_load_side_ptrs,
    emit_program_at, emit_store_parted_output, emit_store_row_output, hook_out_io_dtype,
    hooks_symbol_tag, target_thread_reg_budget, validate_collapsed_hooks, validate_row_program,
};
use crate::codegen::rows::plan::{
    GateActivation, MAX_ABI_STREAM_DIVISOR, RowLaunchPlan, RowSpecError, derive_row_launch_plan,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_gate_act_f32, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, finalize_planned_row_kernel,
    io_to_buffer_dtype, plain_row_abi, plan_row_kernel, row_legalize_dtype,
    row_target_min_cta_per_sm,
};
use crate::codegen::rows::row_map::{
    RowMapOut, row_map_price_opts, row_map_vec_width_and_regs,
};

/// Hardware-derived register target for unhooked vectorized `rime.gated_read`:
/// `64` regs (`4` CTAs/SM = 50% occ at 256t) everywhere except Ampere/Ada backward with
/// `has_other=true` (whose extra base/load pair spills 8 B at 64 regs, so `80` regs = 3 CTAs/SM).
pub(crate) fn gated_read_target_regs(spec: GatedReadSpec, facts: NvidiaTargetFacts) -> u32 {
    if spec.backward
        && spec.has_other
        && matches!(facts.family, ProductPath::MmaSync(false))
    {
        80
    } else {
        64
    }
}

/// Specification for Stage 4 fused `gated_read` (forward or backward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatedReadSpec {
    pub target_sm: TargetSm,
    /// `streams` / `d_streams` / `other` storage dtype.
    pub io_dtype: ReductionIoDType,
    /// `up` / `d_up` storage dtype.
    pub up_dtype: ReductionIoDType,
    /// Forward `out` / backward `d_read` storage dtype.
    pub out_dtype: ReductionIoDType,
    /// Number of streams (`1..=MAX_ABI_STREAM_DIVISOR`).
    pub ways: u32,
    /// Interleaved run width (`0` = contiguous `[R, ways, D]`; `> 0` = interleaved runs of
    /// `run_cols` columns per stream, `((col / run_cols) * ways + s) * run_cols + (col % run_cols)`).
    pub run_cols: u32,
    pub backward: bool,
    /// Backward only: add `other [R, ways * D]` into `d_streams` in one pass.
    pub has_other: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

impl GatedReadSpec {
    fn legalize_dtype(self) -> ReductionIoDType {
        row_legalize_dtype(self.io_dtype, &[self.up_dtype, self.out_dtype])
    }
}

/// Optional element-program hooks attached to `GatedReadSpec`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GatedReadHooks<'a> {
    /// 1-lane element program over `[R, ways * D]` transforming each loaded `streams` element in
    /// registers (forward: before multiplying by `logistic(up)`; backward: before forming `d_up`).
    pub streams_prologue: Option<&'a Program>,
    /// Backward-only post-`d_streams` cotangent consumer hook (`hook=`, `hook_outs=`).
    pub cotangent: Option<(&'a Program, &'a [CollapsedHookOut])>,
}

/// Pricing metadata derived from [`GatedReadHooks`] and `[rows, cols]` via
/// `cost::gated_read_price_opts`, shared across Stage 4 launch selection (`stage4_rows.rs`),
/// Stage 5 cost gating (`rms_split_fusion.rs`), and `cost.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GatedReadPriceOpts {
    /// True when `streams_prologue` or `cotangent` hooks are attached.
    pub has_hooks: bool,
    /// When `Some(bytes_per_elem)`, backward replaces the `[R, ways * C]` `d_streams` store with
    /// cotangent hook outputs writing `bytes_per_elem` bytes per `(row, col)` element.
    pub cotangent_out_bytes_per_elem: Option<u32>,
    /// Max element byte width across vectorizable (`Bf16`/`F16`/`F32`) cotangent outputs (`0` when none).
    pub cotangent_vec_max_bytes: u32,
    /// Number of narrow (16-bit) cotangent output lanes needing an even-element staging float.
    pub cotangent_narrow_out_slots: u32,
    /// True when any cotangent output has a non-vectorizable dtype (outside `Bf16`/`F16`/`F32`).
    pub cotangent_unvectorizable: bool,
    /// Total distinct bytes read by cotangent hook side operands across `[rows, cols]`.
    pub cotangent_side_bytes: u64,
    /// Per-element narrow (`< 4 B`) conversions from cotangent hook outputs and side/entry reads.
    pub cotangent_narrow_convs_per_elem: u32,
}

impl GatedReadHooks<'_> {
    pub(crate) const fn has_any(&self) -> bool {
        self.streams_prologue.is_some() || self.cotangent.is_some()
    }

    /// Shape-independent layout & vectorization metadata shared by kernel planning and `cost.rs`.
    pub(crate) fn layout_price_opts(&self, ways: u32) -> GatedReadPriceOpts {
        let mut opts = GatedReadPriceOpts {
            has_hooks: self.has_any(),
            ..GatedReadPriceOpts::default()
        };
        if let Some((_, outs)) = self.cotangent {
            let mut out_bytes = 0u32;
            let mut max_elem = 0u32;
            let mut narrow_slots = 0u32;
            let mut unvec = false;
            for &out in outs {
                let (lanes, dt) = match out {
                    CollapsedHookOut::Row(d) => (1u32, d),
                    CollapsedHookOut::Parted(d) => (ways, d),
                    CollapsedHookOut::RowSums(d) => (0u32, d),
                };
                out_bytes = out_bytes.saturating_add(lanes.saturating_mul(dt.bytes()));
                match hook_out_io_dtype(dt) {
                    Some(io) => {
                        let eb = io.element_bytes();
                        max_elem = max_elem.max(eb);
                        if eb < 4 {
                            narrow_slots = narrow_slots.saturating_add(lanes);
                        }
                    }
                    None => unvec = true,
                }
            }
            opts.cotangent_out_bytes_per_elem = Some(out_bytes);
            opts.cotangent_vec_max_bytes = max_elem;
            opts.cotangent_narrow_out_slots = narrow_slots;
            opts.cotangent_unvectorizable = unvec;
        }
        opts
    }
}

const fn gated_read_packed_reg_budget(
    opts: GatedReadPriceOpts,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    target_thread_reg_budget(threads, facts)
        .saturating_sub(48u32.saturating_add(opts.cotangent_narrow_out_slots))
}

/// Compile-time vector width (`4` or `8` for contiguous BF16/F16/F32 forward/backward, including
/// hooked `streams_prologue` and hardware-register-bounded `cotangent` outputs; `1` otherwise)
/// shared between [`emit_gated_read_ptx_with_facts`], [`gated_read_launch_plan`], and `cost.rs`.
pub(crate) const fn gated_read_vec_elems(
    spec: GatedReadSpec,
    opts: GatedReadPriceOpts,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    if spec.run_cols > 0 || opts.cotangent_unvectorizable {
        return 1;
    }
    let io_b = spec.io_dtype.element_bytes();
    let up_b = spec.up_dtype.element_bytes();
    let out_b = spec.out_dtype.element_bytes();
    let mut max_b = if io_b >= up_b { io_b } else { up_b };
    if out_b > max_b {
        max_b = out_b;
    }
    if opts.cotangent_vec_max_bytes > max_b {
        max_b = opts.cotangent_vec_max_bytes;
    }
    let base_v = 16 / max_b;
    let Some(cot_bpe) = opts.cotangent_out_bytes_per_elem else {
        return base_v;
    };
    let budget = gated_read_packed_reg_budget(opts, threads, facts);
    let per_col_bytes = spec.ways * io_b + cot_bpe;
    let mut v = base_v;
    while v >= 4 {
        if (per_col_bytes * v) / 4 <= budget {
            return v;
        }
        v /= 2;
    }
    1
}

/// Runtime effective vector width for `cols` columns (`v` when `cols % v == 0`, else scalar `1`),
/// shared across launch warp derivation, `cost.rs` register pricing, and warp candidate filtering.
pub(crate) const fn gated_read_runtime_vec_elems(
    spec: GatedReadSpec,
    opts: GatedReadPriceOpts,
    threads: u32,
    cols: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    let v = gated_read_vec_elems(spec, opts, threads, facts);
    if cols > 0 && cols.is_multiple_of(v) { v } else { 1 }
}

/// Validates static `GatedReadSpec` parameters and derives the launch plan for `opts`
/// without requiring full hook ASTs, shared between kernel planning and `cost.rs`.
pub(crate) fn gated_read_launch_plan(
    spec: GatedReadSpec,
    opts: GatedReadPriceOpts,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if spec.ways == 0 || spec.ways > MAX_ABI_STREAM_DIVISOR {
        return Err(RowSpecError::InvalidStreamCount);
    }
    if spec.has_other && !spec.backward {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let plan = derive_row_launch_plan(
        spec.io_dtype,
        spec.row_width_hint,
        0,
        false,
        spec.threads_per_block,
        facts,
    )?;
    let mut warps = plan.warps_per_block;
    if spec.threads_per_block == 0 && spec.row_width_hint > 0 {
        for _ in 0..2 {
            let width = gated_read_runtime_vec_elems(spec, opts, warps * 32, spec.row_width_hint, facts);
            warps = plan.warps_per_block.min(spec.row_width_hint.div_ceil(width * 32).max(1));
        }
    }
    let threads = warps * 32;
    let vlen = gated_read_vec_elems(spec, opts, threads, facts);
    let min_cta_per_sm = if !opts.has_hooks && threads <= 512 {
        row_target_min_cta_per_sm(
            threads,
            0,
            gated_read_target_regs(spec, facts),
            plan.min_cta_per_sm,
            facts,
        )
    } else {
        plan.min_cta_per_sm
    };
    Ok(RowLaunchPlan {
        threads_per_block: threads,
        warps_per_block: warps,
        vec_elems: vlen,
        reduce_scratch_bytes: 0,
        stage_smem_bytes: 0,
        total_smem_bytes: 0,
        min_cta_per_sm,
        ..plan
    })
}

pub(crate) fn validate_gated_read_spec(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if let Some(prog) = hooks.streams_prologue {
        validate_row_program(prog, 1, facts)?;
        if prog.outputs().len() != 1
            || prog.outputs()[0].dtype.kind() != crate::codegen::hooks::Kind::F32
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    if let Some((prog, outs)) = hooks.cotangent {
        validate_collapsed_hooks(
            CollapsedHooks { formed: None, cotangent: Some((prog, outs)), epilogue: None },
            spec.ways,
            spec.backward,
            facts,
        )?;
        if outs.iter().any(|o| matches!(o, CollapsedHookOut::RowSums(_))) {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    gated_read_launch_plan(spec, hooks.layout_price_opts(spec.ways), facts)
}

fn plan_gated_read_inner(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_gated_read_spec(spec, hooks, facts)?;
    let ways = spec.ways;
    let ways_u16 = u16::try_from(ways).map_err(|_| RowSpecError::InvalidStreamCount)?;
    let up_div = if spec.run_cols > 0 {
        ways.checked_mul(spec.run_cols)
            .ok_or(RowSpecError::InvalidChainConfig)?
    } else {
        ways
    };
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let up_mask = dtype_bit(io_to_buffer_dtype(spec.up_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(spec.out_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_wd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: ways_u16 };

    let mut params = vec![
        PtxParam { name: "p_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: up_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::MultipleOf(up_div), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_wd, d_any, d_any, d_any],
            same_dtype_as_arg: (spec.io_dtype == spec.up_dtype).then_some(0),
        },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];
    let mut ret_specs = Vec::new();

    if !spec.backward {
        if let Some(prog) = hooks.streams_prologue {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_sides(
                &mut tables,
                prog,
                RowHookRole::Formed,
                Extent::of(0, 0),
                Extent::of(0, 1),
            )?;
        }
        params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, div_d, d_any, d_any, d_any],
            same_dtype_as_arg: (spec.out_dtype == spec.up_dtype).then_some(0),
        });
    } else {
        params.push(PtxParam { name: "p_dread".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, div_d, d_any, d_any, d_any],
            same_dtype_as_arg: (spec.out_dtype == spec.up_dtype).then_some(0),
        });
        if spec.has_other {
            params.push(PtxParam { name: "p_other".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wd, d_any, d_any, d_any],
                same_dtype_as_arg: Some(1),
            });
        }
        if let Some((prog, _)) = hooks.cotangent {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_sides(
                &mut tables,
                prog,
                RowHookRole::Cotangent,
                Extent::of(0, 0),
                Extent::divided(0, 1, ways_u16),
            )?;
        }
        if let Some(prog) = hooks.streams_prologue {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_sides(
                &mut tables,
                prog,
                RowHookRole::Formed,
                Extent::of(0, 0),
                Extent::of(0, 1),
            )?;
        }
        params.push(PtxParam { name: "p_dup".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: up_mask,
            rank: Some(2),
            dims: [eq_r, eq_wd, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        if let Some((_, outs)) = hooks.cotangent {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_collapsed_cotangent_outputs(
                &mut tables,
                outs,
                ways,
                Extent::of(0, 0),
                Extent::divided(0, 1, ways_u16),
            )?;
        } else {
            params.push(PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(1));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wd, d_any, d_any, d_any],
                same_dtype_as_arg: Some(1),
            });
        }
    }

    let extent = params.len();
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    check_param_budget(params.len())?;
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: ways },
    ]);

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: 0,
    });
    let planned = plan_row_kernel(
        spec.target_sm, spec.legalize_dtype(), plan.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )?;
    Ok((plan, planned))
}

/// Whether `streams_prologue` can be lifted cleanly onto `[R, ways * D]` inside a unified
/// `TiledProgram` (`RowProgram`): requires no flat column coordinate nodes and only broadcast /
/// elementwise row & column axes.
fn streams_prologue_liftable(prog: &Program) -> bool {
    let no_col_coord = prog.nodes().iter().all(|n| {
        !matches!(n, Node::Coordinate(Coordinate::Col) | Node::Index(Coordinate::Col))
    });
    let sides_ok = prog.sides().iter().all(|s| {
        !s.index.group
            && matches!(s.index.row, Axis::Broadcast | Axis::Block(1))
            && matches!(s.index.col, Axis::Broadcast | Axis::Block(1))
    });
    no_col_coord && sides_ok
}

/// Whether `GatedReadSpec` + `GatedReadHooks` lowers through the unified `TiledProgram`
/// (`TileOpAttachment::RowProgram`) compiler (all contiguous `run_cols == 0 && ways <= 8` forward,
/// backward, `has_other`, `cotangent`, and liftable `streams_prologue` cases).
fn gated_read_uses_tiled(spec: GatedReadSpec, hooks: GatedReadHooks<'_>) -> bool {
    spec.run_cols == 0
        && spec.ways >= 1
        && spec.ways <= 8
        && hooks.streams_prologue.is_none_or(streams_prologue_liftable)
}

fn gated_read_kernel_name(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    stride: u32,
) -> String {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let hook_tag = hooks_symbol_tag(
        hooks.streams_prologue,
        hooks.cotangent.map(|(p, _)| p),
        hooks.cotangent.map_or(&[], |(_, o)| o),
    );
    let spec_key = format!(
        "rime_rows_gated_read_{}_{}_{}_{}_w{}_rc{}_o{}_t{stride}_{}{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        spec.up_dtype.tag(),
        spec.out_dtype.tag(),
        spec.ways,
        spec.run_cols,
        u8::from(spec.has_other),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        hook_tag,
        arch,
    );
    crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_gated_read_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    )
}

/// Builds the canonical `hooks::Program` and output descriptors for contiguous `GatedRead`
/// (`run_cols == 0`, `ways <= 8`, forward/backward, `has_other`, `streams_prologue`, `cotangent`),
/// matching exact contiguous rounding semantics bit-for-bit.
fn gated_read_hooks_program(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
) -> Result<(Program, Vec<RowMapOut>), HookError> {
    let ways = u16::try_from(spec.ways).map_err(|_| HookError::TooLarge)?;
    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let up_dt = io_to_hook_dtype(spec.up_dtype);
    let out_dt = io_to_hook_dtype(spec.out_dtype);
    let parted_idx = if ways > 1 {
        Index { group: false, row: Axis::EACH, col: Axis::Parts(ways) }
    } else {
        Index::ELEMENT
    };
    let read_part = |b: &mut Builder, side: u8, s: u16| -> Result<Value, HookError> {
        if ways > 1 { b.entry(side, s) } else { b.read(side) }
    };
    let round_if = |b: &mut Builder, dt: Dtype, v: Value| -> Result<Value, HookError> {
        if dt == Dtype::F32 { Ok(v) } else { b.round(dt, v) }
    };

    let mut b = Builder::new(0);
    let s_up = b.declare(up_dt, parted_idx)?;
    let s_st = b.declare(io_dt, parted_idx)?;
    let d_read_val = if spec.backward { Some(b.side(out_dt, Index::ELEMENT)?) } else { None };
    let s_other = if spec.backward && spec.has_other {
        Some(b.declare(io_dt, parted_idx)?)
    } else {
        None
    };
    // Declare cotangent sides BEFORE streams_prologue sides to preserve exact ABI operand order!
    let cot_side_map: Vec<(u8, Option<u16>)> = if let Some((prog, _)) = hooks.cotangent {
        prog.sides()
            .iter()
            .map(|side| Ok((b.declare(side.dtype, side.index)?, None)))
            .collect::<Result<_, HookError>>()?
    } else {
        Vec::new()
    };
    let pro_side_specs: Vec<(u8, bool)> = if let Some(prog) = hooks.streams_prologue {
        prog.sides()
            .iter()
            .map(|side| {
                let lifted_col = ways > 1 && side.index.col == Axis::Block(1);
                let idx = if lifted_col {
                    Index { group: false, row: side.index.row, col: Axis::Parts(ways) }
                } else {
                    side.index
                };
                Ok((b.declare(side.dtype, idx)?, lifted_col))
            })
            .collect::<Result<_, HookError>>()?
    } else {
        Vec::new()
    };

    let inv_ways = b.constant(1.0f32 / (spec.ways as f32))?;
    let apply_pro = |b: &mut Builder, st_val: Value, s: u16| -> Result<Value, HookError> {
        let Some(prog) = hooks.streams_prologue else {
            return Ok(st_val);
        };
        let smap: Vec<(u8, Option<u16>)> = pro_side_specs
            .iter()
            .map(|&(dst, lifted)| (dst, lifted.then_some(s)))
            .collect();
        let outs = b.inline_program(prog, &[st_val], &smap)?;
        Ok(outs[0])
    };

    let mut outs = Vec::with_capacity(4);
    if !spec.backward {
        let mut acc: Option<Value> = None;
        for s in 0..ways {
            let up_v = read_part(&mut b, s_up, s)?;
            let st_raw = read_part(&mut b, s_st, s)?;
            let st_v = apply_pro(&mut b, st_raw, s)?;
            let sig = b.unary(Unary::Sigmoid, up_v)?;
            let g_r = round_if(&mut b, up_dt, sig)?;
            let prod = b.binary(Binary::Mul, g_r, st_v)?;
            let prod_r = round_if(&mut b, out_dt, prod)?;
            acc = Some(match acc {
                None => prod_r,
                Some(prev) => b.binary(Binary::Add, prev, prod_r)?,
            });
        }
        let y = b.binary(Binary::Mul, acc.ok_or(HookError::NoOutput)?, inv_ways)?;
        b.output(y, out_dt)?;
        outs.push(RowMapOut::Row(out_dt));
        return Ok((b.finish()?, outs));
    }

    let dr_raw = b.binary(Binary::Mul, d_read_val.expect("backward d_read"), inv_ways)?;
    let dr_s = round_if(&mut b, out_dt, dr_raw)?;
    let one = if !spec.accurate { Some(b.constant(1.0)?) } else { None };
    let mut dst_vals = Vec::with_capacity(usize::from(ways));
    for s in 0..ways {
        let up_v = read_part(&mut b, s_up, s)?;
        let st_raw = read_part(&mut b, s_st, s)?;
        let st_v = apply_pro(&mut b, st_raw, s)?;
        let sig = b.unary(Unary::Sigmoid, up_v)?;
        let gp = if spec.accurate {
            let neg_u = b.unary(Unary::Neg, up_v)?;
            let sig_neg = b.unary(Unary::Sigmoid, neg_u)?;
            b.binary(Binary::Mul, sig, sig_neg)?
        } else {
            let oms = b.binary(Binary::Sub, one.expect("fast one"), sig)?;
            b.binary(Binary::Mul, sig, oms)?
        };
        let g_r = round_if(&mut b, up_dt, sig)?;
        let dup_m = b.binary(Binary::Mul, dr_s, st_v)?;
        let dup_r1 = round_if(&mut b, out_dt, dup_m)?;
        let dup_r2 = if up_dt != out_dt { round_if(&mut b, up_dt, dup_r1)? } else { dup_r1 };
        let dup_s = b.binary(Binary::Mul, dup_r2, gp)?;
        b.output(dup_s, up_dt)?;

        let dst_m = b.binary(Binary::Mul, dr_s, g_r)?;
        let dst_r1 = round_if(&mut b, out_dt, dst_m)?;
        let mut dst_v = if io_dt != out_dt { round_if(&mut b, io_dt, dst_r1)? } else { dst_r1 };
        if let Some(oth) = s_other {
            let oth_v = read_part(&mut b, oth, s)?;
            dst_v = b.binary(Binary::Add, dst_v, oth_v)?;
            if hooks.cotangent.is_some() {
                dst_v = round_if(&mut b, io_dt, dst_v)?;
            }
        }
        dst_vals.push(dst_v);
    }
    outs.push(if ways > 1 { RowMapOut::Parted { parts: ways, dtype: up_dt } } else { RowMapOut::Row(up_dt) });
    if let Some((prog, cot_outs)) = hooks.cotangent {
        let hooked = b.inline_program(prog, &dst_vals, &cot_side_map)?;
        for (v, out_spec) in hooked.into_iter().zip(prog.outputs()) {
            b.output(v, out_spec.dtype)?;
        }
        for &co in cot_outs {
            match co {
                CollapsedHookOut::Row(dt) => outs.push(RowMapOut::Row(dt)),
                CollapsedHookOut::Parted(dt) => outs.push(if ways > 1 {
                    RowMapOut::Parted { parts: ways, dtype: dt }
                } else {
                    RowMapOut::Row(dt)
                }),
                CollapsedHookOut::RowSums(_) => return Err(HookError::KindMismatch),
            }
        }
    } else {
        for dst_v in dst_vals {
            b.output(dst_v, io_dt)?;
        }
        outs.push(if ways > 1 { RowMapOut::Parted { parts: ways, dtype: io_dt } } else { RowMapOut::Row(io_dt) });
    }
    Ok((b.finish()?, outs))
}

fn build_gated_read_tiled_program(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    let plan = validate_gated_read_spec(spec, hooks, facts)?;
    let (program, outs) =
        gated_read_hooks_program(spec, hooks).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let price = row_map_price_opts(&program, &outs);
    let (_, est_regs) = row_map_vec_width_and_regs(price, plan.threads_per_block, facts);
    let target_regs = if hooks.has_any() {
        est_regs
    } else {
        est_regs.max(gated_read_target_regs(spec, facts))
    };
    let min_cta_per_sm =
        row_target_min_cta_per_sm(plan.threads_per_block, 0, target_regs, 1, facts);
    let kernel_name = gated_read_kernel_name(spec, hooks, plan.threads_per_block);
    let input_dtypes: Vec<_> = program.sides().iter().map(|s| hook_dtype_to_scalar(s.dtype)).collect();
    let out_specs: Vec<_> = outs
        .iter()
        .map(|&o| (hook_dtype_to_scalar(o.dtype()), row_map_out_to_kind(o)))
        .collect();
    let variant = if spec.backward { LaunchVariant::Backward } else { LaunchVariant::Main };
    build_tiled_row_program(
        kernel_name,
        variant,
        plan.threads_per_block,
        min_cta_per_sm,
        spec.row_width_hint,
        spec.accurate,
        spec.uses_pdl,
        program.canonical(),
        &input_dtypes,
        &out_specs,
        0,
    )
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans a Stage 4 `gated_read` kernel without emitting PTX or auditing.
pub fn plan_gated_read_with_facts(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    if gated_read_uses_tiled(spec, hooks) {
        let tiled = build_gated_read_tiled_program(spec, hooks, facts)?;
        return plan_tiled_row_program(&tiled, facts);
    }
    plan_gated_read_inner(spec, hooks, facts).map(|(_, planned)| planned)
}

/// Emits a certified Stage 4 `gated_read` kernel (forward or backward, contiguous or interleaved
/// runs, optional `other` add, optional forward `streams_prologue`, optional post-`d_streams`
/// cotangent hook). Contiguous `ways <= 8` lowers through `TiledProgram` (`cute/schedule/rows.rs`);
/// interleaved `run_cols > 0` and wide `ways > 8` share the compact scalar fallback below.
pub fn emit_gated_read_ptx_with_facts(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    if gated_read_uses_tiled(spec, hooks) {
        let tiled = build_gated_read_tiled_program(spec, hooks, facts)?;
        return emit_tiled_row_program_kernel(&tiled, Emitter::GatedRead, facts);
    }
    let (plan, planned) = plan_gated_read_inner(spec, hooks, facts)?;
    let ways = spec.ways;
    let run_cols = spec.run_cols;
    let stride = plan.threads_per_block;
    let io_bytes = spec.io_dtype.element_bytes();
    let up_bytes = spec.up_dtype.element_bytes();
    let out_bytes = spec.out_dtype.element_bytes();
    let inv_ways_hex = format!("0f{:08x}", (1.0f32 / (ways as f32)).to_bits());
    let kernel_name = gated_read_kernel_name(spec, hooks, stride);

    let mut body = Vec::with_capacity(200);
    let emit_streams_prologue_reg = |body: &mut Vec<String>, prog: &Program, reg: &str| {
        let outs = emit_program_at(
            body, prog, RowHookRole::Formed, &[reg], "%r_row", "%r_cflat", "%r_rows", "%r_wcols",
            spec.accurate,
        );
        if let Some(res_reg) = outs.first() {
            crate::codegen::hooks::emit::emit_round(body, prog.outputs()[0].dtype, res_reg, reg);
        }
    };
    body.push("// Stage 4 fused hyper-connection gated read (interleaved / wide-way fallback)".into());
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_up".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_up".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_up", [vreg_op("%rd_up")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_st".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_streams".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_st", [vreg_op("%rd_st")]));
    if !spec.backward {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_out".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_out", [vreg_op("%rd_out")]));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_dr".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dread".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_dr", [vreg_op("%rd_dr")]));
        if spec.has_other {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_oth".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_other".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_oth", [vreg_op("%rd_oth")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_dup".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dup".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_dup", [vreg_op("%rd_dup")]));
        if let Some((prog, outs)) = hooks.cotangent {
            emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Cotangent);
            emit_load_output_ptrs(&mut body, outs.len());
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_dst".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dstreams".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_dst", [vreg_op("%rd_dst")]));
        }
    }
    if let Some(prog) = hooks.streams_prologue {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Formed);
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    if hooks.streams_prologue.is_some() {
        body.push(format!("mul.lo.u32 %r_wcols, %r_cols, {ways};"));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_cols"), imm(0)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));

    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_cols64", [vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_d_io", [vreg_op("%rd_cols64"), imm(io_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row_io", [vreg_op("%rd_row_el"), imm(io_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row_up", [vreg_op("%rd_row_el"), imm(up_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row_out", [vreg_op("%rd_row_el"), imm(out_bytes as u64)]));
    body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_io, {ways};"));
    body.push(format!("mul.lo.u64 %rd_up_off, %rd_row_up, {ways};"));
    body.emit(Line::scalar(Alu::AddU64, "%rd_up_row", [vreg_op("%rd_up"), vreg_op("%rd_up_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_st_row", [vreg_op("%rd_st"), vreg_op("%rd_st_off")]));
    if !spec.backward {
        body.emit(Line::scalar(Alu::AddU64, "%rd_out_row", [vreg_op("%rd_out"), vreg_op("%rd_row_out")]));
    } else {
        body.emit(Line::scalar(Alu::AddU64, "%rd_dr_row", [vreg_op("%rd_dr"), vreg_op("%rd_row_out")]));
        if spec.has_other {
            body.emit(Line::scalar(Alu::AddU64, "%rd_oth_row", [vreg_op("%rd_oth"), vreg_op("%rd_st_off")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_dup_row", [vreg_op("%rd_dup"), vreg_op("%rd_up_off")]));
        if hooks.cotangent.is_none() {
            body.emit(Line::scalar(Alu::AddU64, "%rd_dst_row", [vreg_op("%rd_dst"), vreg_op("%rd_st_off")]));
        }
    }

    let emit_up_off = |body: &mut Vec<String>, s_reg: &str| {
        if run_cols == 0 {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(s_reg)]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_cols64")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_col64")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_uoff", [vreg_op("%rd_tmp"), imm(up_bytes as u64)]));
        } else {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_run, {ways};"));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_s64", [vreg_op(s_reg)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_s64")]));
            body.push(format!("mul.lo.u64 %rd_tmp, %rd_tmp, {run_cols};"));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_in_run")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_uoff", [vreg_op("%rd_tmp"), imm(up_bytes as u64)]));
        }
    };

    let contiguous = run_cols == 0;
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col64", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_col".into()));
    body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col64"), vreg_op("%rd_cols64")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col64")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_cio", [vreg_op("%rd_col64"), imm(io_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_cout", [vreg_op("%rd_col64"), imm(out_bytes as u64)]));
    if run_cols > 0 {
        body.push(format!("div.u32 %r_run, %r_col, {run_cols};"));
        body.push(format!("rem.u32 %r_in_run, %r_col, {run_cols};"));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_in_run", [vreg_op("%r_in_run")]));
    }

    let emit_streams_prologue = |body: &mut Vec<String>| {
        if let Some(prog) = hooks.streams_prologue {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_cflat", [vreg_op("%r_s"), vreg_op("%r_cols"), vreg_op("%r_col")]));
            emit_streams_prologue_reg(body, prog, "%f_st");
        }
    };

    if !spec.backward {
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
        body.push(format!("L_fs: setp.ge.u32 %p_sd, %r_s, {ways}; @%p_sd bra L_fse;"));
        emit_up_off(&mut body, "%r_s");
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_up_row"), vreg_op("%rd_uoff")]));
        emit_scalar_load_to_f32(&mut body, "%f_up", "%rd_ptr", spec.up_dtype);
        emit_gate_act_f32(&mut body, "%f_up", "%f_g", None, GateActivation::Sigmoid, spec.accurate);
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_s64", [vreg_op("%r_s")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_s64"), vreg_op("%rd_d_io")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_st_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_cio")]));
        emit_scalar_load_to_f32(&mut body, "%f_st", "%rd_ptr", spec.io_dtype);
        emit_streams_prologue(&mut body);
        if contiguous {
            // Round `logistic(up)` to `up_dtype`, multiply in `out_dtype`, then sum in f32.
            emit_round_to_io_f32(&mut body, "%f_g", spec.up_dtype);
            body.emit(Line::scalar(Alu::MulF32, "%f_prod", [vreg_op("%f_g"), vreg_op("%f_st")]));
            emit_round_to_io_f32(&mut body, "%f_prod", spec.out_dtype);
            body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_prod")]));
        } else {
            body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_g"), vreg_op("%f_st"), vreg_op("%f_acc")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_fs".into() }));
        body.emit(Line::Label("L_fse".into()));
        body.push(format!("mul.f32 %f_acc, %f_acc, {inv_ways_hex};"));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_cout")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.out_dtype);
    } else {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dr_row"), vreg_op("%rd_cout")]));
        emit_scalar_load_to_f32(&mut body, "%f_dr", "%rd_ptr", spec.out_dtype);
        body.push(format!("mul.f32 %f_sc, %f_dr, {inv_ways_hex};"));
        if contiguous {
            // Round `d_read / ways` to `out_dtype` before pulling back through `logistic(up) * stream`.
            emit_round_to_io_f32(&mut body, "%f_sc", spec.out_dtype);
        }
        let emit_bwd_stream = |body: &mut Vec<String>, dst_reg: &str, round_for_hook: bool| {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_up_row"), vreg_op("%rd_uoff")]));
            emit_scalar_load_to_f32(body, "%f_up", "%rd_ptr", spec.up_dtype);
            emit_gate_act_f32(body, "%f_up", "%f_g", Some("%f_gp"), GateActivation::Sigmoid, spec.accurate);
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_st_row"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_cio")]));
            emit_scalar_load_to_f32(body, "%f_st", "%rd_ptr", spec.io_dtype);
            emit_streams_prologue(body);
            if contiguous {
                // Contiguous VJP: `g_r = round_up(sig(up))`, `d_g = round_up(round_out(d_prod * stream))`,
                // `d_up = round_up(d_g * slope_f32)`, `d_stream = round_io(round_out(d_prod * g_r))`.
                emit_round_to_io_f32(body, "%f_g", spec.up_dtype);
                body.emit(Line::scalar(Alu::MulF32, "%f_dup", [vreg_op("%f_sc"), vreg_op("%f_st")]));
                emit_round_to_io_f32(body, "%f_dup", spec.out_dtype);
                if spec.up_dtype != spec.out_dtype {
                    emit_round_to_io_f32(body, "%f_dup", spec.up_dtype);
                }
                body.emit(Line::scalar(Alu::MulF32, "%f_dup", [vreg_op("%f_dup"), vreg_op("%f_gp")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dup_row"), vreg_op("%rd_uoff")]));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dup", spec.up_dtype);
                body.emit(Line::scalar(Alu::MulF32, dst_reg, [vreg_op("%f_sc"), vreg_op("%f_g")]));
                emit_round_to_io_f32(body, dst_reg, spec.out_dtype);
                if spec.io_dtype != spec.out_dtype {
                    emit_round_to_io_f32(body, dst_reg, spec.io_dtype);
                }
                if spec.has_other {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_oth_row"), vreg_op("%rd_tmp")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_cio")]));
                    emit_scalar_load_to_f32(body, "%f_oth", "%rd_ptr", spec.io_dtype);
                    body.emit(Line::scalar(Alu::AddF32, dst_reg, [vreg_op(dst_reg), vreg_op("%f_oth")]));
                    if round_for_hook {
                        emit_round_to_io_f32(body, dst_reg, spec.io_dtype);
                    }
                }
            } else {
                // Interleaved `read_reverse` (`gated_read.py:277-282`): unrounded FP32 math, rounded once.
                body.emit(Line::scalar(Alu::MulF32, "%f_dup", [vreg_op("%f_sc"), vreg_op("%f_st")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_dup", [vreg_op("%f_dup"), vreg_op("%f_gp")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dup_row"), vreg_op("%rd_uoff")]));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dup", spec.up_dtype);
                body.emit(Line::scalar(Alu::MulF32, dst_reg, [vreg_op("%f_sc"), vreg_op("%f_g")]));
                if spec.has_other {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_oth_row"), vreg_op("%rd_tmp")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_cio")]));
                    emit_scalar_load_to_f32(body, "%f_oth", "%rd_ptr", spec.io_dtype);
                    body.emit(Line::scalar(Alu::AddF32, dst_reg, [vreg_op(dst_reg), vreg_op("%f_oth")]));
                }
                if round_for_hook {
                    emit_round_to_io_f32(body, dst_reg, spec.io_dtype);
                }
            }
        };

        if let Some((prog, outs)) = hooks.cotangent {
            let lane_names: Vec<String> = (0..ways).map(|s| format!("%f_ds{s}")).collect();
            for s in 0..ways {
                body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(s as u64)]));
                emit_up_off(&mut body, "%r_s");
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_d_io"), imm(s as u64)]));
                emit_bwd_stream(&mut body, &lane_names[s as usize], true);
            }
            let lane_refs: Vec<&str> = lane_names.iter().map(String::as_str).collect();
            let hook_regs = emit_program_at(
                &mut body,
                prog,
                RowHookRole::Cotangent,
                &lane_refs,
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            let mut cursor = 0usize;
            for (out_idx, out_kind) in outs.iter().enumerate() {
                match *out_kind {
                    CollapsedHookOut::Row(dt) => {
                        emit_store_row_output(&mut body, out_idx, &hook_regs[cursor], dt, "%r_row", "%r_col", "%r_cols");
                        cursor += 1;
                    }
                    CollapsedHookOut::Parted(dt) => {
                        for s in 0..ways {
                            emit_store_parted_output(
                                &mut body,
                                out_idx,
                                &hook_regs[cursor + s as usize],
                                dt,
                                "%r_row",
                                s,
                                ways,
                                "%r_col",
                                "%r_cols",
                            );
                        }
                        cursor += ways as usize;
                    }
                    CollapsedHookOut::RowSums(_) => unreachable!("validated above"),
                }
            }
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
            body.push(format!("L_bs: setp.ge.u32 %p_sd, %r_s, {ways}; @%p_sd bra L_bse;"));
            emit_up_off(&mut body, "%r_s");
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_s64", [vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_s64"), vreg_op("%rd_d_io")]));
            emit_bwd_stream(&mut body, "%f_dst", false);
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dst_row"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_cio")]));
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dst", spec.io_dtype);
            body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_bs".into() }));
            body.emit(Line::Label("L_bse".into()));
        }
    }
    body.push(format!("add.u64 %rd_col64, %rd_col64, {stride}; bra L_col;"));

    body.emit(Line::Label("L_exit".into()));
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));

    let mut f32_regs: Vec<String> = vec![
        "%f_acc", "%f_prod", "%f_up", "%f_g", "%f_gp", "%f_st", "%f_dr", "%f_sc", "%f_dup", "%f_dst", "%f_oth",
        "%f_sig_tmp", "%f_one_m_sig",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if hooks.cotangent.is_some() {
        for s in 0..ways {
            f32_regs.push(format!("%f_ds{s}"));
        }
    }
    let f32_refs: Vec<&str> = f32_regs.iter().map(String::as_str).collect();
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &f32_refs),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col", "%r_s",
                "%r_run", "%r_in_run", "%r_cvt", "%r_wcols", "%r_cflat",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_up", "%rd_st", "%rd_out", "%rd_dr", "%rd_oth", "%rd_dup", "%rd_dst",
                "%rd_cols64", "%rd_d_io", "%rd_row_el", "%rd_row_io", "%rd_row_up", "%rd_row_out",
                "%rd_st_off", "%rd_up_off", "%rd_up_row", "%rd_st_row", "%rd_out_row", "%rd_dr_row",
                "%rd_oth_row", "%rd_dup_row", "%rd_dst_row", "%rd_col64", "%rd_cio", "%rd_cout",
                "%rd_s64", "%rd_in_run", "%rd_uoff", "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_sd", "%p_sig_zero"]),
    ];

    finalize_planned_row_kernel(
        Emitter::GatedRead,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}
