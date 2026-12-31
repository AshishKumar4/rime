//! Site-indexed and subwarp row kernels (`rime.l2_clip`, `rime.pair_rms_norm`,
//! `rime.cross_pass_blend`) lowered directly onto unified `TiledProgram`
//! (`TileOpAttachment::RowProgram` / `TileOpAttachment::RowReduceProgram` -> `cute/schedule/rows.rs`,
//! `#![forbid(unsafe_code)]`).

use rime_facts::TargetSm;
use rime_schedule::ir::LaunchVariant;
use rime_schedule::tile_graph::{
    RowGridConfig, RowInputLayout, RowKernelBase, RowOutputKind, RowProgramExtConfig,
    RowReduceMode, RowReduceProgramExtConfig, TiledProgram, build_tiled_row_program_ext,
    build_tiled_row_reduce_program_ext,
};

use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    check_row_facts, emit_tiled_row_program_kernel, emit_tiled_row_reduce_program_kernel,
    hook_dtype_to_scalar, io_to_hook_dtype, plan_tiled_row_program, plan_tiled_row_reduce_program,
};
use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index, Unary};
use crate::codegen::ir::{GeneratedKernel, align_up, kernel_symbol};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::RowSpecError;
use crate::codegen::rows::primitives::{PlannedRowKernel, row_target_min_cta_per_sm};

/// Compile-time specification for `rime.l2_clip` (row-wise L2-norm clip with optional periodic
/// pre-scale, zero-SMEM subwarp multi-row fast path, zero static width cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct L2ClipSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub has_scale: bool,
    pub scale_dtype: ReductionIoDType,
    pub scale_period: u32,
    pub row_width_hint: u32,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2ClipLayout {
    pub threads: u32,
    pub sub_lanes: u32,
    pub n_chunks: u32,
    pub rows_per_cta: u32,
    pub persist_ctas: u32,
    pub fast_vec: bool,
    pub wide_vec: bool,
}

fn resolve_row_threads(requested: u32, default_threads: u32, facts: NvidiaTargetFacts) -> Result<u32, RowSpecError> {
    if requested == 0 {
        Ok(default_threads.min(facts.max_threads_per_block))
    } else if requested >= 32 && requested <= facts.max_threads_per_block && requested.is_multiple_of(32) {
        Ok(requested)
    } else {
        Err(RowSpecError::InvalidThreadsPerBlock)
    }
}

fn derive_site_fast_reg_threads(
    out_dtype: ReductionIoDType,
    row_width_hint: u32,
    requested_threads: u32,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, bool), RowSpecError> {
    let vlen = 16 / out_dtype.element_bytes();
    let fast_threads = row_width_hint / vlen;
    let fast_reg = row_width_hint > 0
        && row_width_hint.is_multiple_of(32 * vlen)
        && fast_threads >= 32
        && fast_threads <= 512.min(facts.max_threads_per_block)
        && (requested_threads == 0 || requested_threads == fast_threads);
    let threads = if fast_reg {
        fast_threads
    } else {
        resolve_row_threads(requested_threads, 128, facts)?
    };
    Ok((threads, vlen, fast_reg))
}

fn validate_site_spec(
    sites: u32,
    raw_total_sites: u32,
    raw_site_offset: u32,
    raw_site_inner: bool,
    uses_pdl: bool,
    facts: NvidiaTargetFacts,
) -> Result<(), RowSpecError> {
    if uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if sites == 0
        || raw_total_sites == 0
        || raw_site_offset.saturating_add(sites) > raw_total_sites
        || (!raw_site_inner && (raw_total_sites != sites || raw_site_offset != 0))
    {
        return Err(RowSpecError::ZeroRows);
    }
    Ok(())
}

/// Derives zero-SMEM subwarp/warp launch geometry for `L2ClipSpec`.
pub fn l2_clip_layout(
    spec: L2ClipSpec,
    facts: NvidiaTargetFacts,
) -> Result<L2ClipLayout, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if spec.has_scale && spec.scale_period == 0 {
        return Err(RowSpecError::ZeroPeriod);
    }
    let vlen = 16 / spec.io_dtype.element_bytes();
    let vec_aligned = spec.row_width_hint > 0 && spec.row_width_hint.is_multiple_of(vlen);
    let fast_vec = vec_aligned && spec.row_width_hint <= 32 * vlen;
    let wide_vec = vec_aligned && !fast_vec;
    let n_chunks = if fast_vec { spec.row_width_hint / vlen } else { 0 };
    let sub_lanes = if fast_vec { n_chunks.next_power_of_two() } else { 32 };
    let threads = resolve_row_threads(spec.threads_per_block, 128, facts)?;
    let rows_per_cta = threads / sub_lanes;
    let persist_ctas = facts.multiprocessors.max(1).saturating_mul(8).min(65_535);
    Ok(L2ClipLayout {
        threads,
        sub_lanes,
        n_chunks,
        rows_per_cta,
        persist_ctas,
        fast_vec,
        wide_vec,
    })
}

fn build_l2_clip_tiled_program(
    spec: L2ClipSpec,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    let layout = l2_clip_layout(spec, facts)?;
    let io_h = io_to_hook_dtype(spec.io_dtype);
    let io_s = hook_dtype_to_scalar(io_h);

    let pre_prog = {
        let mut b = Builder::new(0);
        let x = b.side(io_h, Index::COL).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let v = if spec.has_scale {
            let s = b
                .side(io_to_hook_dtype(spec.scale_dtype), Index::COL)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
            b.binary(Binary::Mul, x, s).map_err(|_| RowSpecError::InvalidChainConfig)?
        } else {
            x
        };
        b.output(v, Dtype::F32).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?
    };
    let post_prog = {
        let mut b = Builder::new(3);
        let nrm = b.lane(0).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.output(nrm, io_h).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?
    };

    let mut inputs = vec![(io_s, RowInputLayout::Element)];
    let mut pre_side_indices = vec![0usize];
    if spec.has_scale {
        let s_s = hook_dtype_to_scalar(io_to_hook_dtype(spec.scale_dtype));
        let scale_layout = if spec.scale_period == 1 {
            RowInputLayout::SingletonRow
        } else {
            RowInputLayout::PeriodicRows { period: spec.scale_period }
        };
        inputs.push((s_s, scale_layout));
        pre_side_indices.push(1);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "l2_clip_{}_s{}_{}_p{}_w{}_t{}{}_{arch}",
        spec.io_dtype.tag(),
        u8::from(spec.has_scale),
        spec.scale_dtype.tag(),
        spec.scale_period,
        spec.row_width_hint,
        layout.threads,
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let min_cta = row_target_min_cta_per_sm(layout.threads, 0, 48, 1, facts).min(2);
    build_tiled_row_reduce_program_ext(RowReduceProgramExtConfig {
        base: RowKernelBase {
            name: kernel_symbol("rime_rows_l2_clip", &spec_key),
            variant: LaunchVariant::Main,
            block_threads: layout.threads,
            min_cta_per_sm: min_cta,
            row_width_hint: spec.row_width_hint,
            accurate: true,
            uses_pdl: spec.uses_pdl,
            grid_cfg: RowGridConfig {
                sites: None,
                sub_lanes: layout.sub_lanes,
                persist_ctas: layout.persist_ctas,
                register_resident: layout.fast_vec,
            },
            smem_bytes: 0,
        },
        reduce: RowReduceMode::L2ClipNorm,
        pre_program: pre_prog.canonical(),
        pre_side_indices,
        post_program: post_prog.canonical(),
        post_side_indices: Vec::new(),
        inputs,
        outputs: vec![(io_s, RowOutputKind::Row)],
        aux_sources: Vec::new(),
        stage_cap_elems: 0,
    })
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans `rime.l2_clip` without emitting PTX.
pub fn plan_l2_clip_with_facts(
    spec: L2ClipSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_l2_clip_tiled_program(spec, facts)?;
    plan_tiled_row_reduce_program(&tiled, facts)
}

/// Emits certified PTX for `rime.l2_clip` via unified `TiledProgram` (`cute/schedule/rows.rs`).
pub fn emit_l2_clip_ptx_with_facts(
    spec: L2ClipSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_l2_clip_tiled_program(spec, facts)?;
    emit_tiled_row_reduce_program_kernel(&tiled, Emitter::RowNorm, facts)
}

/// Compile-time specification for `rime.pair_rms_norm` (fused paired RMSNorm + `[S, R, 2*D]`
/// concat + optional FP32 `sigma` of `u`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PairRmsNormSpec {
    pub target_sm: TargetSm,
    pub u_dtype: ReductionIoDType,
    pub raw_dtype: ReductionIoDType,
    pub out_dtype: ReductionIoDType,
    pub sites: u32,
    pub raw_total_sites: u32,
    pub raw_site_offset: u32,
    pub shared_u: bool,
    pub raw_site_inner: bool,
    pub emit_sigma: bool,
    pub row_width_hint: u32,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairRmsNormLayout {
    pub threads: u32,
    pub warps: u32,
    pub smem_bytes: u32,
    pub persist_ctas: u32,
    pub fast_reg: bool,
    pub vlen: u32,
}

fn site_u_raw_layouts(
    shared_u: bool,
    raw_site_inner: bool,
    raw_total_sites: u32,
    raw_site_offset: u32,
) -> (RowInputLayout, RowInputLayout) {
    let u_layout = if shared_u { RowInputLayout::SharedSiteElement } else { RowInputLayout::Element };
    let raw_layout = if raw_site_inner {
        RowInputLayout::InnerSiteElement { total_sites: raw_total_sites, site_offset: raw_site_offset }
    } else {
        RowInputLayout::Element
    };
    (u_layout, raw_layout)
}

struct SiteLayoutArgs {
    target_sm: TargetSm,
    out_dtype: ReductionIoDType,
    sites: u32,
    raw_total_sites: u32,
    raw_site_offset: u32,
    raw_site_inner: bool,
    row_width_hint: u32,
    uses_pdl: bool,
    threads_per_block: u32,
    smem_per_warp: u32,
}

fn derive_site_layout_common(
    args: SiteLayoutArgs,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, u32, bool, u32), RowSpecError> {
    check_row_facts(args.target_sm, facts)?;
    validate_site_spec(
        args.sites, args.raw_total_sites, args.raw_site_offset, args.raw_site_inner, args.uses_pdl, facts,
    )?;
    let (threads, vlen, fast_reg) =
        derive_site_fast_reg_threads(args.out_dtype, args.row_width_hint, args.threads_per_block, facts)?;
    let warps = threads / 32;
    let smem_bytes = if args.smem_per_warp > 0 && warps > 1 {
        align_up(warps * args.smem_per_warp, 128)
    } else {
        0
    };
    if smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    let persist_ctas = facts.multiprocessors.max(1).saturating_mul(8).min(65_535);
    Ok((threads, warps, smem_bytes, persist_ctas, fast_reg, vlen))
}

pub fn pair_rms_norm_layout(
    spec: PairRmsNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PairRmsNormLayout, RowSpecError> {
    let (threads, warps, smem_bytes, persist_ctas, fast_reg, vlen) = derive_site_layout_common(
        SiteLayoutArgs {
            target_sm: spec.target_sm, out_dtype: spec.out_dtype, sites: spec.sites,
            raw_total_sites: spec.raw_total_sites, raw_site_offset: spec.raw_site_offset,
            raw_site_inner: spec.raw_site_inner, row_width_hint: spec.row_width_hint,
            uses_pdl: spec.uses_pdl, threads_per_block: spec.threads_per_block, smem_per_warp: 8,
        },
        facts,
    )?;
    Ok(PairRmsNormLayout { threads, warps, smem_bytes, persist_ctas, fast_reg, vlen })
}

fn build_pair_rms_norm_tiled_program(
    spec: PairRmsNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    let layout = pair_rms_norm_layout(spec, facts)?;
    let u_h = io_to_hook_dtype(spec.u_dtype);
    let raw_h = io_to_hook_dtype(spec.raw_dtype);
    let out_h = io_to_hook_dtype(spec.out_dtype);

    let pre_prog = {
        let mut b = Builder::new(0);
        let u = b.side(u_h, Index::COL).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let r = b.side(raw_h, Index::COL).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.output(u, Dtype::F32).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.output(r, Dtype::F32).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?
    };
    let post_prog = {
        let mut b = Builder::new(2);
        let nu = b.lane(0).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let nr = b.lane(1).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.output(nu, out_h).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.output(nr, out_h).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?
    };

    let (u_layout, raw_layout) = site_u_raw_layouts(
        spec.shared_u,
        spec.raw_site_inner,
        spec.raw_total_sites,
        spec.raw_site_offset,
    );
    let mut outputs = vec![(hook_dtype_to_scalar(out_h), RowOutputKind::Parted { parts: 2 })];
    if spec.emit_sigma {
        outputs.push((rime_schedule::ir::ScalarDType::F32, RowOutputKind::RowStat));
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "pair_rms_norm_{}_{}_{}_s{}_rt{}_ro{}_su{}_ri{}_sig{}_w{}_t{}{}_{arch}",
        spec.u_dtype.tag(),
        spec.raw_dtype.tag(),
        spec.out_dtype.tag(),
        spec.sites,
        spec.raw_total_sites,
        spec.raw_site_offset,
        u8::from(spec.shared_u),
        u8::from(spec.raw_site_inner),
        u8::from(spec.emit_sigma),
        spec.row_width_hint,
        layout.threads,
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let min_cta = row_target_min_cta_per_sm(layout.threads, layout.smem_bytes, 48, 1, facts).min(2);
    build_tiled_row_reduce_program_ext(RowReduceProgramExtConfig {
        base: RowKernelBase {
            name: kernel_symbol("rime_rows_pair_rms_norm", &spec_key),
            variant: LaunchVariant::Main,
            block_threads: layout.threads,
            min_cta_per_sm: min_cta,
            row_width_hint: spec.row_width_hint,
            accurate: true,
            uses_pdl: spec.uses_pdl,
            grid_cfg: RowGridConfig {
                sites: Some(spec.sites),
                sub_lanes: 0,
                persist_ctas: layout.persist_ctas,
                register_resident: layout.fast_reg,
            },
            smem_bytes: layout.smem_bytes,
        },
        reduce: RowReduceMode::MultiRmsNormRuntime {
            count: 2,
            emit_first_sigma: spec.emit_sigma,
        },
        pre_program: pre_prog.canonical(),
        pre_side_indices: vec![0, 1],
        post_program: post_prog.canonical(),
        post_side_indices: Vec::new(),
        inputs: vec![
            (hook_dtype_to_scalar(u_h), u_layout),
            (hook_dtype_to_scalar(raw_h), raw_layout),
        ],
        outputs,
        aux_sources: Vec::new(),
        stage_cap_elems: 0,
    })
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans `rime.pair_rms_norm` without emitting PTX.
pub fn plan_pair_rms_norm_with_facts(
    spec: PairRmsNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_pair_rms_norm_tiled_program(spec, facts)?;
    plan_tiled_row_reduce_program(&tiled, facts)
}

/// Emits certified PTX for `rime.pair_rms_norm` via unified `TiledProgram` (`cute/schedule/rows.rs`).
pub fn emit_pair_rms_norm_ptx_with_facts(
    spec: PairRmsNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_pair_rms_norm_tiled_program(spec, facts)?;
    emit_tiled_row_reduce_program_kernel(&tiled, Emitter::RowNorm, facts)
}

/// Compile-time specification for `rime.cross_pass_blend` (fused `tanh` + blend + optional RMSNorm).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrossPassBlendSpec {
    pub target_sm: TargetSm,
    pub u_dtype: ReductionIoDType,
    pub raw_dtype: ReductionIoDType,
    pub gates_dtype: ReductionIoDType,
    pub norm_weight_dtype: ReductionIoDType,
    pub out_dtype: ReductionIoDType,
    pub sites: u32,
    pub raw_total_sites: u32,
    pub raw_site_offset: u32,
    pub shared_u: bool,
    pub raw_site_inner: bool,
    pub additive: bool,
    pub has_sigma: bool,
    pub has_norm: bool,
    pub shared_norm_weight: bool,
    pub scale_offset: bool,
    pub scale_after_cast: bool,
    pub round_before_norm: bool,
    pub row_width_hint: u32,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossPassBlendLayout {
    pub threads: u32,
    pub warps: u32,
    pub smem_bytes: u32,
    pub persist_ctas: u32,
    pub fast_reg: bool,
    pub vlen: u32,
}

pub fn cross_pass_blend_layout(
    spec: CrossPassBlendSpec,
    facts: NvidiaTargetFacts,
) -> Result<CrossPassBlendLayout, RowSpecError> {
    let (threads, warps, smem_bytes, persist_ctas, fast_reg, vlen) = derive_site_layout_common(
        SiteLayoutArgs {
            target_sm: spec.target_sm, out_dtype: spec.out_dtype, sites: spec.sites,
            raw_total_sites: spec.raw_total_sites, raw_site_offset: spec.raw_site_offset,
            raw_site_inner: spec.raw_site_inner, row_width_hint: spec.row_width_hint,
            uses_pdl: spec.uses_pdl, threads_per_block: spec.threads_per_block,
            smem_per_warp: if spec.has_norm { 4 } else { 0 },
        },
        facts,
    )?;
    Ok(CrossPassBlendLayout { threads, warps, smem_bytes, persist_ctas, fast_reg, vlen })
}

fn build_cross_pass_blend_tiled_program(
    spec: CrossPassBlendSpec,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    let layout = cross_pass_blend_layout(spec, facts)?;
    let u_h = io_to_hook_dtype(spec.u_dtype);
    let raw_h = io_to_hook_dtype(spec.raw_dtype);
    let gates_h = io_to_hook_dtype(spec.gates_dtype);
    let nw_h = io_to_hook_dtype(spec.norm_weight_dtype);
    let out_h = io_to_hook_dtype(spec.out_dtype);
    let gate_parts: u16 = if spec.additive { 3 } else { 2 };

    let blend_prog = {
        let mut b = Builder::new(0);
        let u = b.side(u_h, Index::COL).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let raw = b.side(raw_h, Index::COL).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let g_side = b
            .declare(gates_h, Index { group: false, row: Axis::Broadcast, col: Axis::Parts(gate_parts) })
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        let gain = b.entry(g_side, 0).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let forget = b.entry(g_side, 1).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let tg = b.unary(Unary::Tanh, gain).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let tf = b.unary(Unary::Tanh, forget).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let one = b.constant(1.0).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let keep = b.binary(Binary::Sub, one, tf).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let kept_u = b.binary(Binary::Mul, keep, u).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let mut r = b.binary(Binary::Mul, tg, raw).map_err(|_| RowSpecError::InvalidChainConfig)?;
        if spec.additive {
            let added = b.entry(g_side, 2).map_err(|_| RowSpecError::InvalidChainConfig)?;
            let ta = b.unary(Unary::Tanh, added).map_err(|_| RowSpecError::InvalidChainConfig)?;
            r = b.binary(Binary::Add, r, ta).map_err(|_| RowSpecError::InvalidChainConfig)?;
        }
        if spec.has_sigma {
            let sig = b.side(Dtype::F32, Index::SCALAR).map_err(|_| RowSpecError::InvalidChainConfig)?;
            r = b.binary(Binary::Mul, sig, r).map_err(|_| RowSpecError::InvalidChainConfig)?;
        }
        let mut x = b.binary(Binary::Add, kept_u, r).map_err(|_| RowSpecError::InvalidChainConfig)?;
        if spec.has_norm && spec.round_before_norm && out_h != Dtype::F32 {
            x = b.round(out_h, x).map_err(|_| RowSpecError::InvalidChainConfig)?;
        }
        let out_dt = if spec.has_norm { Dtype::F32 } else { out_h };
        b.output(x, out_dt).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?
    };

    let (u_layout, raw_layout) = site_u_raw_layouts(
        spec.shared_u,
        spec.raw_site_inner,
        spec.raw_total_sites,
        spec.raw_site_offset,
    );
    let mut inputs = vec![
        (hook_dtype_to_scalar(u_h), u_layout),
        (hook_dtype_to_scalar(raw_h), raw_layout),
        (hook_dtype_to_scalar(gates_h), RowInputLayout::PartedElement { parts: gate_parts }),
    ];
    let mut pre_side_indices = vec![0usize, 1, 2];
    if spec.has_sigma {
        inputs.push((rime_schedule::ir::ScalarDType::F32, RowInputLayout::SiteRowScalar));
        pre_side_indices.push(3);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "cp_blend_{}_{}_{}_{}_{}_s{}_rt{}_ro{}_su{}_ri{}_a{}_sg{}_n{}_sn{}_so{}_sac{}_rb{}_w{}_t{}{}_{arch}",
        spec.u_dtype.tag(),
        spec.raw_dtype.tag(),
        spec.gates_dtype.tag(),
        spec.norm_weight_dtype.tag(),
        spec.out_dtype.tag(),
        spec.sites,
        spec.raw_total_sites,
        spec.raw_site_offset,
        u8::from(spec.shared_u),
        u8::from(spec.raw_site_inner),
        u8::from(spec.additive),
        u8::from(spec.has_sigma),
        u8::from(spec.has_norm),
        u8::from(spec.shared_norm_weight),
        u8::from(spec.scale_offset),
        u8::from(spec.scale_after_cast),
        u8::from(spec.round_before_norm),
        spec.row_width_hint,
        layout.threads,
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let kernel_name = kernel_symbol("rime_rows_cp_blend", &spec_key);
    let min_cta = row_target_min_cta_per_sm(layout.threads, layout.smem_bytes, 48, 1, facts).min(2);
    let grid_cfg = RowGridConfig {
        sites: Some(spec.sites),
        sub_lanes: 0,
        persist_ctas: layout.persist_ctas,
        register_resident: layout.fast_reg,
    };

    let base = RowKernelBase {
        name: kernel_name,
        variant: LaunchVariant::Main,
        block_threads: layout.threads,
        min_cta_per_sm: min_cta,
        row_width_hint: spec.row_width_hint,
        accurate: false,
        uses_pdl: spec.uses_pdl,
        grid_cfg,
        smem_bytes: if spec.has_norm { layout.smem_bytes } else { 0 },
    };

    if !spec.has_norm {
        return build_tiled_row_program_ext(RowProgramExtConfig {
            base,
            program_canonical: blend_prog.canonical(),
            inputs,
            outputs: vec![(hook_dtype_to_scalar(out_h), RowOutputKind::Row)],
            extra_f32_scalars: 1,
        })
        .map_err(|_| RowSpecError::InvalidChainConfig);
    }

    let nw_arg = inputs.len();
    let nw_layout = if spec.shared_norm_weight {
        RowInputLayout::SingletonRow
    } else {
        RowInputLayout::ColBroadcast
    };
    inputs.push((hook_dtype_to_scalar(nw_h), nw_layout));

    let post_prog = {
        let mut b = Builder::new(3);
        let mut nrm = b.lane(0).map_err(|_| RowSpecError::InvalidChainConfig)?;
        let mut w = b.side(nw_h, Index::COL).map_err(|_| RowSpecError::InvalidChainConfig)?;
        if spec.scale_offset {
            let one = b.constant(1.0).map_err(|_| RowSpecError::InvalidChainConfig)?;
            w = b.binary(Binary::Add, w, one).map_err(|_| RowSpecError::InvalidChainConfig)?;
        }
        if spec.scale_after_cast && out_h != Dtype::F32 {
            nrm = b.round(out_h, nrm).map_err(|_| RowSpecError::InvalidChainConfig)?;
            w = b.round(out_h, w).map_err(|_| RowSpecError::InvalidChainConfig)?;
        }
        let y = b.binary(Binary::Mul, nrm, w).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.output(y, out_h).map_err(|_| RowSpecError::InvalidChainConfig)?;
        b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?
    };

    build_tiled_row_reduce_program_ext(RowReduceProgramExtConfig {
        base,
        reduce: RowReduceMode::RmsNormRuntime,
        pre_program: blend_prog.canonical(),
        pre_side_indices,
        post_program: post_prog.canonical(),
        post_side_indices: vec![nw_arg],
        inputs,
        outputs: vec![(hook_dtype_to_scalar(out_h), RowOutputKind::Row)],
        aux_sources: Vec::new(),
        stage_cap_elems: 0,
    })
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans `rime.cross_pass_blend` without emitting PTX.
pub fn plan_cross_pass_blend_with_facts(
    spec: CrossPassBlendSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_cross_pass_blend_tiled_program(spec, facts)?;
    if spec.has_norm {
        plan_tiled_row_reduce_program(&tiled, facts)
    } else {
        plan_tiled_row_program(&tiled, facts)
    }
}

/// Emits certified PTX for `rime.cross_pass_blend` via unified `TiledProgram` (`cute/schedule/rows.rs`).
pub fn emit_cross_pass_blend_ptx_with_facts(
    spec: CrossPassBlendSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_cross_pass_blend_tiled_program(spec, facts)?;
    if spec.has_norm {
        emit_tiled_row_reduce_program_kernel(&tiled, Emitter::RowNorm, facts)
    } else {
        emit_tiled_row_program_kernel(&tiled, Emitter::RowNorm, facts)
    }
}
