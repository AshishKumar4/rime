//! Stage 4 general row-wise element-program composite (`rime.row_map`, `#![forbid(unsafe_code)]`).
//!
//! Runs any `lanes == 0` [`Program`] over `[R, C]` rows: inputs are arbitrary typed [`hooks::Side`]
//! operands (`Row` `[R, C]`, `Parted` `[R, P*C]`, per-row scalars `[R]`, per-col vectors `[C]`,
//! broadcast scalars `[1]`, etc.), and outputs partition `program.outputs()` 1-to-1 into typed
//! `Row` (`[R, C]`), `Parted` (`[R, P*C]`), or per-row `RowSums` (`[R, K]`) buffers. Retires
//! standalone Pallas `rows.pointwise` callers such as `gemm/pulled.py` (`PROLOGUE_PULLBACK`,
//! unpacked and packed in-place, with optional grouped row mask).

use rime_facts::TargetSm;
use rime_schedule::ir::LaunchVariant;
use rime_schedule::tile_graph::{RowOutputKind, TiledProgram, build_tiled_row_program};

use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    emit_tiled_row_program_kernel, hook_dtype_to_scalar, plan_tiled_row_program,
    row_map_out_to_kind,
};
use crate::codegen::hooks::emit::col_vector_entries;
use crate::codegen::hooks::{Axis, Dtype, Kind, Program};
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    hook_out_io_dtype, target_thread_reg_budget, validate_row_program,
};
use crate::codegen::rows::plan::{
    ROW_CONTROL_REGISTERS, RowLaunchPlan, RowSpecError, derive_row_launch_plan,
};
use crate::codegen::rows::primitives::PlannedRowKernel;

/// One logical output buffer of [`RowMapSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowMapOut {
    /// `[R, C]` elementwise output (consumes 1 `Program` output).
    Row(Dtype),
    /// `[R, parts * C]` packed output (`parts >= 1`, consumes `parts` `Program` outputs).
    Parted { parts: u16, dtype: Dtype },
    /// `[R, count]` per-row FP32 reduction rounded once to `dtype` (`count >= 1`, consumes `count`
    /// `Program` outputs).
    RowSums { count: u16, dtype: Dtype },
    /// Rank-1 `[R]` scalar per-row FP32 reduction rounded once to `dtype` (consumes 1 `Program`
    /// output).
    RowSumScalar(Dtype),
}

impl RowMapOut {
    pub const fn dtype(self) -> Dtype {
        match self {
            Self::Row(d)
            | Self::Parted { dtype: d, .. }
            | Self::RowSums { dtype: d, .. }
            | Self::RowSumScalar(d) => d,
        }
    }

    pub const fn program_outputs(self) -> usize {
        match self {
            Self::Row(_) | Self::RowSumScalar(_) => 1,
            Self::Parted { parts, .. } => parts as usize,
            Self::RowSums { count, .. } => count as usize,
        }
    }

    pub const fn row_sum_count(self) -> Option<(u16, Dtype)> {
        match self {
            Self::RowSums { count, dtype } => Some((count, dtype)),
            Self::RowSumScalar(dtype) => Some((1, dtype)),
            Self::Row(_) | Self::Parted { .. } => None,
        }
    }

    pub fn tag_string(self) -> String {
        match self {
            Self::Row(d) => format!("row:{}", d.tag()),
            Self::Parted { parts, dtype } => format!("parted:{parts}:{}", dtype.tag()),
            Self::RowSums { count, dtype } => format!("rowsums:{count}:{}", dtype.tag()),
            Self::RowSumScalar(d) => format!("rowsum1:{}", d.tag()),
        }
    }

    /// Reconstructs `RowMapOut` descriptors from wire entries `(kind_tag, count)` (`0=Row`,
    /// `1=Parted`, `2=RowSums`), validating 1-to-1 coverage and uniform dtype per group.
    pub fn from_wire(entries: &[(u8, u16)], program: &Program) -> Result<Vec<Self>, String> {
        if entries.is_empty() {
            return Err("row_map outputs must be non-empty".into());
        }
        let mut outs = Vec::with_capacity(entries.len());
        let mut offset = 0usize;
        for &(tag, count) in entries {
            let n = match tag {
                0 | 3 => {
                    if count != 1 {
                        return Err(format!("row_map Row/RowSumScalar output expects count 1, got {count}"));
                    }
                    1usize
                }
                1 | 2 => {
                    if count == 0 {
                        return Err("row_map Parted/RowSums count must be > 0".into());
                    }
                    count as usize
                }
                other => return Err(format!("unknown row_map output tag {other}")),
            };
            let Some(slice) = program.outputs().get(offset..offset + n) else {
                return Err("row_map outputs exceed program outputs".into());
            };
            let dt = slice[0].dtype;
            if slice.iter().any(|o| o.dtype != dt) {
                return Err("row_map Parted/RowSums outputs must share one dtype".into());
            }
            if matches!(tag, 2 | 3) && dt.kind() != Kind::F32 {
                return Err("row_map RowSums/RowSumScalar output must have a floating-point dtype".into());
            }
            outs.push(match tag {
                0 => Self::Row(dt),
                1 => Self::Parted { parts: count, dtype: dt },
                2 => Self::RowSums { count, dtype: dt },
                3 => Self::RowSumScalar(dt),
                _ => unreachable!(),
            });
            offset += n;
        }
        if offset != program.outputs().len() {
            return Err("row_map outputs do not cover all program outputs".into());
        }
        Ok(outs)
    }

    /// Parses comma-separated `"row,parted:2,rowsums:4"` (or empty -> all `Row`) against `program`.
    pub fn parse_list(spec_str: Option<&str>, program: &Program) -> Result<Vec<Self>, String> {
        let Some(raw) = spec_str.map(str::trim).filter(|s| !s.is_empty()) else {
            if program.outputs().is_empty() {
                return Err("row_map program must declare at least one output".into());
            }
            return Ok(program.outputs().iter().map(|o| Self::Row(o.dtype)).collect());
        };
        let mut entries = Vec::new();
        for tok in raw.split(',').map(str::trim) {
            if tok.is_empty() {
                return Err("empty entry in row_map outputs".into());
            }
            if tok == "row" {
                entries.push((0u8, 1u16));
            } else if let Some(rest) = tok.strip_prefix("parted:") {
                let parts: u16 = rest
                    .parse()
                    .map_err(|_| format!("invalid row_map parted count {rest:?}"))?;
                entries.push((1u8, parts));
            } else if let Some(rest) = tok.strip_prefix("rowsums:") {
                let count: u16 = rest
                    .parse()
                    .map_err(|_| format!("invalid row_map rowsums count {rest:?}"))?;
                entries.push((2u8, count));
            } else {
                return Err(format!("unsupported row_map output {tok:?}"));
            }
        }
        Self::from_wire(&entries, program)
    }
}

/// Hardware/scheduling parameters for a Stage 4 `rime.row_map` kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowMapSpec {
    pub target_sm: TargetSm,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

fn validate_row_map_inputs(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, usize), RowSpecError> {
    if spec.target_sm != facts.target_sm {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    validate_row_program(program, 0, facts)?;
    if program.sides().is_empty() || outputs.is_empty() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut offset = 0usize;
    let mut total_rowsums = 0usize;
    for &out in outputs {
        let count = out.program_outputs();
        if count == 0 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(slice) = program.outputs().get(offset..offset + count) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if slice.iter().any(|o| o.dtype != out.dtype()) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if out.row_sum_count().is_some() {
            if out.dtype().kind() != Kind::F32 {
                return Err(RowSpecError::InvalidChainConfig);
            }
            total_rowsums += count;
        }
        offset += count;
    }
    if offset != program.outputs().len() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let live_regs = ROW_CONTROL_REGISTERS + 16 + u32::try_from(total_rowsums).unwrap_or(255);
    if live_regs > facts.thread_registers {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let plan = derive_row_launch_plan(
        ReductionIoDType::Bf16,
        spec.row_width_hint,
        0,
        false,
        spec.threads_per_block,
        facts,
    )?;
    Ok((plan, total_rowsums))
}

/// Shared SMEM byte footprint for batched `rime.row_map` `RowSums` cross-warp reduction
/// (`0` for 1-warp CTAs or zero rowsums; `align_up(total_rowsums * warps * 4, 128)` otherwise).
pub(crate) fn row_map_smem_bytes(
    total_rowsums: usize,
    warps: u32,
    max_smem_bytes: u32,
) -> Result<u32, RowSpecError> {
    if total_rowsums == 0 || warps <= 1 {
        return Ok(0);
    }
    let bytes = u32::try_from(total_rowsums)
        .ok()
        .and_then(|n| n.checked_mul(warps * 4))
        .and_then(|b| b.checked_next_multiple_of(128))
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    if bytes > max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    Ok(bytes)
}

fn build_row_map_tiled_program(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    crate::codegen::cute::schedule::rows::check_row_facts(spec.target_sm, facts)?;
    let (plan, total_rowsums) = validate_row_map_inputs(spec, program, outputs, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let stride = plan.threads_per_block;
    let smem_bytes = row_map_smem_bytes(total_rowsums, plan.warps_per_block, facts.max_smem_bytes)?;
    let mut sig = program.canonical();
    for out in outputs {
        sig.push('|');
        sig.push_str(&out.tag_string());
    }
    let spec_key = format!(
        "rime_rows_map_{}{}_t{}_{}_{}",
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        stride,
        sig,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rows_map", &spec_key);
    let input_dtypes: Vec<_> = program
        .sides()
        .iter()
        .map(|s| hook_dtype_to_scalar(s.dtype))
        .collect();
    let out_specs: Vec<(_, RowOutputKind)> = outputs
        .iter()
        .map(|&o| (hook_dtype_to_scalar(o.dtype()), row_map_out_to_kind(o)))
        .collect();
    build_tiled_row_program(
        kernel_name,
        LaunchVariant::Main,
        stride,
        plan.min_cta_per_sm,
        spec.row_width_hint,
        spec.accurate,
        spec.uses_pdl,
        program.canonical(),
        &input_dtypes,
        &out_specs,
        smem_bytes,
    )
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans a Stage 4 `rime.row_map` kernel without emitting PTX or auditing.
pub fn plan_row_map_with_facts(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_row_map_tiled_program(spec, program, outputs, facts)?;
    plan_tiled_row_program(&tiled, facts)
}

/// Copyable pricing & vectorization summary for a `rime.row_map` program + outputs, shared
/// between PTX emission (`row_map_vec_elems`) and Stage 4 cost ranking (`codegen::cost`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RowMapPriceOpts {
    /// Exact element program and logical output layout, independent of its operation count.
    pub program_digest: u64,
    pub io_bytes: u32,
    pub row_sums: u32,
    pub ops: u32,
    /// All outputs are vectorizable (`Bf16`/`F16`/`F32` `Row`/`Parted`, or `RowSums` with at
    /// least one vectorizable input side).
    pub vectorizable: bool,
    /// Maximum output element byte width (`2` or `4`) when `vectorizable`.
    pub max_out_bytes: u32,
    /// Total packed output bytes per column across all outputs.
    pub out_bytes_per_col: u32,
    /// Total narrow (`< 4 B`) output slots across all outputs.
    pub out_narrow_slots: u32,
    /// Any output is multi-part `Parted { parts > 1 }` (forces scalar fallback when `cols % vlen != 0`).
    pub has_parted_gt1: bool,
    /// Count of `col_vector_sides(program, 8)` operands.
    pub vec_sides_8: u32,
    /// Count of `col_vector_sides(program, 4)` operands.
    pub vec_sides_4: u32,
    /// Total scalar `Axis::Slots` entries hoisted live across the column loop.
    pub held_slots: u32,
}

/// Summarizes a `rime.row_map` program and outputs for Stage 4 cost ranking and shared
/// vectorization/register budgeting.
pub fn row_map_price_opts(program: &Program, outputs: &[RowMapOut]) -> RowMapPriceOpts {
    let held_slots: u32 = program
        .sides()
        .iter()
        .map(|s| match s.index.col {
            Axis::Slots(n) => u32::from(n),
            Axis::Slot { .. } => 1,
            _ => 0,
        })
        .sum();
    let io_bytes: u32 = program
        .sides()
        .iter()
        .filter(|s| !matches!(s.index.row, Axis::Broadcast) && !matches!(s.index.col, Axis::Broadcast))
        .map(|s| s.dtype.bytes())
        .sum::<u32>()
        + outputs
            .iter()
            .map(|o| match *o {
                RowMapOut::Row(d) => d.bytes(),
                RowMapOut::Parted { parts, dtype } => u32::from(parts) * dtype.bytes(),
                RowMapOut::RowSums { .. } | RowMapOut::RowSumScalar(_) => 0,
            })
            .sum::<u32>();
    let row_sums: u32 = outputs
        .iter()
        .filter_map(|o| o.row_sum_count().map(|(c, _)| u32::from(c)))
        .sum();
    let ops = (program.nodes().len() as u32).max(1);
    let mut vectorizable = !outputs.is_empty();
    let mut max_out_bytes = 0u32;
    let mut out_bytes_per_col = 0u32;
    let mut out_narrow_slots = 0u32;
    let mut has_parted_gt1 = false;
    if vectorizable {
        for &out in outputs {
            if out.row_sum_count().is_some() {
                continue;
            }
            let Some(io) = hook_out_io_dtype(out.dtype()) else {
                vectorizable = false;
                break;
            };
            if matches!(out, RowMapOut::Parted { parts, .. } if parts > 1) {
                has_parted_gt1 = true;
            }
            let eb = io.element_bytes();
            let slots = out.program_outputs() as u32;
            max_out_bytes = max_out_bytes.max(eb);
            out_bytes_per_col = out_bytes_per_col.saturating_add(slots.saturating_mul(eb));
            if eb < 4 {
                out_narrow_slots = out_narrow_slots.saturating_add(slots);
            }
        }
    }
    let (vec_sides_8, vec_sides_4) = if vectorizable {
        (
            col_vector_entries(program, 8).len() as u32,
            col_vector_entries(program, 4).len() as u32,
        )
    } else {
        (0, 0)
    };
    if out_bytes_per_col == 0 && vec_sides_8 == 0 && vec_sides_4 == 0 {
        vectorizable = false;
    }
    RowMapPriceOpts {
        program_digest: crate::codegen::cost::fingerprint((program, outputs)),
        io_bytes,
        row_sums,
        ops,
        vectorizable,
        max_out_bytes,
        out_bytes_per_col,
        out_narrow_slots,
        has_parted_gt1,
        vec_sides_8,
        vec_sides_4,
        held_slots,
    }
}

/// Shared hardware-register-bounded column vector width (`8`, `4`, or `1`) and estimated live
/// register footprint for `rime.row_map` at `threads` threads/CTA.
pub(crate) fn row_map_vec_width_and_regs(
    opts: RowMapPriceOpts,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> (u32, u32) {
    let scalar_regs = 40u32
        .saturating_add(opts.row_sums)
        .saturating_add(opts.held_slots)
        .min(facts.thread_registers);
    if !opts.vectorizable {
        return (1, scalar_regs);
    }
    let per_thread = target_thread_reg_budget(threads, facts);
    // `emit_load_row_col_vector_sides` reloads F32 sides every 4 elements in the same 4 `%hkv`
    // registers; keep `v = 8` (128-bit IO) for BF16/F16 `Row`/`Parted` maps (including mixed
    // `Row(Bf16) + RowSums(F32)` pullbacks) and cap pure `RowSums` (`out_bytes_per_col == 0`) or
    // F32 outputs at `v = 4` so live accumulators + unpacked FP32 temps stay within 64 regs.
    let start_v = if opts.max_out_bytes == 4 || (opts.out_bytes_per_col == 0 && opts.row_sums > 0) {
        4
    } else {
        8
    };
    let mut v = start_v;
    while v >= 4 {
        let side_count = if v == 8 { opts.vec_sides_8 } else { opts.vec_sides_4 };
        // Each live column stream needs its address pair as well as
        // four loaded words. Output bases live until the packed drain.
        let side_regs = side_count.saturating_mul(4 + 2);
        let out_address_regs = 2 * opts.out_bytes_per_col.div_ceil(opts.max_out_bytes.max(1));
        let out_packed_regs = opts.out_bytes_per_col.saturating_mul(v) / 4;
        let est_regs = ROW_CONTROL_REGISTERS
            .saturating_add(32)
            .saturating_add(side_regs)
            .saturating_add(out_address_regs)
            .saturating_add(out_packed_regs)
            .saturating_add(opts.out_narrow_slots)
            .saturating_add(opts.row_sums)
            .saturating_add(opts.held_slots);
        if est_regs <= per_thread {
            return (v, est_regs);
        }
        v /= 2;
    }
    (1, scalar_regs)
}

/// Emits a certified Stage 4 `rime.row_map` kernel through the unified `TiledProgram` row lowerer.
pub fn emit_row_map_ptx_with_facts(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_row_map_tiled_program(spec, program, outputs, facts)?;
    emit_tiled_row_program_kernel(&tiled, Emitter::RowMap, facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::hooks::{Builder, Index};
    use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};

    #[test]
    fn row_map_batched_rowsums_matches_oracle_across_single_and_multi_warp() {
        let p = {
            let mut b = Builder::new(0);
            for part in 0..4u16 {
                let s = b
                    .side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Part { at: part, count: 4 } })
                    .unwrap();
                b.output(s, Dtype::F32).unwrap();
            }
            b.finish().unwrap()
        };
        let outs = [RowMapOut::RowSums { count: 4, dtype: Dtype::F32 }];
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let (rows, cols) = (2usize, 130usize);
        let input: Vec<f32> = (0..rows * 4 * cols)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let mut want = vec![0.0f64; rows * 4];
        for r in 0..rows {
            for part in 0..4 {
                for c in 0..cols {
                    want[r * 4 + part] += f64::from(input[(r * 4 + part) * cols + c]);
                }
            }
        }
        for &(threads, uses_pdl, want_smem) in &[
            (32u32, false, 0u32),
            (64u32, false, 128u32),
            (128u32, true, 128u32),
            (192u32, false, 128u32),
            (512u32, false, 256u32),
        ] {
            let spec = RowMapSpec {
                target_sm: TargetSm::Sm103a,
                accurate: false,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: cols as u32,
            };
            let k = emit_row_map_ptx_with_facts(spec, &p, &outs, facts).unwrap();
            assert_eq!(k.smem_bytes, want_smem, "threads={threads} SMEM mismatch");
            assert_eq!(
                row_map_smem_bytes(4, threads / 32, facts.max_smem_bytes).unwrap(),
                want_smem,
                "shared SMEM sizer must match emitted kernel"
            );
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_hook_s0", ParamVal::Buf(0)),
                    ("p_hook_s1", ParamVal::Buf(0)),
                    ("p_hook_s2", ParamVal::Buf(0)),
                    ("p_hook_s3", ParamVal::Buf(0)),
                    ("p_hook_o0", ParamVal::Buf(1)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![f32_bytes(&input), vec![0u8; rows * 4 * 4]],
            );
            let got = read_f32s(&res.buffers[1]);
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!((f64::from(g) - w).abs() < 1e-4, "threads={threads} idx={i}: got={g} want={w}");
            }
        }
    }

    #[test]
    fn row_map_vectorized_pointwise_and_parted_match_scalar_across_alignment_and_tails() {
        use crate::codegen::hooks::{Binary, Compare};
        use crate::codegen::machine::launch::{bf16_bytes, read_bf16s};

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        // 1. Two-output BF16 `Row` map with 3 column-contiguous BF16 sides + 1 hoisted `U8`
        //    row mask (`Index::ROW`) over non-multiple-of-8 width (`cols = 19`, 2 vector chunks +
        //    3-element tail): exercises `held_over`, 128-bit `col_vector_sides`, 128-bit `v4.b32`
        //    stores, misaligned input fallback (`p_hook_s0`), and misaligned output fallback (`p_hook_o1`).
        let prog = {
            let mut b = Builder::new(0);
            let g = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let u = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let dy = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let act = b.side(Dtype::U8, Index::ROW).unwrap();
            let zero_u = b.integer(0).unwrap();
            let live = b.compare(Compare::Ne, act, zero_u).unwrap();
            let zero_f = b.constant(0.0).unwrap();
            let gu = b.binary(Binary::Mul, g, u).unwrap();
            let dg = b.binary(Binary::Add, gu, dy).unwrap();
            let du = b.binary(Binary::Sub, u, dy).unwrap();
            let dg_m = b.select(live, dg, zero_f).unwrap();
            let du_m = b.select(live, du, zero_f).unwrap();
            b.output(dg_m, Dtype::Bf16).unwrap();
            b.output(du_m, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let outs = [RowMapOut::Row(Dtype::Bf16), RowMapOut::Row(Dtype::Bf16)];
        let (rows, cols) = (3usize, 19usize);
        let spec = RowMapSpec {
            target_sm: TargetSm::Sm103a,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };
        assert_eq!(row_map_vec_width_and_regs(row_map_price_opts(&prog, &outs), 32, facts).0, 8);
        let k = emit_row_map_ptx_with_facts(spec, &prog, &outs, facts).unwrap();
        let g_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17 - 0.3).sin()).collect();
        let u_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.23 + 0.1).cos()).collect();
        let dy_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.11 - 0.5).sin() * 0.7).collect();
        let act_b = vec![1u8, 0u8, 1u8];
        let prepend = |n: usize, data: &[u8]| {
            let mut v = vec![0u8; n];
            v.extend_from_slice(data);
            v
        };
        let run = |shift_s0: usize, shift_o1: usize| {
            let g_b = prepend(shift_s0, &bf16_bytes(&g_v));
            let u_b = bf16_bytes(&u_v);
            let dy_b = bf16_bytes(&dy_v);
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_hook_s0", if shift_s0 > 0 { ParamVal::BufFrom(0, shift_s0) } else { ParamVal::Buf(0) }),
                    ("p_hook_s1", ParamVal::Buf(1)),
                    ("p_hook_s2", ParamVal::Buf(2)),
                    ("p_hook_s3", ParamVal::Buf(3)),
                    ("p_hook_o0", ParamVal::Buf(4)),
                    ("p_hook_o1", if shift_o1 > 0 { ParamVal::BufFrom(5, shift_o1) } else { ParamVal::Buf(5) }),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    g_b,
                    u_b,
                    dy_b,
                    act_b.clone(),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; shift_o1 + rows * cols * 2],
                ],
            );
            (res.buffers[4].clone(), res.buffers[5][shift_o1..].to_vec())
        };
        let aligned = run(0, 0);
        assert_eq!(aligned, run(2, 0), "misaligned input side must match aligned vector path");
        assert_eq!(aligned, run(0, 2), "misaligned output must match aligned vector path");
        // Row 1 is masked off (`act[1] == 0`), rows 0 & 2 non-zero.
        let o0 = read_bf16s(&aligned.0);
        assert!(o0[cols..2 * cols].iter().all(|&v| v == 0.0), "masked row 1 must be zero");
        assert!(o0[..cols].iter().any(|&v| v != 0.0), "active row 0 must be non-zero");

        // 2. In-place `Parted { parts: 2, dtype: F32 }` (`vlen = 4`) aliasing input side 0 on
        //    both `cols = 16` (vector path) and `cols = 10` (`parts > 1` non-divisible scalar fallback).
        let p_parted = {
            let mut b = Builder::new(0);
            let s = b
                .declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Parts(2) })
                .unwrap();
            let p0 = b.entry(s, 0).unwrap();
            let p1 = b.entry(s, 1).unwrap();
            let sum = b.binary(Binary::Add, p0, p1).unwrap();
            let diff = b.binary(Binary::Sub, p0, p1).unwrap();
            b.output(sum, Dtype::F32).unwrap();
            b.output(diff, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let p_outs = [RowMapOut::Parted { parts: 2, dtype: Dtype::F32 }];
        assert_eq!(row_map_vec_width_and_regs(row_map_price_opts(&p_parted, &p_outs), 32, facts).0, 4);
        let kp = emit_row_map_ptx_with_facts(spec, &p_parted, &p_outs, facts).unwrap();
        for p_cols in [16usize, 10usize] {
            let inp: Vec<f32> = (0..2 * 2 * p_cols).map(|i| ((i as f32) * 0.25) - 3.0).collect();
            let run_p = |inplace: bool| {
                let bufs = if inplace {
                    vec![f32_bytes(&inp)]
                } else {
                    vec![f32_bytes(&inp), vec![0u8; inp.len() * 4]]
                };
                let out_buf = if inplace { 0 } else { 1 };
                let res = run_ptx_grid(
                    &kp.ptx_text,
                    [2, 1],
                    kp.threads_per_block,
                    kp.smem_bytes,
                    &[
                        ("p_hook_s0", ParamVal::Buf(0)),
                        ("p_hook_o0", ParamVal::Buf(out_buf)),
                        ("p_rows", ParamVal::U32(2)),
                        ("p_cols", ParamVal::U32(p_cols as u32)),
                    ],
                    bufs,
                );
                read_f32s(&res.buffers[out_buf])
            };
            let got = run_p(true);
            assert_eq!(got, run_p(false), "in-place Parted row_map cols={p_cols} must match out-of-place");
            for r in 0..2 {
                for c in 0..p_cols {
                    let a = inp[(r * 2) * p_cols + c];
                    let b = inp[(r * 2 + 1) * p_cols + c];
                    assert_eq!(got[(r * 2) * p_cols + c], a + b);
                    assert_eq!(got[(r * 2 + 1) * p_cols + c], a - b);
                }
            }
        }

        // 3. Vectorized BF16 `Row` + F32 `RowSums` (SwiGLU backward + router `d_weights` shape,
        //    `vlen = 8`) across aligned `cols = 512` and odd-tail `cols = 515`.
        let rs_prog = {
            let mut b = Builder::new(0);
            let g = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let u = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let dy = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let gu = b.binary(Binary::Mul, g, u).unwrap();
            let dg = b.binary(Binary::Add, gu, dy).unwrap();
            let rw = b.binary(Binary::Mul, gu, dy).unwrap();
            b.output(dg, Dtype::Bf16).unwrap();
            b.output(rw, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let rs_outs = [RowMapOut::Row(Dtype::Bf16), RowMapOut::RowSums { count: 1, dtype: Dtype::F32 }];
        assert_eq!(row_map_vec_width_and_regs(row_map_price_opts(&rs_prog, &rs_outs), 32, facts).0, 8);
        let rs_spec = RowMapSpec {
            target_sm: TargetSm::Sm103a,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 512,
        };
        let k_rs = emit_row_map_ptx_with_facts(rs_spec, &rs_prog, &rs_outs, facts).unwrap();
        assert_eq!(k_rs.smem_bytes, 0);
        for rs_cols in [512usize, 515usize] {
            let rs_rows = 3usize;
            let gv: Vec<f32> = (0..rs_rows * rs_cols).map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.125).collect();
            let uv: Vec<f32> = (0..rs_rows * rs_cols).map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.125).collect();
            let dv: Vec<f32> = (0..rs_rows * rs_cols).map(|i| (((i * 3 + 2) % 15) as f32 - 7.0) * 0.125).collect();
            let res = run_ptx_grid(
                &k_rs.ptx_text,
                [rs_rows as u32, 1],
                k_rs.threads_per_block,
                k_rs.smem_bytes,
                &[
                    ("p_hook_s0", ParamVal::Buf(0)),
                    ("p_hook_s1", ParamVal::Buf(1)),
                    ("p_hook_s2", ParamVal::Buf(2)),
                    ("p_hook_o0", ParamVal::Buf(3)),
                    ("p_hook_o1", ParamVal::Buf(4)),
                    ("p_rows", ParamVal::U32(rs_rows as u32)),
                    ("p_cols", ParamVal::U32(rs_cols as u32)),
                ],
                vec![
                    bf16_bytes(&gv),
                    bf16_bytes(&uv),
                    bf16_bytes(&dv),
                    vec![0u8; rs_rows * rs_cols * 2],
                    vec![0u8; rs_rows * 4],
                ],
            );
            let got_dg = read_bf16s(&res.buffers[3]);
            let got_rs = read_f32s(&res.buffers[4]);
            for (r, &got_r) in got_rs.iter().enumerate().take(rs_rows) {
                let mut sum = 0.0f64;
                for c in 0..rs_cols {
                    let idx = r * rs_cols + c;
                    let g_q = read_bf16s(&bf16_bytes(&[gv[idx]]))[0];
                    let u_q = read_bf16s(&bf16_bytes(&[uv[idx]]))[0];
                    let d_q = read_bf16s(&bf16_bytes(&[dv[idx]]))[0];
                    let gu = g_q * u_q;
                    let want_dg = read_bf16s(&bf16_bytes(&[gu + d_q]))[0];
                    assert_eq!(got_dg[idx], want_dg, "cols={rs_cols} r={r} c={c}");
                    sum += f64::from(gu * d_q);
                }
                assert!((f64::from(got_r) - sum).abs() < 1e-2, "cols={rs_cols} r={r}: got={got_r} want={sum}");
            }
        }
    }
}
