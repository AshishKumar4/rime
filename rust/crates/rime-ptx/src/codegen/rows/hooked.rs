//! Shared `codegen::hooks` integration for Stage 4 `rows` backward cotangent hooks (`rms_bwd`,
//! `collapsed_bwd`) and formed-input prologues (`collapsed_fwd`, `collapsed_bwd`)
//! (`#![forbid(unsafe_code)]`).
//!
//! Declares side-operand inputs (`p_hook_s*` / `p_hook_a*`) and extra outputs (`p_hook_o*`) in
//! `FormalKernelAbi`, emits pointer loads once at kernel entry, invokes the one `hooks::emit::emit`
//! seam, and stores results via shared `hooks::emit::emit_store`.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, ScalarParamRule, dtype_bit,
};
use crate::codegen::hooks::emit::{
    Site, defect, emit_load_col_side_vec, emit_store, emit_stored_address, emit_where_preloaded,
};
use crate::codegen::hooks::{Axis, Dtype, Extent, Program};
use crate::codegen::ir::{PtxParam, PtxParamKind, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{ROW_CHAIN_MAX_ABI_PARAMS, RowSpecError};

/// Which element program role a `rows` kernel runs, naming its side pointer params and registers
/// in `hooks::emit`'s reserved `%hk*` banks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowHookRole {
    /// Post-cotangent consumer program (`p_hook_s*`, `%hks*`).
    Cotangent,
    /// Pre-collapse formed-input prologue (`p_hook_a*`, `%hka*`).
    Formed,
    /// Post-norm forward/backward epilogue (`p_hook_b*`, `%hkb*`).
    Epilogue,
}

impl RowHookRole {
    const fn prefixes(self) -> (&'static str, &'static str) {
        match self {
            Self::Cotangent => ("p_hook_s", "%hks"),
            Self::Formed => ("p_hook_a", "%hka"),
            Self::Epilogue => ("p_hook_b", "%hkb"),
        }
    }
}

const OUTPUT_PARAM: &str = "p_hook_o";
pub(crate) const OUTPUT_REG: &str = "%hko";

/// How one logical output of a `collapsed_bwd` cotangent `Program` is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollapsedHookOut {
    /// One `[R, C]` value per element (consumes 1 `Program` output).
    Row(Dtype),
    /// One `[R, S * C]` value per stream element (consumes `S` `Program` outputs, stored at `s * C + col`).
    Parted(Dtype),
    /// One `[R, S]` per-stream FP32 sum along each row, rounded once to `Dtype` (consumes `S` `Program` outputs).
    RowSums(Dtype),
}

impl CollapsedHookOut {
    pub const fn dtype(self) -> Dtype {
        match self {
            Self::Row(d) | Self::Parted(d) | Self::RowSums(d) => d,
        }
    }

    pub const fn program_outputs(self, streams: u32) -> usize {
        match self {
            Self::Row(_) => 1,
            Self::Parted(_) | Self::RowSums(_) => streams as usize,
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::Row(_) => "row",
            Self::Parted(_) => "parted",
            Self::RowSums(_) => "rowsums",
        }
    }

    /// Reconstructs `CollapsedHookOut` descriptors from wire tags (`0=Row, 1=Parted, 2=RowSums`),
    /// validating 1-to-1 coverage and uniform dtype across each parted/rowsums group.
    pub fn from_tags(
        tags: &[u8],
        program: &Program,
        streams: u32,
    ) -> Result<Vec<Self>, String> {
        if tags.is_empty() || streams == 0 {
            return Err("hook_outs must be non-empty with streams > 0".into());
        }
        let mut outs = Vec::with_capacity(tags.len());
        let mut offset = 0usize;
        let s_usize = streams as usize;
        for &tag in tags {
            let count = match tag {
                0 => 1,
                1 | 2 => s_usize,
                other => return Err(format!("unknown CollapsedHookOut tag {other}")),
            };
            let Some(slice) = program.outputs().get(offset..offset + count) else {
                return Err("hook_outs exceeds program outputs".into());
            };
            let dt = slice[0].dtype;
            if slice.iter().any(|o| o.dtype != dt) {
                return Err("parted/rowsums hook outputs must share one dtype".into());
            }
            outs.push(match tag {
                0 => Self::Row(dt),
                1 => Self::Parted(dt),
                2 => Self::RowSums(dt),
                _ => unreachable!(),
            });
            offset += count;
        }
        if offset != program.outputs().len() {
            return Err("hook_outs does not cover all program outputs".into());
        }
        Ok(outs)
    }

    /// Parses a comma-separated `"row,parted,rowsums"` list against `program` and `streams`.
    pub fn parse_list(
        spec_str: &str,
        program: &Program,
        streams: u32,
    ) -> Result<Vec<Self>, String> {
        let mut tags = Vec::new();
        for raw in spec_str.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                return Err("empty entry in hook_outs".into());
            }
            let tag = match tok {
                "row" => 0,
                "parted" => 1,
                "rowsums" => 2,
                other => return Err(format!("unsupported hook_out {other:?}")),
            };
            tags.push(tag);
        }
        Self::from_tags(&tags, program, streams)
    }
}

/// Optional `formed` stream prologue, `cotangent` consumer hook, and post-norm `epilogue` hook
/// attached to `MhcCollapsedNormSpec`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CollapsedHooks<'a> {
    /// Formed-input prologue at `(row, col)` over `[R, C]`: `lanes == 0`, `outputs.len() == streams`.
    /// Replaces the materialized `p_streams` input buffer.
    pub formed: Option<&'a Program>,
    /// Backward-only cotangent consumer hook at `(row, col)` over `[R, C]`: `lanes == streams`.
    /// Replaces `p_dstreams`; `outs` partitions `program.outputs()` 1-to-1.
    pub cotangent: Option<(&'a Program, &'a [CollapsedHookOut])>,
    /// Forward activation epilogue (`1`-lane `y_pre -> y`) or backward epilogue derivative
    /// (`1`-lane `y_pre -> f'(y_pre)` multiplied into `dy`).
    pub epilogue: Option<&'a Program>,
}

/// Mutable kernel ABI tables extended by `declare_*` helpers.
pub(crate) struct RowAbiTables<'a> {
    pub params: &'a mut Vec<PtxParam>,
    pub param_roles: &'a mut Vec<FormalParamRole>,
    pub scalar_rules: &'a mut Vec<ScalarParamRule>,
    pub arg_specs: &'a mut Vec<FormalBufferSpec>,
    pub ret_specs: &'a mut Vec<FormalBufferSpec>,
}

/// Validates that `program` is legal for an ungrouped `rows` kernel on `facts` with `expected_lanes`.
pub fn validate_row_program(
    program: &Program,
    expected_lanes: u8,
    facts: NvidiaTargetFacts,
) -> Result<(), RowSpecError> {
    // A row's statistic summed over runs of its columns is a GEMM epilogue's output alone.
    if program.lanes() != expected_lanes
        || program.outputs().is_empty()
        || program.sums_rows()
        || program.reads_group()
        || (0..expected_lanes).any(|l| program.lane_kind(l) != crate::codegen::hooks::Kind::F32)
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if program.makes_fp8() && !facts.supports_fp8 {
        return Err(RowSpecError::Fp8UnsupportedOnTarget);
    }
    Ok(())
}

/// Validates `CollapsedHooks` against `streams`, `backward`, and `facts`.
pub(crate) fn validate_collapsed_hooks(
    hooks: CollapsedHooks<'_>,
    streams: u32,
    backward: bool,
    facts: NvidiaTargetFacts,
) -> Result<(), RowSpecError> {
    if let Some(formed) = hooks.formed {
        validate_row_program(formed, 0, facts)?;
        if formed.outputs().len() != streams as usize
            || formed.outputs().iter().any(|o| o.dtype.kind() != crate::codegen::hooks::Kind::F32)
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    if let Some((cotangent, outs)) = hooks.cotangent {
        if !backward || outs.is_empty() {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let expected_lanes = u8::try_from(streams).map_err(|_| RowSpecError::InvalidStreamCount)?;
        validate_row_program(cotangent, expected_lanes, facts)?;
        let mut offset = 0usize;
        for out in outs {
            let count = out.program_outputs(streams);
            let Some(slice) = cotangent.outputs().get(offset..offset + count) else {
                return Err(RowSpecError::InvalidChainConfig);
            };
            if slice.iter().any(|o| o.dtype != out.dtype()) {
                return Err(RowSpecError::InvalidChainConfig);
            }
            offset += count;
        }
        if offset != cotangent.outputs().len() {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    if let Some(ep) = hooks.epilogue {
        validate_row_program(ep, 1, facts)?;
        if ep.outputs().len() != 1
            || ep.outputs()[0].dtype.kind() != crate::codegen::hooks::Kind::F32
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    Ok(())
}

/// Ensures total kernel parameters fit `FormalKernelAbi`'s `u8::MAX` ceiling.
pub(crate) fn check_param_budget(param_count: usize) -> Result<(), RowSpecError> {
    if param_count > ROW_CHAIN_MAX_ABI_PARAMS as usize {
        Err(RowSpecError::InvalidChainConfig)
    } else {
        Ok(())
    }
}

/// Appends `program`'s side operands to `tables` over `(rows, cols)`.
pub(crate) fn declare_sides(
    tables: &mut RowAbiTables<'_>,
    program: &Program,
    role: RowHookRole,
    rows: Extent,
    cols: Extent,
) -> Result<(), RowSpecError> {
    let (param_prefix, _) = role.prefixes();
    let specs = crate::codegen::hooks::side_specs(program, rows, cols, DimConstraint::AnyPos)
        .ok_or(RowSpecError::InvalidChainConfig)?;
    for (idx, spec) in specs.into_iter().enumerate() {
        let arg_idx = u8::try_from(tables.arg_specs.len())
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        tables.params.push(PtxParam {
            name: format!("{param_prefix}{idx}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        tables.param_roles.push(FormalParamRole::DeviceArg(arg_idx));
        tables.scalar_rules.push(ScalarParamRule::Any);
        tables.arg_specs.push(spec);
    }
    check_param_budget(tables.params.len())
}

/// Declares a `formed` prologue's side operands when no prior argument pins `cols` (`collapsed_fwd`
/// without weight): locates the first side spanning columns (`EACH`, `Part` or a whole `Parts`) as the column anchor,
/// derives `cols` from it, and declares every side cleanly without self-referential constraints.
pub(crate) fn declare_formed_sides_anchoring_cols(
    tables: &mut RowAbiTables<'_>,
    formed: &Program,
    rows: Extent,
) -> Result<Extent, RowSpecError> {
    let base_arg = tables.arg_specs.len();
    let (anchor_idx, div, anchor_col_dim) = formed
        .sides()
        .iter()
        .enumerate()
        .find_map(|(i, s)| {
            // `Axis::Member` spans two dimensions along `row`, so for rank-1 column axes
            // (`Block(1)` / `Part` / `Parts`) the column dimension sits at `s.index.rank() - 1`.
            let col_dim = u8::try_from(s.index.rank().checked_sub(1)?).ok()?;
            match s.index.col {
                Axis::Block(1) => Some((i, 1u16, col_dim)),
                Axis::Part { count, .. } | Axis::Parts(count) => Some((i, count, col_dim)),
                _ => None,
            }
        })
        .ok_or(RowSpecError::InvalidChainConfig)?;
    let anchor_arg = u8::try_from(base_arg + anchor_idx)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let cols = Extent::divided(anchor_arg, anchor_col_dim, div);

    let (param_prefix, _) = RowHookRole::Formed.prefixes();
    let mut specs = crate::codegen::hooks::side_specs(formed, rows, cols, DimConstraint::AnyPos)
        .ok_or(RowSpecError::InvalidChainConfig)?;
    // Replace the anchor side's self-referential column constraint with its intrinsic divisibility.
    specs[anchor_idx].dims[usize::from(anchor_col_dim)] = if div == 1 {
        DimConstraint::AnyPos
    } else {
        DimConstraint::MultipleOf(u32::from(div))
    };
    for (idx, spec) in specs.into_iter().enumerate() {
        let arg_idx = u8::try_from(tables.arg_specs.len())
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        tables.params.push(PtxParam {
            name: format!("{param_prefix}{idx}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        tables.param_roles.push(FormalParamRole::DeviceArg(arg_idx));
        tables.scalar_rules.push(ScalarParamRule::Any);
        tables.arg_specs.push(spec);
    }
    check_param_budget(tables.params.len())?;
    Ok(cols)
}

/// Appends every output of a `rms_bwd` cotangent `Program` (`outputs[0..]`) as extra `[R, C]`
/// device return buffers `p_hook_o0..`.
pub(crate) fn declare_rms_cotangent_outputs(
    tables: &mut RowAbiTables<'_>,
    program: &Program,
    rows: Extent,
    cols: Extent,
) -> Result<(), RowSpecError> {
    for (idx, out) in program.outputs().iter().enumerate() {
        let ret_idx = u8::try_from(tables.ret_specs.len())
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        tables.params.push(PtxParam {
            name: format!("{OUTPUT_PARAM}{idx}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        tables.param_roles.push(FormalParamRole::DeviceRet(ret_idx));
        tables.scalar_rules.push(ScalarParamRule::Any);
        let mut dims = [DimConstraint::AnyPos; 5];
        dims[0] = rows.whole();
        dims[1] = cols.whole();
        tables.ret_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(crate::codegen::hooks::buffer_dtype(out.dtype)),
            rank: Some(2),
            dims,
            same_dtype_as_arg: None,
        });
    }
    check_param_budget(tables.params.len())
}

/// Appends `collapsed_bwd` cotangent hook return buffers (`Row`: `[R, C]`, `Parted`: `[R, S*C]`,
/// `RowSums`: `[R, S]`) as `p_hook_o0..`.
pub(crate) fn declare_collapsed_cotangent_outputs(
    tables: &mut RowAbiTables<'_>,
    outs: &[CollapsedHookOut],
    streams: u32,
    rows: Extent,
    cols: Extent,
) -> Result<(), RowSpecError> {
    let streams_u16 = u16::try_from(streams).map_err(|_| RowSpecError::InvalidStreamCount)?;
    for (idx, out) in outs.iter().enumerate() {
        let ret_idx = u8::try_from(tables.ret_specs.len())
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        tables.params.push(PtxParam {
            name: format!("{OUTPUT_PARAM}{idx}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        tables.param_roles.push(FormalParamRole::DeviceRet(ret_idx));
        tables.scalar_rules.push(ScalarParamRule::Any);
        let mut dims = [DimConstraint::AnyPos; 5];
        dims[0] = rows.whole();
        dims[1] = match out {
            CollapsedHookOut::Row(_) => cols.whole(),
            CollapsedHookOut::Parted(_) => cols
                .parts(streams_u16)
                .ok_or(RowSpecError::InvalidStreamCount)?,
            CollapsedHookOut::RowSums(_) => DimConstraint::Fixed(streams.into()),
        };
        tables.ret_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(crate::codegen::hooks::buffer_dtype(out.dtype())),
            rank: Some(2),
            dims,
            same_dtype_as_arg: None,
        });
    }
    check_param_budget(tables.params.len())
}

/// Loads side pointer params for `role` once at kernel entry into `%hks*` or `%hka*`.
pub(crate) fn emit_load_side_ptrs(body: &mut Vec<String>, side_count: usize, role: RowHookRole) {
    let (param_prefix, reg_prefix) = role.prefixes();
    for idx in 0..side_count {
        body.push(format!(
            "ld.param.u64 {reg_prefix}{idx}, [{param_prefix}{idx}];"
        ));
        body.push(format!(
            "cvta.to.global.u64 {reg_prefix}{idx}, {reg_prefix}{idx};"
        ));
    }
}

/// Loads extra output pointer params `p_hook_o0..` once at kernel entry into `%hko*`.
pub(crate) fn emit_load_output_ptrs(body: &mut Vec<String>, output_count: usize) {
    for idx in 0..output_count {
        body.push(format!(
            "ld.param.u64 {OUTPUT_REG}{idx}, [{OUTPUT_PARAM}{idx}];"
        ));
        body.push(format!(
            "cvta.to.global.u64 {OUTPUT_REG}{idx}, {OUTPUT_REG}{idx};"
        ));
    }
}

/// Maps a floating-point `hooks::Dtype` eligible for 64/128-bit vector load/store packing to its
/// [`ReductionIoDType`], returning `None` for 8-bit/predicate/integer dtypes.
pub(crate) const fn hook_out_io_dtype(dt: Dtype) -> Option<ReductionIoDType> {
    match dt {
        Dtype::Bf16 => Some(ReductionIoDType::Bf16),
        Dtype::F16 => Some(ReductionIoDType::F16),
        Dtype::F32 => Some(ReductionIoDType::F32),
        _ => None,
    }
}

/// Hardware-derived per-thread register budget targeting 2 CTAs/SM when `threads <= 512`.
pub(crate) const fn target_thread_reg_budget(threads: u32, facts: NvidiaTargetFacts) -> u32 {
    let target_cta = if threads <= 512 && threads * 2 <= facts.resident_threads { 2 } else { 1 };
    match facts.block_registers.checked_div(threads.saturating_mul(target_cta)) {
        Some(by_block) if by_block < facts.thread_registers => by_block,
        _ => facts.thread_registers,
    }
}

/// Packs one hook output element `hreg` at lane index `e` (`0..vec_elems`) into `%r_ho{slot_idx}_*`
/// (moving F32 directly, or staging even BF16/F16 elements in `%f_ho_ev{slot_idx}` and packing
/// pairs on odd `e` via `cvt.rn.{bf16,f16}x2.f32`).
pub(crate) fn emit_pack_hook_out_elem(
    body: &mut Vec<String>,
    slot_idx: usize,
    dt: ReductionIoDType,
    e: u32,
    hreg: &str,
) {
    match dt {
        ReductionIoDType::F32 => {
            body.push(format!("mov.b32 %r_ho{slot_idx}_{e}, {hreg};"));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            if e.is_multiple_of(2) {
                body.push(format!("mov.f32 %f_ho_ev{slot_idx}, {hreg};"));
            } else {
                let pack = if matches!(dt, ReductionIoDType::Bf16) {
                    "cvt.rn.bf16x2.f32"
                } else {
                    "cvt.rn.f16x2.f32"
                };
                body.push(format!("{pack} %r_ho{slot_idx}_{}, {hreg}, %f_ho_ev{slot_idx};", e / 2));
            }
        }
    }
}

/// Emits one 64-bit (`v2.b32`) or 128-bit (`v4.b32`) global store from packed registers
/// `{pfx}0..` for `vec_elems` elements of `dt`.
pub(crate) fn emit_vec_store_b32(
    body: &mut Vec<String>,
    ptr: &str,
    pfx: &str,
    vec_elems: u32,
    dt: ReductionIoDType,
) {
    match (vec_elems * dt.element_bytes()) / 4 {
        8 => {
            body.push(format!("st.global.v4.b32 [{ptr}], {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}};"));
            body.push(format!("st.global.v4.b32 [{ptr} + 16], {{{pfx}4, {pfx}5, {pfx}6, {pfx}7}};"));
        }
        4 => body.push(format!("st.global.v4.b32 [{ptr}], {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}};")),
        2 => body.push(format!("st.global.v2.b32 [{ptr}], {{{pfx}0, {pfx}1}};")),
        1 => body.push(format!("st.global.b32 [{ptr}], {pfx}0;")),
        other => unreachable!("unsupported row vector store word count: {other}"),
    }
}

/// Drains packed `{pfx}0..` registers (from [`emit_pack_hook_out_elem`]) via element-aligned
/// scalar global stores (`st.global.b32` for `F32`, unpacked `st.global.b16` for `Bf16`/`F16`)
/// when the destination buffer is not aligned for a vector store.
pub(crate) fn emit_scalar_store_packed_b32(
    body: &mut Vec<String>,
    ptr: &str,
    pfx: &str,
    vec_elems: u32,
    dt: ReductionIoDType,
) {
    let addr = |off: u32| if off == 0 { format!("[{ptr}]") } else { format!("[{ptr} + {off}]") };
    match dt {
        ReductionIoDType::F32 => {
            for w in 0..vec_elems {
                body.push(format!("st.global.b32 {}, {pfx}{w};", addr(w * 4)));
            }
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            for w in 0..(vec_elems / 2) {
                body.push(format!("mov.b32 {{%h0, %h1}}, {pfx}{w};"));
                body.push(format!("st.global.b16 {}, %h0;", addr(w * 4)));
                body.push(format!("st.global.b16 {}, %h1;", addr(w * 4 + 2)));
            }
        }
    }
}

/// Row-kernel hook evaluation site: role, coordinate/shape registers, and rounding mode.
#[derive(Clone, Copy)]
pub(crate) struct RowHookSite<'a> {
    pub role: RowHookRole,
    pub row: &'a str,
    pub col: &'a str,
    pub rows: &'a str,
    pub cols: &'a str,
    pub accurate: bool,
}

impl<'a> RowHookSite<'a> {
    pub(crate) const fn standard(role: RowHookRole, col: &'a str, accurate: bool) -> Self {
        Self { role, row: "%r_row", col, rows: "%r_rows", cols: "%r_cols", accurate }
    }

    fn side_regs(self, program: &Program) -> Vec<String> {
        let (_, reg_prefix) = self.role.prefixes();
        (0..program.sides().len()).map(|i| format!("{reg_prefix}{i}")).collect()
    }

    fn to_site<'b>(self, lanes: &'b [&'b str], sides: &'b [&'b str]) -> Site<'b>
    where
        'a: 'b,
    {
        Site {
            lanes,
            row: self.row,
            col: self.col,
            group: None,
            rows: self.rows,
            cols: self.cols,
            sides,
            accurate: self.accurate,
        }
    }
}

/// Runs `program` at `(row, col)` over `[rows, cols]` with `lanes`, returning each output's FP32
/// (or predicate) register name.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_program_at(
    body: &mut Vec<String>, program: &Program, role: RowHookRole, lanes: &[&str],
    row: &str, col: &str, rows: &str, cols: &str, accurate: bool,
) -> Vec<String> {
    let site = RowHookSite { role, row, col, rows, cols, accurate };
    emit_program_where_preloaded(body, program, site, lanes, |_| true, &[], 0)
}

/// Runs the subset of `program` nodes selected by `wanted` at `site`, reading any sides in
/// `preloaded` from `%hkv*`/`%hkvp*` at `elem_idx`.
pub(crate) fn emit_program_where_preloaded(
    body: &mut Vec<String>,
    program: &Program,
    site: RowHookSite<'_>,
    lanes: &[&str],
    wanted: impl Fn(usize) -> bool,
    preloaded: &[(u8, u32)],
    elem_idx: u32,
) -> Vec<String> {
    let side_regs = site.side_regs(program);
    let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
    let hook_site = site.to_site(lanes, &side_refs);
    match emit_where_preloaded(body, program, &hook_site, wanted, preloaded, elem_idx) {
        Ok(outputs) => outputs,
        Err(err) => {
            defect(body, &err.to_string());
            Vec::new()
        }
    }
}

/// Emits 128-bit vector loads for all `preloaded` column-contiguous sides of `program` at `site`
/// whose hardware vector (`16 / side.dtype.bytes()`) starts at `elem_idx`.
pub(crate) fn emit_load_row_col_vector_sides(
    body: &mut Vec<String>,
    program: &Program,
    site: RowHookSite<'_>,
    preloaded: &[(u8, u32)],
    elem_idx: u32,
    tag: &str,
) {
    if preloaded.is_empty() {
        return;
    }
    let side_regs = site.side_regs(program);
    let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
    let hook_site = site.to_site(&[], &side_refs);
    for &(side, base_slot) in preloaded {
        let length = 16 / program.sides()[usize::from(side)].dtype.bytes();
        if elem_idx.is_multiple_of(length) {
            let step_tag = format!("{tag}_{elem_idx}");
            emit_load_col_side_vec(body, program, &hook_site, side, length, base_slot, &step_tag);
        }
    }
}

/// Loads any vector-aligned side chunks starting at `elem_idx` and evaluates `program` at `site`
/// using those preloaded registers.
pub(crate) fn emit_program_preloaded_at(
    body: &mut Vec<String>,
    program: &Program,
    site: RowHookSite<'_>,
    lanes: &[&str],
    preloaded: &[(u8, u32)],
    elem_idx: u32,
    tag: &str,
) -> Vec<String> {
    emit_load_row_col_vector_sides(body, program, site, preloaded, elem_idx, tag);
    emit_program_where_preloaded(body, program, site, lanes, |_| true, preloaded, elem_idx)
}

/// Stores `value` as `dtype` to extra output `out_idx` at `(row, col)` in a `[_, cols]` buffer.
pub(crate) fn emit_store_row_output(
    body: &mut Vec<String>,
    out_idx: usize,
    value: &str,
    dtype: Dtype,
    row: &str,
    col: &str,
    cols: &str,
) {
    let base = format!("{OUTPUT_REG}{out_idx}");
    emit_stored_address(body, dtype, &base, row, col, cols);
    emit_store(body, value, dtype, "%hkd0");
}

/// Stores `value` as `dtype` to extra output `out_idx` at `(row, part_idx * cols + col)` in a
/// `[_, streams * cols]` buffer in 64 bits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_store_parted_output(
    body: &mut Vec<String>,
    out_idx: usize,
    value: &str,
    dtype: Dtype,
    row: &str,
    part_idx: u32,
    streams: u32,
    col: &str,
    cols: &str,
) {
    let base = format!("{OUTPUT_REG}{out_idx}");
    body.push(format!("mov.u32 %hkr0, {cols};"));
    body.push(format!("cvt.u64.u32 %hkd0, {row};"));
    body.push("cvt.u64.u32 %hkd1, %hkr0;".into());
    body.push(format!("mul.lo.u64 %hkd2, %hkd1, {streams};"));
    body.push("mul.lo.u64 %hkd0, %hkd0, %hkd2;".into());
    if part_idx > 0 {
        body.push(format!("mul.lo.u64 %hkd3, %hkd1, {part_idx};"));
        body.push("add.u64 %hkd0, %hkd0, %hkd3;".into());
    }
    body.push(format!("cvt.u64.u32 %hkd3, {col};"));
    body.push("add.u64 %hkd0, %hkd0, %hkd3;".into());
    body.push(format!("mul.lo.u64 %hkd0, %hkd0, {};", dtype.bytes()));
    body.push(format!("add.u64 %hkd0, %hkd0, {base};"));
    emit_store(body, value, dtype, "%hkd0");
}

/// Stores scalar `value` as `dtype` to extra output `out_idx` at `(row, slot)` in a `[_, streams]` buffer.
pub(crate) fn emit_store_rowsum_output(
    body: &mut Vec<String>,
    out_idx: usize,
    value: &str,
    dtype: Dtype,
    row: &str,
    slot: u32,
    streams: u32,
) {
    emit_store_rowsum_at(body, out_idx, value, dtype, row, slot, None, streams);
}

/// Stores `value` as `dtype` to extra output `out_idx` at `(row, base_slot + lane_reg)` in a
/// `[_, streams]` buffer, letting warp-0 lanes write up to 32 contiguous row-sums convergently.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_store_rowsum_lane(
    body: &mut Vec<String>,
    out_idx: usize,
    value: &str,
    dtype: Dtype,
    row: &str,
    base_slot: u32,
    lane_reg: &str,
    streams: u32,
) {
    emit_store_rowsum_at(body, out_idx, value, dtype, row, base_slot, Some(lane_reg), streams);
}

#[allow(clippy::too_many_arguments)]
fn emit_store_rowsum_at(
    body: &mut Vec<String>,
    out_idx: usize,
    value: &str,
    dtype: Dtype,
    row: &str,
    slot: u32,
    lane_reg: Option<&str>,
    streams: u32,
) {
    let base = format!("{OUTPUT_REG}{out_idx}");
    body.push(format!("cvt.u64.u32 %hkd0, {row};"));
    body.push(format!("mul.lo.u64 %hkd0, %hkd0, {streams};"));
    if slot > 0 {
        body.push(format!("add.u64 %hkd0, %hkd0, {slot};"));
    }
    if let Some(lane) = lane_reg {
        body.push(format!("cvt.u64.u32 %hkd1, {lane};"));
        body.push("add.u64 %hkd0, %hkd0, %hkd1;".into());
    }
    body.push(format!("mul.lo.u64 %hkd0, %hkd0, {};", dtype.bytes()));
    body.push(format!("add.u64 %hkd0, %hkd0, {base};"));
    emit_store(body, value, dtype, "%hkd0");
}

/// Canonical digest tag for kernel symbol uniqueness when hooks are attached.
pub(crate) fn hooks_symbol_tag(
    formed: Option<&Program>,
    cotangent: Option<&Program>,
    outs: &[CollapsedHookOut],
) -> String {
    hooks_symbol_tag_with_epilogue(formed, cotangent, None, outs)
}

/// Canonical digest tag for kernel symbol uniqueness including an optional post-norm epilogue hook.
pub(crate) fn hooks_symbol_tag_with_epilogue(
    formed: Option<&Program>,
    cotangent: Option<&Program>,
    epilogue: Option<&Program>,
    outs: &[CollapsedHookOut],
) -> String {
    if formed.is_none() && cotangent.is_none() && epilogue.is_none() {
        return String::new();
    }
    let mut text = String::new();
    if let Some(f) = formed {
        text.push_str("f:");
        text.push_str(&f.canonical());
    }
    if let Some(c) = cotangent {
        text.push_str("|c:");
        text.push_str(&c.canonical());
        for o in outs {
            text.push(',');
            text.push_str(o.tag());
            text.push(':');
            text.push_str(o.dtype().tag());
        }
    }
    if let Some(e) = epilogue {
        text.push_str("|e:");
        text.push_str(&e.canonical());
    }
    format!("_hk{}", &blake3::hash(text.as_bytes()).to_hex()[..12])
}

#[cfg(test)]
mod tests {
    use rime_facts::TargetSm;

    use super::*;
    use crate::codegen::abi::validate_stage4_launch_against_abi;
    use crate::codegen::hooks::{Binary, Builder, Index};
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, read_bf16s, read_f32s, run_ptx_grid,
    };
    use crate::codegen::reduction::ReductionIoDType;
    use crate::codegen::rows::{
        GateActivation, GateForm, MhcCollapsedNormSpec, ResidualMode, RowNormEpilogue,
        RowNormKind, RowNormOperands, RowNormSpec, emit_mhc_collapsed_norm_ptx_hooked,
        emit_row_norm_bwd_ptx_hooked, emit_row_norm_bwd_ptx_with_operands,
    };
    use crate::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};

    fn round_bf16(v: f32) -> f32 {
        bf16_to_f32(bf16_bytes(&[v])[0] as u16 | ((bf16_bytes(&[v])[1] as u16) << 8))
    }

    fn buf2(dtype: BufferDType, d0: u64, d1: u64) -> BufferContract {
        BufferContract { dtype, rank: 2, dims: [d0, d1, 1, 1, 1] }
    }

    fn buf1(dtype: BufferDType, d0: u64) -> BufferContract {
        BufferContract { dtype, rank: 1, dims: [d0, 1, 1, 1, 1] }
    }

    #[test]
    fn rms_bwd_cotangent_hook_keeps_dx_and_writes_extra_outputs() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let rows = 3usize;
        let cols = 19usize;
        let spec = RowNormSpec {
            target_sm: TargetSm::Sm90a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };

        let mut b = Builder::new(1);
        let dx = b.lane(0).unwrap();
        let side_el = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
        let side_row = b.side(Dtype::F32, Index::ROW).unwrap();
        let scaled = b.binary(Binary::Mul, dx, side_row).unwrap();
        let out0 = b.binary(Binary::Add, scaled, side_el).unwrap();
        let out1 = b.binary(Binary::Mul, dx, side_el).unwrap();
        b.output(out0, Dtype::Bf16).unwrap();
        b.output(out1, Dtype::F32).unwrap();
        let cot = b.finish().unwrap();

        let s_row: Vec<f32> = (0..rows).map(|r| 1.25 + (r as f32) * 0.5).collect();
        let eval_bwd = |test_cols: usize, omit_dx: bool| {
            let mut s = spec;
            s.row_width_hint = test_cols as u32;
            let kernel = emit_row_norm_bwd_ptx_with_operands(
                s,
                RowNormOperands { cotangent_hook: Some(&cot), omit_dx, ..Default::default() },
                facts,
            )
            .unwrap();
            let tx: Vec<f32> = (0..rows * test_cols).map(|i| round_bf16(((i % 13) as f32 - 6.0) * 0.25)).collect();
            let tdy: Vec<f32> = (0..rows * test_cols).map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.2)).collect();
            let tw: Vec<f32> = (0..test_cols).map(|i| round_bf16(0.75 + (i as f32) * 0.03)).collect();
            let tds: Vec<f32> = (0..rows * test_cols).map(|i| round_bf16(((i % 5) as f32 - 2.0) * 0.1)).collect();
            let ts_el: Vec<f32> = (0..rows * test_cols).map(|i| round_bf16(0.5 + ((i % 9) as f32) * 0.1)).collect();
            let tmsq: Vec<f32> = (0..rows)
                .map(|r| (0..test_cols).map(|c| tx[r * test_cols + c].powi(2)).sum::<f32>() / (test_cols as f32) + 1e-6)
                .collect();

            let args = vec![
                buf2(BufferDType::Bf16, rows as u64, test_cols as u64),
                buf2(BufferDType::Bf16, rows as u64, test_cols as u64),
                buf1(BufferDType::F32, rows as u64),
                buf1(BufferDType::Bf16, test_cols as u64),
                buf2(BufferDType::Bf16, rows as u64, test_cols as u64),
                buf2(BufferDType::Bf16, rows as u64, test_cols as u64),
                buf1(BufferDType::F32, rows as u64),
            ];
            let mut rets = Vec::with_capacity(4);
            if !omit_dx {
                rets.push(buf2(BufferDType::Bf16, rows as u64, test_cols as u64));
            }
            rets.extend([
                buf2(BufferDType::F32, 2, test_cols as u64),
                buf2(BufferDType::Bf16, rows as u64, test_cols as u64),
                buf2(BufferDType::F32, rows as u64, test_cols as u64),
            ]);
            let mut bindings: Vec<KernelParamBinding> =
                (0..7u8).map(KernelParamBinding::DeviceArg).collect();
            bindings.extend((0..rets.len() as u8).map(KernelParamBinding::DeviceRet));
            bindings.extend([
                KernelParamBinding::ScalarU32(rows as u32),
                KernelParamBinding::ScalarU32(test_cols as u32),
            ]);
            validate_stage4_launch_against_abi(
                &kernel.formal_abi,
                &bindings,
                TargetSm::Sm90a,
                &args,
                &rets,
                [2, 1, 1],
                [kernel.threads_per_block, 1, 1],
                [1, 1, 1],
                kernel.smem_bytes,
                None,
            )
            .unwrap();

            let mut params: Vec<(&str, ParamVal)> = vec![
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_ds", ParamVal::Buf(4)),
                ("p_hook_s0", ParamVal::Buf(5)),
                ("p_hook_s1", ParamVal::Buf(6)),
            ];
            let mut bufs = vec![
                bf16_bytes(&tx),
                bf16_bytes(&tdy),
                f32_bytes(&tmsq),
                bf16_bytes(&tw),
                bf16_bytes(&tds),
                bf16_bytes(&ts_el),
                f32_bytes(&s_row),
            ];
            if !omit_dx {
                params.push(("p_dx", ParamVal::Buf(bufs.len())));
                bufs.push(vec![0u8; rows * test_cols * 2]);
            }
            for (name, bytes) in [
                ("p_dw", 2 * test_cols * 4),
                ("p_hook_o0", rows * test_cols * 2),
                ("p_hook_o1", rows * test_cols * 4),
            ] {
                params.push((name, ParamVal::Buf(bufs.len())));
                bufs.push(vec![0u8; bytes]);
            }
            params.push(("p_rows", ParamVal::U32(rows as u32)));
            params.push(("p_cols", ParamVal::U32(test_cols as u32)));
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [2, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                bufs,
            );
            (kernel, res, (tx, tdy, tw, tds, ts_el, tmsq))
        };

        let (kernel, res, (x, dy, w, ds, s_el, msq)) = eval_bwd(cols, false);
        assert_eq!(kernel.formal_abi.arg_specs.len(), 7);
        assert_eq!(kernel.formal_abi.ret_specs.len(), 4);
        let got_dx = read_bf16s(&res.buffers[7]);
        let got_o0 = read_bf16s(&res.buffers[9]);
        let got_o1 = read_f32s(&res.buffers[10]);
        for r in 0..rows {
            let inv = 1.0f32 / msq[r].sqrt();
            let dot: f32 = (0..cols)
                .map(|c| (dy[r * cols + c] * w[c]) * (x[r * cols + c] * inv))
                .sum();
            let corr = dot * (-0.5 / msq[r]) / (cols as f32);
            for (c, &wc) in w.iter().enumerate() {
                let idx = r * cols + c;
                let dx_f = dy[idx] * wc * inv + (2.0 * x[idx]) * corr + ds[idx];
                let dx_r = round_bf16(dx_f);
                assert!((got_dx[idx] - dx_r).abs() <= 1e-3, "dx[{r},{c}]: {} vs {dx_r}", got_dx[idx]);
                let exp_o0 = round_bf16(dx_r * s_row[r] + s_el[idx]);
                let exp_o1 = dx_r * s_el[idx];
                assert!((got_o0[idx] - exp_o0).abs() <= 2e-2, "o0[{r},{c}]: {} vs {exp_o0}", got_o0[idx]);
                assert!((got_o1[idx] - exp_o1).abs() <= 2e-3, "o1[{r},{c}]: {} vs {exp_o1}", got_o1[idx]);
            }
        }

        // `omit_dx = true` omits `p_dx` from ABI & PTX and matches `dw`, `o0`, `o1` bit-for-bit
        // across both scalar (`cols = 19`) and 16B-vectorized (`cols = 32`) backward paths.
        assert!(
            emit_row_norm_bwd_ptx_with_operands(
                spec,
                RowNormOperands { omit_dx: true, ..Default::default() },
                facts,
            )
            .is_err(),
            "omit_dx without cotangent_hook must fail validation"
        );
        for &test_cols in &[19usize, 32usize] {
            let (keep, r_keep, _) = eval_bwd(test_cols, false);
            let (nodx, r_nodx, _) = eval_bwd(test_cols, true);
            assert_eq!(nodx.formal_abi.arg_specs.len(), 7);
            assert_eq!(nodx.formal_abi.ret_specs.len(), 3); // dw, hook_o0, hook_o1
            assert_ne!(nodx.symbol, keep.symbol);
            assert_eq!(r_nodx.buffers[7], r_keep.buffers[8], "dw mismatch at cols={test_cols}");
            assert_eq!(r_nodx.buffers[8], r_keep.buffers[9], "o0 mismatch at cols={test_cols}");
            assert_eq!(r_nodx.buffers[9], r_keep.buffers[10], "o1 mismatch at cols={test_cols}");
        }
    }

    #[test]
    fn collapsed_fwd_and_bwd_formed_prologue_and_at_once_cotangent_hooks() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let rows = 2usize;
        let cols = 17usize;
        let streams = 3usize;
        let s_u16 = streams as u16;

        // Formed prologue: out_s = rate[r, s] * prev[r, s*C + c] + branch[r, c] (Bf16 outputs).
        let mut fb = Builder::new(0);
        let branch = fb.side(Dtype::Bf16, Index::ELEMENT).unwrap();
        for s in 0..s_u16 {
            let rate = fb
                .side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slot { at: s, count: s_u16 } })
                .unwrap();
            let prev = fb
                .side(Dtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: s, count: s_u16 } })
                .unwrap();
            let prod = fb.binary(Binary::Mul, rate, prev).unwrap();
            let sum = fb.binary(Binary::Add, prod, branch).unwrap();
            fb.output(sum, Dtype::Bf16).unwrap();
        }
        let formed = fb.finish().unwrap();

        // Forward with formed prologue (both weighted and unweighted anchor paths).
        for has_weight in [true, false] {
            let fwd_spec = MhcCollapsedNormSpec {
                target_sm: TargetSm::Sm90a,
                io_dtype: ReductionIoDType::Bf16,
                streams: streams as u32,
                has_weight,
                weight_offset: false,
                after_cast: false,
                backward: false,
                has_read_cotangent: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 32,
                row_width_hint: cols as u32,
            };
            let fwd_k = emit_mhc_collapsed_norm_ptx_hooked(
                fwd_spec,
                CollapsedHooks { formed: Some(&formed), cotangent: None, epilogue: None },
                facts,
            )
            .unwrap();
            assert!(!fwd_k.module.kernels[0].params.iter().any(|p| p.name == "p_streams"));
        }

        // Backward with BOTH formed prologue AND S-lane AtOnce cotangent hook (Parted, Row, RowSums).
        let mut cb = Builder::new(streams as u8);
        let c_branch = cb.side(Dtype::Bf16, Index::ELEMENT).unwrap();
        let lanes: Vec<_> = (0..streams as u8).map(|s| cb.lane(s).unwrap()).collect();
        // Output 0: Parted(Bf16) — lane(s) * rate[r, s]
        for s in 0..s_u16 {
            let rate = cb
                .side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slot { at: s, count: s_u16 } })
                .unwrap();
            let v = cb.binary(Binary::Mul, lanes[s as usize], rate).unwrap();
            cb.output(v, Dtype::Bf16).unwrap();
        }
        // Output 1: Row(Bf16) — sum_s lane(s)
        let s01 = cb.binary(Binary::Add, lanes[0], lanes[1]).unwrap();
        let s012 = cb.binary(Binary::Add, s01, lanes[2]).unwrap();
        cb.output(s012, Dtype::Bf16).unwrap();
        // Output 2: RowSums(F32) — sum_col (lane(s) * branch[r, c])
        for &lane in &lanes {
            let term = cb.binary(Binary::Mul, lane, c_branch).unwrap();
            cb.output(term, Dtype::F32).unwrap();
        }
        let cot = cb.finish().unwrap();
        let outs = [
            CollapsedHookOut::Parted(Dtype::Bf16),
            CollapsedHookOut::Row(Dtype::Bf16),
            CollapsedHookOut::RowSums(Dtype::F32),
        ];

        let bwd_spec = MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm90a,
            io_dtype: ReductionIoDType::Bf16,
            streams: streams as u32,
            has_weight: true,
            weight_offset: false,
            after_cast: false,
            backward: true,
            has_read_cotangent: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };
        let bwd_k = emit_mhc_collapsed_norm_ptx_hooked(
            bwd_spec,
            CollapsedHooks { formed: Some(&formed), cotangent: Some((&cot, &outs)), epilogue: None },
            facts,
        )
        .unwrap();
        assert!(!bwd_k.module.kernels[0].params.iter().any(|p| p.name == "p_streams"));
        assert!(!bwd_k.module.kernels[0].params.iter().any(|p| p.name == "p_dstreams"));

        let pre: Vec<f32> = (0..rows * streams).map(|i| 0.25 + 0.15 * (i as f32)).collect();
        let rates: Vec<f32> = (0..rows * streams).map(|i| 0.8 + 0.1 * (i as f32)).collect();
        let prev: Vec<f32> = (0..rows * streams * cols)
            .map(|i| round_bf16(((i % 11) as f32 - 5.0) * 0.2))
            .collect();
        let br: Vec<f32> = (0..rows * cols)
            .map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.15))
            .collect();
        let w: Vec<f32> = (0..cols).map(|c| round_bf16(0.9 + 0.02 * (c as f32))).collect();
        let dy: Vec<f32> = (0..rows * cols)
            .map(|i| round_bf16(((i % 9) as f32 - 4.0) * 0.1))
            .collect();
        let dread: Vec<f32> = (0..rows * cols)
            .map(|i| round_bf16(((i % 5) as f32 - 2.0) * 0.05))
            .collect();

        // Independent forward reference for formed streams, collapsed read, and msq.
        let mut formed_ref = vec![0.0f32; rows * streams * cols];
        let mut read_ref = vec![0.0f32; rows * cols];
        let mut msq = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sum_sq = 0.0f32;
            for c in 0..cols {
                let mut acc = 0.0f32;
                for s in 0..streams {
                    let idx = r * streams * cols + s * cols + c;
                    let fv = round_bf16(rates[r * streams + s] * prev[idx] + br[r * cols + c]);
                    formed_ref[idx] = fv;
                    acc += pre[r * streams + s] * fv;
                }
                let rv = round_bf16(acc);
                read_ref[r * cols + c] = rv;
                sum_sq += rv * rv;
            }
            msq[r] = sum_sq / (cols as f32) + 1e-6;
        }

        // Buffers: 0=pre, 1=dy, 2=msq, 3=w, 4=dread, 5=branch, 6=rates, 7=prev,
        //          8=dpre, 9=dw, 10=out_parted, 11=out_row, 12=out_rowsums.
        let res = run_ptx_grid(
            &bwd_k.ptx_text,
            [2, 1],
            bwd_k.threads_per_block,
            bwd_k.smem_bytes,
            &[
                ("p_pre", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_msq", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_dread", ParamVal::Buf(4)),
                // formed sides: branch, (rate_0, prev_0), (rate_1, prev_1), (rate_2, prev_2)
                ("p_hook_a0", ParamVal::Buf(5)),
                ("p_hook_a1", ParamVal::Buf(6)),
                ("p_hook_a2", ParamVal::Buf(7)),
                ("p_hook_a3", ParamVal::Buf(6)),
                ("p_hook_a4", ParamVal::Buf(7)),
                ("p_hook_a5", ParamVal::Buf(6)),
                ("p_hook_a6", ParamVal::Buf(7)),
                // cotangent sides: branch, rate_0, rate_1, rate_2
                ("p_hook_s0", ParamVal::Buf(5)),
                ("p_hook_s1", ParamVal::Buf(6)),
                ("p_hook_s2", ParamVal::Buf(6)),
                ("p_hook_s3", ParamVal::Buf(6)),
                ("p_dpre", ParamVal::Buf(8)),
                ("p_dw", ParamVal::Buf(9)),
                ("p_hook_o0", ParamVal::Buf(10)),
                ("p_hook_o1", ParamVal::Buf(11)),
                ("p_hook_o2", ParamVal::Buf(12)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                f32_bytes(&pre),
                bf16_bytes(&dy),
                f32_bytes(&msq),
                bf16_bytes(&w),
                bf16_bytes(&dread),
                bf16_bytes(&br),
                f32_bytes(&rates),
                bf16_bytes(&prev),
                vec![0u8; rows * streams * 4],
                vec![0u8; 2 * cols * 4],
                vec![0u8; rows * streams * cols * 2],
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * streams * 4],
            ],
        );

        let got_dpre = read_f32s(&res.buffers[8]);
        let got_parted = read_bf16s(&res.buffers[10]);
        let got_row = read_bf16s(&res.buffers[11]);
        let got_rowsums = read_f32s(&res.buffers[12]);

        for r in 0..rows {
            let inv = 1.0f32 / msq[r].sqrt();
            let dot: f32 = (0..cols)
                .map(|c| (dy[r * cols + c] * w[c]) * (read_ref[r * cols + c] * inv))
                .sum();
            let corr = dot * (-0.5 / msq[r]) / (cols as f32);
            let mut exp_dpre = [0.0f32; 3];
            let mut exp_rs = [0.0f32; 3];
            for (c, &wc) in w.iter().enumerate() {
                let rc = r * cols + c;
                let dx_read = dy[rc] * wc * inv + (2.0 * read_ref[rc]) * corr + dread[rc];
                let mut lane_sum = 0.0f32;
                for s in 0..streams {
                    let sc = r * streams * cols + s * cols + c;
                    exp_dpre[s] += formed_ref[sc] * dx_read;
                    let ds_s = round_bf16(pre[r * streams + s] * dx_read);
                    lane_sum += ds_s;
                    let exp_part = round_bf16(ds_s * rates[r * streams + s]);
                    assert!(
                        (got_parted[sc] - exp_part).abs() <= 2e-2,
                        "parted[{r},{s},{c}]: {} vs {exp_part}",
                        got_parted[sc]
                    );
                    exp_rs[s] += ds_s * br[rc];
                }
                let exp_row_v = round_bf16(lane_sum);
                assert!(
                    (got_row[rc] - exp_row_v).abs() <= 2e-2,
                    "row[{r},{c}]: {} vs {exp_row_v}",
                    got_row[rc]
                );
            }
            for s in 0..streams {
                assert!(
                    (got_dpre[r * streams + s] - exp_dpre[s]).abs() <= 2e-3,
                    "dpre[{r},{s}]: {} vs {}",
                    got_dpre[r * streams + s],
                    exp_dpre[s]
                );
                assert!(
                    (got_rowsums[r * streams + s] - exp_rs[s]).abs() <= 2e-3,
                    "rowsums[{r},{s}]: {} vs {}",
                    got_rowsums[r * streams + s],
                    exp_rs[s]
                );
            }
        }
    }

    #[test]
    fn formed_no_weight_member_anchor_preserves_fixed_count_and_reads_member_in_bounds() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let rows = 3usize;
        let cols = 16usize; // C != count (= 2)
        let streams = 2usize;

        // Weightless `formed` prologue whose column anchor uses a 2-dim `Axis::Member` row axis:
        // side 0 has shape [R, 2, C] (`Member { span: 1, at: 1, count: 2 }` × `EACH`),
        // side 1 has shape [R, 2, C] (`Member { span: 1, at: 0, count: 2 }` × `EACH`).
        let mut b = Builder::new(0);
        let m1 = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::Member { span: 1, at: 1, count: 2 },
                    col: Axis::Block(1),
                },
            )
            .unwrap();
        let m0 = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::Member { span: 1, at: 0, count: 2 },
                    col: Axis::Block(1),
                },
            )
            .unwrap();
        b.output(m1, Dtype::Bf16).unwrap();
        b.output(m0, Dtype::Bf16).unwrap();
        let formed = b.finish().unwrap();

        let spec = MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm90a,
            io_dtype: ReductionIoDType::Bf16,
            streams: streams as u32,
            has_weight: false,
            weight_offset: false,
            after_cast: false,
            backward: false,
            has_read_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };
        let fwd_k = emit_mhc_collapsed_norm_ptx_hooked(
            spec,
            CollapsedHooks { formed: Some(&formed), cotangent: None, epilogue: None },
            facts,
        )
        .unwrap();

        // Anchor side 0 must keep dims[1] == Fixed(2) and place AnyPos at dims[2] (`cols`).
        let s0_spec = &fwd_k.formal_abi.arg_specs[1];
        assert_eq!(s0_spec.rank, Some(3));
        assert_eq!(s0_spec.dims[1], DimConstraint::Fixed(2));
        assert_eq!(s0_spec.dims[2], DimConstraint::AnyPos);

        let buf3 = |d0: u64, d1: u64, d2: u64| BufferContract {
            dtype: BufferDType::Bf16,
            rank: 3,
            dims: [d0, d1, d2, 1, 1],
        };
        let bindings = |c: u32| {
            vec![
                KernelParamBinding::DeviceArg(0),
                KernelParamBinding::DeviceArg(1),
                KernelParamBinding::DeviceArg(2),
                KernelParamBinding::DeviceRet(0),
                KernelParamBinding::DeviceRet(1),
                KernelParamBinding::DeviceRet(2),
                KernelParamBinding::ScalarU32(rows as u32),
                KernelParamBinding::ScalarU32(c),
                KernelParamBinding::ScalarF32Bits(1e-6f32.to_bits()),
            ]
        };

        // Malformed anchor side [R, 1, 1] with valid second side [R, 2, 1] MUST be rejected by anchor's Fixed(2).
        assert!(
            validate_stage4_launch_against_abi(
                &fwd_k.formal_abi,
                &bindings(1),
                TargetSm::Sm90a,
                &[
                    buf2(BufferDType::F32, rows as u64, streams as u64),
                    buf3(rows as u64, 1, 1),
                    buf3(rows as u64, 2, 1),
                ],
                &[
                    buf2(BufferDType::Bf16, rows as u64, 1),
                    buf2(BufferDType::Bf16, rows as u64, 1),
                    buf1(BufferDType::F32, rows as u64),
                ],
                [rows as u32, 1, 1],
                fwd_k.formal_abi.required_block,
                fwd_k.formal_abi.required_cluster,
                fwd_k.smem_bytes,
                Some(&[]),
            )
            .is_err()
        );

        // Well-formed [R, 2, C] with C=16 != count=2 MUST pass ABI and compute exact collapsed read.
        validate_stage4_launch_against_abi(
            &fwd_k.formal_abi,
            &bindings(cols as u32),
            TargetSm::Sm90a,
            &[
                buf2(BufferDType::F32, rows as u64, streams as u64),
                buf3(rows as u64, 2, cols as u64),
                buf3(rows as u64, 2, cols as u64),
            ],
            &[
                buf2(BufferDType::Bf16, rows as u64, cols as u64),
                buf2(BufferDType::Bf16, rows as u64, cols as u64),
                buf1(BufferDType::F32, rows as u64),
            ],
            [rows as u32, 1, 1],
            fwd_k.formal_abi.required_block,
            fwd_k.formal_abi.required_cluster,
            fwd_k.smem_bytes,
            Some(&[]),
        )
        .unwrap();

        let pre: Vec<f32> = (0..rows * streams).map(|i| 0.3 + 0.1 * (i as f32)).collect();
        let mem: Vec<f32> = (0..rows * 2 * cols)
            .map(|i| round_bf16((((i * 17 + 5) % 29) as f32 - 14.0) * 0.0625))
            .collect();
        let kp = &fwd_k.module.kernels[0].params;
        let res = run_ptx_grid(
            &fwd_k.ptx_text,
            [rows as u32, 1],
            fwd_k.threads_per_block,
            fwd_k.smem_bytes,
            &[
                (kp[0].name.as_str(), ParamVal::Buf(0)),
                (kp[1].name.as_str(), ParamVal::Buf(1)),
                (kp[2].name.as_str(), ParamVal::Buf(1)),
                (kp[3].name.as_str(), ParamVal::Buf(2)),
                (kp[4].name.as_str(), ParamVal::Buf(3)),
                (kp[5].name.as_str(), ParamVal::Buf(4)),
                (kp[6].name.as_str(), ParamVal::U32(rows as u32)),
                (kp[7].name.as_str(), ParamVal::U32(cols as u32)),
                (kp[8].name.as_str(), ParamVal::U32(1e-6f32.to_bits())),
            ],
            vec![
                f32_bytes(&pre),
                bf16_bytes(&mem),
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * 4],
            ],
        );
        let got_read = read_bf16s(&res.buffers[3]);
        for r in 0..rows {
            for c in 0..cols {
                let v1 = mem[(r * 2 + 1) * cols + c];
                let v0 = mem[(r * 2) * cols + c];
                let exp = round_bf16(pre[r * 2] * v1 + pre[r * 2 + 1] * v0);
                assert!(
                    (got_read[r * cols + c] - exp).abs() <= 2e-2,
                    "member-anchored read[{r},{c}]: got {} exp {exp}",
                    got_read[r * cols + c]
                );
            }
        }
    }

    #[test]
    fn formed_no_weight_parts_anchor_reads_each_entry_of_one_side_held_whole() {
        // Weightless `formed` prologue reading entries 0 and 1 of one `[R, 2 * C]` side held whole (`Parts(2)`):
        // the side anchors `cols` as its columns over 2, and each stream reads its own part of each row.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let (rows, cols, streams) = (3usize, 16usize, 2usize);
        let mut b = Builder::new(0);
        let whole =
            b.declare(Dtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Parts(2) }).unwrap();
        let (e0, e1) = (b.entry(whole, 0).unwrap(), b.entry(whole, 1).unwrap());
        b.output(e1, Dtype::Bf16).unwrap();
        b.output(e0, Dtype::Bf16).unwrap();
        let formed = b.finish().unwrap();

        let spec = MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm90a,
            io_dtype: ReductionIoDType::Bf16,
            streams: streams as u32,
            has_weight: false,
            weight_offset: false,
            after_cast: false,
            backward: false,
            has_read_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };
        let fwd_k = emit_mhc_collapsed_norm_ptx_hooked(
            spec,
            CollapsedHooks { formed: Some(&formed), cotangent: None, epilogue: None },
            facts,
        )
        .unwrap();

        let launch = |side_cols: u64| {
            validate_stage4_launch_against_abi(
                &fwd_k.formal_abi,
                &[
                    KernelParamBinding::DeviceArg(0),
                    KernelParamBinding::DeviceArg(1),
                    KernelParamBinding::DeviceRet(0),
                    KernelParamBinding::DeviceRet(1),
                    KernelParamBinding::DeviceRet(2),
                    KernelParamBinding::ScalarU32(rows as u32),
                    KernelParamBinding::ScalarU32(cols as u32),
                    KernelParamBinding::ScalarF32Bits(1e-6f32.to_bits()),
                ],
                TargetSm::Sm90a,
                &[
                    buf2(BufferDType::F32, rows as u64, streams as u64),
                    buf2(BufferDType::Bf16, rows as u64, side_cols),
                ],
                &[
                    buf2(BufferDType::Bf16, rows as u64, cols as u64),
                    buf2(BufferDType::Bf16, rows as u64, cols as u64),
                    buf1(BufferDType::F32, rows as u64),
                ],
                [rows as u32, 1, 1],
                fwd_k.formal_abi.required_block,
                fwd_k.formal_abi.required_cluster,
                fwd_k.smem_bytes,
                Some(&[]),
            )
        };
        // An odd side holds no two parts of its rows.
        assert!(launch(2 * cols as u64 + 1).is_err());
        launch(2 * cols as u64).unwrap();

        let pre: Vec<f32> = (0..rows * streams).map(|i| 0.3 + 0.1 * (i as f32)).collect();
        let side: Vec<f32> = (0..rows * 2 * cols)
            .map(|i| round_bf16((((i * 13 + 3) % 31) as f32 - 15.0) * 0.0625))
            .collect();
        let kp = &fwd_k.module.kernels[0].params;
        let res = run_ptx_grid(
            &fwd_k.ptx_text,
            [rows as u32, 1],
            fwd_k.threads_per_block,
            fwd_k.smem_bytes,
            &[
                (kp[0].name.as_str(), ParamVal::Buf(0)),
                (kp[1].name.as_str(), ParamVal::Buf(1)),
                (kp[2].name.as_str(), ParamVal::Buf(2)),
                (kp[3].name.as_str(), ParamVal::Buf(3)),
                (kp[4].name.as_str(), ParamVal::Buf(4)),
                (kp[5].name.as_str(), ParamVal::U32(rows as u32)),
                (kp[6].name.as_str(), ParamVal::U32(cols as u32)),
                (kp[7].name.as_str(), ParamVal::U32(1e-6f32.to_bits())),
            ],
            vec![
                f32_bytes(&pre),
                bf16_bytes(&side),
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * 4],
            ],
        );
        let got_read = read_bf16s(&res.buffers[3]);
        for r in 0..rows {
            for c in 0..cols {
                let (part0, part1) = (side[r * 2 * cols + c], side[r * 2 * cols + cols + c]);
                let exp = round_bf16(pre[r * 2] * part1 + pre[r * 2 + 1] * part0);
                assert!(
                    (got_read[r * cols + c] - exp).abs() <= 2e-2,
                    "parts-anchored read[{r},{c}]: got {} exp {exp}",
                    got_read[r * cols + c]
                );
            }
        }
    }

    #[test]
    fn formed_fp8_output_rounds_through_shared_hook_emitter_in_fwd_and_bwd() {
        // S=1, pre=1, F32 EACH input 1.0625 -> F8E4M3 output, io_dtype=f32:
        // E4M3 rounds 1.0625 (1 + 1/16, halfway between 1.0 and 1.125) to nearest-even = 1.0,
        // so both forward `read` and backward `dpre` must use 1.0 rather than raw 1.0625.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let mut b = Builder::new(0);
        let x = b.side(Dtype::F32, Index::ELEMENT).unwrap();
        b.output(x, Dtype::F8E4M3).unwrap();
        let formed = b.finish().unwrap();

        let base_spec = MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm90a,
            io_dtype: ReductionIoDType::F32,
            streams: 1,
            has_weight: false,
            weight_offset: false,
            after_cast: false,
            backward: false,
            has_read_cotangent: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 4,
        };
        let fwd_k = emit_mhc_collapsed_norm_ptx_hooked(
            base_spec,
            CollapsedHooks { formed: Some(&formed), cotangent: None, epilogue: None },
            facts,
        )
        .unwrap();
        let kp = &fwd_k.module.kernels[0].params;
        let fwd_res = run_ptx_grid(
            &fwd_k.ptx_text,
            [1, 1],
            fwd_k.threads_per_block,
            fwd_k.smem_bytes,
            &[
                (kp[0].name.as_str(), ParamVal::Buf(0)),
                (kp[1].name.as_str(), ParamVal::Buf(1)),
                (kp[2].name.as_str(), ParamVal::Buf(2)),
                (kp[3].name.as_str(), ParamVal::Buf(3)),
                (kp[4].name.as_str(), ParamVal::Buf(4)),
                (kp[5].name.as_str(), ParamVal::U32(1)),
                (kp[6].name.as_str(), ParamVal::U32(4)),
                (kp[7].name.as_str(), ParamVal::U32(0.0f32.to_bits())),
            ],
            vec![
                f32_bytes(&[1.0]),
                f32_bytes(&[1.0625; 4]),
                vec![0u8; 16],
                vec![0u8; 16],
                vec![0u8; 4],
            ],
        );
        let got_read = read_f32s(&fwd_res.buffers[3]);
        assert_eq!(got_read, vec![1.0; 4], "formed F8E4M3 output must round 1.0625 -> 1.0");

        let bwd_spec = MhcCollapsedNormSpec { backward: true, ..base_spec };
        let bwd_k = emit_mhc_collapsed_norm_ptx_hooked(
            bwd_spec,
            CollapsedHooks { formed: Some(&formed), cotangent: None, epilogue: None },
            facts,
        )
        .unwrap();
        let bwd_res = run_ptx_grid(
            &bwd_k.ptx_text,
            [1, 1],
            bwd_k.threads_per_block,
            bwd_k.smem_bytes,
            &[
                ("p_pre", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_msq", ParamVal::Buf(2)),
                ("p_dread", ParamVal::Buf(3)),
                ("p_hook_a0", ParamVal::Buf(4)),
                ("p_dpre", ParamVal::Buf(5)),
                ("p_dstreams", ParamVal::Buf(6)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(4)),
            ],
            vec![
                f32_bytes(&[1.0]),
                f32_bytes(&[0.0; 4]),
                f32_bytes(&[1.0]),
                f32_bytes(&[1.0; 4]),
                f32_bytes(&[1.0625; 4]),
                vec![0u8; 4],
                vec![0u8; 16],
            ],
        );
        // With dy=0 and dread=1.0 across 4 cols, dpre = sum(rounded_stream * 1.0) = 4.0 (not 4.25).
        let got_dpre = read_f32s(&bwd_res.buffers[5]);
        assert_eq!(got_dpre, vec![4.0], "bwd dpre must use E4M3-rounded 1.0 stream");

        // Targets without FP8 support reject FP8 formed outputs at admission.
        let sm80_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        assert!(
            emit_mhc_collapsed_norm_ptx_hooked(
                MhcCollapsedNormSpec { target_sm: TargetSm::Sm80, ..base_spec },
                CollapsedHooks { formed: Some(&formed), cotangent: None, epilogue: None },
                sm80_facts,
            )
            .is_err()
        );

        // Row cotangents always supply widened f32 lanes, so U32-lane (`u0`) programs are rejected.
        let mut ub = Builder::with_lanes(&[crate::codegen::hooks::Kind::U32]).unwrap();
        let u0 = ub.lane(0).unwrap();
        let f = ub.convert(crate::codegen::hooks::Convert::ToF32, u0).unwrap();
        ub.output(f, Dtype::Bf16).unwrap();
        let u32_cot = ub.finish().unwrap();
        let rms_spec = RowNormSpec {
            target_sm: TargetSm::Sm90a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: false,
            has_bias: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 16,
        };
        assert!(emit_row_norm_bwd_ptx_hooked(rms_spec, Some(&u32_cot), facts).is_err());
    }
}
