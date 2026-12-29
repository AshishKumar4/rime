//! Stage 5.2 in-process XLA:GPU bridge for lightning indexer scores (`rime.indexer_scores`):
//! `rime_ptx::codegen::attention::indexer`, `#![forbid(unsafe_code)]`.
//!
//! Computes `scale * sum_{h=0..H-1} relu(query[:, :, h] @ keys^T)` `[B, S, chunk]` in FP32 from
//! 16-bit (`bf16`/`f16`) `query [B, S, H, D]` and either dense `keys [B, T, D]` (`paged = false`)
//! or paged `pool [P, page_size, D]` + `table [B, max_pages]` (`paged = true`), with optional
//! `live [B]` (`has_live`) and `offset [1]` or `[B]` (`has_offset`) S32/U32 operands.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::indexer::{
    IndexerBackend, IndexerIntKind, IndexerOffset, IndexerPages, IndexerScoresSpec,
    IndexerSelectedLayout, emit_indexer_scores_ptx_for_selection, plan_indexer_scores_with_selection,
};
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::ir::MmaDType;

use crate::compile::CompiledKernel;
use crate::plan::PlanResult;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, check_compile_target, check_plan_target, device_facts, emission_failure, emit_reason,
    finalize_stage4_compile, finalize_stage4_plan_abi, positive_u32_dim,
};
use crate::wire::{CompileKernelRequest, Dtype, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

pub use crate::schema::COMPOSITE_INDEXER_SCORES;

/// Binary magic header for encoded Stage 4 indexer-scores plans (`"RXI4"`).
pub const MAGIC_STAGE4_INDEXER_PLAN: &[u8; 4] = b"RXI4";

/// Planned `rime.indexer_scores` launch carried in `backend_config` from plan to compile,
/// including the ranked layout choice so compilation emits directly without re-pricing candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerPlan {
    pub spec: IndexerScoresSpec,
    pub selection: IndexerSelectedLayout,
    scale_bits: u32,
    max_smem_bytes: u32,
    sm_count: u32,
}

struct ParsedIndexerRequest {
    spec: IndexerScoresSpec,
    scale_bits: u32,
    max_smem_bytes: u32,
    sm_count: u32,
}

impl IndexerPlan {
    fn encode(&self) -> Vec<u8> {
        let s = self.spec;
        let sel = self.selection;
        let kind_byte = |k: Option<IndexerIntKind>| match k {
            None => 0u8,
            Some(IndexerIntKind::S32) => 1u8,
            Some(IndexerIntKind::U32) => 2u8,
        };
        let offset_byte = match s.offset {
            None => 0u8,
            Some(IndexerOffset { kind: IndexerIntKind::S32, per_row: false }) => 1u8,
            Some(IndexerOffset { kind: IndexerIntKind::U32, per_row: false }) => 2u8,
            Some(IndexerOffset { kind: IndexerIntKind::S32, per_row: true }) => 3u8,
            Some(IndexerOffset { kind: IndexerIntKind::U32, per_row: true }) => 4u8,
        };
        let backend_byte = match sel.backend {
            IndexerBackend::MmaSync => 0u8,
            IndexerBackend::HopperWgmma => 1u8,
            IndexerBackend::BlackwellTcgen05 => 2u8,
        };
        let mut out = Vec::with_capacity(88);
        out.extend_from_slice(MAGIC_STAGE4_INDEXER_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&s.target_sm.as_u16().to_le_bytes());
        out.push(u8::from(s.dtype == MmaDType::F16));
        out.push(kind_byte(s.paged.map(|p| p.table_kind)));
        out.push(kind_byte(s.live));
        out.push(offset_byte);
        out.push(u8::from(s.uses_pdl));
        out.push(backend_byte);
        out.push(u8::from(sel.k_resident));
        let (num_pages, page_size, max_pages, per, size) =
            s.paged.map_or((0, 0, 0, 0, 0), |p| (p.num_pages, p.page_size, p.max_pages, p.per, p.size));
        for v in [
            s.rows,
            s.queries,
            s.heads,
            s.width,
            s.total_keys,
            s.chunk,
            num_pages,
            page_size,
            max_pages,
            per,
            size,
            sel.block_m,
            sel.block_k,
            sel.k_chunk,
            self.scale_bits,
            self.max_smem_bytes,
            self.sm_count,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_INDEXER_PLAN, "Stage4IndexerPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm =
            TargetSm::from_u16(sm_code).ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let dtype = if cur.read_bool()? { MmaDType::F16 } else { MmaDType::Bf16 };
        let decode_kind = |tag: u8, what: &str| match tag {
            0 => Ok(None),
            1 => Ok(Some(IndexerIntKind::S32)),
            2 => Ok(Some(IndexerIntKind::U32)),
            other => Err(XlaError::Wire(format!("unknown Stage4IndexerPlan {what} kind {other}"))),
        };
        let table_kind = decode_kind(cur.read_u8()?, "table")?;
        let live = decode_kind(cur.read_u8()?, "live")?;
        let offset = match cur.read_u8()? {
            0 => None,
            1 => Some(IndexerOffset::broadcast(IndexerIntKind::S32)),
            2 => Some(IndexerOffset::broadcast(IndexerIntKind::U32)),
            3 => Some(IndexerOffset::per_row(IndexerIntKind::S32)),
            4 => Some(IndexerOffset::per_row(IndexerIntKind::U32)),
            other => return Err(XlaError::Wire(format!("unknown Stage4IndexerPlan offset kind {other}"))),
        };
        let uses_pdl = cur.read_bool()?;
        let backend = match cur.read_u8()? {
            0 => IndexerBackend::MmaSync,
            1 => IndexerBackend::HopperWgmma,
            2 => IndexerBackend::BlackwellTcgen05,
            other => return Err(XlaError::Wire(format!("unknown Stage4IndexerPlan backend {other}"))),
        };
        let k_resident = cur.read_bool()?;
        let mut d = [0u32; 17];
        for slot in &mut d {
            *slot = cur.read_u32()?;
        }
        if cur.remaining() != 0 {
            return Err(XlaError::Wire("trailing bytes after Stage4IndexerPlan".into()));
        }
        let [
            rows,
            queries,
            heads,
            width,
            total_keys,
            chunk,
            num_pages,
            page_size,
            max_pages,
            per,
            size,
            block_m,
            block_k,
            k_chunk,
            scale_bits,
            max_smem_bytes,
            sm_count,
        ] = d;
        let paged = if let Some(table_kind) = table_kind {
            Some(IndexerPages { num_pages, page_size, max_pages, per, size, table_kind })
        } else if num_pages != 0 || page_size != 0 || max_pages != 0 || per != 0 || size != 0 {
            return Err(XlaError::Wire("dense Stage4IndexerPlan carries non-zero paging dims".into()));
        } else {
            None
        };
        Ok(Self {
            spec: IndexerScoresSpec::new(
                target_sm,
                dtype,
                (rows, queries, heads, width),
                (total_keys, chunk),
                paged,
                (live, offset, uses_pdl),
            ),
            selection: IndexerSelectedLayout { backend, block_m, block_k, k_chunk, k_resident },
            scale_bits,
            max_smem_bytes,
            sm_count,
        })
    }
}

fn narrow_mma_dtype(dtype: Dtype) -> Option<MmaDType> {
    match dtype {
        Dtype::Bf16 => Some(MmaDType::Bf16),
        Dtype::F16 => Some(MmaDType::F16),
        _ => None,
    }
}

fn int_kind(dtype: Dtype) -> Option<IndexerIntKind> {
    match dtype {
        Dtype::S32 => Some(IndexerIntKind::S32),
        Dtype::U32 => Some(IndexerIntKind::U32),
        _ => None,
    }
}

fn parse_indexer_request(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
) -> Result<Result<ParsedIndexerRequest, String>, XlaError> {
    let name = COMPOSITE_INDEXER_SCORES;
    let mut attrs = AttrMap::build(name, &req.attrs)?;
    let scale_f64 = attrs.take_req_f64("scale")?;
    let paged = attrs.take_bool("paged", false)?;
    let (per_attr, size_attr) = if paged {
        (attrs.take_u32("per", 0)?, attrs.take_u32("size", 0)?)
    } else {
        (0, 0)
    };
    let has_live = attrs.take_bool("has_live", false)?;
    let has_offset = attrs.take_bool("has_offset", false)?;
    let total_keys_attr = attrs.take_u32("total_keys", 0)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let scale_f32 = scale_f64 as f32;
    if !scale_f32.is_finite() {
        return Ok(Err(format!("{name}: scale {scale_f64} is not finite in f32")));
    }
    let expected_ops = 2 + usize::from(paged) + usize::from(has_live) + usize::from(has_offset);
    if req.operands.len() != expected_ops {
        return Ok(Err(format!("{name}: expected {expected_ops} operands, got {}", req.operands.len())));
    }
    let q = &req.operands[0];
    let k = &req.operands[1];
    let Some(dtype) = narrow_mma_dtype(q.dtype) else {
        return Ok(Err(format!("{name}: query dtype {:?} is not bf16/f16", q.dtype)));
    };
    if k.dtype != q.dtype {
        return Ok(Err(format!("{name}: keys dtype {:?} != query dtype {:?}", k.dtype, q.dtype)));
    }
    if q.dims.len() != 4 || k.dims.len() != 3 {
        return Ok(Err(format!("{name}: query must be [B, S, H, D] and keys/pool rank 3")));
    }
    let (Ok(rows), Ok(queries), Ok(heads), Ok(width)) = (
        positive_u32_dim(q.dims[0], "rows"),
        positive_u32_dim(q.dims[1], "queries"),
        positive_u32_dim(q.dims[2], "heads"),
        positive_u32_dim(q.dims[3], "width"),
    ) else {
        return Ok(Err(format!("{name}: query dims exceed u32 or are zero")));
    };
    if k.dims[2] != u64::from(width) {
        return Ok(Err(format!("{name}: keys width {} != query width {width}", k.dims[2])));
    }
    let mut op_idx = 2usize;
    let (paged_spec, total_keys) = if paged {
        if per_attr == 0 || size_attr == 0 {
            return Ok(Err(format!("{name}: paged=true requires positive per and size attrs")));
        }
        let tbl = &req.operands[op_idx];
        op_idx += 1;
        let Some(table_kind) = int_kind(tbl.dtype) else {
            return Ok(Err(format!("{name}: paged table must be [B, max_pages] s32/u32")));
        };
        if tbl.dims.len() != 2 || tbl.dims[0] != u64::from(rows) {
            return Ok(Err(format!("{name}: paged table must be [B, max_pages] s32/u32")));
        }
        let (Ok(num_pages), Ok(page_size), Ok(max_pages)) = (
            positive_u32_dim(k.dims[0], "num_pages"),
            positive_u32_dim(k.dims[1], "page_size"),
            positive_u32_dim(tbl.dims[1], "max_pages"),
        ) else {
            return Ok(Err(format!("{name}: paging dims exceed u32 or are zero")));
        };
        if size_attr.div_ceil(per_attr) > page_size {
            return Ok(Err(format!(
                "{name}: pool entries/page {page_size} < ceil(size={size_attr} / per={per_attr})"
            )));
        }
        let capacity = u64::from(max_pages).saturating_mul(u64::from(size_attr)) / u64::from(per_attr);
        if capacity == 0 {
            return Ok(Err(format!("{name}: paged capacity max_pages*size/per is zero")));
        }
        let total = if total_keys_attr == 0 {
            match u32::try_from(capacity) {
                Ok(v) => v,
                Err(_) => return Ok(Err(format!("{name}: paged capacity {capacity} exceeds u32"))),
            }
        } else if u64::from(total_keys_attr) <= capacity {
            total_keys_attr
        } else {
            return Ok(Err(format!("{name}: total_keys {total_keys_attr} exceeds paged capacity {capacity}")));
        };
        (Some(IndexerPages { num_pages, page_size, max_pages, per: per_attr, size: size_attr, table_kind }), total)
    } else {
        if k.dims[0] != u64::from(rows) {
            return Ok(Err(format!("{name}: keys batch {} != query batch {rows}", k.dims[0])));
        }
        let Ok(t_dim) = positive_u32_dim(k.dims[1], "total_keys") else {
            return Ok(Err(format!("{name}: keys length exceeds u32 or is zero")));
        };
        if total_keys_attr != 0 && total_keys_attr != t_dim {
            return Ok(Err(format!("{name}: dense total_keys {total_keys_attr} != keys length {t_dim}")));
        }
        (None, t_dim)
    };
    let live = if has_live {
        let lv = &req.operands[op_idx];
        op_idx += 1;
        let Some(kind) = int_kind(lv.dtype) else {
            return Ok(Err(format!("{name}: live must be [B] s32/u32")));
        };
        if lv.dims.as_slice() != [u64::from(rows)] {
            return Ok(Err(format!("{name}: live must be [B] s32/u32")));
        }
        Some(kind)
    } else {
        None
    };
    let offset = if has_offset {
        let off = &req.operands[op_idx];
        let Some(kind) = int_kind(off.dtype) else {
            return Ok(Err(format!("{name}: offset must be [1] or [{rows}] s32/u32")));
        };
        match off.dims.as_slice() {
            [1] => Some(IndexerOffset::broadcast(kind)),
            [n] if *n == u64::from(rows) => Some(IndexerOffset::per_row(kind)),
            _ => return Ok(Err(format!("{name}: offset must be [1] or [{rows}] s32/u32"))),
        }
    } else {
        None
    };
    let chunk = if results_optional && req.results.is_empty() {
        total_keys
    } else if req.results.len() == 1
        && req.results[0].dtype == Dtype::F32
        && req.results[0].dims.len() == 3
        && req.results[0].dims[0] == u64::from(rows)
        && req.results[0].dims[1] == u64::from(queries)
    {
        match positive_u32_dim(req.results[0].dims[2], "chunk") {
            Ok(c) => c,
            Err(_) => return Ok(Err(format!("{name}: result chunk dim exceeds u32 or is zero"))),
        }
    } else {
        return Ok(Err(format!("{name}: expected one f32 [B, S, chunk] result")));
    };
    Ok(Ok(ParsedIndexerRequest {
        spec: IndexerScoresSpec::new(
            target_sm,
            dtype,
            (rows, queries, heads, width),
            (total_keys, chunk),
            paged_spec,
            (live, offset, uses_pdl),
        ),
        scale_bits: scale_f32.to_bits(),
        max_smem_bytes: req.target.smem_per_block_optin,
        sm_count: req.target.sm_count,
    }))
}

/// Plans one `rime.indexer_scores` request without emitting PTX.
pub(crate) fn plan_stage4_indexer_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(format!("{COMPOSITE_INDEXER_SCORES} aliases no operand")));
    }
    let parsed = match parse_indexer_request(req, target_sm, results_optional)? {
        Ok(parsed) => parsed,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let facts = match device_facts(target_sm, parsed.max_smem_bytes, parsed.sm_count) {
        Ok(facts) => facts,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let sel = match plan_indexer_scores_with_selection(parsed.spec, facts) {
        Ok(res) => res,
        Err(reason) => return Ok(PlanResult::declined(format!("Stage 4 {COMPOSITE_INDEXER_SCORES} rejected: {reason:?}"))),
    };
    let plan = IndexerPlan {
        spec: parsed.spec,
        selection: sel.selection,
        scale_bits: parsed.scale_bits,
        max_smem_bytes: parsed.max_smem_bytes,
        sm_count: parsed.sm_count,
    };
    Ok(finalize_stage4_plan_abi(
        req,
        target_sm,
        &sel.planned.formal_abi,
        sel.planned.isa_plan.ptx_version,
        Vec::new(),
        &[plan.scale_bits],
        plan.encode(),
        b"rime.xla.plan.stage4_indexer.v1",
        COMPOSITE_INDEXER_SCORES,
        results_optional,
    )?
    .with_seconds(sel.seconds))
}

/// Compiles a planned `rime.indexer_scores` custom call directly from its carried layout selection.
pub fn compile_stage4_indexer_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let plan = IndexerPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.spec.target_sm, COMPOSITE_INDEXER_SCORES)?;
    let facts = device_facts(target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(|reason| emission_failure(COMPOSITE_INDEXER_SCORES, EmitError::Internal(reason)))?;
    let emitted = emit_indexer_scores_ptx_for_selection(plan.spec, facts, plan.selection)
        .map_err(|err| emission_failure(COMPOSITE_INDEXER_SCORES, emit_reason(err)))?;
    finalize_stage4_compile(req, target_sm, emitted, &[plan.scale_bits], plan.spec.uses_pdl, COMPOSITE_INDEXER_SCORES)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::{PlanOutcome, plan_region, plan_region_standalone_with_output_dims};
    use crate::wire::{AttrValue, DeviceTarget, TensorDesc};

    fn td(dtype: Dtype, dims: &[u64]) -> TensorDesc {
        TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
    }

    fn with_layouts(req: &RegionPlanRequest, plan: &crate::wire::RegionPlanResponse) -> CompileKernelRequest {
        let apply = |ts: &[TensorDesc], ls: &[Vec<u32>]| {
            ts.iter().zip(ls).map(|(t, l)| TensorDesc { minor_to_major: l.clone(), ..t.clone() }).collect()
        };
        CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: req.target,
            operands: apply(&req.operands, &plan.operand_layouts),
            results: apply(&req.results, &plan.result_layouts),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        }
    }

    #[test]
    fn stage4_indexer_scores_plans_roundtrips_compiles_and_declines_invalid() {
        let dev = DeviceTarget::B300;
        // 1. Dense BF16 prefill with live + offset + sliced chunk (< T).
        let dense_req = RegionPlanRequest {
            composite_name: COMPOSITE_INDEXER_SCORES.into(),
            composite_version: 1,
            target: dev,
            operands: vec![
                td(Dtype::Bf16, &[2, 64, 8, 64]),
                td(Dtype::Bf16, &[2, 256, 64]),
                td(Dtype::S32, &[2]),
                td(Dtype::S32, &[1]),
            ],
            results: vec![td(Dtype::F32, &[2, 64, 192])],
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.125)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("has_offset".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(dense_plan) = plan_region(&dense_req).unwrap() else {
            panic!("dense indexer_scores must be accepted");
        };
        let dense_dec = IndexerPlan::decode(&dense_plan.backend_config).unwrap();
        assert_eq!(dense_dec.encode(), dense_plan.backend_config);
        assert!(dense_dec.selection.k_resident);
        let dense_compiled = compile_kernel(&with_layouts(&dense_req, &dense_plan)).unwrap();
        assert_eq!(dense_compiled.launches.len(), 1);
        assert_eq!(
            dense_compiled.launches[0].grid_dims,
            [192u32.div_ceil(dense_dec.selection.block_k), 64u32.div_ceil(dense_dec.selection.block_m), 2]
        );
        // Carried selection drives emission directly without re-ranking: substituting an alternate
        // valid layout (`BlackwellTcgen05` 64x64 or `MmaSync` 32x64) emits that exact selection's grid
        // and block size, while an illegal target backend is rejected.
        let mut alt_dec = dense_dec;
        let want_alt = if dense_dec.selection.backend == IndexerBackend::BlackwellTcgen05 {
            IndexerSelectedLayout { backend: IndexerBackend::MmaSync, block_m: 32, block_k: 64, k_chunk: 64, k_resident: true }
        } else {
            IndexerSelectedLayout { backend: IndexerBackend::BlackwellTcgen05, block_m: 64, block_k: 64, k_chunk: 64, k_resident: true }
        };
        alt_dec.selection = want_alt;
        let mut alt_compile = with_layouts(&dense_req, &dense_plan);
        alt_compile.backend_config = alt_dec.encode();
        let alt_compiled = compile_kernel(&alt_compile).unwrap();
        assert_eq!(
            alt_compiled.launches[0].grid_dims,
            [192u32.div_ceil(want_alt.block_k), 64u32.div_ceil(want_alt.block_m), 2]
        );
        assert_ne!(
            alt_compiled.launches[0].tma_descriptors.is_empty(),
            dense_compiled.launches[0].tma_descriptors.is_empty(),
            "alternate carried backend must compile directly instead of re-ranking to the original backend"
        );
        // Reject malformed wire selections without panicking: zero dims, off-ladder tiles, and wrong target backend.
        for bad_sel in [
            IndexerSelectedLayout { block_m: 0, ..alt_dec.selection },
            IndexerSelectedLayout { block_k: 0, ..alt_dec.selection },
            IndexerSelectedLayout { k_chunk: 0, ..alt_dec.selection },
            IndexerSelectedLayout { backend: IndexerBackend::MmaSync, block_m: 24, block_k: 64, k_chunk: 64, k_resident: true },
            IndexerSelectedLayout { backend: IndexerBackend::MmaSync, block_m: 16, block_k: 32, k_chunk: 64, k_resident: true },
            IndexerSelectedLayout { backend: IndexerBackend::BlackwellTcgen05, block_m: 128, block_k: 64, k_chunk: 64, k_resident: true },
            IndexerSelectedLayout { backend: IndexerBackend::HopperWgmma, block_m: 64, block_k: 64, k_chunk: 64, k_resident: true },
        ] {
            alt_dec.selection = bad_sel;
            alt_compile.backend_config = alt_dec.encode();
            assert!(compile_kernel(&alt_compile).is_err(), "malformed selection {bad_sel:?} must fail");
        }

        // 2. Paged F16 single-token decode (head-packed) with boundary-split `per=6, size=32` (`ceil(32/6)=6` entries/page,
        // `count = 8*32/6 = 42` default total_keys) + live + unaligned D=20.
        let paged_req = RegionPlanRequest {
            composite_name: COMPOSITE_INDEXER_SCORES.into(),
            composite_version: 1,
            target: dev,
            operands: vec![
                td(Dtype::F16, &[4, 1, 8, 20]),
                td(Dtype::F16, &[32, 6, 20]),
                td(Dtype::S32, &[4, 8]),
                td(Dtype::S32, &[4]),
            ],
            results: vec![td(Dtype::F32, &[4, 1, 40])],
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.25)),
                ("paged".into(), AttrValue::Bool(true)),
                ("per".into(), AttrValue::I64(6)),
                ("size".into(), AttrValue::I64(32)),
                ("has_live".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(paged_plan) = plan_region(&paged_req).unwrap() else {
            panic!("paged decode indexer_scores must be accepted");
        };
        let paged_dec = IndexerPlan::decode(&paged_plan.backend_config).unwrap();
        assert_eq!(paged_dec.encode(), paged_plan.backend_config);
        assert_eq!(paged_dec.spec.total_keys, 42);
        assert_eq!(paged_dec.spec.paged.map(|p| (p.per, p.size)), Some((6, 32)));
        let paged_compiled = compile_kernel(&with_layouts(&paged_req, &paged_plan)).unwrap();
        assert_eq!(paged_compiled.launches.len(), 1);
        assert_eq!(paged_compiled.launches[0].grid_dims, [1, 1, 4]);
        // Packed-head decode (`S=1, H=8`) must reject non-16 MmaSync tiles and non-MmaSync backends.
        for bad_packed in [
            IndexerSelectedLayout { backend: IndexerBackend::MmaSync, block_m: 32, block_k: 64, k_chunk: 32, k_resident: true },
            IndexerSelectedLayout { backend: IndexerBackend::BlackwellTcgen05, block_m: 64, block_k: 64, k_chunk: 32, k_resident: true },
        ] {
            let mut bad_pg = paged_dec;
            bad_pg.selection = bad_packed;
            let mut bad_req = with_layouts(&paged_req, &paged_plan);
            bad_req.backend_config = bad_pg.encode();
            assert!(compile_kernel(&bad_req).is_err(), "packed decode selection {bad_packed:?} must fail");
        }

        // 3. Low-SMEM L4 (`101,376 B`) D=256 S=64 H=2 and large-batch B=65,536 + U32 live/offset roundtrip.
        let l4 = DeviceTarget {
            sm_major: 8,
            sm_minor: 9,
            arch_suffix: crate::wire::ArchSuffix::Base,
            sm_count: 58,
            clock_mhz: 2040,
            smem_per_block_optin: 101_376,
            l2_bytes: 48 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: 5,
        };
        let l4_req = RegionPlanRequest {
            composite_name: COMPOSITE_INDEXER_SCORES.into(),
            composite_version: 1,
            target: l4,
            operands: vec![td(Dtype::Bf16, &[1, 64, 2, 256]), td(Dtype::Bf16, &[1, 64, 256])],
            results: vec![td(Dtype::F32, &[1, 64, 64])],
            attrs: vec![("scale".into(), AttrValue::F64(0.125))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(l4_plan) = plan_region(&l4_req).unwrap() else {
            panic!("L4 101376 B D=256 S=64 H=2 must be accepted");
        };
        let l4_compiled = compile_kernel(&with_layouts(&l4_req, &l4_plan)).unwrap();
        assert!(l4_compiled.launches[0].shared_memory_bytes <= 101_376);

        let big_req = RegionPlanRequest {
            composite_name: COMPOSITE_INDEXER_SCORES.into(),
            composite_version: 1,
            target: dev,
            operands: vec![
                td(Dtype::Bf16, &[65_536, 1, 1, 16]),
                td(Dtype::Bf16, &[65_536, 1, 16]),
                td(Dtype::U32, &[65_536]),
                td(Dtype::U32, &[1]),
            ],
            results: vec![td(Dtype::F32, &[65_536, 1, 1])],
            attrs: vec![
                ("scale".into(), AttrValue::F64(1.0)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("has_offset".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(big_plan) = plan_region(&big_req).unwrap() else {
            panic!("B=65536 U32 live/offset must be accepted");
        };
        let big_dec = IndexerPlan::decode(&big_plan.backend_config).unwrap();
        assert_eq!(big_dec.spec.live, Some(IndexerIntKind::U32));
        assert_eq!(big_dec.spec.offset, Some(IndexerOffset::broadcast(IndexerIntKind::U32)));
        let big_compiled = compile_kernel(&with_layouts(&big_req, &big_plan)).unwrap();
        assert_eq!(big_compiled.launches[0].grid_dims, [65_536, 1, 1]);

        // 3b. Per-row `[B]` S32/U32 offsets on dense and paged calls under existing `has_offset=true`,
        // plus hardware cost-model `plan_seconds()` monotonicity across pass chunk widths.
        let dense_row_off = RegionPlanRequest {
            operands: vec![
                td(Dtype::Bf16, &[2, 64, 8, 64]),
                td(Dtype::Bf16, &[2, 256, 64]),
                td(Dtype::S32, &[2]),
                td(Dtype::S32, &[2]),
            ],
            ..dense_req.clone()
        };
        let dense_row_res = plan_region_standalone_with_output_dims(&dense_row_off).unwrap();
        let dense_row_secs = dense_row_res.plan_seconds().unwrap().expect("admitted indexer_scores must quote seconds");
        assert!(dense_row_secs.is_finite() && dense_row_secs > 0.0);
        let PlanOutcome::Accepted(dense_row_plan) = dense_row_res.outcome else {
            panic!("dense per-row offset indexer_scores must be accepted");
        };
        let dense_row_dec = IndexerPlan::decode(&dense_row_plan.backend_config).unwrap();
        assert_eq!(dense_row_dec.encode(), dense_row_plan.backend_config);
        assert_eq!(dense_row_dec.spec.offset, Some(IndexerOffset::per_row(IndexerIntKind::S32)));
        assert_eq!(compile_kernel(&with_layouts(&dense_row_off, &dense_row_plan)).unwrap().launches.len(), 1);

        let wide_chunk = RegionPlanRequest {
            operands: vec![
                td(Dtype::Bf16, &[2, 2048, 8, 64]),
                td(Dtype::Bf16, &[2, 4096, 64]),
                td(Dtype::S32, &[2]),
                td(Dtype::S32, &[2]),
            ],
            results: vec![td(Dtype::F32, &[2, 2048, 4096])],
            ..dense_row_off.clone()
        };
        let narrow_chunk = RegionPlanRequest {
            results: vec![td(Dtype::F32, &[2, 2048, 512])],
            ..wide_chunk.clone()
        };
        let wide_secs = plan_region_standalone_with_output_dims(&wide_chunk).unwrap().plan_seconds().unwrap().unwrap();
        let narrow_secs = plan_region_standalone_with_output_dims(&narrow_chunk).unwrap().plan_seconds().unwrap().unwrap();
        assert!(wide_secs > narrow_secs, "wider chunk ({wide_secs}) must price higher than narrower ({narrow_secs})");

        let paged_row_off = RegionPlanRequest {
            operands: vec![
                td(Dtype::Bf16, &[4, 1, 8, 64]),
                td(Dtype::Bf16, &[32, 6, 64]),
                td(Dtype::U32, &[4, 8]),
                td(Dtype::U32, &[4]),
                td(Dtype::U32, &[4]),
            ],
            results: vec![td(Dtype::F32, &[4, 1, 40])],
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.25)),
                ("paged".into(), AttrValue::Bool(true)),
                ("per".into(), AttrValue::I64(6)),
                ("size".into(), AttrValue::I64(32)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("has_offset".into(), AttrValue::Bool(true)),
            ],
            ..paged_req.clone()
        };
        let paged_row_res = plan_region_standalone_with_output_dims(&paged_row_off).unwrap();
        assert!(paged_row_res.plan_seconds().unwrap().is_some_and(|s| s.is_finite() && s > 0.0));
        let PlanOutcome::Accepted(paged_row_plan) = paged_row_res.outcome else {
            panic!("paged per-row offset indexer_scores must be accepted");
        };
        let paged_row_dec = IndexerPlan::decode(&paged_row_plan.backend_config).unwrap();
        assert_eq!(paged_row_dec.encode(), paged_row_plan.backend_config);
        assert_eq!(paged_row_dec.spec.offset, Some(IndexerOffset::per_row(IndexerIntKind::U32)));
        assert_eq!(compile_kernel(&with_layouts(&paged_row_off, &paged_row_plan)).unwrap().launches.len(), 1);

        for bad_dims in [&[3u64][..], &[4, 1]] {
            let mut bad_off = paged_row_off.clone();
            bad_off.operands[4] = td(Dtype::U32, bad_dims);
            let declined = plan_region_standalone_with_output_dims(&bad_off).unwrap();
            assert!(matches!(declined.outcome, PlanOutcome::Declined(_)));
            assert_eq!(declined.plan_seconds().unwrap(), None);
        }

        // 4. Invalid contracts decline cleanly: FP32 input, mismatched dtypes, missing/invalid per/size, total_keys > capacity.
        let fp32_req = RegionPlanRequest {
            operands: vec![td(Dtype::F32, &[2, 64, 8, 64]), td(Dtype::F32, &[2, 256, 64]), td(Dtype::S32, &[2]), td(Dtype::S32, &[1])],
            ..dense_req.clone()
        };
        let mismatch_req = RegionPlanRequest {
            operands: vec![td(Dtype::Bf16, &[2, 64, 8, 64]), td(Dtype::F16, &[2, 256, 64]), td(Dtype::S32, &[2]), td(Dtype::S32, &[1])],
            ..dense_req.clone()
        };
        let dense_with_per = RegionPlanRequest {
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.125)),
                ("per".into(), AttrValue::I64(2)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("has_offset".into(), AttrValue::Bool(true)),
            ],
            ..dense_req.clone()
        };
        let dense_with_zero_per = RegionPlanRequest {
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.125)),
                ("per".into(), AttrValue::I64(0)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("has_offset".into(), AttrValue::Bool(true)),
            ],
            ..dense_req.clone()
        };
        let dense_with_zero_size = RegionPlanRequest {
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.125)),
                ("size".into(), AttrValue::I64(0)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("has_offset".into(), AttrValue::Bool(true)),
            ],
            ..dense_req
        };
        let missing_per_size = RegionPlanRequest {
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.25)),
                ("paged".into(), AttrValue::Bool(true)),
                ("has_live".into(), AttrValue::Bool(true)),
            ],
            ..paged_req.clone()
        };
        let pool_too_small = RegionPlanRequest {
            operands: vec![
                td(Dtype::F16, &[4, 1, 8, 20]),
                td(Dtype::F16, &[32, 5, 20]),
                td(Dtype::S32, &[4, 8]),
                td(Dtype::S32, &[4]),
            ],
            ..paged_req.clone()
        };
        let overflow_total = RegionPlanRequest {
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.25)),
                ("paged".into(), AttrValue::Bool(true)),
                ("per".into(), AttrValue::I64(6)),
                ("size".into(), AttrValue::I64(32)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("total_keys".into(), AttrValue::I64(43)),
            ],
            ..paged_req
        };
        for bad in [
            fp32_req,
            mismatch_req,
            dense_with_per,
            dense_with_zero_per,
            dense_with_zero_size,
            missing_per_size,
            pool_too_small,
            overflow_total,
        ] {
            assert!(matches!(plan_region(&bad).unwrap(), PlanOutcome::Declined(_)));
        }
    }
}
