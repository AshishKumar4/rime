//! Stage 5.2 in-process XLA:GPU bridge for QSA's selection packed as bits (`rime.packed_bits`, row 20095):
//! `rime_ptx::codegen::attention::bits`, `#![forbid(unsafe_code)]`.
//!
//! `rime.packed_bits` takes `chosen [B, Q, T]` U8 (not 0 where a query chose an entry), `entry [B, 32 W]` S32 (each
//! key's entry, outside `[0, T)` none), and optionally a query's own run of keys `own [B, Q, 2]` S32 and the ids of
//! the queries' and keys' documents `[B, Q]` and `[B, 32 W]` S32; it returns the words `[B, W, Q]` S32, bit `b` of
//! word `w` key `32 w + b`'s (Dew's `packed_bits`). What a call states is its operands' count: three with `own`,
//! four with the documents, five with both. Its one attribute, `uses_pdl`, is optional.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::bits::{PackedBitsSpec, emit_packed_bits_ptx_with_facts, plan_packed_bits_with_facts};

use crate::compile::CompiledKernel;
use crate::plan::PlanResult;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, check_compile_target, check_plan_target, device_facts, emission_failure, emit_reason,
    finalize_stage4_compile, finalize_stage4_plan_abi, positive_u32_dim,
};
use crate::wire::{CompileKernelRequest, Dtype, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

pub use crate::schema::COMPOSITE_PACKED_BITS;

/// Binary magic header for encoded Stage 4 bit-packing plans (`"RXB4"`).
pub const MAGIC_STAGE4_BITS_PLAN: &[u8; 4] = b"RXB4";

/// A planned packing, as its `backend_config` carries it from plan to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BitsPlan {
    spec: PackedBitsSpec,
    max_smem_bytes: u32,
    sm_count: u32,
}

impl BitsPlan {
    fn encode(&self) -> Vec<u8> {
        let spec = &self.spec;
        let mut out = Vec::with_capacity(40);
        out.extend_from_slice(MAGIC_STAGE4_BITS_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&spec.target_sm.as_u16().to_le_bytes());
        out.extend([u8::from(spec.own), u8::from(spec.documents), u8::from(spec.uses_pdl)]);
        for value in [spec.rows, spec.queries, spec.entries, spec.words, self.max_smem_bytes, self.sm_count] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_BITS_PLAN, "Stage4BitsPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm =
            TargetSm::from_u16(sm_code).ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let (own, documents, uses_pdl) = (cur.read_bool()?, cur.read_bool()?, cur.read_bool()?);
        let (rows, queries, entries, words) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
        let (max_smem_bytes, sm_count) = (cur.read_u32()?, cur.read_u32()?);
        if cur.remaining() != 0 {
            return Err(XlaError::Wire("trailing bytes after Stage4BitsPlan".into()));
        }
        let spec = PackedBitsSpec { target_sm, rows, queries, entries, words, own, documents, uses_pdl };
        Ok(Self { spec, max_smem_bytes, sm_count })
    }
}

/// The packing `req` asks for on `target_sm`, `Err` a reason to decline it: its spec from its operands' count, dtypes
/// and shapes. The kernel's ABI checks every operand's and result's shape (`finalize_stage4_plan_abi`).
fn build_bits_plan(req: &RegionPlanRequest, target_sm: TargetSm) -> Result<Result<BitsPlan, String>, XlaError> {
    let name = req.composite_name.as_str();
    let mut attrs = AttrMap::build(name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let (own, documents) = match req.operands.len() {
        2 => (false, false),
        3 => (true, false),
        4 => (false, true),
        5 => (true, true),
        n => return Ok(Err(format!("{name} takes 2 to 5 operands, not {n}"))),
    };
    let (chosen, entry) = (&req.operands[0], &req.operands[1]);
    if chosen.dtype != Dtype::U8 || req.operands[1..].iter().any(|operand| operand.dtype != Dtype::S32) {
        return Ok(Err(format!("{name}: chosen is U8 and every other operand S32")));
    }
    if chosen.dims.len() != 3 || entry.dims.len() != 2 {
        return Ok(Err(format!("{name}: chosen must be [B, Q, T] and entry [B, 32 W]")));
    }
    let (Ok(rows), Ok(queries), Ok(entries), Ok(keys)) = (
        positive_u32_dim(chosen.dims[0], "rows"),
        positive_u32_dim(chosen.dims[1], "queries"),
        positive_u32_dim(chosen.dims[2], "entries"),
        positive_u32_dim(entry.dims[1], "keys"),
    ) else {
        return Ok(Err(format!("{name}: dimensions exceed u32 or are zero")));
    };
    if !keys.is_multiple_of(32) {
        return Ok(Err(format!("{name}: {keys} keys fill no whole words of 32")));
    }
    let spec = PackedBitsSpec { target_sm, rows, queries, entries, words: keys / 32, own, documents, uses_pdl };
    let (max_smem_bytes, sm_count) = (req.target.smem_per_block_optin, req.target.sm_count);
    Ok(Ok(BitsPlan { spec, max_smem_bytes, sm_count }))
}

/// Plans one `rime.packed_bits` request; with `results_optional`, a request stating no results gets its results'
/// dims from the kernel's formal ABI.
pub(crate) fn plan_stage4_bits_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(format!("{} aliases no operand", req.composite_name)));
    }
    let plan = match build_bits_plan(req, target_sm)? {
        Ok(plan) => plan,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let facts = match device_facts(target_sm, plan.max_smem_bytes, plan.sm_count) {
        Ok(facts) => facts,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let planned = match plan_packed_bits_with_facts(plan.spec, facts) {
        Ok(planned) => planned,
        Err(reason) => return Ok(PlanResult::declined(format!("Stage 4 {COMPOSITE_PACKED_BITS} rejected: {reason:?}"))),
    };
    finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        Vec::new(),
        &[],
        plan.encode(),
        b"rime.xla.plan.stage4_bits.v1",
        COMPOSITE_PACKED_BITS,
        results_optional,
    )
}

/// Compiles a planned `rime.packed_bits` `"__rime$kernel"` custom call: its kernel, emitted and certified.
pub fn compile_stage4_bits_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let plan = BitsPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.spec.target_sm, COMPOSITE_PACKED_BITS)?;
    let facts = device_facts(target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(|reason| emission_failure(COMPOSITE_PACKED_BITS, rime_ptx::codegen::certify::EmitError::Internal(reason)))?;
    let emitted = emit_packed_bits_ptx_with_facts(plan.spec, facts)
        .map_err(|err| emission_failure(COMPOSITE_PACKED_BITS, emit_reason(err)))?;
    finalize_stage4_compile(req, target_sm, emitted, &[], plan.spec.uses_pdl, COMPOSITE_PACKED_BITS)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::{PlanOutcome, plan_region};
    use crate::wire::{ArchSuffix, DeviceTarget, TensorDesc};

    fn b300() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 2032,
            smem_per_block_optin: 232_448,
            l2_bytes: 132_120_576,
            driver_ptx_major: 0,
            driver_ptx_minor: 0,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
        TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
    }

    fn laid(tensors: &[TensorDesc], layouts: &[Vec<u32>]) -> Vec<TensorDesc> {
        tensors.iter().zip(layouts).map(|(t, l)| TensorDesc { minor_to_major: l.clone(), ..t.clone() }).collect()
    }

    /// QSA's packing at 4096 queries over 4096 keys of 256 entries, bare, with each query's own run, with documents
    /// and with both: planned, its plan round-tripped, and compiled to one kernel over a row's word blocks and query
    /// tiles; calls of the wrong operands are declined.
    #[test]
    fn a_packing_plans_and_compiles_as_its_operands_state_it() {
        let (rows, queries, entries, keys) = (2u64, 4096u64, 256u64, 4096u64);
        let chosen = tensor(Dtype::U8, &[rows, queries, entries]);
        let entry = tensor(Dtype::S32, &[rows, keys]);
        let own = tensor(Dtype::S32, &[rows, queries, 2]);
        let (qids, kids) = (tensor(Dtype::S32, &[rows, queries]), tensor(Dtype::S32, &[rows, keys]));
        let words = tensor(Dtype::S32, &[rows, keys / 32, queries]);
        let calls = [
            vec![chosen.clone(), entry.clone()],
            vec![chosen.clone(), entry.clone(), own.clone()],
            vec![chosen.clone(), entry.clone(), qids.clone(), kids.clone()],
            vec![chosen.clone(), entry.clone(), own, qids, kids],
        ];
        for operands in calls {
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_PACKED_BITS.into(),
                composite_version: 1,
                target: b300(),
                operands,
                results: vec![words.clone()],
                attrs: Vec::new(),
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("{} operands must be accepted", req.operands.len());
            };
            assert_eq!(BitsPlan::decode(&plan.backend_config).unwrap().encode(), plan.backend_config);
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config.clone(),
                target: b300(),
                // Laid as the plan lays them, which the compiler reads back.
                operands: laid(&req.operands, &plan.operand_layouts),
                results: laid(&req.results, &plan.result_layouts),
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(compiled.launches.len(), 1);
            assert_eq!(compiled.launches[0].grid_dims, [64 * 16, rows as u32, 1], "{} operands", req.operands.len());
        }
        // A selection of 32-bit choices, keys of no whole words, and too many operands are declined.
        let wide = RegionPlanRequest {
            composite_name: COMPOSITE_PACKED_BITS.into(),
            composite_version: 1,
            target: b300(),
            operands: vec![tensor(Dtype::S32, &[rows, queries, entries]), entry.clone()],
            results: vec![words.clone()],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let ragged = RegionPlanRequest { operands: vec![chosen.clone(), tensor(Dtype::S32, &[rows, keys - 1])], ..wide.clone() };
        let crowded = RegionPlanRequest { operands: vec![chosen.clone(); 6], ..wide.clone() };
        for declined in [wide, ragged, crowded] {
            assert!(matches!(plan_region(&declined).unwrap(), PlanOutcome::Declined(_)));
        }
    }
}
