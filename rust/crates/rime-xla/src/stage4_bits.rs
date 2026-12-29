//! Stage 5.2 in-process XLA:GPU bridge for QSA's selections packed as bits (`rime.packed_bits`, `rime.packed_slot_bits`,
//! row 20095):
//! `rime_ptx::codegen::attention::bits`, `#![forbid(unsafe_code)]`.
//!
//! `rime.packed_bits` takes `chosen [B, Q, T]` U8 (not 0 where a query chose an entry), `entry [B, 32 W]` S32 (each
//! key's entry, outside `[0, T)` none), and optionally a query's own run of keys `own [B, Q, 2]` S32 and the ids of
//! the queries' and keys' documents `[B, Q]` and `[B, 32 W]` S32; it returns the words `[B, W, Q]` S32, bit `b` of
//! word `w` key `32 w + b`'s (Dew's `packed_bits`). What a call states is its operands' count: three with `own`,
//! four with the documents, five with both. `rime.packed_slot_bits` takes each query's ascending kept `slots [B, Q, K]`
//! S32, the live ones' `count [B, Q]` S32 and the documents' ids, and returns the words `[B, ceil(keys / 32), Q]` of the
//! live slots of each query's document (Dew's `packed_slot_bits`). Each has one optional attribute, `uses_pdl`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::bits::{
    PackedBitsSpec, PackedSlotBitsSpec, emit_packed_bits_ptx_with_facts, emit_packed_slot_bits_ptx_with_facts,
    packed_bits_seconds, packed_slot_bits_seconds, plan_packed_bits_with_facts, plan_packed_slot_bits_with_facts,
};
use rime_ptx::codegen::certify::EmitError;

use crate::compile::CompiledKernel;
use crate::plan::PlanResult;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, check_compile_target, check_plan_target, device_facts, emission_failure, emit_reason,
    finalize_stage4_compile, finalize_stage4_plan_abi, positive_u32_dim,
};
use crate::wire::{CompileKernelRequest, Dtype, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

pub use crate::schema::{COMPOSITE_PACKED_BITS, COMPOSITE_PACKED_SLOT_BITS};

/// Binary magic header for encoded Stage 4 bit-packing plans (`"RXB4"`).
pub const MAGIC_STAGE4_BITS_PLAN: &[u8; 4] = b"RXB4";

/// What a call packs: a selection's choices, or kept slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Packing {
    Selection(PackedBitsSpec),
    Slots(PackedSlotBitsSpec),
}

/// A planned packing, as its `backend_config` carries it from plan to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitsPlan {
    packing: Packing,
    max_smem_bytes: u32,
    sm_count: u32,
}

impl BitsPlan {
    const fn composite_name(&self) -> &'static str {
        match self.packing {
            Packing::Selection(_) => COMPOSITE_PACKED_BITS,
            Packing::Slots(_) => COMPOSITE_PACKED_SLOT_BITS,
        }
    }

    const fn target_sm(&self) -> TargetSm {
        match self.packing {
            Packing::Selection(spec) => spec.target_sm,
            Packing::Slots(spec) => spec.target_sm,
        }
    }

    const fn uses_pdl(&self) -> bool {
        match self.packing {
            Packing::Selection(spec) => spec.uses_pdl,
            Packing::Slots(spec) => spec.uses_pdl,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(44);
        out.extend_from_slice(MAGIC_STAGE4_BITS_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm().as_u16().to_le_bytes());
        let (kind, flags, sizes) = match self.packing {
            Packing::Selection(s) => (0, [s.own, s.documents, s.uses_pdl], [s.rows, s.queries, s.entries, s.words]),
            Packing::Slots(s) => (1, [false, false, s.uses_pdl], [s.rows, s.queries, s.kept, s.keys]),
        };
        out.push(kind);
        out.extend(flags.map(u8::from));
        for value in sizes.into_iter().chain([self.max_smem_bytes, self.sm_count]) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_BITS_PLAN, "Stage4BitsPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm =
            TargetSm::from_u16(sm_code).ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let kind = cur.read_u8()?;
        let (own, documents, uses_pdl) = (cur.read_bool()?, cur.read_bool()?, cur.read_bool()?);
        let (rows, queries, third, fourth) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
        let (max_smem_bytes, sm_count) = (cur.read_u32()?, cur.read_u32()?);
        if cur.remaining() != 0 {
            return Err(XlaError::Wire("trailing bytes after Stage4BitsPlan".into()));
        }
        let packing = match kind {
            0 => Packing::Selection(PackedBitsSpec {
                target_sm,
                rows,
                queries,
                entries: third,
                words: fourth,
                own,
                documents,
                uses_pdl,
            }),
            1 if !own && !documents => {
                Packing::Slots(PackedSlotBitsSpec { target_sm, rows, queries, kept: third, keys: fourth, uses_pdl })
            }
            other => return Err(XlaError::Wire(format!("Stage4BitsPlan of packing {other} with flags {own} {documents}"))),
        };
        Ok(Self { packing, max_smem_bytes, sm_count })
    }
}

/// The packing `req` asks for on `target_sm`, `Err` a reason to decline it: its spec from its operands' count, dtypes
/// and shapes. The kernel's ABI checks every operand's and result's shape (`finalize_stage4_plan_abi`).
///
/// A selection's call states its own runs and documents by its operands' count: three with `own`, four with the
/// documents, five with both. Kept slots' takes `slots`, `count` and the documents always.
fn build_bits_plan(req: &RegionPlanRequest, target_sm: TargetSm) -> Result<Result<BitsPlan, String>, XlaError> {
    let name = req.composite_name.as_str();
    let mut attrs = AttrMap::build(name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let slots = name == COMPOSITE_PACKED_SLOT_BITS;
    let count = req.operands.len();
    let (own, documents) = match (slots, count) {
        (false, 2) => (false, false),
        (false, 3) => (true, false),
        (false, 4) => (false, true),
        (false, 5) => (true, true),
        (true, 4) => (false, true),
        (_, n) => return Ok(Err(format!("{name} takes no call of {n} operands"))),
    };
    let first = &req.operands[0];
    let bytes = if slots { Dtype::S32 } else { Dtype::U8 };
    if first.dtype != bytes || req.operands[1..].iter().any(|operand| operand.dtype != Dtype::S32) {
        return Ok(Err(format!("{name}: its first operand is {bytes:?} and every other S32")));
    }
    let keyed = &req.operands[if slots { 3 } else { 1 }];
    if first.dims.len() != 3 || keyed.dims.len() != 2 {
        return Ok(Err(format!("{name}: its first operand must be [B, Q, *] and its keys' [B, keys]")));
    }
    let (Ok(rows), Ok(queries), Ok(third), Ok(keys)) = (
        positive_u32_dim(first.dims[0], "rows"),
        positive_u32_dim(first.dims[1], "queries"),
        positive_u32_dim(first.dims[2], "entries"),
        positive_u32_dim(keyed.dims[1], "keys"),
    ) else {
        return Ok(Err(format!("{name}: dimensions exceed u32 or are zero")));
    };
    let packing = if slots {
        Packing::Slots(PackedSlotBitsSpec { target_sm, rows, queries, kept: third, keys, uses_pdl })
    } else if keys.is_multiple_of(32) {
        let words = keys / 32;
        Packing::Selection(PackedBitsSpec { target_sm, rows, queries, entries: third, words, own, documents, uses_pdl })
    } else {
        return Ok(Err(format!("{name}: {keys} keys fill no whole words of 32")));
    };
    let (max_smem_bytes, sm_count) = (req.target.smem_per_block_optin, req.target.sm_count);
    Ok(Ok(BitsPlan { packing, max_smem_bytes, sm_count }))
}

/// Plans one `rime.packed_bits` or `rime.packed_slot_bits` request; with `results_optional`, a request stating no
/// results gets its results' dims from the kernel's formal ABI.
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
    let (planned, seconds) = match plan.packing {
        Packing::Selection(spec) => (plan_packed_bits_with_facts(spec, facts), packed_bits_seconds(spec, facts)),
        Packing::Slots(spec) => (plan_packed_slot_bits_with_facts(spec, facts), packed_slot_bits_seconds(spec, facts)),
    };
    let planned = match planned {
        Ok(planned) => planned,
        Err(reason) => return Ok(PlanResult::declined(format!("Stage 4 {} rejected: {reason:?}", plan.composite_name()))),
    };
    Ok(finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        Vec::new(),
        &[],
        plan.encode(),
        b"rime.xla.plan.stage4_bits.v1",
        plan.composite_name(),
        results_optional,
    )?
    .with_seconds(seconds))
}

/// Compiles a planned packing's `"__rime$kernel"` custom call: its kernel, emitted and certified.
pub fn compile_stage4_bits_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let plan = BitsPlan::decode(&req.backend_config)?;
    let name = plan.composite_name();
    let target_sm = check_compile_target(req, plan.target_sm(), name)?;
    let facts = device_facts(target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(|reason| emission_failure(name, EmitError::Internal(reason)))?;
    let emitted = match plan.packing {
        Packing::Selection(spec) => emit_packed_bits_ptx_with_facts(spec, facts),
        Packing::Slots(spec) => emit_packed_slot_bits_ptx_with_facts(spec, facts),
    };
    let emitted = emitted.map_err(|err| emission_failure(name, emit_reason(err)))?;
    finalize_stage4_compile(req, target_sm, emitted, &[], plan.uses_pdl(), name)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::{PlanOutcome, plan_region, plan_region_standalone_with_output_dims};
    use crate::wire::{DeviceTarget, TensorDesc};

    fn b300() -> DeviceTarget {
        DeviceTarget::B300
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
            let res = plan_region_standalone_with_output_dims(&req).unwrap();
            assert!(res.plan_seconds().unwrap().is_some_and(|s| s.is_finite() && s > 0.0));
            let PlanOutcome::Accepted(plan) = res.outcome else {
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

    /// Kept slots' packing at 4096 queries keeping 64 slots of 4000 keys (words of which the last is partial): planned,
    /// round-tripped and compiled to one kernel; a call without the documents is declined.
    #[test]
    fn kept_slots_plan_and_compile() {
        let (rows, queries, kept, keys) = (2u64, 4096u64, 64u64, 4000u64);
        let per_query = tensor(Dtype::S32, &[rows, queries]);
        let operands =
            vec![tensor(Dtype::S32, &[rows, queries, kept]), per_query.clone(), per_query, tensor(Dtype::S32, &[rows, keys])];
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_PACKED_SLOT_BITS.into(),
            composite_version: 1,
            target: b300(),
            operands,
            results: vec![tensor(Dtype::S32, &[rows, keys.div_ceil(32), queries])],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let res = plan_region_standalone_with_output_dims(&req).unwrap();
        let secs = res.plan_seconds().unwrap().expect("packed_slot_bits must quote seconds");
        assert!(secs.is_finite() && secs > 0.0);
        let PlanOutcome::Accepted(plan) = res.outcome else {
            panic!("kept slots must be accepted");
        };
        let short_req = RegionPlanRequest {
            operands: vec![
                tensor(Dtype::S32, &[rows, queries, kept]),
                tensor(Dtype::S32, &[rows, queries]),
                tensor(Dtype::S32, &[rows, queries]),
                tensor(Dtype::S32, &[rows, 1024]),
            ],
            results: vec![tensor(Dtype::S32, &[rows, 1024u64.div_ceil(32), queries])],
            ..req.clone()
        };
        let short_secs = plan_region_standalone_with_output_dims(&short_req)
            .unwrap()
            .plan_seconds()
            .unwrap()
            .expect("packed_slot_bits must quote seconds");
        assert!(secs > short_secs, "more keys ({secs}) must price higher than fewer ({short_secs})");
        let mut short_no_res = short_req;
        short_no_res.results.clear();
        let opt_secs = plan_stage4_bits_composite_detailed(&short_no_res, true)
            .unwrap()
            .plan_seconds()
            .unwrap()
            .expect("results-optional packed_slot_bits must quote seconds");
        assert_eq!(opt_secs, short_secs);
        assert_eq!(BitsPlan::decode(&plan.backend_config).unwrap().encode(), plan.backend_config);
        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: b300(),
            operands: laid(&req.operands, &plan.operand_layouts),
            results: laid(&req.results, &plan.result_layouts),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(compiled.launches[0].grid_dims, [64 * 16, rows as u32, 1]);
        let mut bare = req.clone();
        bare.operands.truncate(3);
        assert!(matches!(plan_region(&bare).unwrap(), PlanOutcome::Declined(_)));
    }
}
