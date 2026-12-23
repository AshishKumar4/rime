//! Prices GEMM and prefill attention launch plans: `rime_facts::work` at the target's catalogued rates and latencies
//! is the analytic price, which `rime_facts::quote` calibrates on GPU receipts and bounds below by physics
//! (`#![forbid(unsafe_code)]`).
//!
//! The planner decides in integers, and Lean proves it. Its default tiles come from measured policies; a quote ranks
//! the tiles a caller compares.

use std::num::NonZeroU32;

use rime_facts::catalog::target_for_sm;
use rime_facts::gbdt::LaunchFeatureInput;
use rime_facts::quote::{quote, sku_of};
use rime_facts::work::{
    Chain, PricedTarget, Work, launch_seconds, mode_work_field, multiplied, nvfp4_product,
};

use crate::codegen::attention::AttentionMask;
use crate::codegen::attention::plan::{
    AttentionLaunchPlan, AttentionPlanError, AttentionPlanRequest, AttentionScheduleKind,
    blackwell_prefill_consumers, derive_attention_plan,
};
use crate::codegen::gemm::plan::{
    GemmKernelKind, GemmLaunchPlan, GemmPlanError, GemmPlanRequest, derive_gemm_plan,
};
use crate::codegen::ir::MmaDType;
use crate::codegen::legalize::{IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts};

/// The device `facts` describes, at its catalogued rates and its own multiprocessor count.
fn priced_target(facts: &NvidiaTargetFacts) -> Result<PricedTarget, IsaLegalityError> {
    let unavailable = |_| IsaLegalityError::CatalogFactUnavailable;
    let mut spec = target_for_sm(facts.target_sm).map_err(unavailable)?;
    spec.multiprocessors = NonZeroU32::new(facts.multiprocessors);
    PricedTarget::new(spec).map_err(unavailable)
}

/// What one launch of `work` over `programs` CTAs of `threads` threads and `shared` bytes each, `resident` to a
/// multiprocessor, is quoted at on `facts`' device, for a kernel `family`. Live registers are not modelled here, and
/// are none to the calibration, as for the receipts whose launches did not say.
fn quoted(
    facts: &NvidiaTargetFacts,
    family: &str,
    work: Work,
    (programs, resident, threads, shared): (i64, i64, u32, u32),
) -> Result<f64, IsaLegalityError> {
    let target = priced_target(facts)?;
    let warps = f64::from(threads) / 32.0;
    let analytic = launch_seconds(&work, programs, &target, resident, warps, None);
    let sku = sku_of(facts.target_sm).ok_or(IsaLegalityError::CatalogFactUnavailable)?;
    let (programs, resident) = (programs.unsigned_abs(), resident.unsigned_abs());
    let launch = LaunchFeatureInput { work, programs, resident, warps, live_regs: 0.0, shared_bytes_cta: shared.into() };
    quote(sku, family, &[launch], analytic).map_err(|_| IsaLegalityError::CatalogFactUnavailable)
}

/// The tensor-core work of `flops` products of `dtype`.
fn products_of(dtype: MmaDType, flops: f64) -> Option<Work> {
    let mode = match dtype {
        MmaDType::Bf16 | MmaDType::F16 => "16bit",
        MmaDType::Tf32 => "tf32",
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => "8bit",
        MmaDType::NvFp4 | MmaDType::MxFp4 => return None,
    };
    multiplied(mode_work_field(mode), flops).ok()
}

/// What one program waits for in turn: each step's products, which add to the last step's, the barrier
/// that ends the step, and its copy. Hopper warp-specialized, Blackwell 3-role `tcgen05` TMA, and
/// `mma.sync` ring loops overlap copies across the multi-stage ring; only serial fallback loops wait
/// on each step's copy in series.
fn gemm_chain(req: &GemmPlanRequest, plan: &GemmLaunchPlan, family: NvidiaIsaFamily) -> Chain {
    let steps = f64::from(req.k.div_ceil(plan.tile_k));
    let columns = steps * f64::from(plan.tile_n);
    let staged = steps
        * f64::from(plan.tile_m + plan.tile_n)
        * f64::from(plan.tile_k)
        * f64::from(req.dtype.element_bits())
        / 8.0
        / f64::from(plan.cluster_ctas);
    let waited = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma => {
            Chain { products: steps, columns, ..Chain::default() }
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            Chain { mma_products: steps, mma_columns: columns, ..Chain::default() }
        }
    };
    match NonZeroU32::new(plan.stages) {
        Some(stages) if stages.get() > 1 => {
            Chain { copies: steps, copy_bytes: staged, stages, ..waited }
        }
        _ => Chain {
            whole_copies: steps,
            whole_copy_bytes: staged,
            barriers: steps,
            ..waited
        },
    }
}

/// What launching `plan` makes the device do. A partial tile costs a whole one, and every tile
/// stages its own copy of its rows and columns.
fn gemm_work(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    family: NvidiaIsaFamily,
) -> Option<Work> {
    let tiles = |extent: u32, tile: u32| i64::from(extent.div_ceil(tile));
    let (tiles_m, tiles_n) = (tiles(req.m, plan.tile_m), tiles(req.n, plan.tile_n));
    let depth = tiles(req.k, plan.tile_k) * i64::from(plan.tile_k);
    let (rows, columns) =
        (tiles_m * i64::from(plan.tile_m), tiles_n * i64::from(plan.tile_n));
    let area = rows.checked_mul(columns)?;
    let tensor = match req.dtype {
        MmaDType::NvFp4 | MmaDType::MxFp4 => nvfp4_product(area, depth, false),
        dtype => products_of(dtype, 2.0 * area as f64 * depth as f64)?,
    };
    let element = f64::from(req.dtype.element_bits()) / 8.0;
    let operands = (f64::from(req.m) + f64::from(req.n)) * f64::from(req.k) * element;
    let result =
        f64::from(req.m) * f64::from(req.n) * f64::from(req.output_dtype.element_bytes());
    let staged = tiles_m as f64
        * tiles_n as f64
        * f64::from(plan.tile_m + plan.tile_n)
        * depth as f64
        * element;
    Some(Work {
        device_bytes: operands + result,
        l2_bytes: staged + result,
        shared_bytes: staged,
        kernels: 1.0,
        chains: vec![gemm_chain(req, plan, family)],
        ..tensor
    })
}

/// Predicted seconds of a dense launch of `plan`, which `facts`' planner derived for `req`. `None` for the
/// kinds whose rows are routed or split, which `gemm_work` does not describe.
pub fn gemm_plan_seconds(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, GemmPlanError> {
    if req.kind != GemmKernelKind::Dense {
        return Ok(None);
    }
    let Some(work) = gemm_work(req, plan, facts.family) else {
        return Ok(None);
    };
    let programs = i64::from(req.m.div_ceil(plan.tile_m))
        * i64::from(req.n.div_ceil(plan.tile_n))
        * i64::from(plan.splits.max(1))
        * i64::from(plan.cluster_ctas);
    let by_threads = facts.resident_threads / plan.threads_per_block.max(1);
    let by_memory = facts.max_smem_bytes / plan.smem_bytes.max(1);
    let resident = i64::from(by_threads.min(by_memory).max(1));
    let launch = (programs, resident, plan.threads_per_block, plan.smem_bytes);
    quoted(facts, "gemm", work, launch).map(Some).map_err(GemmPlanError::Legalize)
}

/// `req` with the tile whose plan has the lowest price, of those the planner allows. Sides that `req` states stay, and at
/// the same price so does the planner's own tile, which is also the answer for kinds that have no price. The planner's
/// error stands only where no tile is legal.
pub fn cheapest_gemm_request(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
) -> Result<GemmPlanRequest, GemmPlanError> {
    let own = derive_gemm_plan(req, *facts);
    let mut least = match &own {
        Ok(plan) => match gemm_plan_seconds(&req, plan, facts)? {
            Some(price) => price,
            None => return Ok(req),
        },
        Err(_) => f64::INFINITY,
    };
    // Every side the planner could take: a multiple of the finest step an instruction takes along it (8 rows or columns,
    // and along K the dtype's least step of K on any family), with an accumulator no larger than a CTA's registers (tensor
    // memory holds as many words) and a stage within its shared memory. A CTA stages at least half of each side: a pair
    // splits both, and Hopper's ping-pong stages the rows of one warpgroup.
    let dtype = req.dtype;
    let step_k = dtype.tcgen05_k().min(dtype.wgmma_k()).min(dtype.mma_sync_k());
    let sides = |asked: u32, step: u32, most: u64| {
        let (from, to, step) = if asked > 0 { (asked, asked, 1) } else { (step, most.min(u32::MAX.into()) as u32, step) };
        (from..=to).step_by(step as usize)
    };
    let registers = u64::from(facts.block_registers);
    let deepest = |tile_m: u32, tile_n: u32| {
        u64::from(facts.max_smem_bytes) * 16 / ((u64::from(tile_m) + u64::from(tile_n)) * u64::from(dtype.element_bits()))
    };
    let mut best = own.map(|_| req);
    for tile_m in sides(req.requested_tile_m, 8, registers / 8) {
        for tile_n in sides(req.requested_tile_n, 8, registers / u64::from(tile_m)) {
            for tile_k in sides(req.requested_tile_k, step_k, deepest(tile_m, tile_n)) {
                let asked = GemmPlanRequest {
                    requested_tile_m: tile_m,
                    requested_tile_n: tile_n,
                    requested_tile_k: tile_k,
                    ..req
                };
                let Ok(plan) = derive_gemm_plan(asked, *facts) else { continue };
                let price = gemm_plan_seconds(&asked, &plan, facts)?;
                if let Some(price) = price.filter(|price| *price < least) {
                    (least, best) = (price, Ok(asked));
                }
            }
        }
    }
    best
}

/// The tiles of keys each tile of `block_q` queries of a prefill forward walks, as its kernel bounds them: all keys, those
/// up to its last query, or those of its window.
fn prefill_key_tiles(req: &AttentionPlanRequest, block_q: u32, block_kv: u32) -> Vec<u64> {
    let (seq_q, seq_kv, block_q, block_kv) =
        (u64::from(req.seq_q), u64::from(req.seq_kv), u64::from(block_q), u64::from(block_kv));
    (0..seq_q.div_ceil(block_q))
        .map(|tile| {
            let first = tile * block_q;
            let (start, end) = match req.mask {
                AttentionMask::Full => (0, seq_kv),
                AttentionMask::Causal => (0, seq_kv.min(first + block_q)),
                AttentionMask::SlidingWindow { window_size } => {
                    let start = (first + 1).saturating_sub(u64::from(window_size)) / block_kv * block_kv;
                    (start, seq_kv.min(first + block_q))
                }
            };
            end.saturating_sub(start).div_ceil(block_kv)
        })
        .collect()
}

/// What a prefill forward of `plan` makes the device do: per tile of keys, both products of every softmax warpgroup, a
/// probability for each score (masked ones on the tiles a mask cuts), its stage of keys and values, and per tile of
/// queries its queries, outputs and sums. The program that walks the most tiles is the longest chain.
fn attention_work(req: &AttentionPlanRequest, plan: &AttentionLaunchPlan) -> Option<Work> {
    let tiles = prefill_key_tiles(req, plan.block_q, plan.block_kv);
    let walked = tiles.iter().sum::<u64>() as f64;
    let longest = tiles.iter().copied().max().unwrap_or(0) as f64;
    let heads = f64::from(req.batch) * f64::from(req.num_q_heads);
    let kv_heads = f64::from(req.batch) * f64::from(req.num_kv_heads);
    let (block_q, block_kv, head_dim) = (f64::from(plan.block_q), f64::from(plan.block_kv), f64::from(plan.head_dim));
    let element = f64::from(req.dtype.element_bits()) / 8.0;
    // Blackwell multiplies `P` by `V` a whole `tcgen05` step of keys at a time.
    let pv_k = f64::from(match plan.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => plan.block_kv.next_multiple_of(req.dtype.tcgen05_k()),
        _ => plan.block_kv,
    });
    let scores = walked * block_q * block_kv * heads;
    // A mask cuts the tiles that hold the diagonal or the end of the keys, which take a compare and a select a score.
    let cut = match req.mask {
        AttentionMask::Full => f64::from(u32::from(!req.seq_kv.is_multiple_of(plan.block_kv))) * tiles.len() as f64,
        _ => (block_q / block_kv).ceil().max(1.0) * tiles.len() as f64,
    }
    .min(walked);
    let mut work = products_of(req.dtype, 2.0 * walked * block_q * (block_kv + pv_k) * head_dim * heads)?;
    let stage_bytes = (block_kv + pv_k) * head_dim * element;
    let queries = f64::from(req.seq_q) * head_dim * heads;
    let staged = walked * stage_bytes * heads + queries * element;
    let consumers = f64::from(match plan.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            blackwell_prefill_consumers(plan.block_q / if plan.uses_cta_group_2 { 2 } else { 1 })
        }
        NvidiaIsaFamily::HopperWgmmaTma => (plan.block_q / 64).max(1),
        _ => 1,
    });
    work.exponentials = scores + walked * block_q * heads;
    work.operations = 4.0 * scores + 3.0 * cut * block_q * block_kv * heads;
    work.conversions = scores / 2.0;
    work.device_bytes = queries * element
        + 2.0 * f64::from(req.seq_kv) * head_dim * element * kv_heads
        + queries * 4.0
        + f64::from(req.seq_q) * heads * 4.0;
    work.l2_bytes = staged + queries * 4.0;
    // Each warpgroup's products read its queries, the keys and the values of a tile.
    work.shared_bytes = staged + walked * (block_q + consumers * 2.0 * block_kv) * head_dim * element * heads;
    work.kernels = 1.0;
    let steps = longest * consumers;
    work.chains = vec![Chain {
        products: 2.0 * steps,
        columns: steps * (block_kv + head_dim),
        barriers: steps,
        copies: longest,
        copy_bytes: longest * stage_bytes,
        stages: NonZeroU32::new(plan.stages)?,
        ..Chain::default()
    }];
    Some(work)
}

/// Predicted seconds of a prefill forward launch of `plan`, which `facts`' planner derived for `req`. `None` for the other
/// kinds, which `attention_work` does not describe.
pub fn attention_plan_seconds(
    req: &AttentionPlanRequest,
    plan: &AttentionLaunchPlan,
    facts: &NvidiaTargetFacts,
) -> Result<Option<f64>, AttentionPlanError> {
    if req.kind != AttentionScheduleKind::PrefillForward {
        return Ok(None);
    }
    let Some(work) = attention_work(req, plan) else {
        return Ok(None);
    };
    let programs = i64::from(req.seq_q.div_ceil(plan.block_q))
        * i64::from(req.batch)
        * i64::from(req.num_q_heads)
        * i64::from(plan.cluster_ctas.max(1));
    let by_threads = facts.resident_threads / plan.threads_per_block.max(1);
    let by_memory = facts.max_smem_bytes / plan.smem_bytes.max(1);
    let by_tmem = facts.max_tmem_columns.checked_div(plan.tmem_columns).unwrap_or(u32::MAX);
    let resident = i64::from(by_threads.min(by_memory).min(by_tmem).max(1));
    let launch = (programs, resident, plan.threads_per_block, plan.smem_bytes);
    quoted(facts, "attention", work, launch).map(Some).map_err(AttentionPlanError::Legalize)
}

/// `req` with the prefill forward tile whose plan has the lowest price, of those the planner allows. What `req` states
/// stays, and at the same price so does the planner's own tile, which is also the answer for the kinds that have no price.
/// The planner's error stands only where no tile is legal.
pub fn cheapest_attention_request(
    req: AttentionPlanRequest,
    facts: &NvidiaTargetFacts,
) -> Result<AttentionPlanRequest, AttentionPlanError> {
    let own = derive_attention_plan(req, *facts);
    let mut least = match &own {
        Ok(plan) => match attention_plan_seconds(&req, plan, facts)? {
            Some(price) => price,
            None => return Ok(req),
        },
        Err(_) => f64::INFINITY,
    };
    let asked = |asked: u32, all: &[u32]| if asked > 0 { vec![asked] } else { all.to_vec() };
    let block_kvs: Vec<u32> = (16..=256).step_by(16).collect();
    let mut best = own.map(|_| req);
    for block_q in asked(req.requested_block_q, &[64, 128, 256]) {
        for block_kv in asked(req.requested_block_kv, &block_kvs) {
            // Rings as deep as shared memory holds: a deeper one only takes more, so the first that no plan holds ends them.
            let mut stages = req.requested_stages.max(1);
            loop {
                let tile = AttentionPlanRequest {
                    requested_block_q: block_q,
                    requested_block_kv: block_kv,
                    requested_stages: stages,
                    ..req
                };
                let Ok(plan) = derive_attention_plan(tile, *facts) else { break };
                if let Some(price) = attention_plan_seconds(&tile, &plan, facts)?.filter(|price| *price < least) {
                    (least, best) = (price, Ok(tile));
                }
                if req.requested_stages > 0 {
                    break;
                }
                stages += 1;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::gemm::plan::{GemmEpilogue, GemmGatherMode, GemmOutputDType, GemmScaleMode};
    use rime_facts::TargetSm;

    fn request(m: u32, n: u32, k: u32) -> GemmPlanRequest {
        GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m,
            n,
            k,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        }
    }

    #[test]
    fn every_dense_plan_has_a_finite_price() {
        for sm in [TargetSm::Sm80, TargetSm::Sm86, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let price = |m, n, k| {
                let req = request(m, n, k);
                let plan = derive_gemm_plan(req, facts).unwrap();
                gemm_plan_seconds(&req, &plan, &facts).unwrap().unwrap()
            };
            let small = price(300, 1000, 256);
            let large = price(4096, 4096, 4096);
            assert!(small.is_finite() && small > 0.0, "{sm:?}: {small}");
            assert!(large.is_finite() && large > small, "{sm:?}: {small} {large}");
        }
    }

    #[test]
    fn no_legal_tile_is_cheaper_than_the_cheapest() {
        for sm in [TargetSm::Sm80, TargetSm::Sm86, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let price = |req| {
                let plan = derive_gemm_plan(req, facts).ok()?;
                gemm_plan_seconds(&req, &plan, &facts).unwrap()
            };
            for (m, n, k) in [(1024, 1024, 64), (300, 1000, 256), (128, 4096, 4096)] {
                let least = price(cheapest_gemm_request(request(m, n, k), &facts).unwrap()).unwrap();
                for requested_tile_m in [0, 64, 128, 256] {
                    for requested_tile_n in [0, 64, 128, 192, 256] {
                        for requested_tile_k in [0, 32, 64, 128] {
                            let req = GemmPlanRequest {
                                requested_tile_m,
                                requested_tile_n,
                                requested_tile_k,
                                ..request(m, n, k)
                            };
                            assert!(price(req).is_none_or(|other| other >= least), "{sm:?} {req:?}");
                        }
                    }
                }
            }
            // What is asked for stays.
            let asked = GemmPlanRequest { requested_tile_n: 64, ..request(1024, 1024, 256) };
            assert_eq!(cheapest_gemm_request(asked, &facts).unwrap().requested_tile_n, 64);
        }
    }

    /// Sides the planner would not pick itself, and asked sides its own choice of the others does not fit, are searched.
    #[test]
    fn the_search_takes_every_legal_side() {
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let price = |req, facts| {
            let plan = derive_gemm_plan(req, facts).unwrap();
            gemm_plan_seconds(&req, &plan, &facts).unwrap().unwrap()
        };
        let tf32 = GemmPlanRequest {
            dtype: MmaDType::Tf32,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_stages: 1,
            requested_splits: 1,
            ..request(64, 64, 8)
        };
        let shallow = GemmPlanRequest { requested_tile_k: 8, ..tf32 };
        assert!(price(cheapest_gemm_request(tf32, &b200).unwrap(), b200) <= price(shallow, b200));
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let wide =
            GemmPlanRequest { requested_tile_m: 128, requested_tile_n: 256, requested_stages: 5, ..request(4096, 4096, 4096) };
        assert!(derive_gemm_plan(wide, h100).is_err());
        let found = cheapest_gemm_request(wide, &h100).unwrap();
        assert!(price(found, h100).is_finite());
        assert_eq!((found.requested_tile_m, found.requested_tile_n, found.requested_stages), (128, 256, 5));
        // Only a pair of CTAs, each staging half the tile, holds these sides.
        let paired = GemmPlanRequest {
            requested_tile_n: 256,
            requested_tile_k: 384,
            requested_stages: 1,
            ..request(128, 256, 384)
        };
        assert!(derive_gemm_plan(paired, b200).is_err());
        assert!(price(cheapest_gemm_request(paired, &b200).unwrap(), b200).is_finite());
    }

    fn prefill(seq: u32, head_dim: u32, mask: AttentionMask) -> AttentionPlanRequest {
        AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            dtype: MmaDType::Bf16,
            batch: 1,
            seq_q: seq,
            seq_kv: seq,
            num_q_heads: 16,
            num_kv_heads: 16,
            head_dim,
            value_dim: head_dim,
            page_size: 0,
            mask,
            softcap: false,
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: false,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
        }
    }

    #[test]
    fn no_legal_attention_tile_is_cheaper_than_the_cheapest() {
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let price = |req| {
                let plan = derive_attention_plan(req, facts).ok()?;
                attention_plan_seconds(&req, &plan, &facts).unwrap()
            };
            for (seq, head_dim, mask) in [(4096, 128, AttentionMask::Causal), (1000, 64, AttentionMask::Full)] {
                let req = prefill(seq, head_dim, mask);
                let least = price(cheapest_attention_request(req, &facts).unwrap()).unwrap();
                for requested_block_q in [0, 64, 128, 256] {
                    for requested_block_kv in [0, 32, 64, 128, 256] {
                        let tile = AttentionPlanRequest { requested_block_q, requested_block_kv, ..req };
                        assert!(price(tile).is_none_or(|other| other >= least), "{sm:?} {tile:?}");
                    }
                }
                // What is asked for stays.
                let asked = AttentionPlanRequest { requested_block_kv: 32, ..req };
                assert_eq!(cheapest_attention_request(asked, &facts).unwrap().requested_block_kv, 32);
            }
        }
    }

    #[test]
    fn padding_and_repeated_staging_cost_time() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let req = request(64, 64, 4096);
        let plan = derive_gemm_plan(req, facts).unwrap();
        let padded = GemmLaunchPlan { tile_m: 2 * plan.tile_m, ..plan };
        let (exact, wide) = (
            gemm_work(&req, &plan, facts.family).unwrap(),
            gemm_work(&req, &padded, facts.family).unwrap(),
        );
        assert!(wide.flops > exact.flops);
        assert!(wide.shared_bytes > exact.shared_bytes);
        // The operands and result cross device memory once whatever the tile.
        assert_eq!(wide.device_bytes, exact.device_bytes);
    }
}
