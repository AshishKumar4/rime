//! Prices a GEMM launch plan with `rime_facts::work`, at the target's catalogued rates and latencies
//! (`#![forbid(unsafe_code)]`).
//!
//! The planner decides in integers, and Lean proves it. Its default tiles come from measured policies, and
//! no run of these kernels has calibrated the prices here yet, so a price informs a caller comparing
//! tiles and does not change the defaults.

use std::num::NonZeroU32;

use rime_facts::catalog::target_for_sm;
use rime_facts::work::{
    Chain, PricedTarget, Work, launch_seconds, mode_work_field, multiplied, nvfp4_product,
};

use crate::codegen::gemm::plan::{
    GemmKernelKind, GemmLaunchPlan, GemmPlanError, GemmPlanRequest, derive_gemm_plan,
};
use crate::codegen::ir::MmaDType;
use crate::codegen::legalize::{IsaLegalityError, NvidiaIsaFamily, NvidiaTargetFacts};

/// The device `facts` describes, at its catalogued rates and its own multiprocessor count.
fn priced_target(facts: &NvidiaTargetFacts) -> Result<PricedTarget, GemmPlanError> {
    let unavailable = |_| GemmPlanError::Legalize(IsaLegalityError::CatalogFactUnavailable);
    let mut spec = target_for_sm(facts.target_sm).map_err(unavailable)?;
    spec.multiprocessors = NonZeroU32::new(facts.multiprocessors);
    PricedTarget::new(spec).map_err(unavailable)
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
    let products = |mode| multiplied(mode_work_field(mode), 2.0 * area as f64 * depth as f64);
    let tensor = match req.dtype {
        MmaDType::Bf16 | MmaDType::F16 => products("16bit").ok()?,
        MmaDType::Tf32 => products("tf32").ok()?,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => products("8bit").ok()?,
        MmaDType::NvFp4 | MmaDType::MxFp4 => nvfp4_product(area, depth, false),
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
    let target = priced_target(facts)?;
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
    let warps = f64::from(plan.threads_per_block) / 32.0;
    Ok(Some(launch_seconds(&work, programs, &target, resident, warps, None)))
}

/// `req` with the tile whose plan has the lowest price, of those the planner allows. Sides that `req` states stay, and at
/// the same price so does the planner's own tile, which is also the answer for kinds that have no price.
pub fn cheapest_gemm_request(
    req: GemmPlanRequest,
    facts: &NvidiaTargetFacts,
) -> Result<GemmPlanRequest, GemmPlanError> {
    let own = derive_gemm_plan(req, *facts)?;
    let Some(mut least) = gemm_plan_seconds(&req, &own, facts)? else {
        return Ok(req);
    };
    // The planner takes no longer side, and no other multiple.
    let sides = |asked: u32, step: u32| if asked > 0 { vec![asked] } else { (step..=256).step_by(step as usize).collect() };
    let mut best = req;
    for tile_m in sides(req.requested_tile_m, 32) {
        for tile_n in sides(req.requested_tile_n, 8) {
            for tile_k in sides(req.requested_tile_k, 16) {
                let asked = GemmPlanRequest {
                    requested_tile_m: tile_m,
                    requested_tile_n: tile_n,
                    requested_tile_k: tile_k,
                    ..req
                };
                let Ok(plan) = derive_gemm_plan(asked, *facts) else { continue };
                let price = gemm_plan_seconds(&asked, &plan, facts)?;
                if let Some(price) = price.filter(|price| *price < least) {
                    (least, best) = (price, asked);
                }
            }
        }
    }
    Ok(best)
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
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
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
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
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
