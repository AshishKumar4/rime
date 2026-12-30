//! Fused Alternative-Basis Fast Matrix Multiplication (`Karstadt–Schwartz (2, 2, 2; 7)`).
//!
//! Computes `C[M, N] = A[M, K] @ B[N, K]^T` in 7 half-size quadrant GEMMs (`7/8 = 0.875×` tensor
//! FLOPs) using a unimodular basis transform (`phi_A`, `phi_B`) with zero standalone output
//! addition kernels:
//! - Basis pre-transform emits only `x2 = a10 + a11 - a00` (`1/4` of A) and `y2 = B11 - B10 + B00`
//!   (`1/4` of B) through certified `rows::row_map` (or fuses orthogonal `H_2 = [[1,1],[1,-1]]/√2`
//!   K-preconditioning into a single `row_map` pass per operand to balance K-half outliers while
//!   preserving exact `(A H_2)(B H_2)^T = A B^T`).
//! - Every 2-term input combination (`a11 - x2`, `x2 + a00`, `a01 - x2`, `y2 - B00`, `y2 - B01`,
//!   `B11 - y2`) fuses into `gemm::hooked` operand prologues (`Lane(0) ± Side(0)`).
//! - All 4 output quadrants (`C00, C10, C11, C01`) fuse directly into `M2, M4, M5, M3` epilogue
//!   hooks with three FP32 quarter-matrix scratch buffers (`t = M1 + M6`, `m7 = M7`, and
//!   `tm5 = t + M5`, keeping `C01 = M3 + tm5` free of narrowed `C11` rounding).
//! - [`plan_bilinear_gemm`] prices both the direct GEMM and the full 9-kernel bilinear schedule
//!   through CM02 (`cost::gemm_product_seconds_for` + `rime_facts::work::launch_seconds`) so
//!   callers adopt bilinear multiplication only past the hardware crossover.

use rime_facts::TargetSm;

use crate::codegen::certify::EmitError;
use crate::codegen::cost::{RowPriceSpec, gemm_product_seconds_for, resolve_row_plan_seconds};
use crate::codegen::gemm::epilogue::GemmEpilogueScales;
use crate::codegen::gemm::hooked::{Hooks, Read, Stored, element_type};
use crate::codegen::gemm::persistent::{
    Stage4GemmSpec, emit_stage4_gemm_ptx_hooked, plan_stage4_gemm_hooked,
    plan_stage4_gemm_with_facts,
};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanError,
    GemmPlanRequest, GemmScaleMode,
};
use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index, Program};
use crate::codegen::ir::{GeneratedKernel, MmaDType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::rows::row_map::{
    RowMapOut, RowMapSpec, emit_row_map_ptx_with_facts, plan_row_map_with_facts,
    row_map_price_opts,
};

/// Unimodular alternative-basis mode for 2×2×2 → 7 bilinear GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BilinearBasisMode {
    /// Karstadt–Schwartz `(2, 2, 2; 7)` unimodular basis (`det = ±1`): transforms only one
    /// quarter-matrix per operand (`x2 = a10 + a11 - a00`, `y2 = B11 - B10 + B00`).
    KarstadtSchwartz,
    /// Orthogonal `H_2 = [[1, 1], [1, -1]] / sqrt(2)` K-preconditioning fused with the
    /// Karstadt–Schwartz basis (`(A H_2)(B H_2)^T = A B^T`, `cond(H_2) = 1.0`), balancing
    /// channel outliers equally across both K-halves.
    KarstadtSchwartzH2,
}

/// Request specification for a fused alternative-basis `(2, 2, 2; 7)` dense GEMM (`C = A @ B^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BilinearGemmSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub basis: BilinearBasisMode,
    pub accurate: bool,
    pub uses_pdl: bool,
}

/// Named `[M/2, K/2]`, `[N/2, K/2]`, or `[M/2, N/2]` quadrant buffer in a [`BilinearGemmPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BilinearQuadrantSource {
    A00,
    A01,
    A10,
    A11,
    B00,
    B01,
    B10,
    B11,
    X0,
    X1,
    X2,
    X3,
    Y0,
    Y1,
    Y2,
    Y3,
    TempT,
    TempM7,
    TempTM5,
    OutC00,
    OutC01,
    OutC10,
    OutC11,
}

/// Planned basis-transform `rime.row_map` stage (`phi_A` or `phi_B`).
#[derive(Debug, Clone)]
pub struct BilinearStage {
    pub spec: RowMapSpec,
    pub program: Program,
    pub outputs: Vec<RowMapOut>,
    pub estimated_seconds: f64,
}

/// One of the 7 hooked quadrant products `M1..M7` in execution order (`M1, M2, M6, M7, M4, M5, M3`).
#[derive(Debug, Clone)]
pub struct BilinearProductStep {
    pub index: u8,
    pub a_primary: BilinearQuadrantSource,
    pub a_side: Option<BilinearQuadrantSource>,
    pub prologue_a: Option<Program>,
    pub b_primary: BilinearQuadrantSource,
    pub b_side: Option<BilinearQuadrantSource>,
    pub prologue_b: Option<Program>,
    pub epilogue_sides: Vec<BilinearQuadrantSource>,
    pub epilogue: Option<Program>,
    pub accumulate: bool,
    pub dest: BilinearQuadrantSource,
    pub extra_dest: Option<BilinearQuadrantSource>,
    pub spec: Stage4GemmSpec,
    pub plan: GemmLaunchPlan,
    pub estimated_seconds: f64,
}

/// Complete CM02-priced plan for fused Karstadt–Schwartz `(2, 2, 2; 7)` GEMM vs direct GEMM.
#[derive(Debug, Clone)]
pub struct BilinearGemmPlan {
    pub spec: BilinearGemmSpec,
    pub direct_plan: GemmLaunchPlan,
    pub direct_seconds: f64,
    pub basis_a: BilinearStage,
    pub basis_b: BilinearStage,
    pub steps: Vec<BilinearProductStep>,
    pub bilinear_seconds: f64,
    pub preferred: bool,
}

/// Certified PTX kernels emitted for a [`BilinearGemmPlan`]: `(basis_a, basis_b, M1..M7)`.
#[derive(Debug, Clone)]
pub struct EmittedBilinearGemm {
    pub basis_a: GeneratedKernel,
    pub basis_b: GeneratedKernel,
    pub steps: Vec<GeneratedKernel>,
}

fn output_to_hook_dtype(dtype: GemmOutputDType) -> Result<HookDtype, GemmPlanError> {
    match dtype {
        GemmOutputDType::F32 => Ok(HookDtype::F32),
        GemmOutputDType::Bf16 => Ok(HookDtype::Bf16),
        GemmOutputDType::F16 => Ok(HookDtype::F16),
        GemmOutputDType::F8E4M3 => Ok(HookDtype::F8E4M3),
        GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => {
            Err(GemmPlanError::TileUnsupportedOnFamily)
        }
    }
}

fn build_basis_program(
    basis: BilinearBasisMode,
    is_a: bool,
    in_hdt: HookDtype,
) -> Result<(Program, Vec<RowMapOut>), GemmPlanError> {
    let mut b = Builder::new(0);
    let err = |_| GemmPlanError::TileUnsupportedOnFamily;
    match (basis, is_a) {
        (BilinearBasisMode::KarstadtSchwartz, true) => {
            // `x2 = (a10 + a11) - a00`, sides = [a00, a10, a11].
            let a00 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let a10 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let a11 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let sum = b.binary(Binary::Add, a10, a11).map_err(err)?;
            let x2 = b.binary(Binary::Sub, sum, a00).map_err(err)?;
            b.output(x2, in_hdt).map_err(err)?;
            Ok((b.finish().map_err(err)?, vec![RowMapOut::Row(in_hdt)]))
        }
        (BilinearBasisMode::KarstadtSchwartz, false) => {
            // `y2 = (B11 - B10) + B00`, sides = [B00, B10, B11].
            let b00 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let b10 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let b11 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let diff = b.binary(Binary::Sub, b11, b10).map_err(err)?;
            let y2 = b.binary(Binary::Add, diff, b00).map_err(err)?;
            b.output(y2, in_hdt).map_err(err)?;
            Ok((b.finish().map_err(err)?, vec![RowMapOut::Row(in_hdt)]))
        }
        (BilinearBasisMode::KarstadtSchwartzH2, true) => {
            // Orthogonal `H_2` on K-halves fused with Karstadt–Schwartz:
            //   x0 = (a00 + a01) / √2,  x1 = (a00 - a01) / √2,
            //   x2 = √2 * a10 - x0,     x3 = (a10 - a11) / √2.
            let a00 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let a01 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let a10 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let a11 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let inv_s2 = b.constant(std::f32::consts::FRAC_1_SQRT_2).map_err(err)?;
            let s2 = b.constant(std::f32::consts::SQRT_2).map_err(err)?;
            let s0 = b.binary(Binary::Add, a00, a01).map_err(err)?;
            let d0 = b.binary(Binary::Sub, a00, a01).map_err(err)?;
            let d1 = b.binary(Binary::Sub, a10, a11).map_err(err)?;
            let x0 = b.binary(Binary::Mul, s0, inv_s2).map_err(err)?;
            let x1 = b.binary(Binary::Mul, d0, inv_s2).map_err(err)?;
            let a10_s2 = b.binary(Binary::Mul, a10, s2).map_err(err)?;
            let x2 = b.binary(Binary::Sub, a10_s2, x0).map_err(err)?;
            let x3 = b.binary(Binary::Mul, d1, inv_s2).map_err(err)?;
            for out in [x0, x1, x2, x3] {
                b.output(out, in_hdt).map_err(err)?;
            }
            Ok((b.finish().map_err(err)?, vec![RowMapOut::Row(in_hdt); 4]))
        }
        (BilinearBasisMode::KarstadtSchwartzH2, false) => {
            // Orthogonal `H_2` on K-halves fused with Karstadt–Schwartz:
            //   y0 = (B00 + B01) / √2,  y1 = (B00 - B01) / √2,
            //   y2 = y0 - √2 * B11,     y3 = (B10 - B11) / √2.
            let b00 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let b01 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let b10 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let b11 = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
            let inv_s2 = b.constant(std::f32::consts::FRAC_1_SQRT_2).map_err(err)?;
            let s2 = b.constant(std::f32::consts::SQRT_2).map_err(err)?;
            let s0 = b.binary(Binary::Add, b00, b01).map_err(err)?;
            let d0 = b.binary(Binary::Sub, b00, b01).map_err(err)?;
            let d1 = b.binary(Binary::Sub, b10, b11).map_err(err)?;
            let y0 = b.binary(Binary::Mul, s0, inv_s2).map_err(err)?;
            let y1 = b.binary(Binary::Mul, d0, inv_s2).map_err(err)?;
            let b11_s2 = b.binary(Binary::Mul, b11, s2).map_err(err)?;
            let y2 = b.binary(Binary::Sub, y0, b11_s2).map_err(err)?;
            let y3 = b.binary(Binary::Mul, d1, inv_s2).map_err(err)?;
            for out in [y0, y1, y2, y3] {
                b.output(out, in_hdt).map_err(err)?;
            }
            Ok((b.finish().map_err(err)?, vec![RowMapOut::Row(in_hdt); 4]))
        }
    }
}

fn build_prologue_pair(in_hdt: HookDtype, op: Binary) -> Result<Program, GemmPlanError> {
    let err = |_| GemmPlanError::TileUnsupportedOnFamily;
    let mut b = Builder::new(1);
    let x = b.lane(0).map_err(err)?;
    let s = b.side(in_hdt, Index::ELEMENT).map_err(err)?;
    let y = b.binary(op, x, s).map_err(err)?;
    b.output(y, in_hdt).map_err(err)?;
    b.finish().map_err(err)
}

#[derive(Clone, Copy)]
enum EpilogueCombine {
    None,
    LaneAddSide0,
    SumSidesSubLane,
    SumSidesAddLaneAndTM5,
}

fn build_epilogue_combine(
    kind: EpilogueCombine,
    out_hdt: HookDtype,
) -> Result<Option<Program>, GemmPlanError> {
    let err = |_| GemmPlanError::TileUnsupportedOnFamily;
    let mut b = Builder::new(1);
    let acc = b.lane(0).map_err(err)?;
    match kind {
        EpilogueCombine::None => return Ok(None),
        EpilogueCombine::LaneAddSide0 => {
            let s0 = b.side(HookDtype::F32, Index::ELEMENT).map_err(err)?;
            let out = b.binary(Binary::Add, acc, s0).map_err(err)?;
            b.output(out, out_hdt).map_err(err)?;
        }
        EpilogueCombine::SumSidesSubLane => {
            let s0 = b.side(HookDtype::F32, Index::ELEMENT).map_err(err)?;
            let s1 = b.side(HookDtype::F32, Index::ELEMENT).map_err(err)?;
            let t = b.binary(Binary::Add, s0, s1).map_err(err)?;
            let out = b.binary(Binary::Sub, t, acc).map_err(err)?;
            b.output(out, out_hdt).map_err(err)?;
        }
        EpilogueCombine::SumSidesAddLaneAndTM5 => {
            // Emit both `C11 = round(t + M5 + m7)` and full-FP32 `TempTM5 = t + M5` so `M3`
            // forms `C01 = round(M3 + TempTM5)` without feeding narrowed `C11` back into `C01`.
            let s0 = b.side(HookDtype::F32, Index::ELEMENT).map_err(err)?;
            let s1 = b.side(HookDtype::F32, Index::ELEMENT).map_err(err)?;
            let tm5 = b.binary(Binary::Add, s0, acc).map_err(err)?;
            let c11 = b.binary(Binary::Add, tm5, s1).map_err(err)?;
            b.output(c11, out_hdt).map_err(err)?;
            b.output(tm5, HookDtype::F32).map_err(err)?;
        }
    }
    Ok(Some(b.finish().map_err(err)?))
}

fn make_dense_spec(
    spec: BilinearGemmSpec,
    m: u32,
    n: u32,
    k: u32,
    output_dtype: GemmOutputDType,
    accumulate: bool,
) -> Stage4GemmSpec {
    let req = GemmPlanRequest {
        kind: GemmKernelKind::Dense, dtype: spec.dtype, output_dtype, epilogue: GemmEpilogue::Plain,
        scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None, m, n, k, groups: 1,
        accumulate, tiled_scales: false, persistent: true, uses_pdl: spec.uses_pdl,
        uses_clc: false, accurate: spec.accurate,
        requested_tile_m: 0, requested_tile_n: 0, requested_tile_k: 0, requested_stages: 0,
        requested_splits: 1,
    };
    Stage4GemmSpec {
        target_sm: spec.target_sm, req, b_kn: false, b_parts: 1,
        epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false,
        round_pre_act: false,
    }
}

/// Plans and CM02-prices a fused Karstadt–Schwartz `(2, 2, 2; 7)` bilinear GEMM against the
/// direct Stage 4 GEMM on `facts`, setting `preferred = bilinear_seconds < direct_seconds`.
pub fn plan_bilinear_gemm(
    spec: BilinearGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<BilinearGemmPlan, EmitError<GemmPlanError>> {
    if spec.target_sm != facts.target_sm {
        return Err(EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily));
    }
    if spec.m == 0
        || spec.n == 0
        || spec.k == 0
        || !spec.m.is_multiple_of(2)
        || !spec.n.is_multiple_of(2)
        || !spec.k.is_multiple_of(2)
    {
        return Err(EmitError::Plan(GemmPlanError::InvalidDimensions));
    }
    let in_hdt = element_type(spec.dtype).ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let out_hdt = output_to_hook_dtype(spec.output_dtype)?;
    let (mh, nh, kh) = (spec.m / 2, spec.n / 2, spec.k / 2);

    // 1. Direct GEMM baseline priced with CM02.
    let direct_spec = make_dense_spec(spec, spec.m, spec.n, spec.k, spec.output_dtype, false);
    let direct_planned = plan_stage4_gemm_with_facts(direct_spec, facts)?;
    let direct_plan = direct_planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let direct_seconds = gemm_product_seconds_for(
        &direct_spec.req,
        &direct_plan,
        &facts,
        false,
        Hooks::default(),
        Default::default(),
        false,
        false,
    )?
    .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;

    // 2. Basis `row_map` stages (`phi_A` and `phi_B`) priced through `RowPriceSpec::RowMap`.
    let build_stage = |is_a: bool, rows: u32| -> Result<BilinearStage, EmitError<GemmPlanError>> {
        let (program, outputs) = build_basis_program(spec.basis, is_a, in_hdt)?;
        let rm_spec = RowMapSpec {
            target_sm: spec.target_sm,
            accurate: spec.accurate,
            uses_pdl: spec.uses_pdl,
            threads_per_block: 0,
            row_width_hint: kh,
        };
        let (chosen, estimated_seconds) = resolve_row_plan_seconds(
            RowPriceSpec::RowMap { spec: rm_spec, opts: row_map_price_opts(&program, &outputs) },
            rows,
            kh,
            &facts,
        )
        .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
        let resolved_spec = RowMapSpec { threads_per_block: chosen.requested_threads(), ..rm_spec };
        let _ = plan_row_map_with_facts(resolved_spec, &program, &outputs, facts)
            .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
        Ok(BilinearStage { spec: resolved_spec, program, outputs, estimated_seconds })
    };
    let basis_a = build_stage(true, mh)?;
    let basis_b = build_stage(false, nh)?;

    // 3. All 7 Karstadt–Schwartz quadrant products `M1..M7` with fused prologues/epilogues.
    use BilinearQuadrantSource as Q;
    let (a0, a1, a2, a3, b0, b1, b2, b3) = match spec.basis {
        BilinearBasisMode::KarstadtSchwartz => (Q::A00, Q::A01, Q::X2, Q::A11, Q::B00, Q::B01, Q::Y2, Q::B11),
        BilinearBasisMode::KarstadtSchwartzH2 => (Q::X0, Q::X1, Q::X2, Q::X3, Q::Y0, Q::Y1, Q::Y2, Q::Y3),
    };
    struct StepDef {
        index: u8,
        a: (Q, Option<(Q, Binary)>),
        b: (Q, Option<(Q, Binary)>),
        ep: EpilogueCombine,
        ep_sides: &'static [Q],
        out_dtype: GemmOutputDType,
        accumulate: bool,
        dest: Q,
        extra_dest: Option<Q>,
    }
    let defs = [
        StepDef {
            index: 1, a: (a0, None), b: (b0, None), ep: EpilogueCombine::None,
            ep_sides: &[], out_dtype: GemmOutputDType::F32, accumulate: false,
            dest: Q::TempT, extra_dest: None,
        },
        StepDef {
            index: 2, a: (a1, None), b: (b1, None), ep: EpilogueCombine::LaneAddSide0,
            ep_sides: &[Q::TempT], out_dtype: spec.output_dtype, accumulate: false,
            dest: Q::OutC00, extra_dest: None,
        },
        StepDef {
            index: 6, a: (a2, None), b: (b2, None), ep: EpilogueCombine::None,
            ep_sides: &[], out_dtype: GemmOutputDType::F32, accumulate: true,
            dest: Q::TempT, extra_dest: None,
        },
        StepDef {
            index: 7, a: (a3, Some((a2, Binary::Sub))), b: (b2, Some((b0, Binary::Sub))),
            ep: EpilogueCombine::None, ep_sides: &[], out_dtype: GemmOutputDType::F32,
            accumulate: false, dest: Q::TempM7, extra_dest: None,
        },
        StepDef {
            index: 4, a: (a3, None), b: (b2, Some((b1, Binary::Sub))),
            ep: EpilogueCombine::SumSidesSubLane, ep_sides: &[Q::TempT, Q::TempM7],
            out_dtype: spec.output_dtype, accumulate: false, dest: Q::OutC10, extra_dest: None,
        },
        StepDef {
            index: 5, a: (a2, Some((a0, Binary::Add))), b: (b3, Some((b2, Binary::Sub))),
            ep: EpilogueCombine::SumSidesAddLaneAndTM5, ep_sides: &[Q::TempT, Q::TempM7],
            out_dtype: spec.output_dtype, accumulate: false,
            dest: Q::OutC11, extra_dest: Some(Q::TempTM5),
        },
        StepDef {
            index: 3, a: (a1, Some((a2, Binary::Sub))), b: (b3, None),
            ep: EpilogueCombine::LaneAddSide0, ep_sides: &[Q::TempTM5],
            out_dtype: spec.output_dtype, accumulate: false, dest: Q::OutC01, extra_dest: None,
        },
    ];

    let stored = Stored::Elements(spec.dtype);
    let mut steps = Vec::with_capacity(7);
    let mut bilinear_seconds = basis_a.estimated_seconds + basis_b.estimated_seconds;
    for def in defs {
        let prologue_a = match def.a.1 {
            Some((_, op)) => Some(build_prologue_pair(in_hdt, op)?),
            None => None,
        };
        let prologue_b = match def.b.1 {
            Some((_, op)) => Some(build_prologue_pair(in_hdt, op)?),
            None => None,
        };
        let epilogue = build_epilogue_combine(def.ep, out_hdt)?;
        let step_spec = make_dense_spec(spec, mh, nh, kh, def.out_dtype, def.accumulate);
        let hooks = Hooks {
            epilogue: epilogue.as_ref(),
            a: prologue_a.as_ref().map(|p| Read { stored, program: p }),
            b: prologue_b.as_ref().map(|p| Read { stored, program: p }),
        };
        let planned = plan_stage4_gemm_hooked(step_spec, facts, hooks)?;
        let plan = planned
            .launch_plan
            .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
        let estimated_seconds = gemm_product_seconds_for(
            &step_spec.req,
            &plan,
            &facts,
            false,
            hooks,
            Default::default(),
            false,
            false,
        )?
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
        bilinear_seconds += estimated_seconds;
        steps.push(BilinearProductStep {
            index: def.index,
            a_primary: def.a.0,
            a_side: def.a.1.map(|(s, _)| s),
            prologue_a,
            b_primary: def.b.0,
            b_side: def.b.1.map(|(s, _)| s),
            prologue_b,
            epilogue_sides: def.ep_sides.to_vec(),
            epilogue,
            accumulate: def.accumulate,
            dest: def.dest,
            extra_dest: def.extra_dest,
            spec: step_spec,
            plan,
            estimated_seconds,
        });
    }

    Ok(BilinearGemmPlan {
        spec,
        direct_plan,
        direct_seconds,
        basis_a,
        basis_b,
        steps,
        bilinear_seconds,
        preferred: bilinear_seconds < direct_seconds,
    })
}

/// Emits and formally certifies all 9 PTX kernels (`basis_a`, `basis_b`, and `M1..M7`) for `plan`.
pub fn emit_bilinear_gemm_kernels(
    plan: &BilinearGemmPlan,
    facts: NvidiaTargetFacts,
) -> Result<EmittedBilinearGemm, EmitError<GemmPlanError>> {
    let basis_a = emit_row_map_ptx_with_facts(
        plan.basis_a.spec,
        &plan.basis_a.program,
        &plan.basis_a.outputs,
        facts,
    )
    .map_err(|_| EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily))?;
    let basis_b = emit_row_map_ptx_with_facts(
        plan.basis_b.spec,
        &plan.basis_b.program,
        &plan.basis_b.outputs,
        facts,
    )
    .map_err(|_| EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily))?;
    let stored = Stored::Elements(plan.spec.dtype);
    let mut steps = Vec::with_capacity(plan.steps.len());
    for step in &plan.steps {
        let hooks = Hooks {
            epilogue: step.epilogue.as_ref(),
            a: step.prologue_a.as_ref().map(|p| Read { stored, program: p }),
            b: step.prologue_b.as_ref().map(|p| Read { stored, program: p }),
        };
        steps.push(emit_stage4_gemm_ptx_hooked(step.spec, facts, hooks)?);
    }
    Ok(EmittedBilinearGemm { basis_a, basis_b, steps })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::abi::FormalParamRole;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid_3d,
        swizzled_tma2d_param,
    };
    use crate::codegen::tma::{BufferContract, BufferDType};
    use std::collections::HashMap;

    fn split_quadrants<T: Copy + Default>(mat: &[T], rows: usize, cols: usize) -> [Vec<T>; 4] {
        let (rh, ch) = (rows / 2, cols / 2);
        let mut qs = [
            vec![T::default(); rh * ch],
            vec![T::default(); rh * ch],
            vec![T::default(); rh * ch],
            vec![T::default(); rh * ch],
        ];
        for r in 0..rh {
            for c in 0..ch {
                qs[0][r * ch + c] = mat[r * cols + c];
                qs[1][r * ch + c] = mat[r * cols + (ch + c)];
                qs[2][r * ch + c] = mat[(rh + r) * cols + c];
                qs[3][r * ch + c] = mat[(rh + r) * cols + (ch + c)];
            }
        }
        qs
    }

    fn visit_quadrants<T: Copy>(
        mh: usize,
        nh: usize,
        (c00, c01, c10, c11): (&[T], &[T], &[T], &[T]),
        mut f: impl FnMut(T, usize, usize),
    ) {
        for r in 0..mh {
            for c in 0..nh {
                f(c00[r * nh + c], r, c);
                f(c01[r * nh + c], r, nh + c);
                f(c10[r * nh + c], mh + r, c);
                f(c11[r * nh + c], mh + r, nh + c);
            }
        }
    }

    fn run_row_map_kernel(
        kern: &GeneratedKernel,
        target_sm: TargetSm,
        rows: usize,
        cols: usize,
        in_bufs: Vec<Vec<u8>>,
        n_outs: usize,
        elem_bytes: usize,
    ) -> Vec<Vec<u8>> {
        let dt = if elem_bytes == 2 { BufferDType::Bf16 } else { BufferDType::F32 };
        let contract = BufferContract {
            dtype: dt,
            rank: 2,
            dims: [rows as u64, cols as u64, 1, 1, 1],
        };
        let args = vec![contract; in_bufs.len()];
        let rets = vec![contract; n_outs];
        let grid = kern
            .formal_abi
            .eval_launch(target_sm, &args, &rets, &[], None)
            .unwrap()
            .grid();
        let n_in = in_bufs.len();
        let mut buffers = in_bufs;
        for _ in 0..n_outs {
            buffers.push(vec![0u8; rows * cols * elem_bytes]);
        }
        let params: Vec<(&str, ParamVal)> = kern.module.kernels[0]
            .params
            .iter()
            .zip(&kern.formal_abi.param_roles)
            .map(|(p, role)| {
                let name = p.name.as_str();
                let val = match *role {
                    FormalParamRole::DeviceArg(i) => ParamVal::Buf(usize::from(i)),
                    FormalParamRole::DeviceRet(i) => ParamVal::Buf(n_in + usize::from(i)),
                    FormalParamRole::ScalarU32 if name == "p_rows" => ParamVal::U32(rows as u32),
                    FormalParamRole::ScalarU32 if name == "p_cols" => ParamVal::U32(cols as u32),
                    other => panic!("unexpected row_map role {other:?} ({name})"),
                };
                (name, val)
            })
            .collect();
        let res = run_ptx_grid_3d(&kern.ptx_text, grid, kern.threads_per_block, kern.smem_bytes, &params, buffers);
        res.buffers[n_in..].to_vec()
    }

    fn run_bilinear_step_kernel(
        kern: &GeneratedKernel,
        step: &BilinearProductStep,
        target_sm: TargetSm,
        mh: usize,
        nh: usize,
        kh: usize,
        store: &mut HashMap<BilinearQuadrantSource, Vec<u8>>,
    ) {
        let out_bytes = step.spec.req.output_dtype.element_bytes() as usize;
        let out_dt = match step.spec.req.output_dtype {
            GemmOutputDType::F32 => BufferDType::F32,
            GemmOutputDType::Bf16 => BufferDType::Bf16,
            other => panic!("unexpected bilinear test output dtype {other:?}"),
        };
        let buf2 = |dtype, r, c| BufferContract { dtype, rank: 2, dims: [r as u64, c as u64, 1, 1, 1] };

        let mut arg_bufs: Vec<(BufferContract, Vec<u8>)> = vec![
            (buf2(BufferDType::Bf16, mh, kh), store[&step.a_primary].clone()),
            (buf2(BufferDType::Bf16, nh, kh), store[&step.b_primary].clone()),
        ];
        if step.accumulate {
            arg_bufs.push((buf2(out_dt, mh, nh), store[&step.dest].clone()));
        }
        for &src in &step.epilogue_sides {
            arg_bufs.push((buf2(BufferDType::F32, mh, nh), store[&src].clone()));
        }
        if let Some(src) = step.a_side {
            arg_bufs.push((buf2(BufferDType::Bf16, mh, kh), store[&src].clone()));
        }
        if let Some(src) = step.b_side {
            arg_bufs.push((buf2(BufferDType::Bf16, nh, kh), store[&src].clone()));
        }

        let args: Vec<BufferContract> = arg_bufs.iter().map(|(c, _)| *c).collect();
        let mut rets = vec![buf2(out_dt, mh, nh)];
        if step.extra_dest.is_some() {
            rets.push(buf2(BufferDType::F32, mh, nh));
        }
        let grid = kern
            .formal_abi
            .eval_launch(target_sm, &args, &rets, &[], None)
            .unwrap()
            .grid();

        let out_idx = arg_bufs.len();
        let mut buffers: Vec<Vec<u8>> = arg_bufs.into_iter().map(|(_, b)| b).collect();
        buffers.push(vec![0u8; mh * nh * out_bytes]);
        if step.extra_dest.is_some() {
            buffers.push(vec![0u8; mh * nh * 4]);
        }

        let params: Vec<(&str, ParamVal)> = kern.module.kernels[0]
            .params
            .iter()
            .zip(&kern.formal_abi.param_roles)
            .enumerate()
            .map(|(pidx, (p, role))| {
                let name = p.name.as_str();
                let val = match *role {
                    FormalParamRole::TmaInput(0) => {
                        swizzled_tma2d_param(&kern.formal_abi, pidx, 0, (mh as u32, kh as u32), 2)
                    }
                    FormalParamRole::TmaInput(1) => {
                        swizzled_tma2d_param(&kern.formal_abi, pidx, 1, (nh as u32, kh as u32), 2)
                    }
                    FormalParamRole::TmaOutput(0) => swizzled_tma2d_param(
                        &kern.formal_abi, pidx, out_idx, (mh as u32, nh as u32), out_bytes as u32,
                    ),
                    FormalParamRole::DeviceArg(i) => ParamVal::Buf(usize::from(i)),
                    FormalParamRole::DeviceRet(i) => ParamVal::Buf(out_idx + usize::from(i)),
                    FormalParamRole::ScalarU32 if name == "p_m" => ParamVal::U32(mh as u32),
                    FormalParamRole::ScalarU32 if name == "p_n" => ParamVal::U32(nh as u32),
                    FormalParamRole::ScalarU32 if name == "p_k" => ParamVal::U32(kh as u32),
                    other => panic!("unexpected GEMM role {other:?} ({name}) in bilinear M{}", step.index),
                };
                (name, val)
            })
            .collect();
        let res = run_ptx_grid_3d(&kern.ptx_text, grid, kern.threads_per_block, kern.smem_bytes, &params, buffers);
        store.insert(step.dest, res.buffers[out_idx].clone());
        if let Some(extra) = step.extra_dest {
            store.insert(extra, res.buffers[out_idx + 1].clone());
        }
    }

    #[test]
    fn karstadt_schwartz_and_h2_algebraic_exactness_f64() {
        let (m, n, k) = (8usize, 8usize, 8usize);
        let a: Vec<f64> = (0..m * k).map(|i| (((i * 19 + 7) % 37) as f64 - 18.0) * 0.13).collect();
        let b: Vec<f64> = (0..n * k).map(|i| (((i * 23 + 11) % 31) as f64 - 15.0) * 0.17).collect();
        let mm = |x: &[f64], y: &[f64], r: usize, c: usize, d: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; r * c];
            for i in 0..r {
                for j in 0..c {
                    let mut s = 0.0;
                    for kk in 0..d {
                        s += x[i * d + kk] * y[j * d + kk];
                    }
                    out[i * c + j] = s;
                }
            }
            out
        };
        let ref_c = mm(&a, &b, m, n, k);
        let (mh, nh, kh) = (m / 2, n / 2, k / 2);
        let [a00, a01, a10, a11] = split_quadrants(&a, m, k);
        let [b00, b01, b10, b11] = split_quadrants(&b, n, k);
        let add = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x + y).collect::<Vec<_>>();
        let sub = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x - y).collect::<Vec<_>>();

        for use_h2 in [false, true] {
            let (x0, x1, x2, x3, y0, y1, y2, y3) = if !use_h2 {
                (a00.clone(), a01.clone(), sub(&add(&a10, &a11), &a00), a11.clone(),
                 b00.clone(), b01.clone(), add(&sub(&b11, &b10), &b00), b11.clone())
            } else {
                let s = std::f64::consts::FRAC_1_SQRT_2;
                let s2 = std::f64::consts::SQRT_2;
                let x0: Vec<f64> = add(&a00, &a01).into_iter().map(|v| v * s).collect();
                let x1: Vec<f64> = sub(&a00, &a01).into_iter().map(|v| v * s).collect();
                let x2: Vec<f64> = a10.iter().zip(&x0).map(|(v, u)| v * s2 - u).collect();
                let x3: Vec<f64> = sub(&a10, &a11).into_iter().map(|v| v * s).collect();
                let y0: Vec<f64> = add(&b00, &b01).into_iter().map(|v| v * s).collect();
                let y1: Vec<f64> = sub(&b00, &b01).into_iter().map(|v| v * s).collect();
                let y2: Vec<f64> = y0.iter().zip(&b11).map(|(u, v)| u - v * s2).collect();
                let y3: Vec<f64> = sub(&b10, &b11).into_iter().map(|v| v * s).collect();
                (x0, x1, x2, x3, y0, y1, y2, y3)
            };
            let m1 = mm(&x0, &y0, mh, nh, kh);
            let m2 = mm(&x1, &y1, mh, nh, kh);
            let m6 = mm(&x2, &y2, mh, nh, kh);
            let m7 = mm(&sub(&x3, &x2), &sub(&y2, &y0), mh, nh, kh);
            let m4 = mm(&x3, &sub(&y2, &y1), mh, nh, kh);
            let m5 = mm(&add(&x2, &x0), &sub(&y3, &y2), mh, nh, kh);
            let m3 = mm(&sub(&x1, &x2), &y3, mh, nh, kh);
            let t = add(&m1, &m6);
            let t7 = add(&t, &m7);
            let c00 = add(&m1, &m2);
            let c10 = sub(&t7, &m4);
            let c11 = add(&t7, &m5);
            let c01 = add(&sub(&m3, &m7), &c11);
            visit_quadrants(mh, nh, (&c00, &c01, &c10, &c11), |got, rr, cc| {
                let err = (got - ref_c[rr * n + cc]).abs();
                assert!(err < 1e-12, "use_h2={use_h2} ({rr},{cc}): got {got} ref {}", ref_c[rr * n + cc]);
            });
        }
    }

    #[test]
    fn bilinear_karstadt_schwartz_and_h2_end_to_end_ptx_execution() {
        let target_sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
        let (m, n, k) = (64usize, 64usize, 64usize);
        let (mh, nh, kh) = (m / 2, n / 2, k / 2);

        for (basis, output_dtype, spike_outlier) in [
            (BilinearBasisMode::KarstadtSchwartz, GemmOutputDType::F32, false),
            (BilinearBasisMode::KarstadtSchwartz, GemmOutputDType::Bf16, false),
            (BilinearBasisMode::KarstadtSchwartzH2, GemmOutputDType::F32, true),
        ] {
            let mut a: Vec<f32> = (0..m * k)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 17 + 5) % 29) as f32 - 14.0) * 0.0625)))
                .collect();
            let b: Vec<f32> = (0..n * k)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 3) % 23) as f32 - 11.0) * 0.0625)))
                .collect();
            if spike_outlier {
                // Inject a localized channel outlier in K-half 0 to verify H_2 preserves exact A @ B^T.
                for r in 0..m {
                    a[r * k + 3] = bf16_to_f32(f32_to_bf16(if r % 2 == 0 { 4.5 } else { -4.5 }));
                }
            }
            let spec = BilinearGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                basis,
                accurate: false,
                uses_pdl: false,
            };
            let plan = plan_bilinear_gemm(spec, facts).unwrap();
            let emitted = emit_bilinear_gemm_kernels(&plan, facts).unwrap();
            assert_eq!(emitted.steps.len(), 7);

            let [a00, a01, a10, a11] = split_quadrants(&a, m, k);
            let [b00, b01, b10, b11] = split_quadrants(&b, n, k);
            let mut store: HashMap<BilinearQuadrantSource, Vec<u8>> = HashMap::new();
            use BilinearQuadrantSource as Q;
            for (q, vals) in [
                (Q::A00, &a00), (Q::A01, &a01), (Q::A10, &a10), (Q::A11, &a11),
                (Q::B00, &b00), (Q::B01, &b01), (Q::B10, &b10), (Q::B11, &b11),
            ] {
                store.insert(q, bf16_bytes(vals));
            }

            match basis {
                BilinearBasisMode::KarstadtSchwartz => {
                    let xa = run_row_map_kernel(
                        &emitted.basis_a, target_sm, mh, kh,
                        vec![store[&Q::A00].clone(), store[&Q::A10].clone(), store[&Q::A11].clone()],
                        1, 2,
                    );
                    store.insert(Q::X2, xa[0].clone());
                    let yb = run_row_map_kernel(
                        &emitted.basis_b, target_sm, nh, kh,
                        vec![store[&Q::B00].clone(), store[&Q::B10].clone(), store[&Q::B11].clone()],
                        1, 2,
                    );
                    store.insert(Q::Y2, yb[0].clone());
                }
                BilinearBasisMode::KarstadtSchwartzH2 => {
                    let xa = run_row_map_kernel(
                        &emitted.basis_a, target_sm, mh, kh,
                        vec![
                            store[&Q::A00].clone(), store[&Q::A01].clone(),
                            store[&Q::A10].clone(), store[&Q::A11].clone(),
                        ],
                        4, 2,
                    );
                    for (q, buf) in [Q::X0, Q::X1, Q::X2, Q::X3].into_iter().zip(xa) {
                        store.insert(q, buf);
                    }
                    let yb = run_row_map_kernel(
                        &emitted.basis_b, target_sm, nh, kh,
                        vec![
                            store[&Q::B00].clone(), store[&Q::B01].clone(),
                            store[&Q::B10].clone(), store[&Q::B11].clone(),
                        ],
                        4, 2,
                    );
                    for (q, buf) in [Q::Y0, Q::Y1, Q::Y2, Q::Y3].into_iter().zip(yb) {
                        store.insert(q, buf);
                    }
                }
            }

            for (step, kern) in plan.steps.iter().zip(&emitted.steps) {
                run_bilinear_step_kernel(kern, step, target_sm, mh, nh, kh, &mut store);
            }

            let read_out = |q: Q| -> Vec<f32> {
                match output_dtype {
                    GemmOutputDType::F32 => read_f32s(&store[&q]),
                    GemmOutputDType::Bf16 => read_bf16s(&store[&q]),
                    _ => unreachable!(),
                }
            };
            let (c00, c01, c10, c11) = (
                read_out(Q::OutC00),
                read_out(Q::OutC01),
                read_out(Q::OutC10),
                read_out(Q::OutC11),
            );
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            let mut max_err = 0.0f64;
            visit_quadrants(mh, nh, (&c00, &c01, &c10, &c11), |got, rr, cc| {
                let ref_v: f64 = (0..k).map(|kk| f64::from(a[rr * k + kk]) * f64::from(b[cc * k + kk])).sum();
                let e = (f64::from(got) - ref_v).abs();
                sq_err += e * e;
                sq_ref += ref_v * ref_v;
                max_err = max_err.max(e);
            });
            let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
            // Plain BF16 Karstadt–Schwartz rounds intermediate sums/prologues to BF16 (`eps ~ 7.8e-3`).
            let tol = match (basis, output_dtype) {
                (BilinearBasisMode::KarstadtSchwartz, GemmOutputDType::F32) => 0.02,
                (BilinearBasisMode::KarstadtSchwartz, GemmOutputDType::Bf16) => 0.025,
                (BilinearBasisMode::KarstadtSchwartzH2, GemmOutputDType::F32) => 0.03,
                _ => 0.03,
            };
            assert!(
                rel_l2 < tol,
                "{basis:?} {output_dtype:?} rel_l2={rel_l2:.5} max_err={max_err:.5} exceeds {tol}"
            );
        }

        // Exact BF16 cancellation witness: A10 = B10 = 17/16, all other quadrants zero.
        // All input transforms are exact in BF16; feeding full-FP32 `TempTM5 = t + M5` to `M3`
        // (instead of narrowed BF16 `C11`) guarantees exact `C01 == 0.0` (would drift to -1/256 otherwise).
        let exact_spec = BilinearGemmSpec {
            target_sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            basis: BilinearBasisMode::KarstadtSchwartz,
            accurate: false,
            uses_pdl: false,
        };
        let exact_plan = plan_bilinear_gemm(exact_spec, facts).unwrap();
        let exact_emit = emit_bilinear_gemm_kernels(&exact_plan, facts).unwrap();
        let mut store: HashMap<BilinearQuadrantSource, Vec<u8>> = HashMap::new();
        use BilinearQuadrantSource as Q;
        let zeros = bf16_bytes(&vec![0.0f32; mh * kh]);
        let val = bf16_bytes(&vec![17.0f32 / 16.0; mh * kh]);
        for (q, buf) in [
            (Q::A00, &zeros), (Q::A01, &zeros), (Q::A10, &val), (Q::A11, &zeros),
            (Q::B00, &zeros), (Q::B01, &zeros), (Q::B10, &val), (Q::B11, &zeros),
        ] {
            store.insert(q, buf.clone());
        }
        let xa = run_row_map_kernel(
            &exact_emit.basis_a, target_sm, mh, kh,
            vec![zeros.clone(), val.clone(), zeros.clone()], 1, 2,
        );
        store.insert(Q::X2, xa[0].clone());
        let yb = run_row_map_kernel(
            &exact_emit.basis_b, target_sm, nh, kh,
            vec![zeros.clone(), val.clone(), zeros], 1, 2,
        );
        store.insert(Q::Y2, yb[0].clone());
        for (step, kern) in exact_plan.steps.iter().zip(&exact_emit.steps) {
            run_bilinear_step_kernel(kern, step, target_sm, mh, nh, kh, &mut store);
        }
        for (idx, &v) in read_bf16s(&store[&Q::OutC01]).iter().enumerate() {
            assert_eq!(v, 0.0, "BF16 C01 leaked narrowed C11 rounding error at {idx}: got {v}");
        }
        let want_c11 = bf16_to_f32(f32_to_bf16((kh as f32) * (17.0f32 / 16.0) * (17.0f32 / 16.0)));
        for (idx, &v) in read_bf16s(&store[&Q::OutC11]).iter().enumerate() {
            assert_eq!(v, want_c11, "BF16 C11 mismatch at {idx}: got {v} want {want_c11}");
        }
    }

    #[test]
    fn bilinear_cm02_pricing_and_crossover_on_b300() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let quote = |dim: u32, basis: BilinearBasisMode| {
            plan_bilinear_gemm(
                BilinearGemmSpec {
                    target_sm: TargetSm::Sm103a,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16,
                    m: dim,
                    n: dim,
                    k: dim,
                    basis,
                    accurate: false,
                    uses_pdl: false,
                },
                b300,
            )
            .unwrap()
        };
        let small = quote(512, BilinearBasisMode::KarstadtSchwartz);
        assert!(
            !small.preferred,
            "small 512^3 must stay direct: bilinear={} direct={}",
            small.bilinear_seconds,
            small.direct_seconds,
        );
        let large = quote(16_384, BilinearBasisMode::KarstadtSchwartz);
        let ks_8192 = quote(8_192, BilinearBasisMode::KarstadtSchwartz);
        let h2_8192 = quote(8_192, BilinearBasisMode::KarstadtSchwartzH2);
        let sum_parts = large.basis_a.estimated_seconds
            + large.basis_b.estimated_seconds
            + large.steps.iter().map(|s| s.estimated_seconds).sum::<f64>();
        assert!(
            (large.bilinear_seconds - sum_parts).abs() <= 1e-12 * sum_parts.max(1.0),
            "16384^3 total must match sum of basis and step quotes: {} vs {}",
            large.bilinear_seconds,
            sum_parts,
        );
        // Unhooked half-dimension (`8192^3`) steps carry 1/8 the FLOPs of direct `16384^3`;
        // dual-prologue steps drop TMA for software staging and must price strictly above them.
        let unhooked_m1 = large.steps.iter().find(|s| s.index == 1).unwrap().estimated_seconds;
        for step in &large.steps {
            if step.prologue_a.is_none() && step.prologue_b.is_none() {
                assert!(
                    step.estimated_seconds < large.direct_seconds * 0.25,
                    "unhooked M{} (8192^3) must price under 0.25x direct 16384^3: {} vs {}",
                    step.index,
                    step.estimated_seconds,
                    large.direct_seconds,
                );
            } else if step.prologue_a.is_some() && step.prologue_b.is_some() {
                assert!(
                    step.estimated_seconds > unhooked_m1,
                    "dual-prologue M{} must price strictly above unhooked M1: {} vs {}",
                    step.index,
                    step.estimated_seconds,
                    unhooked_m1,
                );
            }
        }
        // Cubic compute scaling (`8192^3 -> 16384^3`) amortizes quadratic basis cost.
        assert!(
            large.direct_seconds > ks_8192.direct_seconds * 5.0
                && large.bilinear_seconds < large.direct_seconds * 6.0,
            "16384^3 scaling/ratio out of physical range: direct_8k={} direct_16k={} bilinear_16k={} (ratio={:.3})",
            ks_8192.direct_seconds,
            large.direct_seconds,
            large.bilinear_seconds,
            large.bilinear_seconds / large.direct_seconds,
        );
        assert!(
            large.basis_a.estimated_seconds / large.bilinear_seconds
                < ks_8192.basis_a.estimated_seconds / ks_8192.bilinear_seconds,
            "O(N^2) basis share must shrink from 8192^3 to 16384^3",
        );
        assert!(
            h2_8192.basis_a.estimated_seconds > ks_8192.basis_a.estimated_seconds,
            "H2 4-output basis must price strictly above 1-output basis at 8192^3"
        );
    }
}
