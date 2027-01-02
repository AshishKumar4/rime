//! Typed launch parameters, view placement, and schedule construction.

use super::ScheduleLowerError;
use crate::codegen::ir::PtxRegDecl;
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm};
use crate::codegen::ir::PtxType as PtxTy;
use std::collections::BTreeMap;

use rime_cute::CopyAtom;
use crate::codegen::legalize::NvidiaTargetFacts;
use rime_schedule::ir::{
    BarrierId, BarrierSpec, BufferId, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace,
    PrecisionMode, RingId, RingSpec, RoleId, RoleKind, RoleSpec, ScalarDType, ScheduleOp, Scope,
    TensorView,
};
use rime_schedule::physical_layout::{
    PhysicalSmemLayout, SmemOverlaySlab, SmemSlabMember, TmemSlicePlacement,
};
use rime_schedule::tile_graph::{
    FragmentMap, DrainMode, GridAxis, GridRemap, LoopDomain, ReduceKind, TileDimMap,
    TileIndexSource, TileOpAttachment, TiledProgram, ViewTileMap,
};

use super::{BoundGmemView, place_tiled_program};
use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole,
    FormalScratchSpec, GridDimRule, ScalarParamRule, FormalTmaExpectation,
};
use crate::codegen::cute;
use crate::codegen::ir::{MmaDType, PtxParam, PtxParamKind, PtxType, SwizzleMode};
use crate::codegen::tma::{emit_tma_swizzle, tma_atom_bytes};

/// Per-lane register allocation in complete warpgroup quanta. The
/// resident entry allocation is conserved during a producer handoff.
#[derive(Clone, Copy)]
pub(crate) struct WarpgroupFile {
    pub entry: u32,
    pub ceiling: u32,
}

impl WarpgroupFile {
    pub(crate) fn new((lane, file): (u32, u32), threads: u32, residency: u32) -> Self {
        use rime_facts::catalog::SETMAXNREG;
        Self {
            entry: SETMAXNREG.below(i64::from((file / residency / threads).min(lane))) as u32,
            ceiling: SETMAXNREG.below(i64::from(lane)) as u32,
        }
    }

    pub(crate) fn partition(self, producers: u32, consumers: u32, live: u32) -> (u32, u32) {
        use rime_facts::catalog::SETMAXNREG;
        let quantum = SETMAXNREG.step as u32;
        let producer = live.max(SETMAXNREG.lowest as u32).next_multiple_of(quantum).min(self.entry);
        let grant = (self.entry - producer) * producers / consumers;
        let consumer = (self.entry + grant / quantum * quantum).min(self.ceiling);
        (producer, consumer)
    }
}

/// Form the launch from the verified block and any explicitly requested residency and cluster.
/// The body owns its audit samples and synchronization evidence.
pub(crate) fn block_kernel(
    name: String,
    params: Vec<PtxParam>,
    block: [u32; 3],
    (minnctapersm, reqnctapercluster): (Option<u32>, Option<[u32; 3]>),
    extern_shared_sym: Option<String>,
    reg_decls: Vec<crate::codegen::ir::PtxRegDecl>,
    body: crate::codegen::inst::PtxBody,
) -> crate::codegen::ir::PtxKernel {
    crate::codegen::ir::PtxKernel {
        name, params,
        directives: crate::codegen::ir::KernelDirectives {
            reqntid: Some(block), maxntid: None, minnctapersm, reqnctapercluster,
        },
        extern_shared_sym, reg_decls, body: crate::codegen::sync_check::bind_transfers(body),
    }
}

#[derive(Default)]
pub(crate) struct KernelAbiBuilder {
    pub params: Vec<PtxParam>,
    pub param_roles: Vec<FormalParamRole>,
    pub scalar_rules: Vec<ScalarParamRule>,
    pub arg_specs: Vec<FormalBufferSpec>,
    pub ret_specs: Vec<FormalBufferSpec>,
    pub scratch_specs: Vec<FormalScratchSpec>,
    pub tma_expectations: Vec<FormalTmaExpectation>,
    pub allowed_aliases: Vec<AliasRule>,
}

pub(crate) fn buf_spec(dtype_mask: u16, rank: u8, dims: [DimConstraint; 5]) -> FormalBufferSpec {
    FormalBufferSpec { dtype_mask, rank: Some(rank), dims, same_dtype_as_arg: None }
}

pub(crate) fn buf_spec_1d(dtype_mask: u16, d0: DimConstraint) -> FormalBufferSpec {
    let a = DimConstraint::AnyPos;
    buf_spec(dtype_mask, 1, [d0, a, a, a, a])
}

pub(crate) fn buf_spec_2d(
    dtype_mask: u16,
    d0: DimConstraint,
    d1: DimConstraint,
) -> FormalBufferSpec {
    let a = DimConstraint::AnyPos;
    buf_spec(dtype_mask, 2, [d0, d1, a, a, a])
}

pub(crate) fn buf_spec_3d(
    dtype_mask: u16,
    d0: DimConstraint,
    d1: DimConstraint,
    d2: DimConstraint,
) -> FormalBufferSpec {
    let a = DimConstraint::AnyPos;
    buf_spec(dtype_mask, 3, [d0, d1, d2, a, a])
}

pub(crate) fn buf_spec_4d(
    dtype_mask: u16,
    d0: DimConstraint,
    d1: DimConstraint,
    d2: DimConstraint,
    d3: DimConstraint,
) -> FormalBufferSpec {
    buf_spec(dtype_mask, 4, [d0, d1, d2, d3, DimConstraint::AnyPos])
}

pub(crate) fn buf_spec_slice(dtype_mask: u16, dims: &[DimConstraint]) -> FormalBufferSpec {
    buf_spec(
        dtype_mask,
        dims.len() as u8,
        std::array::from_fn(|i| dims.get(i).copied().unwrap_or(DimConstraint::AnyPos)),
    )
}

impl KernelAbiBuilder {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            params: Vec::with_capacity(cap),
            param_roles: Vec::with_capacity(cap),
            scalar_rules: Vec::with_capacity(cap),
            ..Self::default()
        }
    }

    pub(crate) fn push_ptr_param(&mut self, name: impl Into<String>, role: FormalParamRole) {
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        self.param_roles.push(role);
        self.scalar_rules.push(ScalarParamRule::Any);
    }

    pub(crate) fn push_tma_param(
        &mut self,
        name: &str,
        role: FormalParamRole,
        mut tma: FormalTmaExpectation,
    ) {
        tma.param_index = self.params.len() as u8;
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::TensorMap });
        self.param_roles.push(role);
        self.scalar_rules.push(ScalarParamRule::Any);
        self.tma_expectations.push(tma);
    }

    pub(crate) fn push_tma_clone_param(&mut self, name: &str, arg_idx: u8, template_idx: usize) {
        let tma = self.tma_expectations[template_idx];
        self.push_tma_param(name, FormalParamRole::TmaInput(arg_idx), tma);
    }

    pub(crate) fn push_device_arg(&mut self, name: impl Into<String>, spec: FormalBufferSpec) -> u8 {
        let idx = self.arg_specs.len() as u8;
        self.push_ptr_param(name, FormalParamRole::DeviceArg(idx));
        self.arg_specs.push(spec);
        idx
    }

    pub(crate) fn push_scratch(&mut self, name: impl Into<String>, spec: FormalScratchSpec) {
        let idx = self.scratch_specs.len() as u8;
        self.push_ptr_param(name, FormalParamRole::Scratch(idx));
        self.scratch_specs.push(spec);
    }

    pub(crate) fn push_ret(&mut self, name: impl Into<String>, spec: FormalBufferSpec) -> u8 {
        let idx = self.ret_specs.len() as u8;
        self.push_ptr_param(name, FormalParamRole::DeviceRet(idx));
        self.ret_specs.push(spec);
        idx
    }

    pub(crate) fn push_scalar_u32(&mut self, name: impl Into<String>, rule: ScalarParamRule) {
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        self.param_roles.push(FormalParamRole::ScalarU32);
        self.scalar_rules.push(rule);
    }

    pub(crate) fn push_scalar_u32s(&mut self, entries: &[(&str, ScalarParamRule)]) {
        for &(name, rule) in entries {
            self.push_scalar_u32(name, rule);
        }
    }

    pub(crate) fn push_scalar_f32(&mut self, name: &str, rule: ScalarParamRule) {
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        self.param_roles.push(FormalParamRole::ScalarF32);
        self.scalar_rules.push(rule);
    }

    pub(crate) fn buf_spec(mask: u16, dims: &[DimConstraint], same_dtype_as_arg: Option<u8>) -> FormalBufferSpec {
        FormalBufferSpec { same_dtype_as_arg, ..buf_spec_slice(mask, dims) }
    }

    pub(crate) fn arg(
        &mut self,
        name: impl Into<String>,
        dtype_mask: u16,
        dims: &[DimConstraint],
        same_dtype_as_arg: Option<u8>,
    ) -> u8 {
        self.push_device_arg(name, Self::buf_spec(dtype_mask, dims, same_dtype_as_arg))
    }

    pub(crate) fn ret(
        &mut self,
        name: impl Into<String>,
        dtype_mask: u16,
        dims: &[DimConstraint],
        same_dtype_as_arg: Option<u8>,
    ) -> u8 {
        self.push_ret(name, Self::buf_spec(dtype_mask, dims, same_dtype_as_arg))
    }

    pub(crate) fn alias(&mut self, arg_index: u8, ret_index: u8, required: bool) {
        self.allowed_aliases.push(AliasRule { arg_index, ret_index, required });
    }

    pub(crate) fn build_abi(
        self,
        threads: u32,
        grid: [GridDimRule; 3],
        smem_bytes: u32,
    ) -> (Vec<PtxParam>, FormalKernelAbi) {
        self.finish((threads, 1, grid, smem_bytes), false, vec![])
    }

    pub(crate) fn push_acc_in(&mut self, spec: FormalBufferSpec, required: bool) -> u8 {
        let idx = self.push_device_arg("p_acc_in", spec);
        self.alias(idx, 0, required);
        idx
    }

    pub(crate) fn finish(
        self,
        (block, cluster, grid_rules, smem_bytes): (u32, u32, [GridDimRule; 3], u32),
        subbyte_fp4: bool,
        zeroed_ret_indices: Vec<u8>,
    ) -> (Vec<PtxParam>, FormalKernelAbi) {
        let abi = FormalKernelAbi {
            param_roles: self.param_roles,
            scalar_rules: self.scalar_rules,
            arg_specs: self.arg_specs,
            ret_specs: self.ret_specs,
            scratch_specs: self.scratch_specs,
            allowed_aliases: self.allowed_aliases,
            zeroed_ret_indices,
            required_block: [block, 1, 1],
            required_cluster: [cluster, 1, 1],
            grid_rules,
            smem_bytes,
            subbyte_fp4,
            tma_expectations: self.tma_expectations,
            starts: Default::default(),
            ptx_blake3: [0u8; 32],
        };
        (self.params, abi)
    }
}

pub(crate) fn emit_load_global_ptr(body: &mut impl crate::codegen::inst::EmitPtx, reg: &str, param: &str) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
}

pub(crate) fn emit_load_global_ptrs(body: &mut impl crate::codegen::inst::EmitPtx, pairs: &[(&str, &str)]) {
    for &(reg, param) in pairs {
        emit_load_global_ptr(body, reg, param);
    }
}

pub(crate) fn emit_load_tma_map(body: &mut impl crate::codegen::inst::EmitPtx, reg: &str, param: &str) {
    body.emit(Line::scalar(Alu::MovU64, reg, [ins::Operand::Symbol(param.to_string())]));
    body.emit(Line::scalar(Alu::CvtaParamU64, reg, [vreg_op(reg)]));
}

pub(crate) fn emit_load_tma_or_ptr(
    body: &mut impl crate::codegen::inst::EmitPtx,
    use_tma: bool,
    (tma_reg, tma_param): (&str, &str),
    (ptr_reg, ptr_param): (&str, &str),
) {
    if use_tma {
        emit_load_tma_map(body, tma_reg, tma_param);
    } else {
        emit_load_global_ptr(body, ptr_reg, ptr_param);
    }
}

pub(crate) fn emit_load_u32_params(body: &mut impl crate::codegen::inst::EmitPtx, pairs: &[(&str, &str)]) {
    for &(reg, param) in pairs {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
    }
}

pub(crate) fn emit_kbytes_from_k(
    body: &mut impl crate::codegen::inst::EmitPtx,
    dtype: MmaDType,
    k_reg: &str,
    dst: &str,
) {
    if dtype.is_block_scaled_fp4() {
        body.emit(Line::scalar(Alu::ShrU32, dst, [vreg_op(k_reg), imm(1)]));
    } else {
        let shift = match dtype {
            MmaDType::Tf32 => 2u32,
            MmaDType::Bf16 | MmaDType::F16 => 1u32,
            _ => 0u32,
        };
        if shift > 0 {
            body.emit(Line::scalar(Alu::ShlB32, dst, [vreg_op(k_reg), imm(shift as u64)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, dst, [vreg_op(k_reg)]));
        }
    }
}

pub(crate) fn emit_stage_advance_parity(
    body: &mut impl crate::codegen::inst::EmitPtx,
    stages: u32,
    stage_reg: &str,
    par_reg: &str,
) {
    body.emit(Line::scalar(Alu::AddU32, stage_reg, [vreg_op(stage_reg), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op(stage_reg), imm(stages as u64)]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::MovU32, dst: stage_reg.into(), srcs: vec![imm(0)] }));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::XorB32, dst: par_reg.into(), srcs: vec![vreg_op(par_reg), imm(1)] }));
}

pub(crate) fn emit_mbar_spin_wait(
    body: &mut impl crate::codegen::inst::EmitPtx,
    bar_reg: &str,
    parity_reg: &str,
    scope: ins::Scope,
    label: &str,
) {
    emit_mbar_wait(body, label, "%p_wait", bar_reg, vreg_op(parity_reg), scope == ins::Scope::Cluster);
}

/// Emits the standard PDL launch-dependents epilogue tail (with optional barrier instruction) before `ret;`.
pub(crate) fn emit_pdl_barrier_exit(body: &mut impl crate::codegen::inst::EmitPtx, uses_pdl: bool, sync: Option<ins::PtxInst>) {
    if uses_pdl {
        if let Some(bar) = sync {
            body.emit(Line::instruction(bar));
        }
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));
}

pub(crate) fn emit_mbar_wait(
    body: &mut impl crate::codegen::inst::EmitPtx, label: &str, wait_pred: &str, bar_reg: &str,
    parity: crate::codegen::inst::Operand, cluster: bool,
) {
    use crate::codegen::inst::{Addr, PtxInst, PtxStmt, Scope as BarrierScope, register};
    body.emit_all([
        PtxStmt::Label(label.into()),
        PtxStmt::instruction(PtxInst::MbarTryWait {
            pred: wait_pred.into(), addr: Addr { base: register(bar_reg), offset: 0 }, parity,
            scope: if cluster { BarrierScope::Cluster } else { BarrierScope::Cta },
        }),
        PtxStmt::guarded(wait_pred, true, PtxInst::Bra { target: label.into() }),
    ]);
}

/// Emits packed dual-FP32 (`fma.rn.f32x2` / `add.rn.f32x2` + `ex2` + 4-way packed sum) and one
/// wide `STTM.x32` (`%r_p0..31`) for 64 BF16/F16 probabilities starting at score column `col_base`.
pub(crate) fn emit_tmem_probabilities_f32x2(
    body: &mut impl crate::codegen::inst::EmitPtx,
    dtype: MmaDType,
    fused_scale: bool,
    ex2: Alu,
    col_base: u32,
    tmem_dst: &str,
) {
    let cvt = if dtype == MmaDType::F16 { Alu::CvtF16x2F32 } else { Alu::CvtBf16x2F32 };
    for g8 in 0..8u32 {
        let r0 = col_base + g8 * 8;
        super::rows::emit_f32x2_scale_ex2_8(
            body, "%f_s", r0, fused_scale.then_some("%rd_s_eff2"), ["%rd_tmp2"; 4], None, ex2,
        );
        for p in 0..4u32 {
            let c = r0 + p * 2;
            let acc = if (p & 1) == 0 { "%rd_rsum0" } else { "%rd_rsum1" };
            body.emit_all([
                Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }),
                Line::scalar(Alu::AddF32x2, acc, [vreg_op(acc), vreg_op(&format!("%rd_v{p}"))]),
                Line::scalar(cvt, &format!("%r_p{}", g8 * 4 + p), [vreg_op(&format!("%f_s{}", c + 1)), vreg_op(&format!("%f_s{c}"))]),
            ]);
        }
    }
    let p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let p32_ref: Vec<&str> = p32.iter().map(String::as_str).collect();
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, tmem_dst, &p32_ref);
}

/// Emits packed `mul.rn.f32x2` TMEM `O` scaling for `step` (16 or 32) registers in `bank[base..]`.
pub(crate) fn emit_f32x2_scale_regs(body: &mut impl crate::codegen::inst::EmitPtx, bank: &str, base: u32, step: u32, scale2_reg: &str) {
    debug_assert!(step.is_multiple_of(2));
    for p in 0..(step / 2) {
        let c = base + p * 2;
        body.emit_all([
            Line::instruction(Typed::Pack { wide: true, dst: "%rd_v0".into(), srcs: vec![format!("{bank}{c}").into(), format!("{bank}{}", c + 1).into()] }),
            Line::scalar(Alu::MulRnF32x2, "%rd_v0", [vreg_op("%rd_v0"), vreg_op(scale2_reg)]),
            Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("{bank}{c}").into(), format!("{bank}{}", c + 1).into()], src: "%rd_v0".into() }),
        ]);
    }
}

/// Returns whether [`emit_two_row_stmatrix`] applies to a TMA-swizzled 16-bit store.
pub(crate) fn supports_two_row_stmatrix(
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_cols: u32,
    part: u32,
) -> bool {
    if !matches!(dtype, MmaDType::Bf16 | MmaDType::F16) || !part.is_multiple_of(16) {
        return false;
    }
    let atom = tma_atom_bytes(dtype, swizzle, tile_cols);
    atom >= 32 && ((part * 2).is_multiple_of(atom) || (part * 2) < atom)
}

/// Packs WGMMA Table-139 FP32 fragments into BF16/F16 and stores into TMA-swizzled SMEM via `stmatrix.m8n8.x4`.
pub(crate) fn emit_two_row_stmatrix(
    body: &mut impl crate::codegen::inst::EmitPtx,
    (dtype, swizzle): (MmaDType, SwizzleMode),
    (rows, tile_cols): (u32, u32),
    (grid_cols, part): (u32, u32),
    (dst_base_reg, val_prefix): (&str, &str),
) {
    let cvt = if dtype == MmaDType::F16 { Alu::CvtF16x2F32 } else { Alu::CvtBf16x2F32 };
    let atom = tma_atom_bytes(dtype, swizzle, tile_cols);
    let part_bytes = part * 2;
    let wcol_in_atom = grid_cols > 1 && part_bytes < atom;
    body.emit_all([
        Line::scalar(Alu::SubU32, "%r_fs_atom", [vreg_op("%r_local_q"), vreg_op("%r_group")]),
        Line::scalar(Alu::AndB32, "%r_swz", [vreg_op("%r_lane"), imm(15)]),
        Line::scalar(Alu::AddU32, "%r_fs_atom", [vreg_op("%r_fs_atom"), vreg_op("%r_swz")]),
        Line::scalar(Alu::MulLoU32, "%r_fs_atom", [vreg_op("%r_fs_atom"), imm(atom as u64)]),
        Line::scalar(Alu::ShrU32, "%r_swz", [vreg_op("%r_lane"), imm(4)]),
        Line::scalar(Alu::ShlB32, "%r_swz", [vreg_op("%r_swz"), imm(4)]),
        Line::scalar(Alu::AddU32, "%r_fs_atom", [vreg_op("%r_fs_atom"), vreg_op("%r_swz")]),
    ]);
    if wcol_in_atom {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_fs_atom", [vreg_op("%r_wcol"), imm(part_bytes as u64), vreg_op("%r_fs_atom")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_fs_col", [vreg_op(dst_base_reg)]));
    } else if grid_cols > 1 {
        let wcol_box = (part_bytes / atom) * rows * atom;
        body.emit(Line::scalar(Alu::MadLoU32, "%r_fs_col", [vreg_op("%r_wcol"), imm(wcol_box as u64), vreg_op(dst_base_reg)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_fs_col", [vreg_op(dst_base_reg)]));
    }
    for q in 0..(part / 16) {
        let (br0, br1) = ((2 * q) * 4, (2 * q + 1) * 4);
        body.emit_all([
            Line::scalar(cvt, "%r_stm0", [vreg_op(&format!("{val_prefix}{}", br0 + 1)), vreg_op(&format!("{val_prefix}{br0}"))]),
            Line::scalar(cvt, "%r_stm1", [vreg_op(&format!("{val_prefix}{}", br0 + 3)), vreg_op(&format!("{val_prefix}{}", br0 + 2))]),
            Line::scalar(cvt, "%r_stm2", [vreg_op(&format!("{val_prefix}{}", br1 + 1)), vreg_op(&format!("{val_prefix}{br1}"))]),
            Line::scalar(cvt, "%r_stm3", [vreg_op(&format!("{val_prefix}{}", br1 + 3)), vreg_op(&format!("{val_prefix}{}", br1 + 2))]),
        ]);
        let byte_col = q * 32;
        let box_off = (byte_col / atom) * rows * atom;
        let in_atom = byte_col % atom;
        if in_atom == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_p_off", [vreg_op("%r_fs_atom")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_p_off", [vreg_op("%r_fs_atom"), imm(in_atom as u64)]));
        }
        emit_tma_swizzle(body, "%r_p_off", "%r_swz", swizzle);
        body.emit(Line::scalar(Alu::AddU32, "%r_p_off", [vreg_op("%r_fs_col"), vreg_op("%r_p_off")]));
        if box_off != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_p_off", [vreg_op("%r_p_off"), imm(box_off as u64)]));
        }
        cute::emit_stmatrix(
            body,
            CopyAtom::StMatrix { matrices: 4, transpose: false },
            "%r_p_off",
            &["%r_stm0", "%r_stm1", "%r_stm2", "%r_stm3"],
        );
    }
}

/// Stage paired accumulator lanes directly in the swizzled TMA boxes.
pub(crate) fn emit_panel_slice(
    body: &mut impl crate::codegen::inst::EmitPtx,
    (bank, dq_stage_base): (&str, &str),
    (block_q, col0, len, reg_g0): (u32, u32, u32, u32),
    (span, swizzle): (u32, SwizzleMode),
    (accumulate, f16_ds): (bool, bool),
) {
    body.emit_all([
        Line::scalar(Alu::MulLoU32, "%r_dq_line0", [vreg_op("%r_local_q"), imm(span as u64)]),
        Line::scalar(Alu::ShrU32, "%r_dq_y", [vreg_op("%r_dq_line0"), imm(3)]),
        Line::scalar(Alu::AndB32, "%r_dq_y", [vreg_op("%r_dq_y"), imm(swizzle.tma_xor_mask() as u64)]),
        Line::scalar(Alu::ShlB32, "%r_dq_at", [vreg_op("%r_col_lane"), imm(3)]),
        Line::scalar(Alu::XorB32, "%r_dq_y", [vreg_op("%r_dq_y"), vreg_op("%r_dq_at")]),
        Line::scalar(Alu::AddU32, "%r_dq_l0", [vreg_op("%r_dq_line0"), vreg_op(dq_stage_base)]),
    ]);
    for g in 0..len / 8 {
        let at = 4 * (col0 + 8 * g);
        let (boxed, in_line) = (at / span * block_q * span, at % span);
        if in_line == 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_dq_at", [vreg_op("%r_dq_y"), vreg_op("%r_dq_l0")]));
        } else {
            body.emit_all([
                Line::scalar(Alu::XorB32, "%r_dq_at", [vreg_op("%r_dq_y"), imm(in_line as u64)]),
                Line::scalar(Alu::AddU32, "%r_dq_at", [vreg_op("%r_dq_at"), vreg_op("%r_dq_l0")]),
            ]);
        }
        for (row_off, row) in [(0u32, 0u32), (8 * span, 2u32)] {
            let off = boxed + row_off;
            let (even, odd) = (
                format!("{bank}{}", 4 * (reg_g0 + g) + row),
                format!("{bank}{}", 4 * (reg_g0 + g) + row + 1),
            );
            if accumulate {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dq_add0".into(), "%f_dq_add1".into()], addr: ins::Addr { base: vreg_op("%r_dq_at"), offset: off as i64 } }));
                if f16_ds {
                    body.emit_all([
                        Line::scalar(Alu::FmaF32, "%f_dq_add0", [vreg_op(&even), vreg_op("%f_ds_scale"), vreg_op("%f_dq_add0")]),
                        Line::scalar(Alu::FmaF32, "%f_dq_add1", [vreg_op(&odd), vreg_op("%f_ds_scale"), vreg_op("%f_dq_add1")]),
                    ]);
                } else {
                    body.emit_all([
                        Line::scalar(Alu::AddF32, "%f_dq_add0", [vreg_op(&even), vreg_op("%f_dq_add0")]),
                        Line::scalar(Alu::AddF32, "%f_dq_add1", [vreg_op(&odd), vreg_op("%f_dq_add1")]),
                    ]);
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dq_add0"), vreg_op("%f_dq_add1")], addr: ins::Addr { base: vreg_op("%r_dq_at"), offset: off as i64 } }));
            } else if f16_ds {
                body.emit_all([
                    Line::scalar(Alu::MulF32, "%f_dq_add0", [vreg_op(&even), vreg_op("%f_ds_scale")]),
                    Line::scalar(Alu::MulF32, "%f_dq_add1", [vreg_op(&odd), vreg_op("%f_ds_scale")]),
                    Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dq_add0"), vreg_op("%f_dq_add1")], addr: ins::Addr { base: vreg_op("%r_dq_at"), offset: off as i64 } }),
                ]);
            } else {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&even), vreg_op(&odd)], addr: ins::Addr { base: vreg_op("%r_dq_at"), offset: off as i64 } }));
            }
        }
    }
}

/// Executable `TiledProgram` lowered directly by `cute::schedule::lower_tiled_schedule`.
#[derive(Debug, Clone)]
pub(crate) struct PlannedTiledSchedule<const N: usize, B> {
    pub(crate) program: TiledProgram,
    pub(crate) view_bindings: BTreeMap<BufferId, BoundGmemView>,
    pub(crate) aux_smem_view: Option<BufferId>,
    pub(crate) minnctapersm: Option<u32>,
    pub(crate) bindings: B,
    pub(crate) tma_boxes: [Option<u32>; N],
    pub(crate) smem_bytes: u32,
    pub(crate) placement: Placement,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Slot {
    Fixed(u8),
    Cycling(u8),
}

impl Slot {
    fn phase(self) -> u8 {
        match self { Self::Fixed(p) => p, Self::Cycling(_) => 0 }
    }
    fn depth(self) -> Option<u8> {
        match self { Self::Fixed(_) => None, Self::Cycling(d) => Some(d) }
    }
}
pub(crate) struct TiledScheduleBuilder {
    name: String,
    family: KernelFamily,
    variant: LaunchVariant,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    cta_group: u8,
    roles: Vec<RoleSpec>,
    views: Vec<TensorView>,
    barriers: Vec<BarrierSpec>,
    rings: Vec<RingSpec>,
    ops: Vec<ScheduleOp>,
    atts: BTreeMap<usize, TileOpAttachment>,
    tile_maps: Vec<ViewTileMap>,
}

impl TiledScheduleBuilder {
    pub(crate) fn new(
        name: impl Into<String>,
        family: KernelFamily,
        variant: LaunchVariant,
        threads: u32,
        cluster_x: u32,
        cta_group: u8,
    ) -> Self {
        let cx = cluster_x.max(1);
        Self {
            name: name.into(),
            family,
            variant,
            grid: [cx, 1, 1],
            block: [threads, 1, 1],
            cluster: [cx, 1, 1],
            cta_group,
            roles: Vec::new(),
            views: Vec::new(),
            barriers: Vec::new(),
            rings: Vec::new(),
            ops: Vec::new(),
            atts: BTreeMap::new(),
            tile_maps: Vec::new(),
        }
    }

    pub(crate) fn gmem(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str], out: bool) -> BufferId {
        let id = self.views.len() as BufferId;
        let mut global_shape = shape.clone();
        let mut mappings = Vec::new();
        if out && self.grid[0] > 1 {
            let step = shape[0];
            global_shape[0] = step * u64::from(self.grid[0]);
            mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step });
        }
        self.tile_maps.push(ViewTileMap { view_id: id, global_shape, mappings });
        self.views.push(TensorView::row_major(id, dtype, shape, axes, MemorySpace::Gmem, out));
        id
    }

    pub(crate) fn view_in(
        &mut self,
        space: MemorySpace,
        dtype: ScalarDType,
        shape: Vec<u64>,
        axes: &[&str],
        swizzle: rime_schedule::ir::SwizzleMode,
    ) -> BufferId {
        let id = self.views.len() as BufferId;
        let mut v = TensorView::row_major(id, dtype, shape, axes, space, false);
        v.swizzle = swizzle;
        self.views.push(v);
        id
    }

    pub(crate) fn smem(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str]) -> BufferId {
        self.view_in(MemorySpace::Smem, dtype, shape, axes, rime_schedule::ir::SwizzleMode::None)
    }

    pub(crate) fn smem_swizzled(
        &mut self,
        dtype: ScalarDType,
        shape: Vec<u64>,
        axes: &[&str],
        swizzle: rime_schedule::ir::SwizzleMode,
    ) -> BufferId {
        self.view_in(MemorySpace::Smem, dtype, shape, axes, swizzle)
    }

    pub(crate) fn tmem(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str]) -> BufferId {
        self.view_in(MemorySpace::Tmem, dtype, shape, axes, rime_schedule::ir::SwizzleMode::None)
    }

    pub(crate) fn reg(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str]) -> BufferId {
        self.view_in(MemorySpace::Reg, dtype, shape, axes, rime_schedule::ir::SwizzleMode::None)
    }

    pub(crate) fn roles<const N: usize>(&mut self, specs: [(RoleKind, u32, Option<u32>); N]) -> [RoleId; N] {
        specs.map(|(kind, threads, reg_target)| {
            let id = self.roles.len() as RoleId;
            self.roles.push(RoleSpec { id, kind, threads, reg_target });
            id
        })
    }

    pub(crate) fn bars<const N: usize>(&mut self, specs: [(Scope, u32, bool); N]) -> [BarrierId; N] {
        specs.map(|(scope, expected_arrivals, track_tx_bytes)| {
            let id = self.barriers.len() as BarrierId;
            self.barriers.push(BarrierSpec { id, scope, expected_arrivals, track_tx_bytes });
            id
        })
    }

    pub(crate) fn ring(
        &mut self,
        stages: u32,
        bytes_per_stage: u64,
        full_barrier: BarrierId,
        empty_barrier: BarrierId,
        producer_role: RoleId,
        consumer_role: RoleId,
    ) -> RingId {
        let id = self.rings.len() as RingId;
        self.rings.push(RingSpec {
            id,
            space: MemorySpace::Smem,
            stages,
            bytes_per_stage,
            full_barrier,
            empty_barrier,
            producer_role,
            consumer_role,
        });
        id
    }

    fn push_att(&mut self, op: ScheduleOp, att: TileOpAttachment) {
        let idx = self.ops.len();
        self.ops.push(op);
        self.atts.insert(idx, att);
    }

    pub(crate) fn init_all_bars(&mut self, role: RoleId) {
        for b in 0..self.barriers.len() as BarrierId {
            self.ops.push(ScheduleOp::BarrierInit { barrier: b, role });
        }
    }

    pub(crate) fn tmem_alloc(&mut self, role: RoleId, columns: u32) {
        self.ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns, cta_group: self.cta_group, role });
    }

    pub(crate) fn tmem_dealloc(&mut self, role: RoleId, columns: u32) {
        self.ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns, cta_group: self.cta_group, role });
    }

    pub(crate) fn cluster_peer_release(&mut self, role: RoleId) {
        self.ops.push(ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role });
    }

    pub(crate) fn loop_start_domain(&mut self, role: RoleId, trip_count_hint: u32, domain: LoopDomain) {
        self.push_att(
            ScheduleOp::LoopStart { trip_count_hint: u64::from(trip_count_hint), role },
            TileOpAttachment::LoopDomain(domain),
        );
    }

    pub(crate) fn loop_end(&mut self, role: RoleId) {
        self.ops.push(ScheduleOp::LoopEnd { role });
    }

    fn rotation(&mut self, slot: Slot, op: ScheduleOp) {
        if let Some(loop_depth) = slot.depth() {
            self.push_att(op, TileOpAttachment::RingCycle { loop_depth });
        } else {
            self.ops.push(op);
        }
    }

    pub(crate) fn consume(&mut self, ring: RingId, slot: Slot) {
        let r = &self.rings[ring as usize];
        let (barrier, role, phase) = (r.full_barrier, r.consumer_role, slot.phase());
        let scope = self.barriers[barrier as usize].scope;
        self.rotation(slot, ScheduleOp::BarrierWait { barrier, role, scope, slot: 0, phase });
        self.rotation(slot, ScheduleOp::RingAcquire { ring, slot: 0, phase, for_producer: false, role });
    }

    pub(crate) fn release(&mut self, ring: RingId, slot: Slot) {
        let role = self.rings[ring as usize].consumer_role;
        self.rotation(slot, ScheduleOp::RingRelease { ring, slot: 0, for_producer: false, role });
    }

    pub(crate) fn fill(&mut self, ring: RingId, slot: Slot, transfers: &[(BufferId, BufferId, Option<FragmentMap>)]) {
        self.stage(ring, slot, transfers);
        self.publish(ring, slot);
    }

    pub(crate) fn stage(&mut self, ring: RingId, slot: Slot, transfers: &[(BufferId, BufferId, Option<FragmentMap>)]) {
        let r = &self.rings[ring as usize];
        let (barrier, role) = (r.full_barrier, r.producer_role);
        let scope = self.barriers[barrier as usize].scope;
        let tx_bytes = transfers.iter().filter(|t| t.2.is_none()).map(|t| self.views[t.1 as usize].bytes()).sum();
        self.rotation(slot, ScheduleOp::RingAcquire { ring, slot: 0, phase: slot.phase(), for_producer: true, role });
        self.rotation(slot, ScheduleOp::BarrierArrive { barrier, role, scope, slot: 0, tx_bytes, masked_drain: false });
        for &(src, dst, transform) in transfers {
            let bytes = self.views[dst as usize].bytes();
            let kind = match transform {
                Some(map) => TileOpAttachment::FragmentCopy { map, tmem_slice: None },
                None => TileOpAttachment::TmaTransfer { ring_cycle_depth: slot.depth(), drain: DrainMode::Store, defer_wait: false },
            };
            self.push_att(ScheduleOp::AsyncCopy { src, dst, ring: Some(ring), slot: 0, bytes, role, multicast_mask: 0 }, kind);
        }
    }

    pub(crate) fn publish(&mut self, ring: RingId, slot: Slot) {
        let role = self.rings[ring as usize].producer_role;
        self.rotation(slot, ScheduleOp::RingRelease { ring, slot: 0, for_producer: true, role });
    }

    pub(crate) fn bar_arrive(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, tx_bytes: u64) {
        self.ops.push(ScheduleOp::BarrierArrive { barrier, role, scope, slot: 0, tx_bytes, masked_drain: false });
    }

    pub(crate) fn bar_arrive_cycled(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, tx_bytes: u64, depth: u8) {
        self.push_att(
            ScheduleOp::BarrierArrive { barrier, role, scope, slot: 0, tx_bytes, masked_drain: false },
            TileOpAttachment::RingCycle { loop_depth: depth },
        );
    }

    pub(crate) fn bar_wait(&mut self, barrier: BarrierId, role: RoleId, scope: Scope) {
        self.ops.push(ScheduleOp::BarrierWait { barrier, role, scope, slot: 0, phase: 0 });
    }

    pub(crate) fn bar_wait_phase(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, phase: u8) {
        self.ops.push(ScheduleOp::BarrierWait { barrier, role, scope, slot: 0, phase });
    }

    pub(crate) fn bar_wait_cycled(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, depth: u8) {
        self.push_att(
            ScheduleOp::BarrierWait { barrier, role, scope, slot: 0, phase: 0 },
            TileOpAttachment::RingCycle { loop_depth: depth },
        );
    }

    pub(crate) fn bar_wait_reuse(
        &mut self,
        barrier: BarrierId,
        role: RoleId,
        scope: Scope,
        loop_depth: u8,
        before_view: BufferId,
    ) {
        let earlier = self.ops.iter().filter(|op| matches!(op,
            ScheduleOp::BarrierWait { barrier: b, role: r, slot: 0, .. } if *r == role && *b == barrier
        )).count();
        self.push_att(
            ScheduleOp::BarrierWait { barrier, role, scope, slot: 0, phase: (earlier & 1) as u8 },
            TileOpAttachment::LoopReuseWait { loop_depth, before_view },
        );
    }

    pub(crate) fn tcgen_commit(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, multicast_mask: u16) {
        self.push_att(
            ScheduleOp::BarrierArrive { barrier, role, scope, slot: 0, tx_bytes: 0, masked_drain: false },
            TileOpAttachment::TcgenCommit { cta_group: self.cta_group, multicast_mask },
        );
    }

    pub(crate) fn fragment_copy(
        &mut self,
        (src, dst): (BufferId, BufferId),
        role: RoleId,
        map: FragmentMap,
        tmem_slice: Option<TmemSlicePlacement>,
    ) {
        let bytes = self.views[dst as usize].bytes();
        self.push_att(
            ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role, multicast_mask: 0 },
            TileOpAttachment::FragmentCopy { map, tmem_slice },
        );
    }

    pub(crate) fn reduce(&mut self, src: BufferId, dst: BufferId, axis: u32, role: RoleId, kind: ReduceKind) {
        self.push_att(ScheduleOp::Reduce { src, dst, axis, role }, TileOpAttachment::Reduce(kind));
    }

    pub(crate) fn tma_reduce_deferred(&mut self, src: BufferId, dst: BufferId, bytes: u64, role: RoleId) {
        self.push_att(
            ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role, multicast_mask: 0 },
            TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::ReduceAdd, defer_wait: true },
        );
    }

    pub(crate) fn tma_bulk_wait(&mut self, role: RoleId, read_remaining: u8) {
        self.push_att(
            ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role },
            TileOpAttachment::TmaBulkWait { read_remaining },
        );
    }

    pub(crate) fn tmem_product(
        &mut self,
        (lhs, rhs, acc): (BufferId, BufferId, BufferId),
        (m, n, k): (u32, u32, u32),
        role: RoleId,
        (src_slice, dst_slice): (Option<TmemSlicePlacement>, TmemSlicePlacement),
        flags: (bool, bool, bool, bool),
    ) {
        self.push_att(
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group: self.cta_group, role },
            TileOpAttachment::TmemSliceSpec { src: src_slice, dst: Some(dst_slice), product_flags: Some(flags) },
        );
    }

    pub(crate) fn product_accum(
        &mut self,
        (lhs, rhs, acc): (BufferId, BufferId, BufferId),
        (m, n, k): (u32, u32, u32),
        role: RoleId,
        (transpose_lhs, transpose_rhs, accumulate_after_first, defer_wait): (bool, bool, bool, bool),
    ) {
        self.push_att(
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group: self.cta_group, role },
            TileOpAttachment::ProductAccum {
                transpose_lhs, transpose_rhs, accumulate_after_first, defer_wait,
            },
        );
    }

    /// Restricts the most recently pushed schedule op to warpgroup `wg` inside a multi-WG role.
    pub(crate) fn sub_wg_last(&mut self, wg: u8) -> Result<(), super::ScheduleLowerError> {
        let idx = self.ops.len().checked_sub(1)
            .ok_or_else(|| super::ScheduleLowerError::Emit("missing warpgroup operation".into()))?;
        let prev = self.atts.remove(&idx).map(Box::new);
        self.atts.insert(idx, TileOpAttachment::SubWg { wg, inner: prev });
        Ok(())
    }

    pub(crate) fn proxy_fence(&mut self, role: RoleId) {
        self.ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role });
    }

    pub(crate) fn proxy_fence_scope(&mut self, role: RoleId, scope: Scope) {
        self.ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope, role });
    }

    /// Subroles of a warpgroup share the same register allocation. Budget a
    /// register pair per address and distribute the remainder in hardware
    /// quanta according to the resident size of each group's fragments.
    pub(crate) fn balance_warpgroups(
        &mut self, facts: NvidiaTargetFacts, residency: u32,
    ) -> Result<(), super::ScheduleLowerError> {
        use rime_facts::catalog::SETMAXNREG;
        let threads = self.block[0];
        let WarpgroupFile { entry, ceiling } = WarpgroupFile::new(
            (facts.thread_registers, facts.block_registers), threads, residency,
        );
        let quantum = SETMAXNREG.step as u32;
        let mut groups = BTreeMap::<u32, (u32, u32, u64)>::new();
        let mut offset = 0;
        for role in &self.roles {
            let (width, base, demand) = groups.entry(offset / 128).or_default();
            *width += role.threads;
            offset += role.threads;
            let mut addresses = std::collections::BTreeSet::new();
            let per_thread = |id: BufferId| self.views[id as usize].elements().div_ceil(u64::from(role.threads));
            for (i, op) in self.ops.iter().enumerate().filter(|(_, op)| op.role() == role.id) {
                match op {
                    ScheduleOp::AsyncCopy { src, dst, .. } => {
                        addresses.extend([*src, *dst]);
                        if role.threads >= 128 {
                            *demand = (*demand).max(per_thread(*src));
                        }
                    }
                    ScheduleOp::Reduce { src, .. } => {
                        let mut elements = per_thread(*src);
                        if let Some(TileOpAttachment::Reduce(kind)) = self.atts.get(&i).and_then(TileOpAttachment::unwrap_wrappers)
                            && let Some(id) = kind.probability_operand()
                        {
                            elements += per_thread(id);
                        }
                        *demand = (*demand).max(elements);
                    }
                    _ => {}
                }
            }
            let pointers = (2 * addresses.len() as u32).div_ceil(quantum) * quantum;
            *base = (*base).max(SETMAXNREG.lowest as u32 + pointers);
        }
        let mut left = entry * threads;
        for &(width, base, _) in groups.values() {
            left = left.checked_sub(width * base).filter(|_| base <= ceiling).ok_or_else(||
                super::ScheduleLowerError::Emit("warpgroup addressing exceeds the resident register file".into()))?;
        }
        // Every iteration consumes one unit. Once a role reaches its
        // per-thread ceiling the next fragment can use the remaining file.
        while let Some((width, target, _)) = groups.values_mut()
            .filter(|g| g.2 > 0 && g.1 < ceiling && g.0 * quantum <= left)
            .min_by_key(|g| u64::from(g.1) * u64::from(threads) / g.2)
        {
            *target += quantum;
            left -= *width * quantum;
        }
        let mut offset = 0;
        for role in &mut self.roles {
            role.reg_target = Some(groups[&(offset / 128)].1);
            offset += role.threads;
        }
        Ok(())
    }

    /// Builds an executable [`PlannedTiledSchedule`] whose shared memory and descriptor box heights
    /// derive directly from `plan_tiled_schedule_smem`.
    pub(crate) fn finish_tiled_schedule<const N: usize, B>(
        self,
        (slab_name, facts, minnctapersm): (&str, NvidiaTargetFacts, Option<u32>),
        aux_smem_view: Option<BufferId>,
        view_bindings: BTreeMap<BufferId, BoundGmemView>,
        bindings: B,
        tma_views: [Option<BufferId>; N],
        members: Vec<SmemSlabMember>,
    ) -> Result<PlannedTiledSchedule<N, B>, super::ScheduleLowerError> {
        let program = TiledProgram {
            schedule: KernelSchedule {
                name: self.name,
                family: self.family,
                variant: self.variant,
                precision: PrecisionMode::FastDefault,
                grid: self.grid,
                block: self.block,
                cluster: self.cluster,
                cta_group: self.cta_group,
                roles: self.roles,
                views: self.views,
                barriers: self.barriers,
                rings: self.rings,
                ops: self.ops,
                requires_gradient_barrier: false,
            },
            grid_remap: GridRemap::Identity,
            tile_maps: self.tile_maps,
            op_attachments: self.atts,
            physical_layout: Some(PhysicalSmemLayout {
                slabs: vec![SmemOverlaySlab { name: slab_name.into(), align_bytes: 1024, members }],
                compact_tail_packing: true,
            }),
        };
        let placement = place_tiled_program(&program, facts)?;
        let view_rows = |vid: Option<BufferId>| -> Option<u32> {
            let id = vid?;
            let v = program.schedule.views.iter().find(|v| v.id == id)?;
            u32::try_from(*v.shape.first()?).ok()
        };
        let tma_boxes = tma_views.map(view_rows);
        Ok(PlannedTiledSchedule {
            program,
            view_bindings,
            aux_smem_view,
            minnctapersm,
            tma_boxes,
            bindings,
            smem_bytes: placement.smem_bytes,
            placement,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FragmentSource {
    Shared { barrier: usize, threads: u32 },
    Tensor { column: u32, group: u8, depth: Option<usize> },
    Registers(BufferId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LaneLayout {
    Row,
    Columns,
    PairedColumns,
    PairedRows,
    RegisterPairs { split: bool },
    Interleaved,
}

/// Index arithmetic and epilogue hooks are evaluated with the current
/// role, lane packet and live storage binding. No instruction stream is
/// materialized until its operation is scheduled.
pub(crate) type Compute<'a, I, O = ()> = Box<dyn Fn(&mut Vec<Line>, I) -> O + 'a>;

pub(crate) struct Predicate<'a> {
    pub begin: Compute<'a, usize>,
    pub element: Compute<'a, u32>,
}

/// Elementwise transforms attached to one reduction. Axis geometry and
/// visibility come from its enclosing iteration, statistics from its inputs.
pub(crate) struct RowTransform<'a> {
    pub saturation: Option<bool>,
    pub zero_singleton: bool,
    pub vector_mask: bool,
    pub predicate: Option<Predicate<'a>>,
}

pub(crate) enum OperandBinding<'a> {
    Direct,
    Interleave(Compute<'a, (usize, u32)>),
    Reduction(RowTransform<'a>),
    Drain {
        view: BufferId, source: MemorySpace,
        emit: Compute<'a, (usize, FragmentSource), Option<usize>>,
    },
}

impl OperandBinding<'_> {
    pub(super) fn drain(
        &self, body: &mut Vec<Line>, index: usize, view: BufferId, input: FragmentSource,
    ) -> Result<Option<usize>, super::ScheduleLowerError> {
        let space = match input {
            FragmentSource::Registers(_) => MemorySpace::Reg,
            FragmentSource::Tensor { .. } => MemorySpace::Tmem,
            FragmentSource::Shared { .. } => MemorySpace::Smem,
        };
        let Self::Drain { view: output, source, emit } = self else {
            return Err(super::ScheduleLowerError::Emit(format!("transfer {index} has no drain")));
        };
        if *output != view || *source != space {
            return Err(super::ScheduleLowerError::Emit(format!("transfer {index} has different endpoints")));
        }
        let start = body.len();
        let release = emit(body, (index, input));
        if release.is_some_and(|pc| !(start..=body.len()).contains(&pc)) {
            return Err(super::ScheduleLowerError::Emit(format!("transfer {index} released outside its lifetime")));
        }
        Ok(release)
    }
}

/// A list parallel to the graph, so one fused operation can consume its
/// producer directly while the others still use their ordinary storage.
pub(crate) struct Bindings<'a> {
    pub registers: Vec<PtxRegDecl>,
    pub entry: Compute<'a, (u32, u8)>,
    pub lanes: Compute<'a, (LaneLayout, u32)>,
    pub group: super::order::GroupIndex,
    pub bitmap: Option<(&'static str, &'static str)>,
    pub operands: Vec<OperandBinding<'a>>,
}

pub(super) struct Walk<'a> {
    pub axes: rime_schedule::tile_graph::IterationAxes,
    pub group_index: super::order::GroupIndex,
    pub bitmap: Option<(&'a str, &'a str)>,
}

pub(super) struct Reduction<'a> {
    pub axes: rime_schedule::tile_graph::IterationAxes,
    pub transform: &'a RowTransform<'a>,
    pub accurate: bool,
    pub residual: bool,
    pub sparse: bool,
}

pub(crate) fn lane_layout(
    program: &rime_schedule::tile_graph::TiledProgram,
    op: usize,
    views: &BTreeMap<BufferId, &TensorView>,
    inside_loop: bool,
) -> Option<LaneLayout> {
    use rime_schedule::ir::ScheduleOp;
    use rime_schedule::tile_graph::{ReduceKind, TileOpAttachment};
    match (program.op_attachment(op), &program.schedule.ops[op]) {
        (Some(TileOpAttachment::Reduce(kind @ (ReduceKind::Normalize { .. } | ReduceKind::SoftmaxPullback { .. }))),
            ScheduleOp::Reduce { src, axis, .. }) => Some(if *axis == 1 {
                LaneLayout::Row
            } else if kind.probability_store().is_some_and(|s| s.tmem.is_none()) {
                LaneLayout::PairedColumns
            } else if views[src].space == MemorySpace::Reg {
                LaneLayout::RegisterPairs { split: views[src].shape[0] == 64 }
            } else {
                LaneLayout::Columns
            }),
        (Some(TileOpAttachment::FragmentCopy { map, .. }), ScheduleOp::AsyncCopy { src, dst, .. }) =>
            match (views[src].space, views[dst].space, map) {
                (MemorySpace::Gmem, _, FragmentMap::InterleaveRows { .. }) => Some(LaneLayout::Interleaved),
                (MemorySpace::Tmem, MemorySpace::Gmem, _) if program.schedule.cta_group == 2 && inside_loop =>
                    Some(LaneLayout::PairedRows),
                _ => None,
            },
        _ => None,
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Placement {
    pub smem_bytes: u32,
    pub smem: BTreeMap<BufferId, u32>,
    pub tmem: BTreeMap<usize, u32>,
    pub issuer: u32,
}
