//! Register arithmetic and data movement for scheduled tile transfers.
use crate::codegen::inst as ins;
use crate::codegen::inst::immediate as imm;
use crate::codegen::cute::{self, CopyAtom, copy::{emit_tmem_double_buf_drain, emit_tmem_row_at}};
use rime_schedule::{ir::MemorySpace, tile_graph::FragmentMap};
use super::{
    RoleCtx, TmemSlice, builder::{self as tb, FragmentSource, OperandBinding},
    rows::emit_normalize_lse, order::emit_stats_row_offset,
};
use super::{
    BufferId, PtxType, ScalarDType, ScheduleLowerError, TensorView, TiledAddrCtx,
    ViewStorage, emit_load_elem_f32, emit_view_elem_addr, tma_ring::RingBinding,
};
use crate::codegen::inst::{
    Addr, EmitPtx, Guard, Imm, Operand, PtxInst, PtxStmt, ScalarOp as S, ShflMode, Space,
};
use rime_schedule::tile_graph::ScaleLayout;
use std::collections::BTreeMap;

fn r(name: &str) -> Operand { Operand::Reg(name.into()) }
fn n(x: u32) -> Operand { Operand::Imm(Imm::Dec(x.into())) }
fn f(x: f32) -> Operand { Operand::Imm(Imm::F32(x.to_bits())) }

pub(super) trait TransferOps: EmitPtx {
    fn op<const N: usize>(&mut self, op: S, dst: &str, args: [Operand; N]) {
        self.emit(PtxStmt::scalar(op, dst, args));
    }

    fn binary(&mut self, op: S, dst: &str, a: &str, b: &str) {
        self.op(op, dst, [r(a), r(b)]);
    }

    /// When a residual escapes, preserve both terms through the addition.
    /// Empty rows publish (-infinity, 0), even for non-finite sink logits.
    fn normalizer(&mut self, log2: bool, tail: bool) {
        self.op(S::Lg2F32, "%f_b", [r("%f_l")]);
        let (term, factor, other) = if log2 {
            ("%f_m", std::f32::consts::LOG2_E, "%f_b")
        } else {
            ("%f_b", std::f32::consts::LN_2, "%f_m")
        };
        if tail {
            self.op(S::MulRnF32, term, [r(term), f(factor)]);
            self.binary(S::AddRnF32, "%f_acc", "%f_m", "%f_b");
            self.binary(S::SubRnF32, "%f_l", "%f_acc", "%f_m");
            self.binary(S::SubRnF32, "%f_a", "%f_acc", "%f_l");
            self.binary(S::SubRnF32, "%f_m", "%f_m", "%f_a");
            self.binary(S::SubRnF32, "%f_b", "%f_b", "%f_l");
            self.binary(S::AddRnF32, "%f_vis", "%f_m", "%f_b");
            self.op(S::SelpF32, "%f_vis", [r("%f_vis"), f(0.0), r("%p_vld")]);
        } else {
            self.op(S::FmaF32, "%f_acc", [r(term), f(factor), r(other)]);
        }
        self.op(S::SelpF32, "%f_b", [r("%f_acc"), f(f32::NEG_INFINITY), r("%p_vld")]);
    }

    fn memory(&mut self, inst: PtxInst, predicate: Option<&str>) {
        let guard = predicate.map(|p| Guard { pred: p.into(), negated: false });
        self.emit(PtxStmt::Op { guard, inst });
    }
}

impl<T: EmitPtx> TransferOps for T {}

pub(super) struct Transfer<'a> {
    pub views: &'a BTreeMap<BufferId, &'a TensorView>,
    pub storage: &'a BTreeMap<BufferId, ViewStorage>,
    pub rings: &'a BTreeMap<BufferId, RingBinding>,
    pub tiled: &'a TiledAddrCtx<'a>,
}

fn addr(base: &str) -> Addr { Addr { base: r(base), offset: 0 } }

impl Transfer<'_> {
    fn address(&self, code: &mut Vec<PtxStmt>, id: BufferId, index: &str)
        -> Result<(bool, bool), ScheduleLowerError>
    {
        emit_view_elem_addr(code, self.views[&id], self.storage[&id], self.rings.get(&id).copied(),
            self.tiled, index, "%rd_a", "%r_saddr")
    }

    fn read(&self, code: &mut Vec<PtxStmt>, id: BufferId, index: &str) -> Result<(), ScheduleLowerError> {
        let (g, p) = self.address(code, id, index)?;
        emit_load_elem_f32(code, g, p, if g { "%rd_a" } else { "%r_saddr" }, self.views[&id].dtype, "%f_a")
    }

    pub fn indexed_add(
        &self, code: &mut Vec<PtxStmt>, src: BufferId, ids: BufferId, output: BufferId, divisor: u32,
    ) -> Result<(), ScheduleLowerError> {
        let dst = self.views[&output];
        let cols = u32::try_from(dst.shape[1]).map_err(|_| ScheduleLowerError::Emit("indexed row too wide".into()))?;
        let shape = self.tiled.tile_maps.get(&output).map_or(&dst.shape, |tm| &tm.global_shape);
        let strides = super::global_phys_strides_u64(shape, &dst.major_to_minor, output)?;
        self.read(code, src, "%r_i")?;
        code.op(S::DivU32, "%r_row", [r("%r_i"), n(cols)]);
        code.op(S::RemU32, "%r_col", [r("%r_i"), n(cols)]);
        let (global, pred) = self.address(code, ids, "%r_row")?;
        if pred { code.op(S::MovU32, "%r_row", [n(u32::MAX)]); }
        code.memory(PtxInst::Load {
            space: if global { Space::Global } else { Space::Shared }, ty: PtxType::U32,
            dst: vec!["%r_row".into()], addr: addr(if global { "%rd_a" } else { "%r_saddr" }),
        }, pred.then_some("%p_inb"));
        // Project the column tile independently. The data-dependent row
        // selects a token in the *result*, never in the routed slot input.
        let (_, tail) = self.address(code, output, "%r_col")?;
        code.op(S::SetpGeS32, "%p_first", [r("%r_row"), n(0)]);
        if divisor > 1 { code.op(S::DivU32, "%r_row", [r("%r_row"), n(divisor)]); }
        code.op(S::CvtU64U32, "%rd_off", [r("%r_row")]);
        code.op(S::SetpLtU64, "%p_vld", [r("%rd_off"), Operand::Imm(Imm::Dec(shape[0]))]);
        code.binary(S::AndPred, "%p_vld", "%p_vld", "%p_first");
        if tail { code.binary(S::AndPred, "%p_vld", "%p_vld", "%p_inb"); }
        code.op(S::MadLoU64, "%rd_a", [r("%rd_off"), Operand::Imm(Imm::Dec(strides[0] * 4)), r("%rd_a")]);
        code.memory(PtxInst::RedGlobal {
            op: crate::codegen::inst::RedOp::AddF32, addr: addr("%rd_a"), src: vec![r("%f_a")],
        }, Some("%p_vld"));
        Ok(())
    }

    /// A warp owns a scale. For one warp-width of data the original
    /// lane value stays live through the reduction. Wider blocks replay
    /// the input after the maximum is known.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize(
        &self, code: &mut Vec<PtxStmt>, op: usize,
        src: BufferId, dst: BufferId, scales: BufferId, block: u32, layout: ScaleLayout,
    ) -> Result<(), ScheduleLowerError> {
        let cols = u32::try_from(self.views[&src].shape[1]).map_err(|_| ScheduleLowerError::Emit("scale row too wide".into()))?;
        let blocks = cols.div_ceil(block);
        let stripes = block.div_ceil(32);
        code.op(S::ShrU32, "%r_off", [r("%r_i"), n(5)]);
        code.op(S::DivU32, "%r_row", [r("%r_off"), n(blocks)]);
        code.op(S::RemU32, "%r_col", [r("%r_off"), n(blocks)]);
        code.op(S::MovU32, "%r_peak", [n(0)]);
        let stripe = |code: &mut Vec<PtxStmt>, read: bool| -> Result<(), ScheduleLowerError> {
            let label = format!("L_SCALE_{op}_{}", u8::from(read));
            code.op(S::AndB32, "%r_k", [r("%r_i"), n(31)]);
            if stripes > 1 {
                code.emit(PtxStmt::Label(label.clone()));
            }
            code.op(S::MadLoU32, "%r_idx", [r("%r_col"), n(block), r("%r_k")]);
            code.op(S::SetpLtU32, "%p_vld", [r("%r_idx"), n(cols)]);
            if !block.is_multiple_of(32) {
                code.op(S::SetpLtU32, "%p_first", [r("%r_k"), n(block)]);
                code.binary(S::AndPred, "%p_vld", "%p_vld", "%p_first");
            }
            code.op(S::MadLoU32, "%r_idx", [r("%r_row"), n(cols), r("%r_idx")]);
            code.op(S::SelpU32, "%r_idx", [r("%r_idx"), n(0), r("%p_vld")]);
            if read || stripes > 1 {
                self.read(code, src, "%r_idx")?;
            }
            if read {
                code.op(S::MovB32, "%r_tmp", [r("%f_a")]);
                code.op(S::AndB32, "%r_tmp", [r("%r_tmp"), n(0x7fff_ffff)]);
                code.op(S::SelpU32, "%r_tmp", [r("%r_tmp"), n(0), r("%p_vld")]);
                code.binary(S::MaxU32, "%r_peak", "%r_peak", "%r_tmp");
            } else {
                code.binary(S::MulF32, "%f_a", "%f_a", "%f_b");
                code.binary(S::CvtE4m3x2F32, "%h_tmp", "%f_a", "%f_a");
                code.op(S::CvtU32U16, "%r_peak", [r("%h_tmp")]);
                let (_, tail) = self.address(code, dst, "%r_idx")?;
                if tail { code.binary(S::AndPred, "%p_vld", "%p_vld", "%p_inb"); }
                code.memory(PtxInst::Store {
                    space: Space::Global, ty: PtxType::U8, addr: addr("%rd_a"), src: vec![r("%r_peak")],
                }, Some("%p_vld"));
            }
            if stripes > 1 {
                code.op(S::AddU32, "%r_k", [r("%r_k"), n(32)]);
                code.op(S::SetpLtU32, "%p_kdone", [r("%r_k"), n(block)]);
                code.emit(PtxStmt::guarded("%p_kdone", false, PtxInst::Bra { target: label }));
            }
            Ok(())
        };
        stripe(code, true)?;
        for step in [16, 8, 4, 2, 1] {
            code.memory(PtxInst::Shfl { mode: ShflMode::Bfly, dst: "%r_tmp".into(), src: "%r_peak".into(),
                lane: n(step), limit: n(31), mask: n(u32::MAX) }, None);
            code.binary(S::MaxU32, "%r_peak", "%r_peak", "%r_tmp");
        }
        let byte = self.views[&scales].dtype == ScalarDType::I8;
        if byte {
            crate::codegen::rows::primitives::emit_mxfp8_scale_from_peak(
                code, "%r_peak", "%r_idx", "%r_tmp", "%r_k", "%r_scaled", "%f_b", "%p_first", "%p_tchk",
            );
        } else {
            code.op(S::MovB32, "%f_acc", [r("%r_peak")]);
            code.op(S::MulRnF32, "%f_acc", [r("%f_acc"), f(1.0 / 448.0)]);
            code.op(S::SetpEqF32, "%p_first", [r("%f_acc"), f(0.0)]);
            code.op(S::SelpF32, "%f_acc", [f(1.0), r("%f_acc"), r("%p_first")]);
            code.op(S::RcpF32, "%f_b", [r("%f_acc")]);
        }
        if layout == ScaleLayout::Tile128x4 {
            code.op(S::MovU32, "%r_blocks", [n(blocks)]);
            crate::codegen::block_scales::emit_place(
                code, "%rd_tmp", ("%r_row", "%r_col", "%r_blocks"), ["%r_tmp", "%r_k"], "%rd_off",
            );
            code.op(S::CvtU32U64, "%r_off", [r("%rd_tmp")]);
        }
        let (_, tail) = self.address(code, scales, "%r_off")?;
        code.op(S::AndB32, "%r_tmp", [r("%r_i"), n(31)]);
        code.op(S::SetpEqU32, "%p_vld", [r("%r_tmp"), n(0)]);
        if tail { code.binary(S::AndPred, "%p_vld", "%p_vld", "%p_inb"); }
        let (ty, reg) = if byte { (PtxType::U8, "%r_scaled") } else { (PtxType::F32, "%f_acc") };
        code.memory(PtxInst::Store {
            space: Space::Global, ty, addr: addr("%rd_a"), src: vec![r(reg)],
        }, Some("%p_vld"));
        stripe(code, false)
    }
}

/// A TMEM word owns either one element or a pair. Its position is
/// independent of the representation the destination uses. The generic
/// path uses the same physical byte map as all shared copies.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tensor_panel(
    body: &mut Vec<PtxStmt>, (view, storage): (&TensorView, ViewStorage),
    (tensor, slice): (&TensorView, &TmemSlice), (binding, second): (RingBinding, Option<u32>),
    span: super::RoleSpan, stage: bool, registers: &mut u32, halves: &mut bool,
) -> Result<(), ScheduleLowerError> {
    let [128, columns] = tensor.shape[..] else {
        return Err(ScheduleLowerError::Emit("each TMEM panel must cover a warpgroup".into()));
    };
    let rows = 128 / (1 + u32::from(second.is_some()));
    let packed = matches!(tensor.dtype, ScalarDType::Bf16 | ScalarDType::F16);
    let lanes = if packed { 2 } else { 1 };
    let columns = u32::try_from(columns).map_err(|_| ScheduleLowerError::Emit("matrix width exceeds u32".into()))?;
    if !columns.is_multiple_of(lanes) || columns / lanes != slice.columns
        || span.threads != 128 || !span.start.is_multiple_of(128)
        || view.elements() != u64::from(rows) * u64::from(columns)
    {
        return Err(ScheduleLowerError::Emit("tensor panel extent disagrees with physical binding".into()));
    }
    let offset = binding.static_off;
    let row_bytes = slice.columns * 4;
    let (pitch, swizzle) = storage.matrix().map_or((row_bytes, rime_cute::Swizzle::NONE), |m| m.panel());
    let ring_step = binding.dyn_cycle.map_or(0, |(_, _, bytes, _, _)| bytes);
    let address_bits = pitch | offset | second.unwrap_or(0) | ring_step;
    let transposed = super::is_col_major_2d(view);
    let contiguous = !transposed && tensor.dtype == view.dtype && row_bytes.is_multiple_of(pitch)
        && address_bits.is_multiple_of(4);
    super::emit_role_local_tid(body, span, "%r_i");
    slice.emit_base(body, span);
    if let Some(other) = second {
        body.emit_all([
            PtxStmt::instruction(PtxInst::ProxyFence { cluster: false }),
            PtxStmt::scalar(S::SetpGeU32, "%p_tchk", [r("%r_i"), imm(rows as u64)]),
            PtxStmt::scalar(S::SelpU32, "%r_saddr", [imm(other as u64), imm(offset as u64), r("%p_tchk")]),
            PtxStmt::scalar(S::AddU32, "%r_saddr", [r("%r_saddr"), r("%r_smem")]),
            PtxStmt::guarded("%p_tchk", false, PtxInst::Scalar { op: S::SubU32, dst: "%r_i".into(), srcs: vec![r("%r_i"), imm(rows as u64)] }),
        ]);
    } else {
        binding.address(body, "%r_saddr");
    }
    let elem = u32::from(super::scalar_elem_bytes(view.dtype));
    if contiguous {
        body.op(S::MadLoU32, "%r_saddr", [r("%r_i"), n(pitch), r("%r_saddr")]);
        let mask = ((1u32 << swizzle.bits()) - 1) << swizzle.base();
        body.op(S::ShrU32, "%r_col", [r("%r_saddr"), n(swizzle.shift() as u32)]);
        body.op(S::AndB32, "%r_col", [r("%r_col"), n(mask)]);
    } else {
        // Save the selected panel origin. copy_address takes a base
        // relative to shared memory and packs the byte index afterward.
        body.binary(S::SubU32, "%r_row", "%r_saddr", "%r_smem");
        body.op(S::MulLoU32, "%r_k", [r("%r_i"), n(if transposed { elem } else { columns * elem })]);
        *halves |= packed;
    }
    // On a stage, two 128-bit shared vectors feed one packet. A
    // drain instead fills a full bank before issuing its shared stores.
    let packet = if stage { 2 * (16 / 4) } else { 32 };
    let mut word = 0;
    while word < slice.columns {
        let pos = word * 4;
        let atom = pos / pitch;
        let in_atom = pos % pitch;
        let physical = slice.physical_col(word);
        let mut count = 1;
        while count < packet && word + count * 2 <= slice.columns && (!contiguous || count * 8 <= pitch - in_atom)
            && slice.physical_col(word + count * 2 - 1) == physical + count * 2 - 1
        {
            count *= 2;
        }
        *registers = (*registers).max(count);
        let regs: Vec<_> = (0..count).map(|i| format!("%b_tst{i}")).collect();
        let values: Vec<_> = regs.iter().map(String::as_str).collect();
        body.emit(PtxStmt::scalar(S::AddU32, "%r_idx", [r("%r_off"), imm((physical - slice.start) as u64)]));
        if !stage {
            cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &values, "%r_idx");
            cute::emit_tcgen05_wait_ld(body);
        }
        if contiguous {
            // A gap can leave the next packet below vector alignment.
            let alignment = 1 << (address_bits | in_atom).trailing_zeros();
            let vector = count.min(4).min(alignment / 4);
            for i in (0..count).step_by(vector as usize) {
                body.op(S::XorB32, "%r_tmp", [r("%r_col"), n(in_atom + i * 4)]);
                body.binary(S::AddU32, "%r_tmp", "%r_saddr", "%r_tmp");
                let addr = ("%r_tmp", atom * pitch * rows);
                let data = &values[i as usize..(i + vector) as usize];
                body.emit(PtxStmt::instruction(if stage {
                    PtxInst::read(Space::Shared, PtxType::B32, addr, data)
                } else {
                    PtxInst::write(Space::Shared, PtxType::B32, addr, data)
                }));
            }
        } else {
            let halves = ["%h_lo", "%h_hi"];
            for (j, &reg) in values.iter().enumerate() {
                if packed && !stage {
                    body.emit(PtxStmt::instruction(PtxInst::Unpack {
                        wide: false, dst: halves.map(Into::into).into(), src: reg.into(),
                    }));
                }
                for lane in 0..lanes {
                    let col = (word + j as u32) * lanes + lane;
                    let stride = if transposed { rows * elem } else { elem };
                    storage.copy_address(body, 0, col * stride, "%r_k", Some("%r_row"));
                    let part = if packed { halves[lane as usize] } else { reg };
                    if tensor.dtype == view.dtype {
                        let ty = if packed { PtxType::B16 } else { PtxType::B32 };
                        body.emit(PtxStmt::instruction(if stage {
                            PtxInst::read(Space::Shared, ty, "%r_saddr", &[part])
                        } else {
                            PtxInst::write(Space::Shared, ty, "%r_saddr", &[part])
                        }));
                    } else {
                        let value = if packed {
                            let cvt = if tensor.dtype == ScalarDType::Bf16 { S::CvtF32Bf16 } else { S::CvtF32F16 };
                            body.op(cvt, "%f_a", [r(part)]);
                            "%f_a"
                        } else { part };
                        super::emit_store_elem_f32(body, false, false, super::DrainMode::Store, "%r_saddr", view.dtype, value)?;
                    }
                }
                if stage && packed {
                    body.emit(PtxStmt::instruction(PtxInst::Pack {
                        wide: false, dst: reg.into(), srcs: halves.map(Into::into).into(),
                    }));
                }
            }
        }
        if stage {
            cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_idx", &values);
            cute::emit_tcgen05_wait_st(body);
        }
        word += count;
    }
    Ok(())
}

/// The four m8n8 matrices issued by a warp transpose into two
/// eight-row strips. Compute their lane address from the role's local
/// warp and the SMEM destination's shape.
pub(super) fn emit_transpose(
    body: &mut Vec<PtxStmt>, src: &TensorView, (offset, ring): (u32, Option<RingBinding>),
    role: RoleCtx, sub_wg: Option<u8>,
) {
    let groups = if sub_wg.is_some() { 1 } else { role.span.threads / 128 };
    let columns = if src.shape[0] == 64 { groups } else { 1 };
    let width = src.shape[1] as u32 / columns;
    let bank = format!("%r_rv{}_", src.id);
    if src.dtype == rime_schedule::ir::ScalarDType::F32 {
        cute::copy::emit_pack_bf16_quads(body, width, &format!("%f_rv{}_", src.id), &bank);
    }
    ring.unwrap_or_else(|| RingBinding::static_only(offset)).address(body, "%r_saddr");
    super::emit_role_local_tid(body, role.span, "%r_i");
    if groups > 1 {
        body.emit_all([
            PtxStmt::scalar(S::ShrU32, "%r_tmp", [r("%r_i"), imm(7)]),
            PtxStmt::scalar(S::MadLoU32, "%r_saddr", [r("%r_tmp"), imm((width * 128) as u64), r("%r_saddr")]),
        ]);
    }
    body.emit_all([
        PtxStmt::scalar(S::AndB32, "%r_tmp", [r("%r_i"), imm(7)]),
        PtxStmt::scalar(S::AndB32, "%r_row", [r("%r_i"), imm(16)]),
        PtxStmt::scalar(S::ShrU32, "%r_row", [r("%r_row"), imm(1)]),
        PtxStmt::scalar(S::OrB32, "%r_row", [r("%r_row"), r("%r_tmp")]),
        PtxStmt::scalar(S::ShlB32, "%r_tmp", [r("%r_tmp"), imm(4)]),
        PtxStmt::scalar(S::AndB32, "%r_col", [r("%r_i"), imm(8)]),
        PtxStmt::scalar(S::ShlB32, "%r_col", [r("%r_col"), imm(1)]),
        PtxStmt::scalar(S::AndB32, "%r_off", [r("%r_i"), imm(96)]),
        PtxStmt::scalar(S::OrB32, "%r_col", [r("%r_col"), r("%r_off")]),
        PtxStmt::scalar(S::XorB32, "%r_col", [r("%r_col"), r("%r_tmp")]),
        PtxStmt::scalar(S::MadLoU32, "%r_off", [r("%r_row"), imm(128), r("%r_col")]),
        PtxStmt::scalar(S::AddU32, "%r_off", [r("%r_saddr"), r("%r_off")]),
    ]);
    for strip in 0..width / 16 {
        let regs: [String; 4] = std::array::from_fn(|k| format!("{bank}{}", strip * 4 + k as u32));
        body.emit(PtxStmt::scalar(S::AddU32, "%r_tmp", [r("%r_off"), imm((strip * 16 * 128) as u64)]));
        cute::emit_stmatrix(body, CopyAtom::StMatrix { matrices: 4, transpose: true }, "%r_tmp", &[&regs[0], &regs[1], &regs[2], &regs[3]]);
    }
}

pub(super) fn emit_copy(
    body: &mut Vec<PtxStmt>,
    binding: &OperandBinding<'_>,
    (map, op_idx, role_ctx, sub_wg): (FragmentMap, usize, RoleCtx, Option<u8>),
    (src_v, dst_v, cta_group): (&TensorView, &TensorView, u8),
    (src_smem_off, dst_smem_off, dst_ring): (Option<u32>, Option<u32>, Option<RingBinding>),
    (tmem_slice, loop_depth_for_acc): (Option<&TmemSlice>, Option<usize>),
) -> Result<Option<usize>, ScheduleLowerError> {
    use MemorySpace::{Gmem, Smem, Reg, Tmem};
    let head_cols = u32::try_from(*src_v.shape.last()
        .ok_or_else(|| ScheduleLowerError::Emit("missing fragment axis".into()))?)
        .map_err(|_| ScheduleLowerError::Emit("fragment axis exceeds PTX address width".into()))?;
    let req_tmem = |msg: &str| tmem_slice.map(|s| s.start).ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    let req_off = |off: Option<u32>, msg: &str| off.ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    match (src_v.space, dst_v.space, map) {
        (Tmem, Smem, FragmentMap::RowXor) => {
            let src_col = req_tmem("fragment requires TMEM src slice")?;
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            body.emit(match loop_depth_for_acc {
                Some(d) => PtxStmt::scalar(S::SetpNeU64, "%p_acc_dq", [r(&format!("%rd_lp{d}")), imm(0)]),
                None => PtxStmt::scalar(S::SetpEqU32, "%p_acc_dq", [r("%r_tid"), r("%r_tid")]),
            });
            body.emit(PtxStmt::instruction(PtxInst::ProxyFence { cluster: false }));
            emit_tmem_row_at(body, "%r_tmem_dq_row", src_col, false);
            body.emit_all([
                PtxStmt::scalar(S::AddU32, "%r_go_stage", [r("%r_smem"), imm(dst_off as u64)]),
                PtxStmt::scalar(S::MadLoU32, "%r_go_row0", [r("%r_local_q"), imm((4 * head_cols) as u64), r("%r_go_stage")]),
                PtxStmt::scalar(S::AndB32, "%r_swz", [r("%r_local_q"), imm(7)]),
                PtxStmt::scalar(S::ShlB32, "%r_swz", [r("%r_swz"), imm(4)]),
            ]);
            let _ = emit_tmem_double_buf_drain(
                body, "%r_tmem_dq_row", (0, head_cols, 32), [("%f_s", 0), ("%f_dp", 0)], (Some("%p_acc_dq"), &format!("TDQ_EP_{op_idx}")),
                |b, col_base, step, (bank, off), _| {
                    for c in (0..step).step_by(4) {
                        b.emit_all([
                            PtxStmt::scalar(S::XorB32, "%r_go_t", [r("%r_swz"), imm((4 * (col_base + c)).into())]),
                            PtxStmt::scalar(S::AddU32, "%r_go_t", [r("%r_go_row0"), r("%r_go_t")]),
                            PtxStmt::instruction(PtxInst::Store {
                                space: ins::Space::Shared, ty: PtxType::F32, addr: "%r_go_t".into(),
                                src: (0..4).map(|i| ins::Operand::Reg(format!("{bank}{}", off + c + i).into())).collect(),
                            }),
                        ]);
                    }
                },
                |b, _| {
                    for c in 0..4 {
                        b.emit(PtxStmt::scalar(S::MovF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0))]));
                    }
                    for col in (0..head_cols).step_by(4) {
                        b.emit_all([
                            PtxStmt::scalar(S::XorB32, "%r_go_t", [r("%r_swz"), imm((4 * col) as u64)]),
                            PtxStmt::scalar(S::AddU32, "%r_go_t", [r("%r_go_row0"), r("%r_go_t")]),
                            PtxStmt::instruction(PtxInst::Store { space: ins::Space::Shared, ty: PtxType::F32, src: vec![r("%f_s0"), r("%f_s1"), r("%f_s2"), r("%f_s3")], addr: ins::Addr::from("%r_go_t") }),
                        ]);
                    }
                },
            );
        }
        (Smem, Gmem, _) => {
            let src_off = req_off(src_smem_off, "fragment requires SMEM src offset")?;
            body.emit(PtxStmt::scalar(S::AddU32, "%r_go_stage", [r("%r_smem"), imm(src_off as u64)]));
            let source = FragmentSource::Shared { barrier: role_ctx.idx + 1, threads: role_ctx.span.threads };
            return binding.drain(body, op_idx, dst_v.id, source);
        }
        (Gmem, Smem, FragmentMap::InterleaveRows { offset: q_row_offset }) => {
            dst_ring.or_else(|| dst_smem_off.map(RingBinding::static_only))
                .ok_or_else(|| ScheduleLowerError::Emit(format!("missing placement for view {}", dst_v.id)))?
                .address(body, "%r_st_addr");
            if q_row_offset != 0 {
                body.emit(PtxStmt::scalar(S::AddU32, "%r_q_half", [r("%r_q"), imm(q_row_offset as u64)]));
            }
            let OperandBinding::Interleave(emit) = binding else {
                return Err(ScheduleLowerError::Emit(format!("missing interleave {op_idx}")));
            };
            emit(body, (op_idx, q_row_offset));
        }
        (Gmem, Smem, FragmentMap::Negate { normalize_infinity }) => {
            let base_reg = format!("%rd_input{}", src_v.id);
            let chunks = src_v.shape[0] as u32 / 32;
            for chunk in 0..chunks {
                body.emit(PtxStmt::scalar(S::AddU32, "%r_q_tok", [r("%r_q"), r("%r_lane")]));
                if chunk > 0 {
                    body.emit(PtxStmt::scalar(S::AddU32, "%r_q_tok", [r("%r_q_tok"), imm((chunk * 32) as u64)]));
                }
                body.emit_all([
                    PtxStmt::scalar(S::SetpLtU32, "%p_in_q", [r("%r_q_tok"), r("%r_seq_q")]),
                    PtxStmt::scalar(S::MovF32, &format!("%f_st_v{chunk}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                    PtxStmt::guarded("%p_in_q", true, PtxInst::Bra { target: format!("L_ST_{op_idx}_SK_{chunk}") }),
                ]);
                emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
                body.emit_all([
                    PtxStmt::scalar(S::AddU64, "%rd_ptr", [r(&base_reg), r("%rd_off")]),
                    PtxStmt::instruction(PtxInst::Load { space: ins::Space::Global, ty: PtxType::F32, dst: vec![format!("%f_st_v{chunk}").into()], addr: ins::Addr::from("%rd_ptr") }),
                    PtxStmt::Label(format!("L_ST_{op_idx}_SK_{chunk}")),
                ]);
            }
            for chunk in 0..chunks {
                if normalize_infinity {
                    emit_normalize_lse(body, &format!("%f_st_v{chunk}"), "%p_m2");
                }
                body.emit(PtxStmt::scalar(S::NegF32, &format!("%f_st_v{chunk}"), [r(&format!("%f_st_v{chunk}"))]));
            }
            body.emit(PtxStmt::scalar(S::ShlB32, "%r_step_a", [r("%r_lane"), imm(2)]));
            dst_ring.or_else(|| dst_smem_off.map(RingBinding::static_only))
                .ok_or_else(|| ScheduleLowerError::Emit(format!("missing placement for view {}", dst_v.id)))?
                .address(body, "%r_st_addr");
            body.emit(PtxStmt::scalar(S::AddU32, "%r_st_addr", [r("%r_st_addr"), r("%r_step_a")]));
            for chunk in 0..chunks {
                body.emit(PtxStmt::instruction(PtxInst::Store { space: ins::Space::Shared, ty: PtxType::F32, src: vec![r(&format!("%f_st_v{chunk}"))], addr: ins::Addr { base: r("%r_st_addr"), offset: (chunk * 128) as i64 } }));
            }
        }
        (Tmem, Gmem, _) => {
            let column = req_tmem("missing global drain source")?;
            let source = FragmentSource::Tensor { column, group: cta_group, depth: loop_depth_for_acc };
            return binding.drain(body, op_idx, dst_v.id, source);
        }
        (Reg, Smem, FragmentMap::Identity) => {
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            let src_bank = format!("%f_rv{}_", src_v.id);
            let (dst_rows, dst_cols) = (dst_v.shape[0] as u32, dst_v.shape[1] as u32);
            body.emit_all([
                PtxStmt::instruction(PtxInst::ProxyFence { cluster: false }),
                PtxStmt::scalar(S::AddU32, "%r_dq_addr", [r("%r_smem"), imm(dst_off as u64)]),
            ]);
            let groups = if sub_wg.is_none() && dst_rows == 64 { role_ctx.span.threads / 128 } else { 1 };
            let width = dst_cols / groups;
            if groups > 1 {
                body.emit(PtxStmt::scalar(S::MadLoU32, "%r_dq_addr", [r("%r_wg_idx"), imm((width * dst_rows * 4) as u64), r("%r_dq_addr")]));
            }
            tb::emit_panel_slice(body, (&src_bank, "%r_dq_addr"), (dst_rows, 0, width, 0),
                (128, crate::codegen::ir::SwizzleMode::B128), (false, false));
        }
        (Reg, Gmem, _) => return binding.drain(body, op_idx, dst_v.id, FragmentSource::Registers(src_v.id)),
        _ => return Err(ScheduleLowerError::Emit(format!("invalid fragment transfer {map:?}"))),
    }
    Ok(None)
}

/// Two workgroups each pack 64 values into 32 words. The second
/// group's logical words need not immediately follow the first.
pub(super) fn emit_packed_store(
    body: &mut Vec<PtxStmt>, slice: &TmemSlice, (src, row): (u32, &str), start: u32, values: &[&str],
) {
    let lo = slice.physical_col(start);
    let hi = slice.physical_col(start + 32);
    let last = values.len() as u32 - 1;
    if slice.physical_col(start + last) != lo + last || slice.physical_col(start + 32 + last) != hi + last {
        let (a, b) = values.split_at(values.len() / 2);
        emit_packed_store(body, slice, (src, row), start, a);
        emit_packed_store(body, slice, (src, row), start + a.len() as u32, b);
        return;
    }
    let dst = if lo == src + start && hi == lo + 64 {
        if start == 0 {
            row
        } else {
            body.emit(PtxStmt::scalar(S::AddU32, "%r_tmem_col", [r(row), imm(start as u64)]));
            "%r_tmem_col"
        }
    } else {
        body.emit_all([
            PtxStmt::scalar(S::SelpU32, "%r_tmem_col", [imm(hi as u64), imm(lo as u64), r("%p_is_wg1")]),
            PtxStmt::scalar(S::AddU32, "%r_tmem_col", [r("%r_tmem_col"), r("%r_tmem_row")]),
            PtxStmt::scalar(S::AddU32, "%r_tmem_col", [r("%r_tmem_col"), r("%r_tmem")]),
        ]);
        "%r_tmem_col"
    };
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, dst, values);
}
