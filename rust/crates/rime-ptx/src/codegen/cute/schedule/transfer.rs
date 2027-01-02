//! Register arithmetic and data movement for scheduled tile transfers.
use super::{
    BufferId, PtxType, ScalarDType, ScheduleLowerError, TensorView, TiledAddrCtx,
    ViewStorage, emit_load_elem_f32, emit_view_elem_addr, tma_ring::RingBinding,
};
use crate::codegen::inst::{
    Addr, Guard, Imm, Operand, PtxBody, PtxInst, PtxStmt, ScalarOp as S, ShflMode, Space, parse_ptx_body,
};
use rime_schedule::tile_graph::ScaleLayout;
use std::collections::BTreeMap;

fn r(name: &str) -> Operand { Operand::Reg(name.into()) }
fn n(x: u32) -> Operand { Operand::Imm(Imm::Dec(x.into())) }
fn f(x: f32) -> Operand { Operand::Imm(Imm::F32(x.to_bits())) }

/// Append typed instructions between the existing emitter's ranges.
/// The positions are boundaries in emission order, never PTX labels.
#[derive(Default)]
pub(super) struct Statements(Vec<(usize, PtxStmt)>);

impl Statements {
    pub fn finish(self, text: Vec<String>) -> Result<PtxBody, ScheduleLowerError> {
        let mut result = Vec::with_capacity(text.len() + self.0.len());
        let mut start = 0;
        for (end, stmt) in self.0 {
            if end != start {
                let part = text.get(start..end).ok_or_else(|| ScheduleLowerError::Emit("invalid instruction interval".into()))?;
                result.extend(parse_ptx_body(part).map_err(ScheduleLowerError::Emit)?);
                start = end;
            }
            result.push(stmt);
        }
        result.extend(parse_ptx_body(&text[start..]).map_err(ScheduleLowerError::Emit)?);
        Ok(PtxBody::from(result))
    }

    fn op<const N: usize>(&mut self, at: usize, op: S, dst: &str, args: [Operand; N]) {
        self.0.push((at, PtxStmt::scalar(op, dst, args)));
    }

    pub fn binary(&mut self, at: usize, op: S, dst: &str, a: &str, b: &str) {
        self.op(at, op, dst, [r(a), r(b)]);
    }

    /// When a residual escapes, preserve both terms through the addition.
    /// Empty rows publish (-infinity, 0), even for non-finite sink logits.
    pub fn normalizer(&mut self, at: usize, log2: bool, tail: bool) {
        self.op(at, S::Lg2F32, "%f_b", [r("%f_l")]);
        let (term, factor, other) = if log2 {
            ("%f_m", std::f32::consts::LOG2_E, "%f_b")
        } else {
            ("%f_b", std::f32::consts::LN_2, "%f_m")
        };
        if tail {
            self.op(at, S::MulRnF32, term, [r(term), f(factor)]);
            self.binary(at, S::AddRnF32, "%f_acc", "%f_m", "%f_b");
            self.binary(at, S::SubRnF32, "%f_l", "%f_acc", "%f_m");
            self.binary(at, S::SubRnF32, "%f_a", "%f_acc", "%f_l");
            self.binary(at, S::SubRnF32, "%f_m", "%f_m", "%f_a");
            self.binary(at, S::SubRnF32, "%f_b", "%f_b", "%f_l");
            self.binary(at, S::AddRnF32, "%f_vis", "%f_m", "%f_b");
            self.op(at, S::SelpF32, "%f_vis", [r("%f_vis"), f(0.0), r("%p_vld")]);
        } else {
            self.op(at, S::FmaF32, "%f_acc", [r(term), f(factor), r(other)]);
        }
        self.op(at, S::SelpF32, "%f_b", [r("%f_acc"), f(f32::NEG_INFINITY), r("%p_vld")]);
    }

    fn memory(&mut self, at: usize, inst: PtxInst, predicate: Option<&str>) {
        let guard = predicate.map(|p| Guard { pred: p.into(), negated: false });
        self.0.push((at, PtxStmt::Op { guard, inst }));
    }
}

pub(super) struct Transfer<'a> {
    pub views: &'a BTreeMap<BufferId, &'a TensorView>,
    pub storage: &'a BTreeMap<BufferId, ViewStorage>,
    pub rings: &'a BTreeMap<BufferId, RingBinding>,
    pub tiled: &'a TiledAddrCtx<'a>,
}

fn addr(base: &str) -> Addr { Addr { base: r(base), offset: 0 } }

impl Transfer<'_> {
    fn address(&self, text: &mut Vec<String>, id: BufferId, index: &str)
        -> Result<(bool, bool), ScheduleLowerError>
    {
        emit_view_elem_addr(text, self.views[&id], self.storage[&id], self.rings.get(&id).copied(),
            self.tiled, index, "%rd_a", "%r_saddr")
    }

    fn read(&self, text: &mut Vec<String>, id: BufferId, index: &str) -> Result<(), ScheduleLowerError> {
        let (g, p) = self.address(text, id, index)?;
        emit_load_elem_f32(text, g, p, if g { "%rd_a" } else { "%r_saddr" }, self.views[&id].dtype, "%f_a")
    }

    pub fn indexed_add(
        &self, text: &mut Vec<String>, code: &mut Statements, src: BufferId, ids: BufferId, output: BufferId, divisor: u32,
    ) -> Result<(), ScheduleLowerError> {
        let dst = self.views[&output];
        let cols = u32::try_from(dst.shape[1]).map_err(|_| ScheduleLowerError::Emit("indexed row too wide".into()))?;
        let shape = self.tiled.tile_maps.get(&output).map_or(&dst.shape, |tm| &tm.global_shape);
        let strides = super::global_phys_strides_u64(shape, &dst.major_to_minor, output)?;
        self.read(text, src, "%r_i")?;
        code.op(text.len(), S::DivU32, "%r_row", [r("%r_i"), n(cols)]);
        code.op(text.len(), S::RemU32, "%r_col", [r("%r_i"), n(cols)]);
        let (global, pred) = self.address(text, ids, "%r_row")?;
        if pred { code.op(text.len(), S::MovU32, "%r_row", [n(u32::MAX)]); }
        code.memory(text.len(), PtxInst::Load {
            space: if global { Space::Global } else { Space::Shared }, ty: PtxType::U32,
            dst: vec!["%r_row".into()], addr: addr(if global { "%rd_a" } else { "%r_saddr" }),
        }, pred.then_some("%p_inb"));
        // Project the column tile independently. The data-dependent row
        // selects a token in the *result*, never in the routed slot input.
        let (_, tail) = self.address(text, output, "%r_col")?;
        let at = text.len();
        code.op(at, S::SetpGeS32, "%p_first", [r("%r_row"), n(0)]);
        if divisor > 1 { code.op(at, S::DivU32, "%r_row", [r("%r_row"), n(divisor)]); }
        code.op(at, S::CvtU64U32, "%rd_off", [r("%r_row")]);
        code.op(at, S::SetpLtU64, "%p_vld", [r("%rd_off"), Operand::Imm(Imm::Dec(shape[0]))]);
        code.binary(at, S::AndPred, "%p_vld", "%p_vld", "%p_first");
        if tail { code.binary(at, S::AndPred, "%p_vld", "%p_vld", "%p_inb"); }
        code.op(at, S::MadLoU64, "%rd_a", [r("%rd_off"), Operand::Imm(Imm::Dec(strides[0] * 4)), r("%rd_a")]);
        code.memory(at, PtxInst::RedGlobal {
            op: crate::codegen::inst::RedOp::AddF32, addr: addr("%rd_a"), src: vec![r("%f_a")],
        }, Some("%p_vld"));
        Ok(())
    }

    /// A warp owns a scale. For one warp-width of data the original
    /// lane value stays live through the reduction. Wider blocks replay
    /// the input after the maximum is known.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize(
        &self, text: &mut Vec<String>, code: &mut Statements, op: usize,
        src: BufferId, dst: BufferId, scales: BufferId, block: u32, layout: ScaleLayout,
    ) -> Result<(), ScheduleLowerError> {
        let cols = u32::try_from(self.views[&src].shape[1]).map_err(|_| ScheduleLowerError::Emit("scale row too wide".into()))?;
        let blocks = cols.div_ceil(block);
        let stripes = block.div_ceil(32);
        let at = text.len();
        code.op(at, S::ShrU32, "%r_off", [r("%r_i"), n(5)]);
        code.op(at, S::DivU32, "%r_row", [r("%r_off"), n(blocks)]);
        code.op(at, S::RemU32, "%r_col", [r("%r_off"), n(blocks)]);
        code.op(at, S::MovU32, "%r_peak", [n(0)]);
        let stripe = |code: &mut Statements, text: &mut Vec<String>, read: bool| -> Result<(), ScheduleLowerError> {
            let at = text.len();
            let label = format!("L_SCALE_{op}_{}", u8::from(read));
            code.op(at, S::AndB32, "%r_k", [r("%r_i"), n(31)]);
            if stripes > 1 {
                code.0.push((at, PtxStmt::Label(label.clone())));
            }
            code.op(at, S::MadLoU32, "%r_idx", [r("%r_col"), n(block), r("%r_k")]);
            code.op(at, S::SetpLtU32, "%p_vld", [r("%r_idx"), n(cols)]);
            if !block.is_multiple_of(32) {
                code.op(at, S::SetpLtU32, "%p_first", [r("%r_k"), n(block)]);
                code.binary(at, S::AndPred, "%p_vld", "%p_vld", "%p_first");
            }
            code.op(at, S::MadLoU32, "%r_idx", [r("%r_row"), n(cols), r("%r_idx")]);
            code.op(at, S::SelpU32, "%r_idx", [r("%r_idx"), n(0), r("%p_vld")]);
            if read || stripes > 1 {
                self.read(text, src, "%r_idx")?;
            }
            let at = text.len();
            if read {
                code.op(at, S::MovB32, "%r_tmp", [r("%f_a")]);
                code.op(at, S::AndB32, "%r_tmp", [r("%r_tmp"), n(0x7fff_ffff)]);
                code.op(at, S::SelpU32, "%r_tmp", [r("%r_tmp"), n(0), r("%p_vld")]);
                code.binary(at, S::MaxU32, "%r_peak", "%r_peak", "%r_tmp");
            } else {
                code.binary(at, S::MulF32, "%f_a", "%f_a", "%f_b");
                code.binary(at, S::CvtE4m3x2F32, "%h_tmp", "%f_a", "%f_a");
                code.op(at, S::CvtU32U16, "%r_peak", [r("%h_tmp")]);
                let (_, tail) = self.address(text, dst, "%r_idx")?;
                if tail { code.binary(text.len(), S::AndPred, "%p_vld", "%p_vld", "%p_inb"); }
                code.memory(text.len(), PtxInst::Store {
                    space: Space::Global, ty: PtxType::U8, addr: addr("%rd_a"), src: vec![r("%r_peak")],
                }, Some("%p_vld"));
            }
            if stripes > 1 {
                let at = text.len();
                code.op(at, S::AddU32, "%r_k", [r("%r_k"), n(32)]);
                code.op(at, S::SetpLtU32, "%p_kdone", [r("%r_k"), n(block)]);
                code.0.push((at, PtxStmt::guarded("%p_kdone", false, PtxInst::Bra { target: label })));
            }
            Ok(())
        };
        stripe(code, text, true)?;
        let at = text.len();
        for step in [16, 8, 4, 2, 1] {
            code.memory(at, PtxInst::Shfl { mode: ShflMode::Bfly, dst: "%r_tmp".into(), src: "%r_peak".into(),
                lane: n(step), limit: n(31), mask: n(u32::MAX) }, None);
            code.binary(at, S::MaxU32, "%r_peak", "%r_peak", "%r_tmp");
        }
        let byte = self.views[&scales].dtype == ScalarDType::I8;
        if byte {
            crate::codegen::rows::primitives::emit_mxfp8_scale_from_peak(
                text, "%r_peak", "%r_idx", "%r_tmp", "%r_k", "%r_scaled", "%f_b", "%p_first", "%p_tchk",
            );
        } else {
            code.op(at, S::MovB32, "%f_acc", [r("%r_peak")]);
            code.op(at, S::MulRnF32, "%f_acc", [r("%f_acc"), f(1.0 / 448.0)]);
            code.op(at, S::SetpEqF32, "%p_first", [r("%f_acc"), f(0.0)]);
            code.op(at, S::SelpF32, "%f_acc", [f(1.0), r("%f_acc"), r("%p_first")]);
            code.op(at, S::RcpF32, "%f_b", [r("%f_acc")]);
        }
        if layout == ScaleLayout::Tile128x4 {
            code.op(text.len(), S::MovU32, "%r_blocks", [n(blocks)]);
            crate::codegen::block_scales::emit_place(
                text, "%rd_tmp", ("%r_row", "%r_col", "%r_blocks"), ["%r_tmp", "%r_k"], "%rd_off",
            );
            code.op(text.len(), S::CvtU32U64, "%r_off", [r("%rd_tmp")]);
        }
        let (_, tail) = self.address(text, scales, "%r_off")?;
        let at = text.len();
        code.op(at, S::AndB32, "%r_tmp", [r("%r_i"), n(31)]);
        code.op(at, S::SetpEqU32, "%p_vld", [r("%r_tmp"), n(0)]);
        if tail { code.binary(at, S::AndPred, "%p_vld", "%p_vld", "%p_inb"); }
        let (ty, reg) = if byte { (PtxType::U8, "%r_scaled") } else { (PtxType::F32, "%f_acc") };
        code.memory(at, PtxInst::Store {
            space: Space::Global, ty, addr: addr("%rd_a"), src: vec![r(reg)],
        }, Some("%p_vld"));
        stripe(code, text, false)
    }
}
