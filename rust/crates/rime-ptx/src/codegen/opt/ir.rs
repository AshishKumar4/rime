//! Typed post-lowering PTX optimization IR (`#![forbid(unsafe_code)]`).
//!
//! Lifts [`PtxKernel`] (`Vec<PtxStmt>`) into a dense-indexed, CFG-structured IR parameterized
//! solely by [`NvidiaTargetFacts`] (all NVIDIA architectures `sm_80`..`sm_120a` uniformly) with
//! unified MMA/tensor-pipeline operand roles and strict `setmaxnreg` / `sync_check` / WGMMA /
//! SMEM-descriptor safety annotations.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::codegen::inst::{
    Access, Addr, Guard, Imm, Operand, PtxBody, PtxInst, PtxStmt, Reg, ScalarOp, Space, SpecialReg,
    Tcgen05A, WgmmaA,
};
use crate::codegen::ir::{KernelDirectives, PtxKernel, PtxParam, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::semantics::{self, Comparison, Rounding};
use crate::codegen::sync_check::{OwnedArrival, Ring, WsRole};
use crate::codegen::typing::{Basic, Compare};

pub type RegId = u32;
pub type BlockId = u32;

/// Target hardware parameters derived exclusively from [`NvidiaTargetFacts`] (zero SM-name silos).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptTarget {
    pub max_smem_bytes: u32,
    pub max_threads_per_block: u32,
    pub thread_registers: u32,
    pub block_registers: u32,
    pub max_tmem_columns: u32,
    pub supports_tma: bool,
    pub hw_cluster_ctas: u32,
    /// Architectural uniform-register budget across `sm_75+` uniform datapaths.
    pub uniform_reg_budget: usize,
    /// Architectural predicate register count (`P0..P6`).
    pub pred_reg_budget: usize,
}

impl OptTarget {
    pub fn from_facts(facts: NvidiaTargetFacts) -> Self {
        Self {
            max_smem_bytes: facts.max_smem_bytes,
            max_threads_per_block: facts.max_threads_per_block,
            thread_registers: facts.thread_registers,
            block_registers: facts.block_registers,
            max_tmem_columns: facts.max_tmem_columns,
            supports_tma: facts.supports_tma,
            hw_cluster_ctas: facts.hw_cluster_ctas,
            uniform_reg_budget: 63,
            pred_reg_budget: 7,
        }
    }

    /// True when CTA shared memory fits in the 14-bit shifted SMEM matrix descriptor start field
    /// (`addr < 256 KiB` => `(addr >> 4) < 0x4000`), derived from `facts.max_smem_bytes`.
    pub const fn smem_fits_desc_start(self) -> bool {
        self.max_smem_bytes <= 256 * 1024
    }
}

/// Disjoint `setmaxnreg` reachability signature of a basic block (`ptxas C7507` wall).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct RegBudgetSeg {
    pub after_dec: bool,
    pub after_inc: bool,
}

/// Provenance of a declared register so `lower` emits compact, clean `.reg` declarations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegOrigin {
    Bank { decl_idx: usize, index: u32 },
    Named { decl_idx: usize, slot: usize },
    Synthetic { prefix: &'static str, index: u32 },
}

/// Metadata for one virtual PTX register.
#[derive(Debug, Clone)]
pub struct RegInfo {
    pub name: Reg,
    pub ty: PtxType,
    pub origin: RegOrigin,
    /// Must never be renamed, coalesced away, or split (WGMMA tuples, TMA maps, `sync_check` rings).
    pub pinned: bool,
    /// Consumed as a 64-bit SMEM matrix descriptor by `wgmma.mma_async` or `tcgen05.mma`.
    pub is_smem_desc: bool,
    /// Accumulator or descriptor/idesc register of `mma.sync`, `wgmma.mma_async`, or `tcgen05.mma`.
    pub is_mma_acc: bool,
    /// TMA tensor-map parameter pointer register (`mov.u64 r, param; cvta.param.u64 r, r;`).
    pub is_tma_map: bool,
}

impl RegInfo {
    pub fn is_synthetic(&self) -> bool {
        matches!(self.origin, RegOrigin::Synthetic { .. })
    }
}

/// One typed instruction inside a [`BasicBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptInst {
    pub guard: Option<Guard<RegId>>,
    pub inst: PtxInst<RegId>,
    /// True for instructions that must keep exact position/spelling (`SetMaxNReg`, `NoUnroll`,
    /// TMA map `mov`+`cvta` pairs, and `sync_check` producer/fetch ring template statements).
    pub pinned_stmt: bool,
}

impl OptInst {
    pub fn new(guard: Option<Guard<RegId>>, inst: PtxInst<RegId>) -> Self {
        Self { guard, inst, pinned_stmt: false }
    }

    pub fn unguarded(inst: PtxInst<RegId>) -> Self {
        Self { guard: None, inst, pinned_stmt: false }
    }
}

/// One basic block in the lifted PTX CFG.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: BlockId,
    pub label: Option<String>,
    pub pin_label: bool,
    pub insts: Vec<OptInst>,
    pub succs: Vec<BlockId>,
    pub preds: Vec<BlockId>,
    pub segment: RegBudgetSeg,
}

impl BasicBlock {
    pub fn new(id: BlockId, label: Option<String>) -> Self {
        Self {
            id,
            label,
            pin_label: false,
            insts: Vec::new(),
            succs: Vec::new(),
            preds: Vec::new(),
            segment: RegBudgetSeg::default(),
        }
    }

    pub fn terminator(&self) -> Option<&OptInst> {
        let last = self.insts.last()?;
        matches!(last.inst, PtxInst::Bra { .. } | PtxInst::Ret).then_some(last)
    }

    pub fn ends_with_uncond_jump_or_ret(&self) -> bool {
        self.insts.last().is_some_and(|s| {
            s.guard.is_none() && matches!(s.inst, PtxInst::Bra { .. } | PtxInst::Ret)
        })
    }

    pub fn has_setmaxnreg(&self) -> bool {
        self.insts.iter().any(|s| matches!(s.inst, PtxInst::SetMaxNReg { .. }))
    }

    pub fn has_nounroll(&self) -> bool {
        self.insts.iter().any(|s| matches!(s.inst, PtxInst::NoUnroll))
    }
}

/// Complete lifted function for post-lowering PTX optimization.
#[derive(Debug, Clone)]
pub struct OptFunc {
    pub name: String,
    pub params: Vec<PtxParam>,
    pub directives: KernelDirectives,
    pub extern_shared_sym: Option<String>,
    pub orig_reg_decls: Vec<PtxRegDecl>,
    pub regs: Vec<RegInfo>,
    pub reg_by_name: HashMap<String, RegId>,
    pub blocks: Vec<BasicBlock>,
    pub has_rings: bool,
    pub target: OptTarget,
    synth_counts: HashMap<&'static str, u32>,
    next_label_id: u32,
}

/// Core `sync_check` ring register names pinned whenever a kernel carries verified `rings`.
const SYNC_CHECK_RING_REGS: &[&str] = &[
    "%r_stage", "%r_pstage", "%r_par", "%r_epar", "%r_fpar_mask", "%r_bit", "%r_tkt", "%r_kidx",
    "%r_pk", "%r_boff", "%r_hoff", "%r_fbar", "%r_pbar", "%r_sbase", "%r_psbase", "%r_owner",
    "%r_twg", "%r_rank", "%r_peer", "%rh_mcast", "%rd_pbar", "%r_smem", "%r_kt", "%r_tid",
    "%r_work_idx", "%r_kper", "%r_krem", "%p_kdone", "%p_kempty", "%p_wait", "%p_wrap", "%p_pref",
    "%p_owner", "%p_held", "%p_t0", "%p_rel", "%p_leader", "%p_peer",
];

impl OptFunc {
    /// Lifts a validated/declared [`PtxKernel`] into [`OptFunc`].
    pub fn lift(kernel: &PtxKernel, facts: NvidiaTargetFacts) -> Result<Self, String> {
        let stmts = kernel.body.stmts()?;
        let mut regs = Vec::new();
        let mut reg_by_name = HashMap::new();
        for (decl_idx, decl) in kernel.reg_decls.iter().enumerate() {
            match decl {
                PtxRegDecl::Bank { ty, prefix, count } => {
                    for index in 0..*count {
                        let name = format!("{prefix}{index}");
                        let id = regs.len() as RegId;
                        if reg_by_name.insert(name.clone(), id).is_some() {
                            return Err(format!("duplicate PTX register declaration `{name}`"));
                        }
                        regs.push(RegInfo {
                            name: Reg::from(name.as_str()),
                            ty: *ty,
                            origin: RegOrigin::Bank { decl_idx, index },
                            pinned: false,
                            is_smem_desc: false,
                            is_mma_acc: false,
                            is_tma_map: false,
                        });
                    }
                }
                PtxRegDecl::Named { ty, names } => {
                    for (slot, name) in names.iter().enumerate() {
                        let id = regs.len() as RegId;
                        if reg_by_name.insert(name.clone(), id).is_some() {
                            return Err(format!("duplicate PTX register declaration `{name}`"));
                        }
                        regs.push(RegInfo {
                            name: Reg::from(name.as_str()),
                            ty: *ty,
                            origin: RegOrigin::Named { decl_idx, slot },
                            pinned: false,
                            is_smem_desc: false,
                            is_mma_acc: false,
                            is_tma_map: false,
                        });
                    }
                }
            }
        }

        // Convert statements to RegId and split into basic blocks.
        let mut blocks: Vec<BasicBlock> = vec![BasicBlock::new(0, None)];
        let mut label_to_block: HashMap<String, BlockId> = HashMap::new();
        let mut undeclared: Option<String> = None;

        for stmt in stmts {
            match stmt {
                PtxStmt::Label(label) => {
                    let cur = blocks.last().expect("at least one block");
                    if cur.insts.is_empty() && cur.label.is_none() {
                        let id = cur.id;
                        blocks[id as usize].label = Some(label.clone());
                        if label_to_block.insert(label.clone(), id).is_some() {
                            return Err(format!("duplicate PTX label `{label}`"));
                        }
                    } else {
                        let id = blocks.len() as BlockId;
                        if label_to_block.insert(label.clone(), id).is_some() {
                            return Err(format!("duplicate PTX label `{label}`"));
                        }
                        blocks.push(BasicBlock::new(id, Some(label.clone())));
                    }
                }
                PtxStmt::Op { guard, inst } => {
                    let mapped_guard = guard.as_ref().map(|g| {
                        let pred = match reg_by_name.get(g.pred.as_str()) {
                            Some(&id) => id,
                            None => {
                                undeclared.get_or_insert_with(|| g.pred.as_str().to_string());
                                0
                            }
                        };
                        Guard { pred, negated: g.negated }
                    });
                    let mapped_inst = inst.map_regs(&mut |_, r| match reg_by_name.get(r.as_str()) {
                        Some(&id) => id,
                        None => {
                            undeclared.get_or_insert_with(|| r.as_str().to_string());
                            0
                        }
                    });
                    if let Some(bad) = undeclared {
                        return Err(format!("undeclared PTX register `{bad}`"));
                    }
                    let ends_block = matches!(mapped_inst, PtxInst::Bra { .. } | PtxInst::Ret);
                    let pinned_stmt = matches!(mapped_inst, PtxInst::SetMaxNReg { .. } | PtxInst::NoUnroll);
                    blocks.last_mut().expect("block").insts.push(OptInst {
                        guard: mapped_guard,
                        inst: mapped_inst,
                        pinned_stmt,
                    });
                    if ends_block {
                        let next_id = blocks.len() as BlockId;
                        blocks.push(BasicBlock::new(next_id, None));
                    }
                }
            }
        }
        // Trim trailing empty unlabeled synthetic block if unreachable/unused.
        if blocks.len() > 1
            && blocks.last().is_some_and(|b| b.insts.is_empty() && b.label.is_none())
        {
            let last_id = (blocks.len() - 1) as BlockId;
            let prev = &blocks[(last_id - 1) as usize];
            if prev.ends_with_uncond_jump_or_ret() {
                blocks.pop();
            }
        }

        let mut func = Self {
            name: kernel.name.clone(),
            params: kernel.params.clone(),
            directives: kernel.directives.clone(),
            extern_shared_sym: kernel.extern_shared_sym.clone(),
            orig_reg_decls: kernel.reg_decls.clone(),
            regs,
            reg_by_name,
            blocks,
            has_rings: !kernel.body.rings().is_empty(),
            target: OptTarget::from_facts(facts),
            synth_counts: HashMap::new(),
            next_label_id: 0,
        };
        func.rebuild_cfg_edges()?;
        func.mark_special_roles(kernel.body.rings());
        Ok(func)
    }

    /// Rebuilds `succs` and `preds` across all basic blocks from their terminators and fallthroughs.
    pub fn rebuild_cfg_edges(&mut self) -> Result<(), String> {
        let mut label_map: HashMap<&str, BlockId> = HashMap::with_capacity(self.blocks.len());
        for b in &self.blocks {
            if let Some(ref l) = b.label {
                label_map.insert(l.as_str(), b.id);
            }
        }
        let n = self.blocks.len();
        let mut succs_all: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for (idx, b) in self.blocks.iter().enumerate() {
            let next_block = (idx + 1 < n).then_some((idx + 1) as BlockId);
            match b.insts.last() {
                Some(OptInst { guard: None, inst: PtxInst::Ret, .. }) => {}
                Some(OptInst { guard: Some(_), inst: PtxInst::Ret, .. }) => {
                    if let Some(next) = next_block {
                        succs_all[idx].push(next);
                    }
                }
                Some(OptInst { guard: None, inst: PtxInst::Bra { target }, .. }) => {
                    let &dst = label_map
                        .get(target.as_str())
                        .ok_or_else(|| format!("undefined branch target `{target}`"))?;
                    succs_all[idx].push(dst);
                }
                Some(OptInst { guard: Some(_), inst: PtxInst::Bra { target }, .. }) => {
                    let &dst = label_map
                        .get(target.as_str())
                        .ok_or_else(|| format!("undefined branch target `{target}`"))?;
                    succs_all[idx].push(dst);
                    if let Some(next) = next_block
                        && next != dst
                    {
                        succs_all[idx].push(next);
                    }
                }
                _ => {
                    if let Some(next) = next_block {
                        succs_all[idx].push(next);
                    }
                }
            }
        }
        for b in &mut self.blocks {
            b.succs.clear();
            b.preds.clear();
        }
        for (idx, succs) in succs_all.into_iter().enumerate() {
            let src = idx as BlockId;
            for &dst in &succs {
                self.blocks[dst as usize].preds.push(src);
            }
            self.blocks[idx].succs = succs;
        }
        Ok(())
    }

    /// Marks WGMMA/MMA/tcgen05 accumulators, SMEM descriptors, TMA maps, and `sync_check` rings.
    fn mark_special_roles(&mut self, rings: &[Ring]) {
        // 1. Collect special operand roles across all instructions.
        for b in &self.blocks {
            for s in &b.insts {
                match &s.inst {
                    PtxInst::WgmmaMma { acc, a, b: b_desc, .. } => {
                        for &r in acc {
                            self.regs[r as usize].pinned = true;
                            self.regs[r as usize].is_mma_acc = true;
                        }
                        match a {
                            WgmmaA::Desc(r) => self.regs[*r as usize].is_smem_desc = true,
                            WgmmaA::Regs(rs) => {
                                for &r in rs {
                                    self.regs[r as usize].pinned = true;
                                }
                            }
                        }
                        self.regs[*b_desc as usize].is_smem_desc = true;
                    }
                    PtxInst::MmaSync { d, c, .. } => {
                        for &r in d.iter().chain(c) {
                            self.regs[r as usize].is_mma_acc = true;
                        }
                    }
                    PtxInst::Tcgen05Mma { dst, a, b: b_desc, idesc, .. } => {
                        if let Operand::Reg(r) = dst.base {
                            self.regs[r as usize].is_mma_acc = true;
                        }
                        if let Tcgen05A::Desc(r) = a {
                            self.regs[*r as usize].is_smem_desc = true;
                        }
                        self.regs[*b_desc as usize].is_smem_desc = true;
                        self.regs[*idesc as usize].is_mma_acc = true;
                    }
                    PtxInst::TmaLoad { map, .. }
                    | PtxInst::TmaStore { map, .. }
                    | PtxInst::TmaReduceAdd { map, .. } => {
                        self.regs[*map as usize].is_tma_map = true;
                        self.regs[*map as usize].pinned = true;
                    }
                    _ => {}
                }
            }
        }

        // Pin `mov.u64 r, param; cvta.param.u64 r, r;` pairs defining TMA map registers so
        // `sync_check::map_parameter` always sees the intact consecutive pair.
        for b in &mut self.blocks {
            for i in 0..b.insts.len() {
                if let PtxInst::Scalar {
                    op: ScalarOp::MovU64 | ScalarOp::CvtaParamU64,
                    dst,
                    ..
                } = b.insts[i].inst
                    && self.regs[dst as usize].is_tma_map
                {
                    b.insts[i].pinned_stmt = true;
                }
            }
        }

        // 2. When a kernel carries verified `sync_check` rings, pin the ring registers and the
        // exact producer/fetch template blocks that `check_transactions` pattern-matches.
        if rings.is_empty() {
            return;
        }
        for &name in SYNC_CHECK_RING_REGS {
            if let Some(&id) = self.reg_by_name.get(name) {
                self.regs[id as usize].pinned = true;
            }
        }
        let mut pin_ring_labels: HashSet<String> = HashSet::new();
        for ring in rings {
            match ring {
                Ring::Pipelined(skel) => {
                    if let Some(&id) = self.reg_by_name.get(&skel.kt) {
                        self.regs[id as usize].pinned = true;
                    }
                }
                Ring::WarpSpecialized(side) => {
                    for name in [&side.full, &side.empty] {
                        if let Some(&id) = self.reg_by_name.get(name) {
                            self.regs[id as usize].pinned = true;
                        }
                    }
                    if let Some(ref turns) = side.turns {
                        for name in [&turns.counter, &turns.full[0], &turns.full[1]] {
                            if let Some(&id) = self.reg_by_name.get(name) {
                                self.regs[id as usize].pinned = true;
                            }
                        }
                    }
                    match &side.role {
                        WsRole::Producer { role, k_loop, done, arrival } => {
                            if matches!(arrival, OwnedArrival::Transactions(_)) {
                                pin_ring_labels.insert(k_loop.clone());
                                pin_ring_labels.insert(format!("L_{role}_SPIN_E"));
                                pin_ring_labels.insert(done.clone());
                            }
                        }
                        WsRole::Fetch { role, k_loop, done, rows, free, beside } => {
                            for name in [rows, free] {
                                if let Some(&id) = self.reg_by_name.get(name) {
                                    self.regs[id as usize].pinned = true;
                                }
                            }
                            if beside.is_some() {
                                pin_ring_labels.insert(k_loop.clone());
                                pin_ring_labels.insert(format!("L_{role}_SPIN_E"));
                                pin_ring_labels.insert(format!("L_{role}_ISSUED"));
                                pin_ring_labels.insert(done.clone());
                            }
                        }
                        WsRole::Settle { rows, moved, .. } => {
                            if let Some(&id) = self.reg_by_name.get(rows) {
                                self.regs[id as usize].pinned = true;
                            }
                            if let Some(m) = moved
                                && let Some(&id) = self.reg_by_name.get(m)
                            {
                                self.regs[id as usize].pinned = true;
                            }
                        }
                        WsRole::Consumer(_) => {}
                    }
                }
            }
        }
        if !pin_ring_labels.is_empty() {
            // Pin all statements from a transaction-producer/fetch `k_loop` (and its entry init
            // right before `k_loop`) up through the loop's back-edge branch.
            let mut tx_loops: Vec<(BlockId, BlockId)> = Vec::new();
            for ring in rings {
                let Ring::WarpSpecialized(side) = ring else { continue };
                let k_loop = match &side.role {
                    WsRole::Producer { k_loop, arrival: OwnedArrival::Transactions(_), .. } => k_loop,
                    WsRole::Fetch { k_loop, beside: Some(_), .. } => k_loop,
                    _ => continue,
                };
                if let Some(start_b) = self.blocks.iter().position(|b| b.label.as_deref() == Some(k_loop.as_str())) {
                    let end_b = self.blocks[start_b..]
                        .iter()
                        .position(|b| {
                            b.insts.last().is_some_and(|s| {
                                matches!(&s.inst, PtxInst::Bra { target } if target == k_loop)
                            })
                        })
                        .map(|rel| start_b + rel)
                        .unwrap_or(start_b);
                    let init_b = start_b.saturating_sub(1);
                    tx_loops.push((init_b as BlockId, end_b as BlockId));
                }
            }
            for b in &mut self.blocks {
                if b.label.as_ref().is_some_and(|l| pin_ring_labels.contains(l)) {
                    b.pin_label = true;
                }
                if tx_loops.iter().any(|&(lo, hi)| b.id >= lo && b.id <= hi) {
                    b.pin_label = b.label.is_some();
                    for s in &mut b.insts {
                        s.pinned_stmt = true;
                    }
                }
            }
        }

        // Every register referenced by a `pinned_stmt` must also be pinned so coalescing /
        // renaming can never rename one side of a pinned instruction while leaving it untouched.
        for b in &self.blocks {
            for s in &b.insts {
                if s.pinned_stmt {
                    visit_uses(s, &mut |r| self.regs[r as usize].pinned = true);
                    visit_defs(&s.inst, &mut |r, _| self.regs[r as usize].pinned = true);
                }
            }
        }
    }

    /// Allocates a fresh synthetic virtual register of type `ty`.
    pub fn alloc_reg(&mut self, ty: PtxType) -> RegId {
        let prefix = synthetic_prefix(ty);
        let counter = self.synth_counts.entry(prefix).or_insert(0);
        loop {
            let idx = *counter;
            *counter += 1;
            let name = format!("{prefix}{idx}");
            if !self.reg_by_name.contains_key(&name) {
                let id = self.regs.len() as RegId;
                self.reg_by_name.insert(name.clone(), id);
                self.regs.push(RegInfo {
                    name: Reg::from(name.as_str()),
                    ty,
                    origin: RegOrigin::Synthetic { prefix, index: idx },
                    pinned: false,
                    is_smem_desc: false,
                    is_mma_acc: false,
                    is_tma_map: false,
                });
                return id;
            }
        }
    }

    /// Ensures block `bid` has a PTX label name, generating a unique one if needed.
    pub fn ensure_label(&mut self, bid: BlockId) -> String {
        if let Some(ref existing) = self.blocks[bid as usize].label {
            return existing.clone();
        }
        let existing: HashSet<&str> = self
            .blocks
            .iter()
            .filter_map(|b| b.label.as_deref())
            .collect();
        loop {
            let idx = self.next_label_id;
            self.next_label_id += 1;
            let cand = format!("L_OPT_{idx}");
            if !existing.contains(cand.as_str()) {
                self.blocks[bid as usize].label = Some(cand.clone());
                return cand;
            }
        }
    }

    /// Lowers back to a [`PtxKernel`], pruning unused register declarations and eliding redundant
    /// fallthrough jumps while preserving `rings` and `samples`.
    pub fn lower(&self, original: &PtxKernel) -> PtxKernel {
        // Determine which labels are actually referenced by remaining branches (or pinned).
        let mut referenced_labels: HashSet<&str> = HashSet::new();
        for b in &self.blocks {
            if b.pin_label
                && let Some(ref l) = b.label
            {
                referenced_labels.insert(l.as_str());
            }
            for s in &b.insts {
                if let PtxInst::Bra { target } = &s.inst {
                    referenced_labels.insert(target.as_str());
                }
            }
        }

        let mut stmts: Vec<PtxStmt> = Vec::new();
        let mut used_regs = vec![false; self.regs.len()];

        for (b_idx, b) in self.blocks.iter().enumerate() {
            if let Some(ref label) = b.label
                && referenced_labels.contains(label.as_str())
            {
                stmts.push(PtxStmt::Label(label.clone()));
            }
            let next_label = self.blocks.get(b_idx + 1).and_then(|nb| nb.label.as_deref());
            for (s_idx, s) in b.insts.iter().enumerate() {
                // Elide redundant branch to the immediately following block (unless pinned).
                if !s.pinned_stmt
                    && s_idx + 1 == b.insts.len()
                    && let PtxInst::Bra { target } = &s.inst
                    && next_label == Some(target.as_str())
                {
                    continue;
                }
                let guard = s.guard.as_ref().map(|g| {
                    used_regs[g.pred as usize] = true;
                    Guard { pred: self.regs[g.pred as usize].name.clone(), negated: g.negated }
                });
                let inst = s.inst.map_regs(&mut |_, &r| {
                    used_regs[r as usize] = true;
                    self.regs[r as usize].name.clone()
                });
                stmts.push(PtxStmt::Op { guard, inst });
            }
        }

        // Rebuild minimal `reg_decls` containing only referenced registers.
        let mut bank_max: Vec<Option<u32>> = vec![None; self.orig_reg_decls.len()];
        let mut named_used: Vec<Vec<usize>> = vec![Vec::new(); self.orig_reg_decls.len()];
        let mut synth_used: BTreeMap<(&'static str, u32), PtxType> = BTreeMap::new();

        for (id, info) in self.regs.iter().enumerate() {
            if !used_regs[id] {
                continue;
            }
            match info.origin {
                RegOrigin::Bank { decl_idx, index } => {
                    bank_max[decl_idx] = Some(bank_max[decl_idx].map_or(index + 1, |m| m.max(index + 1)));
                }
                RegOrigin::Named { decl_idx, slot } => {
                    named_used[decl_idx].push(slot);
                }
                RegOrigin::Synthetic { prefix, index } => {
                    synth_used.insert((prefix, index), info.ty);
                }
            }
        }

        let mut reg_decls: Vec<PtxRegDecl> = Vec::with_capacity(self.orig_reg_decls.len() + 8);
        for (decl_idx, decl) in self.orig_reg_decls.iter().enumerate() {
            match decl {
                PtxRegDecl::Bank { ty, prefix, .. } => {
                    if let Some(count) = bank_max[decl_idx] {
                        reg_decls.push(PtxRegDecl::Bank { ty: *ty, prefix: prefix.clone(), count });
                    }
                }
                PtxRegDecl::Named { ty, names } => {
                    let slots = &named_used[decl_idx];
                    if !slots.is_empty() {
                        let kept = slots.iter().map(|&s| names[s].clone()).collect();
                        reg_decls.push(PtxRegDecl::Named { ty: *ty, names: kept });
                    }
                }
            }
        }
        // Emit synthetic registers compactly grouped by type as `Named` declarations so we never
        // over-declare dead gaps from intermediate optimization steps.
        let mut synth_by_ty: Vec<(PtxType, Vec<String>)> = Vec::new();
        for ((prefix, index), ty) in synth_used {
            let name = format!("{prefix}{index}");
            if let Some((_, list)) = synth_by_ty.iter_mut().find(|(t, _)| *t == ty) {
                list.push(name);
            } else {
                synth_by_ty.push((ty, vec![name]));
            }
        }
        for (ty, names) in synth_by_ty {
            reg_decls.push(PtxRegDecl::Named { ty, names });
        }

        let mut body = PtxBody::from(stmts).with_rings(original.body.rings());
        body.samples = original.body.samples.clone();
        PtxKernel {
            name: self.name.clone(),
            params: self.params.clone(),
            directives: self.directives.clone(),
            extern_shared_sym: self.extern_shared_sym.clone(),
            reg_decls,
            body,
        }
    }
}

pub const fn synthetic_prefix(ty: PtxType) -> &'static str {
    match ty {
        PtxType::Pred => "%opt_p",
        PtxType::B8 => "%opt_b8_",
        PtxType::U8 => "%opt_u8_",
        PtxType::B16 => "%opt_h",
        PtxType::U16 => "%opt_uh",
        PtxType::F16 => "%opt_f16_",
        PtxType::Bf16 => "%opt_bf16_",
        PtxType::B32 => "%opt_b",
        PtxType::U32 => "%opt_r",
        PtxType::S32 => "%opt_s",
        PtxType::F32 => "%opt_f",
        PtxType::B64 => "%opt_bd",
        PtxType::U64 => "%opt_rd",
        PtxType::S64 => "%opt_sd",
        PtxType::F64 => "%opt_fd",
        PtxType::B128 => "%opt_q",
    }
}

/// Returns the canonical `mov` opcode for a register of type `ty`.
pub const fn mov_op_for(ty: PtxType) -> Option<ScalarOp> {
    match ty {
        PtxType::Pred => Some(ScalarOp::MovPred),
        PtxType::B16 | PtxType::F16 | PtxType::Bf16 => Some(ScalarOp::MovB16),
        PtxType::U16 => Some(ScalarOp::MovU16),
        PtxType::B32 => Some(ScalarOp::MovB32),
        PtxType::U32 => Some(ScalarOp::MovU32),
        PtxType::S32 => Some(ScalarOp::MovS32),
        PtxType::F32 => Some(ScalarOp::MovF32),
        PtxType::B64 | PtxType::F64 => Some(ScalarOp::MovB64),
        PtxType::U64 | PtxType::S64 => Some(ScalarOp::MovU64),
        PtxType::B8 | PtxType::U8 | PtxType::B128 => None,
    }
}

/// Returns the canonical `selp` opcode for a register of type `ty`.
pub const fn selp_op_for(ty: PtxType) -> Option<ScalarOp> {
    match ty {
        PtxType::B16 | PtxType::U16 => Some(ScalarOp::SelpU16),
        PtxType::B32 => Some(ScalarOp::SelpB32),
        PtxType::U32 | PtxType::S32 => Some(ScalarOp::SelpU32),
        PtxType::F32 => Some(ScalarOp::SelpF32),
        PtxType::B64 | PtxType::U64 | PtxType::S64 | PtxType::F64 => Some(ScalarOp::SelpB64),
        _ => None,
    }
}

/// True if `op` is any `mov.*` scalar op.
pub const fn is_mov_op(op: ScalarOp) -> bool {
    matches!(
        op,
        ScalarOp::MovB16
            | ScalarOp::MovB32
            | ScalarOp::MovB64
            | ScalarOp::MovF32
            | ScalarOp::MovPred
            | ScalarOp::MovS32
            | ScalarOp::MovU16
            | ScalarOp::MovU32
            | ScalarOp::MovU64
    )
}

/// True if `inst` is a pure scalar instruction (depends only on its operands, no memory/sync/state).
/// Note: integer `div`/`rem` are pure when evaluated at their original site, but NOT speculatable.
pub const fn is_pure_inst(inst: &PtxInst<RegId>) -> bool {
    matches!(inst, PtxInst::Scalar { .. } | PtxInst::Pack { .. } | PtxInst::Unpack { .. })
}

/// True if `inst` is pure AND guaranteed trap/UB-free so it can be speculatively hoisted.
pub const fn is_speculatable(inst: &PtxInst<RegId>) -> bool {
    match inst {
        PtxInst::Scalar { op, .. } => !matches!(
            op,
            ScalarOp::DivU32
                | ScalarOp::DivS32
                | ScalarOp::DivU64
                | ScalarOp::DivS64
                | ScalarOp::RemU32
                | ScalarOp::RemS32
                | ScalarOp::RemU64
                | ScalarOp::RemS64
        ),
        PtxInst::Pack { .. } | PtxInst::Unpack { .. } => true,
        _ => false,
    }
}

/// True if `op` is a pure `mov` copy between two registers of identical `PtxType`.
pub fn as_same_type_copy(stmt: &OptInst, regs: &[RegInfo]) -> Option<(RegId, RegId)> {
    if stmt.guard.is_some() {
        return None;
    }
    let PtxInst::Scalar { op, dst, srcs } = &stmt.inst else {
        return None;
    };
    if !is_mov_op(*op) {
        return None;
    }
    let [Operand::Reg(src)] = srcs.as_slice() else {
        return None;
    };
    (regs[*dst as usize].ty == regs[*src as usize].ty).then_some((*dst, *src))
}

/// True if `inst` reads memory in any non-param space, or is a sync/collective/atomic/async op.
pub const fn may_write_memory(inst: &PtxInst<RegId>) -> bool {
    !matches!(
        inst,
        PtxInst::Scalar { .. }
            | PtxInst::Pack { .. }
            | PtxInst::Unpack { .. }
            | PtxInst::Load { .. }
            | PtxInst::Bra { .. }
            | PtxInst::Ret
            | PtxInst::NoUnroll
            | PtxInst::MapaCluster { .. }
            | PtxInst::ClcIsCanceled { .. }
            | PtxInst::ClcFirstCtaid { .. }
    )
}

/// True if `inst` is a synchronization, fence, async, collective, or control barrier.
pub const fn is_sync_or_collective(inst: &PtxInst<RegId>) -> bool {
    inst.is_protocol()
        || inst.is_collective()
        || matches!(
            inst,
            PtxInst::AtomSharedAddU32 { .. }
                | PtxInst::AtomGlobalCas { .. }
                | PtxInst::RedGlobal { .. }
                | PtxInst::AtomGlobalAddU32 { .. }
                | PtxInst::LoadAcquireU32 { .. }
                | PtxInst::StoreReleaseU32 { .. }
                | PtxInst::DependencyWait
                | PtxInst::LaunchDependents
                | PtxInst::NoUnroll
        )
}

/// True if `inst` is a non-`.rn` / safe-to-touch float op vs exact `.rn` op.
/// Respects Row 15029 (`accurate=True`): never contract `.rn` mul/add/sub into FMA.
pub const fn is_approx_float_op(op: ScalarOp) -> bool {
    matches!(
        op,
        ScalarOp::DivApproxF32
            | ScalarOp::DivFullF32
            | ScalarOp::RcpF32
            | ScalarOp::RcpFtzF32
            | ScalarOp::RsqrtF32
            | ScalarOp::RsqrtFtzF32
            | ScalarOp::SqrtApproxF32
            | ScalarOp::Ex2F32
            | ScalarOp::Ex2FtzF32
            | ScalarOp::Lg2F32
            | ScalarOp::Lg2FtzF32
            | ScalarOp::TanhF32
    )
}

/// Visits every register defined or updated by `inst`.
pub fn visit_defs(inst: &PtxInst<RegId>, f: &mut impl FnMut(RegId, bool)) {
    inst.map_regs(&mut |access, &r| {
        match access {
            Access::Def => f(r, false),
            Access::Update => f(r, true),
            Access::Use => {}
        }
        r
    });
}

/// Visits every register read by `stmt` (including guard predicate and `Access::Update` operands).
pub fn visit_uses(stmt: &OptInst, f: &mut impl FnMut(RegId)) {
    if let Some(ref g) = stmt.guard {
        f(g.pred);
    }
    stmt.inst.map_regs(&mut |access, &r| {
        if matches!(access, Access::Use | Access::Update) {
            f(r);
        }
        r
    });
}

/// Returns all registers defined or updated by `inst`.
pub fn defs_of(inst: &PtxInst<RegId>) -> Vec<RegId> {
    let mut out = Vec::new();
    visit_defs(inst, &mut |r, _| {
        if !out.contains(&r) {
            out.push(r);
        }
    });
    out
}

/// Returns all registers read by `stmt` (guard + uses + updates).
pub fn uses_of(stmt: &OptInst) -> Vec<RegId> {
    let mut out = Vec::new();
    visit_uses(stmt, &mut |r| {
        if !out.contains(&r) {
            out.push(r);
        }
    });
    out
}

/// Rewrites every register USE (and guard) in `stmt` via `f`, leaving pure `Def`s unchanged.
/// Note: `Access::Update` operands (WGMMA accumulators) are NOT rewritten by use-only rewrites.
pub fn rewrite_uses(stmt: &mut OptInst, f: &mut impl FnMut(RegId) -> RegId) -> bool {
    let mut changed = false;
    if let Some(ref mut g) = stmt.guard {
        let nr = f(g.pred);
        if nr != g.pred {
            g.pred = nr;
            changed = true;
        }
    }
    let new_inst = stmt.inst.map_regs(&mut |access, &r| {
        if matches!(access, Access::Use) {
            let nr = f(r);
            if nr != r {
                changed = true;
            }
            nr
        } else {
            r
        }
    });
    if changed {
        stmt.inst = new_inst;
    }
    changed
}

/// Rewrites ALL register references (defs, uses, updates, guard) in `stmt` via `f`.
pub fn rewrite_all_regs(stmt: &mut OptInst, f: &mut impl FnMut(RegId) -> RegId) -> bool {
    let mut changed = false;
    if let Some(ref mut g) = stmt.guard {
        let nr = f(g.pred);
        if nr != g.pred {
            g.pred = nr;
            changed = true;
        }
    }
    let new_inst = stmt.inst.map_regs(&mut |_, &r| {
        let nr = f(r);
        if nr != r {
            changed = true;
        }
        nr
    });
    if changed {
        stmt.inst = new_inst;
    }
    changed
}

/// Returns mutable reference to the primary memory address of a plain load/store/async/tmem op.
pub fn mem_addr_mut(inst: &mut PtxInst<RegId>) -> Option<&mut Addr<RegId>> {
    match inst {
        PtxInst::Load { addr, .. }
        | PtxInst::Store { addr, .. }
        | PtxInst::LdMatrix { addr, .. }
        | PtxInst::StMatrix { addr, .. }
        | PtxInst::AtomSharedAddU32 { addr, .. }
        | PtxInst::AtomGlobalCas { addr, .. }
        | PtxInst::RedGlobal { addr, .. }
        | PtxInst::AtomGlobalAddU32 { addr, .. }
        | PtxInst::LoadAcquireU32 { addr, .. }
        | PtxInst::StoreReleaseU32 { addr, .. }
        | PtxInst::Tcgen05Ld { addr, .. }
        | PtxInst::Tcgen05St { addr, .. } => Some(addr),
        _ => None,
    }
}

/// Returns the primary memory address and space of a plain load/store.
pub fn plain_mem_info(inst: &PtxInst<RegId>) -> Option<(bool, Space, PtxType, usize, &Addr<RegId>)> {
    match inst {
        PtxInst::Load { space, ty, dst, addr } => Some((true, *space, *ty, dst.len(), addr)),
        PtxInst::Store { space, ty, addr, src } => Some((false, *space, *ty, src.len(), addr)),
        _ => None,
    }
}

/// Unified MMA accumulator / descriptor query across Ampere/Ada/`sm_120a` (`MmaSync`),
/// Hopper (`WgmmaMma`), and Blackwell (`Tcgen05Mma`).
pub fn mma_accum_regs(inst: &PtxInst<RegId>) -> Vec<RegId> {
    match inst {
        PtxInst::MmaSync { d, c, .. } => {
            let mut v = d.clone();
            for &r in c {
                if !v.contains(&r) {
                    v.push(r);
                }
            }
            v
        }
        PtxInst::WgmmaMma { acc, .. } => acc.clone(),
        PtxInst::Tcgen05Mma { dst, idesc, .. } => {
            let mut v = vec![*idesc];
            if let Operand::Reg(r) = dst.base {
                v.push(r);
            }
            v
        }
        _ => Vec::new(),
    }
}

/// Formats an integer immediate `bits` cleanly for scalar op `op` (respecting `.f32`/`.f64` hex).
pub fn imm_for_type(ty: PtxType, bits: u64) -> Imm {
    match ty {
        PtxType::F32 => Imm::F32(bits as u32),
        PtxType::F64 => Imm::F64(bits),
        PtxType::S32 => {
            let v = bits as u32 as i32;
            if v < 0 { Imm::Neg(i64::from(v)) } else { Imm::Dec(v as u64) }
        }
        PtxType::S64 => {
            let v = bits as i64;
            if v < 0 { Imm::Neg(v) } else { Imm::Dec(bits) }
        }
        PtxType::B32 | PtxType::U32 => Imm::Dec(bits & 0xFFFF_FFFF),
        PtxType::B16 | PtxType::U16 | PtxType::F16 | PtxType::Bf16 => Imm::Dec(bits & 0xFFFF),
        PtxType::B8 | PtxType::U8 => Imm::Dec(bits & 0xFF),
        _ => Imm::Dec(bits),
    }
}

/// Exact constant folding over [`ScalarOp`] delegating to the formally verified `semantics` module.
/// Returns `None` for hardware-approx ops, integer division/remainder by zero, or non-foldable ops.
pub fn eval_const_scalar(op: ScalarOp, args: &[u64]) -> Option<u64> {
    use ScalarOp as S;
    let a = *args.first()?;
    let b = args.get(1).copied().unwrap_or(0);
    let c = args.get(2).copied().unwrap_or(0);
    let out = match op {
        S::MovPred => semantics::low(1, a),
        S::MovB16 | S::MovU16 => semantics::low(16, a),
        S::MovB32 | S::MovU32 | S::MovS32 | S::MovF32 => semantics::low(32, a),
        S::MovB64 | S::MovU64 => a,

        S::AddU32 => semantics::int_add(32, a, b),
        S::AddU64 => semantics::int_add(64, a, b),
        S::SubU32 => semantics::int_sub(32, a, b),
        S::SubU64 => semantics::int_sub(64, a, b),
        S::MulLoU32 => semantics::mul_lo(32, a, b),
        S::MulLoU64 => semantics::mul_lo(64, a, b),
        S::MulHiU64 => semantics::mul_hi(64, a, b),
        S::MulWideU32 => semantics::mul_wide(a, b),
        S::MadLoU32 => semantics::mad_lo(32, a, b, c),
        S::MadLoU64 => semantics::mad_lo(64, a, b, c),
        S::MadWideU32 => semantics::int_add(64, semantics::mul_wide(a, b), c),
        S::NegS32 => semantics::int_neg(32, a),
        S::NegS64 => semantics::int_neg(64, a),
        S::AbsS32 => semantics::int_abs(32, a),
        S::AbsS64 => semantics::int_abs(64, a),

        S::DivU32 if (b as u32) != 0 => semantics::int_div(false, 32, a, b),
        S::DivS32 if (b as u32) != 0 && !(a as u32 == 0x8000_0000 && b as u32 == u32::MAX) => {
            semantics::int_div(true, 32, a, b)
        }
        S::DivU64 if b != 0 => semantics::int_div(false, 64, a, b),
        S::DivS64 if b != 0 && !(a == (1u64 << 63) && b == u64::MAX) => {
            semantics::int_div(true, 64, a, b)
        }
        S::RemU32 if (b as u32) != 0 => semantics::int_rem(false, 32, a, b),
        S::RemS32 if (b as u32) != 0 && !(a as u32 == 0x8000_0000 && b as u32 == u32::MAX) => {
            semantics::int_rem(true, 32, a, b)
        }
        S::RemU64 if b != 0 => semantics::int_rem(false, 64, a, b),
        S::RemS64 if b != 0 && !(a == (1u64 << 63) && b == u64::MAX) => {
            semantics::int_rem(true, 64, a, b)
        }

        S::MinU32 => semantics::int_min_max(false, false, 32, a, b),
        S::MaxU32 => semantics::int_min_max(false, true, 32, a, b),
        S::MinS32 => semantics::int_min_max(true, false, 32, a, b),
        S::MaxS32 => semantics::int_min_max(true, true, 32, a, b),
        S::MinU64 => semantics::int_min_max(false, false, 64, a, b),
        S::MaxU64 => semantics::int_min_max(false, true, 64, a, b),
        S::MinS64 => semantics::int_min_max(true, false, 64, a, b),
        S::MaxS64 => semantics::int_min_max(true, true, 64, a, b),

        S::AndB32 => semantics::low(32, a & b),
        S::AndB64 => a & b,
        S::AndPred => semantics::low(1, a & b),
        S::OrB32 => semantics::low(32, a | b),
        S::OrB64 => a | b,
        S::OrPred => semantics::low(1, a | b),
        S::XorB32 => semantics::low(32, a ^ b),
        S::XorB64 => a ^ b,
        S::XorPred => semantics::low(1, a ^ b),
        S::NotB32 => semantics::not(32, a),
        S::NotB64 => semantics::not(64, a),
        S::NotPred => semantics::not(1, a),

        S::ShlB32 => semantics::shl(32, a, b),
        S::ShlB64 => semantics::shl(64, a, b),
        S::ShrU32 => semantics::shr(false, 32, a, b),
        S::ShrU64 => semantics::shr(false, 64, a, b),
        S::ShrS32 => semantics::shr(true, 32, a, b),
        S::ShrS64 => semantics::shr(true, 64, a, b),
        S::ShfRB32 => semantics::funnel(a, b, c),
        S::PrmtB32 => semantics::prmt(a, b, c),
        S::ClzB32 => semantics::clz(32, a),
        S::ClzB64 => semantics::clz(64, a),
        S::PopcB32 => semantics::popc(32, a),
        S::PopcB64 => semantics::popc(64, a),

        S::CvtU16U32 => semantics::low(16, a),
        S::CvtU32U16 => semantics::low(16, a),
        S::CvtU32U64 | S::CvtS32U32 | S::CvtU32S32 => semantics::low(32, a),
        S::CvtU64U32 => semantics::low(32, a),
        S::CvtS64S32 => semantics::extended(32, a),

        S::SelpU16 => semantics::low(16, semantics::select((c & 1) != 0, a, b)),
        S::SelpB32 | S::SelpU32 | S::SelpF32 => {
            semantics::low(32, semantics::select((c & 1) != 0, a, b))
        }
        S::SelpB64 => semantics::select((c & 1) != 0, a, b),

        // Exact IEEE-754 scalar float folding (never approximate ops).
        S::AddF32 => semantics::add(semantics::F32, Rounding::Nearest, a, b),
        S::SubF32 => semantics::sub(semantics::F32, Rounding::Nearest, a, b),
        S::MulF32 | S::MulRnF32 => semantics::mul(semantics::F32, Rounding::Nearest, a, b),
        S::FmaF32 => semantics::fma(semantics::F32, Rounding::Nearest, a, b, c),
        S::DivF32 => semantics::div(semantics::F32, Rounding::Nearest, a, b),
        S::SqrtF32 => semantics::sqrt(semantics::F32, Rounding::Nearest, a),
        S::AbsF32 => semantics::abs(semantics::F32, a),
        S::NegF32 => semantics::neg(semantics::F32, a),
        S::MinF32 => semantics::min_max(semantics::F32, false, false, a, b),
        S::MaxF32 => semantics::min_max(semantics::F32, true, false, a, b),
        S::MinNanF32 => semantics::min_max(semantics::F32, false, true, a, b),
        S::MaxNanF32 => semantics::min_max(semantics::F32, true, true, a, b),

        S::AddF64 => semantics::add(semantics::F64, Rounding::Nearest, a, b),
        S::SubF64 => semantics::sub(semantics::F64, Rounding::Nearest, a, b),
        S::MulF64 => semantics::mul(semantics::F64, Rounding::Nearest, a, b),
        S::FmaF64 => semantics::fma(semantics::F64, Rounding::Nearest, a, b, c),
        S::DivF64 => semantics::div(semantics::F64, Rounding::Nearest, a, b),
        S::SqrtF64 => semantics::sqrt(semantics::F64, Rounding::Nearest, a),
        S::AbsF64 => semantics::abs(semantics::F64, a),
        S::NegF64 => semantics::neg(semantics::F64, a),

        S::CvtF32U32 => semantics::int_to_float(semantics::F32, Rounding::Nearest, false, 32, a),
        S::CvtF32S32 => semantics::int_to_float(semantics::F32, Rounding::Nearest, true, 32, a),
        S::CvtF32U64 => semantics::int_to_float(semantics::F32, Rounding::Nearest, false, 64, a),
        S::CvtF32S64 => semantics::int_to_float(semantics::F32, Rounding::Nearest, true, 64, a),
        S::CvtF64U32 => semantics::int_to_float(semantics::F64, Rounding::Nearest, false, 32, a),
        S::CvtF64S32 => semantics::int_to_float(semantics::F64, Rounding::Nearest, true, 32, a),
        S::CvtF64U64 => semantics::int_to_float(semantics::F64, Rounding::Nearest, false, 64, a),
        S::CvtF64S64 => semantics::int_to_float(semantics::F64, Rounding::Nearest, true, 64, a),
        S::CvtF32Bf16 => semantics::convert(semantics::BF16, semantics::F32, Rounding::Nearest, false, a),
        S::CvtF32F16 => semantics::convert(semantics::F16, semantics::F32, Rounding::Nearest, false, a),
        S::CvtBf16F32 => semantics::convert(semantics::F32, semantics::BF16, Rounding::Nearest, false, a),
        S::CvtF16F32 => semantics::convert(semantics::F32, semantics::F16, Rounding::Nearest, false, a),
        S::CvtF64F32 => semantics::convert(semantics::F32, semantics::F64, Rounding::Nearest, false, a),
        S::CvtF32F64 => semantics::convert(semantics::F64, semantics::F32, Rounding::Nearest, false, a),

        // All comparison ops handled generically through `ScalarOp::typing()`.
        other => {
            let typing = other.typing();
            let cmp = typing.compare?;
            let input_ty = *typing.inputs.first()?;
            let res = match (input_ty.basic, cmp) {
                (Basic::Unsigned, Compare::Ordered(c)) => {
                    semantics::int_compare(c, false, input_ty.bits, a, b)
                }
                (Basic::Signed, Compare::Ordered(c)) => {
                    semantics::int_compare(c, true, input_ty.bits, a, b)
                }
                (Basic::Float, Compare::Ordered(c)) => {
                    let fmt = if input_ty.bits == 64 { semantics::F64 } else { semantics::F32 };
                    semantics::compare(fmt, c, false, a, b)
                }
                (Basic::Float, Compare::Unordered(c)) => {
                    let fmt = if input_ty.bits == 64 { semantics::F64 } else { semantics::F32 };
                    semantics::compare(fmt, c, true, a, b)
                }
                (Basic::Float, Compare::NotNumbers) => {
                    let fmt = if input_ty.bits == 64 { semantics::F64 } else { semantics::F32 };
                    fmt.is_nan(a) || fmt.is_nan(b)
                }
                _ => return None,
            };
            u64::from(res)
        }
    };
    Some(out)
}

/// Returns the integer `setp` opcode for `(cmp, signed, bits64)`, or `None` if not in `ScalarOp`.
pub const fn int_setp_op(cmp: Comparison, signed: bool, bits64: bool) -> Option<ScalarOp> {
    use Comparison::*;
    use ScalarOp as S;
    Some(match (cmp, signed, bits64) {
        (Eq, false, false) => S::SetpEqU32,
        (Eq, true, false) => S::SetpEqS32,
        (Eq, _, true) => S::SetpEqU64,
        (Ne, _, false) => S::SetpNeU32,
        (Ne, _, true) => S::SetpNeU64,
        (Lt, false, false) => S::SetpLtU32,
        (Lt, true, false) => S::SetpLtS32,
        (Lt, false, true) => S::SetpLtU64,
        (Lt, true, true) => S::SetpLtS64,
        (Le, false, false) => S::SetpLeU32,
        (Le, true, false) => S::SetpLeS32,
        (Le, false, true) => S::SetpLeU64,
        (Le, true, true) => S::SetpLeS64,
        (Gt, false, false) => S::SetpGtU32,
        (Gt, true, false) => S::SetpGtS32,
        (Gt, false, true) => S::SetpGtU64,
        (Gt, true, true) => S::SetpGtS64,
        (Ge, false, false) => S::SetpGeU32,
        (Ge, true, false) => S::SetpGeS32,
        (Ge, false, true) => S::SetpGeU64,
        (Ge, true, true) => S::SetpGeS64,
    })
}

/// True if `op` is a commutative binary `ScalarOp`.
pub const fn is_commutative_binary(op: ScalarOp) -> bool {
    matches!(
        op,
        ScalarOp::AddU32
            | ScalarOp::AddU64
            | ScalarOp::MulLoU32
            | ScalarOp::MulLoU64
            | ScalarOp::MulHiU64
            | ScalarOp::MulWideU32
            | ScalarOp::AndB32
            | ScalarOp::AndB64
            | ScalarOp::AndPred
            | ScalarOp::OrB32
            | ScalarOp::OrB64
            | ScalarOp::OrPred
            | ScalarOp::XorB32
            | ScalarOp::XorB64
            | ScalarOp::XorPred
            | ScalarOp::MinU32
            | ScalarOp::MaxU32
            | ScalarOp::MinS32
            | ScalarOp::MaxS32
            | ScalarOp::MinU64
            | ScalarOp::MaxU64
            | ScalarOp::MinS64
            | ScalarOp::MaxS64
            | ScalarOp::SetpEqU32
            | ScalarOp::SetpEqS32
            | ScalarOp::SetpEqU64
            | ScalarOp::SetpNeU32
            | ScalarOp::SetpNeU64
            | ScalarOp::AddF32
            | ScalarOp::AddF64
            | ScalarOp::MulF32
            | ScalarOp::MulRnF32
            | ScalarOp::MulF64
    )
}

/// Returns the static upper bound on `SpecialReg` derived from `directives` and `OptTarget`.
pub fn special_reg_bounds(
    reg: SpecialReg,
    directives: &KernelDirectives,
    target: OptTarget,
) -> (u64, u64) {
    match reg {
        SpecialReg::LaneId => (0, 31),
        SpecialReg::Tid(axis) => {
            let i = axis.index();
            let bound = directives
                .reqntid
                .or(directives.maxntid)
                .map(|d| d[i])
                .unwrap_or_else(|| if i == 2 { 64 } else { target.max_threads_per_block });
            (0, u64::from(bound.saturating_sub(1)))
        }
        SpecialReg::Ntid(axis) => {
            let i = axis.index();
            if let Some(req) = directives.reqntid {
                let v = u64::from(req[i]);
                (v, v)
            } else {
                let hi = directives
                    .maxntid
                    .map(|d| d[i])
                    .unwrap_or_else(|| if i == 2 { 64 } else { target.max_threads_per_block });
                (1, u64::from(hi.max(1)))
            }
        }
        SpecialReg::ClusterCtaRank => {
            let max_ctas = directives
                .reqnctapercluster
                .map(|d| d[0].saturating_mul(d[1]).saturating_mul(d[2]))
                .unwrap_or(target.hw_cluster_ctas);
            (0, u64::from(max_ctas.saturating_sub(1)))
        }
        SpecialReg::Ctaid(_) => (0, u64::from(u32::MAX)),
        SpecialReg::Nctaid(_) => (1, u64::from(u32::MAX)),
    }
}
