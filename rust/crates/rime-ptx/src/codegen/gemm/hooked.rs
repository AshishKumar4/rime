//! A GEMM's element programs (`codegen::hooks`) as its kernels take them (`#![forbid(unsafe_code)]`): an
//! epilogue's at each element of the output, its first output the element the kernel stores, every further
//! one stored here; an operand's (`Read`) at each element of A or B as threads stage it, its one output the
//! element the product multiplies. A program's side operands lie among the kernel's arguments and an
//! epilogue's further outputs among its results, each a formal buffer over the extents its elements span,
//! their addresses loaded once.

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalParamRole, ScalarParamRule, dtype_bit,
    mma_dtype_mask,
};
use crate::codegen::gemm::epilogue::{emit_accumulated, emit_epilogue_elem_f32, emit_gated_pair_f32};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmReads,
    GemmScaleMode, RawOperand,
};
use crate::codegen::hooks::emit::{
    KEPT, Run, SUM, Site, col_vector_sides, defect, emit_load_col_side_vec, emit_store,
    emit_stored_address, emit_where, emit_where_preloaded, held_over, register,
};
use crate::codegen::hooks::{Axis, Binary, Coordinate, Dtype, Extent, Index, Kind, Node, Program, Value};
use crate::codegen::ir::{MmaDType, PtxParam, PtxParamKind, PtxType};
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::tma::BufferDType;

/// The product MMA type a read program's one output is, which an operand read through it is multiplied as.
pub fn multiplied_as(program: &Program) -> Option<MmaDType> {
    match program.outputs().first().map(|output| output.dtype) {
        Some(Dtype::Bf16) => Some(MmaDType::Bf16),
        Some(Dtype::F16) => Some(MmaDType::F16),
        Some(Dtype::F32) => Some(MmaDType::Tf32),
        Some(Dtype::F8E4M3) => Some(MmaDType::F8E4M3),
        Some(Dtype::F8E5M2) => Some(MmaDType::F8E5M2),
        Some(Dtype::F8E8M0 | Dtype::Pred | Dtype::U8 | Dtype::U32) | None => None,
    }
}

/// Infers [`GemmOutputDType`] when `output_dtype` is omitted, matching Stage 4's own result
/// contract for scalar (`own_results == 1`) and block-quantized `(codes, scales)` (`own_results == 2`)
/// outputs, including U8-coded MXFP8 and packed NVFP4 with gated width halving.
pub fn infer_output_dtype(
    primary: BufferDType,
    primary_dims: &[u64],
    own_results: usize,
    logical_n: u32,
    epilogue: GemmEpilogue,
) -> Option<GemmOutputDType> {
    match (primary, own_results) {
        (BufferDType::F32, 1) => Some(GemmOutputDType::F32),
        (BufferDType::Bf16, 1) => Some(GemmOutputDType::Bf16),
        (BufferDType::F16, 1) => Some(GemmOutputDType::F16),
        (BufferDType::F8E4M3Fn, 1) => Some(GemmOutputDType::F8E4M3),
        (BufferDType::F8E4M3Fn, 2) => Some(GemmOutputDType::MxFp8),
        (BufferDType::U8, 2) if primary_dims.len() == 2 => {
            let post_n = if epilogue.is_gated_packed() {
                if !logical_n.is_multiple_of(2) {
                    return None;
                }
                u64::from(logical_n / 2)
            } else {
                u64::from(logical_n)
            };
            let code_cols = primary_dims[1];
            if code_cols == post_n {
                Some(GemmOutputDType::MxFp8)
            } else if code_cols.checked_mul(2) == Some(post_n) {
                Some(GemmOutputDType::NvFp4)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A kernel's parameters and formal buffers as its builder lays them, which `Hooked::declare` extends.
pub struct Declared<'a> {
    pub params: &'a mut Vec<PtxParam>,
    pub param_roles: &'a mut Vec<FormalParamRole>,
    pub scalar_rules: &'a mut Vec<ScalarParamRule>,
    pub arg_specs: &'a mut Vec<FormalBufferSpec>,
    pub ret_specs: &'a mut Vec<FormalBufferSpec>,
}

/// Where a GEMM's extents lie among its own buffers: its output's rows and columns (`hooks::Extent`), its
/// groups' count as a constraint (a grouped product's, `offsets[G + 1]`'s; `AnyPos` for a dense one).
#[derive(Debug, Clone, Copy)]
pub struct Extents {
    pub rows: Extent,
    pub cols: Extent,
    pub groups: DimConstraint,
}

/// The registers a GEMM epilogue holds at an element: its row and column, the row its outputs lie at
/// (`stored`: the row itself, or where a grouped call scatters it, `GroupedCall::scatter`), its group's where
/// grouped, and the extents the program's sides are laid over (`.u32` registers or immediates).
#[derive(Debug, Clone, Copy)]
pub struct Element<'a> {
    pub row: &'a str,
    pub col: &'a str,
    pub stored: &'a str,
    pub group: Option<&'a str>,
    pub rows: &'a str,
    pub cols: &'a str,
}

/// Which of a GEMM's element programs one is: the output's, A's or B's. It names the parameters and the
/// registers that hold its sides' addresses, so that a kernel runs all three.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Epilogue,
    A,
    B,
}

impl Role {
    /// Its sides' parameters' and registers' prefixes.
    const fn sides(self) -> (&'static str, &'static str) {
        match self {
            Self::Epilogue => ("p_hook_s", "%hks"),
            Self::A => ("p_hook_a", "%hka"),
            Self::B => ("p_hook_b", "%hkb"),
        }
    }
}

/// An epilogue's further outputs' parameters' and registers' prefixes.
const OUTPUT: (&str, &str) = ("p_hook_o", "%hko");

/// Where a kernel that stores a row of a thread's elements at once keeps an element's further outputs: the
/// element's column among the row's `width`, each output's row stored after it (`Hooked::store_kept`) as the
/// kernel stores its own, so their stores coalesce as the output's do. Such a kernel walks a row's columns in
/// order, a thread a row, each row of `width` starting at a multiple of `width` of its output tile: an output
/// summed over runs of a row's columns sums each run in that order (`summed`).
#[derive(Debug, Clone, Copy)]
pub struct Kept {
    pub column: u32,
    pub width: u32,
}

/// The type a kernel's row store writes a further output of `dtype` as, where it writes one: a mask and an
/// E5M2 output are stored at each element.
const fn row_stored(dtype: Dtype) -> Option<GemmOutputDType> {
    match dtype {
        Dtype::F32 => Some(GemmOutputDType::F32),
        Dtype::Bf16 => Some(GemmOutputDType::Bf16),
        Dtype::F16 => Some(GemmOutputDType::F16),
        Dtype::F8E4M3 => Some(GemmOutputDType::F8E4M3),
        Dtype::F8E5M2 | Dtype::F8E8M0 | Dtype::Pred | Dtype::U8 | Dtype::U32 => None,
    }
}

/// One stream of a packed operand's codes (`Packing`): codes of `bits` bits, `32 / bits` a word, in blocks of
/// `words` words, word `w` of a block holding its code `c` at depth `words * c + w` of the block; the stream's
/// blocks of a group are consecutive from word `offset` of the group's on. One word a block (`words = 1`) is
/// the plain packing, each word's codes consecutive depths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Plane {
    pub bits: u8,
    pub words: u16,
    pub offset: u16,
}

impl Plane {
    /// Depths a block of the stream holds.
    pub const fn block(self) -> u32 {
        self.words as u32 * (32 / self.bits as u32)
    }
}

/// How an operand's codes lie packed in 32-bit words: each `group` depths of a row in `words` words, which hold
/// each of its streams' blocks of the group (`Plane`). A depth's code in each stream is a lane of its program,
/// an unsigned value (`hooks::Kind::U32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Packing {
    pub group: u32,
    pub words: u32,
    pub planes: [Option<Plane>; 2],
}

impl Packing {
    /// `dst` (a `.u32`), the bytes of a packed row the depths in `depth` start at or span: their whole groups'
    /// words, the depths divided by the group first so that no product of K overflows. The one statement of a
    /// packed row's strides and first bytes every kernel's copies read.
    pub(crate) fn emit_bytes_of(&self, body: &mut Vec<String>, depth: &str, dst: &str) {
        body.push(format!("div.u32 {dst}, {depth}, {};", self.group));
        body.push(format!("mul.lo.u32 {dst}, {dst}, {};", 4 * self.words));
    }

    /// Its streams, in their lanes' order.
    pub fn planes(&self) -> impl Iterator<Item = Plane> + '_ {
        self.planes.iter().flatten().copied()
    }

    /// Constructs a validated packing from 1 or 2 planes, returning `None` if the planes do not tile `group`/`words`.
    pub fn from_planes(group: u32, words: u32, planes: &[Plane]) -> Option<Self> {
        let p0 = *planes.first()?;
        let p1 = match planes.len() {
            1 => None,
            2 => Some(planes[1]),
            _ => return None,
        };
        let packing = Self { group, words, planes: [Some(p0), p1] };
        packing.is_valid().then_some(packing)
    }

    /// Parses canonical wire text `g{group} w{words} p{bits}.{words}.{offset}[ p...]` into a validated `Packing`.
    pub fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split(' ');
        let group = fields.next()?.strip_prefix('g')?.parse().ok()?;
        let words = fields.next()?.strip_prefix('w')?.parse().ok()?;
        let mut planes = [None, None];
        for (at, field) in fields.enumerate() {
            let mut parts = field.strip_prefix('p')?.split('.');
            let plane = Plane {
                bits: parts.next()?.parse().ok()?,
                words: parts.next()?.parse().ok()?,
                offset: parts.next()?.parse().ok()?,
            };
            *planes.get_mut(at)? = Some(plane);
            if parts.next().is_some() {
                return None;
            }
        }
        let packing = Self { group, words, planes };
        packing.is_valid().then_some(packing)
    }

    /// Formats this packing in canonical wire text (`g{group} w{words} p{bits}.{words}.{offset}...`).
    pub fn format(&self) -> String {
        let mut out = format!("g{} w{}", self.group, self.words);
        for plane in self.planes() {
            out.push_str(&format!(" p{}.{}.{}", plane.bits, plane.words, plane.offset));
        }
        out
    }

    /// Whether this packing has at least one plane and its planes tile `group` within `words` without overlap.
    pub fn is_valid(&self) -> bool {
        self.group > 0 && self.words > 0 && self.planes[0].is_some() && self.tiles()
    }

    /// Whether each stream's blocks tile its groups within the group's words: a group whole blocks of each
    /// (bits dividing 32), each stream's blocks within the words, apart from every other's.
    fn tiles(&self) -> bool {
        // Each stream's words of a group, `[first, end)`.
        let spans: Vec<Option<(u32, u32)>> = self
            .planes()
            .map(|plane| {
                let whole = (1..=32).contains(&plane.bits) && 32_u32.is_multiple_of(u32::from(plane.bits)) && plane.words > 0;
                let blocks = (whole && self.group.is_multiple_of(plane.block())).then(|| self.group / plane.block())?;
                let first = u32::from(plane.offset);
                let end = first.checked_add(blocks.checked_mul(u32::from(plane.words))?)?;
                (end <= self.words).then_some((first, end))
            })
            .collect();
        let apart = match spans.as_slice() {
            [Some(_)] => true,
            [Some((a, b)), Some((c, d))] => b <= c || d <= a,
            _ => false,
        };
        self.planes[0].is_some() && apart
    }
}

/// How an operand read through a program lies in global memory: as elements of a type, each a lane of FP32
/// widened from it, or packed (`Packing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stored {
    Elements(MmaDType),
    Packed(Packing),
}

impl Stored {
    /// How the plan keeps it in a stage's raw slot.
    pub const fn raw(self) -> RawOperand {
        match self {
            Stored::Elements(dtype) => RawOperand::Elements(dtype),
            Stored::Packed(packing) => RawOperand::Packed { group: packing.group, words: packing.words },
        }
    }

    /// The buffer types it lies as: its elements', or 32-bit words.
    pub const fn buffer_mask(self) -> u16 {
        match self {
            Stored::Elements(dtype) => mma_dtype_mask(dtype),
            Stored::Packed(_) => dtype_bit(BufferDType::U32),
        }
    }

    /// The extent its rows span along K as it lies, from K's (dimension `dim` of argument `arg`): K itself, or
    /// its groups' words; none where a packing's counts exceed what the ABI states.
    pub fn depth_rule(self, arg: u8, dim: u8) -> Option<DimConstraint> {
        match self {
            Stored::Elements(_) => Some(DimConstraint::EqArgDim { arg, dim }),
            Stored::Packed(packing) => Some(DimConstraint::MulDivArgDim {
                arg,
                dim,
                mul: u16::try_from(packing.words).ok()?,
                div: u16::try_from(packing.group).ok()?,
            }),
        }
    }
}

/// An operand a GEMM reads through an element program: how it lies in global memory, and the program, whose
/// lanes are each element widened to FP32 (or its codes, packed) and whose one output is the element the product
/// multiplies, of the product's type. Threads stage the operand (`gemm::staging`), running it on each element;
/// one past K is zero, whatever the program makes of it.
#[derive(Debug, Clone, Copy)]
pub struct Read<'a> {
    pub stored: Stored,
    pub program: &'a Program,
}

/// What a GEMM runs beyond its product: a program at each element of its output, and at each element of A and
/// of B as threads stage them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hooks<'a> {
    pub epilogue: Option<&'a Program>,
    pub a: Option<Read<'a>>,
    pub b: Option<Read<'a>>,
}

impl<'a> Hooks<'a> {
    /// Whether no epilogue or operand hook program is attached.
    pub const fn is_empty(&self) -> bool {
        self.epilogue.is_none() && self.a.is_none() && self.b.is_none()
    }

    /// How the operands it reads through programs lie, which the plan stages them from.
    pub fn reads(&self) -> GemmReads {
        GemmReads {
            a: self.a.map(|read| read.stored.raw()),
            b: self.b.map(|read| read.stored.raw()),
        }
    }

    pub fn epilogue(&self) -> Option<Hooked<'a>> {
        self.epilogue
            .map(|program| Hooked::of(program, Role::Epilogue))
    }

    /// Whether the epilogue program writes any further output directly to global memory inside
    /// the per-element column loop (row-summed runs or non-row-stored types like masks/E5M2).
    pub fn epilogue_has_inline_stores(&self) -> bool {
        self.epilogue().is_some_and(|h| h.has_inline_stores())
    }

    /// Its programs' identity in a kernel's name: their canonical texts' digest (`Program::canonical`).
    pub fn tag(&self) -> String {
        let texts = [
            self.epilogue.map(Program::canonical),
            self.a
                .map(|read| format!("{:?}:{}", read.stored, read.program.canonical())),
            self.b
                .map(|read| format!("{:?}:{}", read.stored, read.program.canonical())),
        ];
        if texts.iter().all(Option::is_none) {
            return String::new();
        }
        let text = texts.map(Option::unwrap_or_default).join("|");
        format!("_hk{}", &blake3::hash(text.as_bytes()).to_hex()[..12])
    }

    /// Each program's sides' addresses, and an epilogue's further outputs', loaded once where the kernel loads
    /// its own.
    pub fn loads(&self, body: &mut Vec<String>) {
        let reads = [(self.a, Role::A), (self.b, Role::B)];
        let operands = reads
            .into_iter()
            .filter_map(|(read, role)| read.map(|read| Hooked::of(read.program, role)));
        for hooked in self.epilogue().into_iter().chain(operands) {
            hooked.loads(body);
        }
    }

    /// Whether a kernel runs its operands' programs, B laid as the plan stages it: every family's,
    /// the tensor-core families' through their staging (`gemm::staging`), an `mma.sync` kernel's through its
    /// fragments made from its copy (`staging::emit_read_fragment`), each staging B as it lies (`b_staged_as_it_lies`:
    /// K-minor, or N-minor where the tensor cores read its type so), not transposed into its stage.
    pub fn read_on(&self, b_staged_as_it_lies: bool) -> Result<(), GemmPlanError> {
        if b_staged_as_it_lies || self.b.is_none() {
            Ok(())
        } else {
            Err(GemmPlanError::ProgramUnfit)
        }
    }

    /// Whether the kernel takes its programs on a target of `facts` at the sites the product `req` names: an
    /// element's group read where the kernel is grouped alone (a grouped GEMM, or a GEMV over routed experts),
    /// FP8 made where the target converts to it, and each fitting the product (`Hooked::fits`, `Read::fits`). An
    /// epilogue program states its own roundings (its `Round` nodes): a request that also rounds a gated pair
    /// before its activation (`round_pre_act`) names an activation the program has none of, and is declined.
    pub fn admitted(
        &self,
        req: GemmPlanRequest,
        round_pre_act: bool,
        facts: NvidiaTargetFacts,
    ) -> Result<(), GemmPlanError> {
        if round_pre_act && self.epilogue.is_some() {
            return Err(GemmPlanError::ProgramUnfit);
        }
        let grouped = match req.kind {
            GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => true,
            GemmKernelKind::SplitKGemv => req.groups > 1 || req.gather_mode == GemmGatherMode::GatheredRows,
            _ => false,
        };
        let programs = self.epilogue.into_iter().chain([self.a, self.b].into_iter().flatten().map(|read| read.program));
        for program in programs {
            if (program.reads_group() && !grouped) || (program.makes_fp8() && !facts.supports_fp8) {
                return Err(GemmPlanError::ProgramUnfit);
            }
        }
        // An output summed over runs of a row's columns is a product's epilogue's, whose kernels walk its rows
        // (`sums_on`).
        if self.epilogue.is_some_and(Program::sums_rows)
            && !matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
        {
            return Err(GemmPlanError::ProgramUnfit);
        }
        // A packed operand's rows hold K's whole groups, a row's bytes within the kernels' 32-bit row offsets.
        let packed_rows_fit = |read: Read<'_>| match read.stored {
            Stored::Packed(packing) => {
                packing.group != 0 && req.k.is_multiple_of(packing.group) && read.stored.raw().row_bytes(req.k).is_some()
            }
            Stored::Elements(_) => true,
        };
        if ![self.a, self.b].into_iter().flatten().all(packed_rows_fit) {
            return Err(GemmPlanError::ProgramUnfit);
        }
        self.fits(req).map_err(|_| GemmPlanError::ProgramUnfit)
    }

    /// The K a kernel reading an operand that lies packed is launched at: the planned one (`Fixed`), whose whole
    /// groups and row bytes `admitted` checked, so that no launch replays it at a K whose packed rows were not.
    pub fn packed_depth(&self, req: GemmPlanRequest) -> Option<DimConstraint> {
        [self.a, self.b]
            .into_iter()
            .flatten()
            .any(|read| matches!(read.stored, Stored::Packed(_)))
            .then_some(DimConstraint::Fixed(req.k.into()))
    }

    /// Whether the operands it reads lie as `b_kn` says B does: a packed B's words run along K, each row one of
    /// N's (`Packing`).
    pub fn lies(&self, b_kn: bool) -> Result<(), GemmPlanError> {
        match (self.a, self.b) {
            // A's rows are the product's own, never packed.
            (Some(Read { stored: Stored::Packed(_), .. }), _) => Err(GemmPlanError::ProgramUnfit),
            (_, Some(Read { stored: Stored::Packed(_), .. })) if b_kn => Err(GemmPlanError::ProgramUnfit),
            _ => Ok(()),
        }
    }

    /// Whether the kernel `plan` lays out stores the epilogue's outputs summed over runs of a row's columns
    /// (`hooks::Output::summed`): a kernel walking each row's columns in order, a thread a row (Blackwell's
    /// tcgen05 epilogue, `Kept`; Hopper's and the mma.sync kernels' fragments hold a row's columns across a
    /// quad's threads, whose runs none of them sums yet), whose per-thread output column width (halved by
    /// gated pairs and halved again under Blackwell Layout B where warps 0..1 and 2..3 split columns)
    /// holds whole runs, so no run's columns lie in two CTAs or two warps.
    pub fn sums_on(
        &self,
        family: NvidiaIsaFamily,
        plan: &super::plan::GemmLaunchPlan,
        req: GemmPlanRequest,
    ) -> Result<(), GemmPlanError> {
        let Some(program) = self.epilogue.filter(|program| program.sums_rows()) else {
            return Ok(());
        };
        let cta_group = if plan.uses_cta_group_2 { 2 } else { 1 };
        let layout_b = super::plan::blackwell_is_layout_b(family, plan.tile_m, cta_group);
        let out_tile_n = if req.epilogue.is_gated_packed() { plan.tile_n / 2 } else { plan.tile_n };
        let tile = if layout_b { out_tile_n / 2 } else { out_tile_n };
        let whole_runs = tile > 0
            && program
                .outputs()
                .iter()
                .filter_map(|output| output.summed)
                .all(|span| tile.is_multiple_of(u32::from(span)));
        if family != NvidiaIsaFamily::BlackwellTcgen05Tmem || !whole_runs {
            return Err(GemmPlanError::ProgramUnfit);
        }
        Ok(())
    }

    /// Whether its programs fit the product `req` names (`Hooked::fits`, `Read::fits`).
    pub fn fits(&self, req: GemmPlanRequest) -> Result<(), String> {
        if let Some(hooked) = self.epilogue() {
            hooked.fits(req)?;
        }
        for read in [self.a, self.b].into_iter().flatten() {
            read.fits(req)?;
        }
        Ok(())
    }
}

/// The hooks type an operand element of `dtype` is.
pub(crate) const fn element_type(dtype: MmaDType) -> Option<Dtype> {
    match dtype {
        MmaDType::Bf16 => Some(Dtype::Bf16),
        MmaDType::F16 => Some(Dtype::F16),
        MmaDType::Tf32 => Some(Dtype::F32),
        MmaDType::F8E4M3 => Some(Dtype::F8E4M3),
        MmaDType::F8E5M2 => Some(Dtype::F8E5M2),
        _ => None,
    }
}

impl Read<'_> {
    /// `dst` (a `.u32`), the bytes of a row of the depths in `k` as the operand lies: its elements', or its groups'
    /// words. The stride between a grouped B's matrices is its rows' (a bank's too), whatever type the product
    /// multiplies.
    pub(crate) fn emit_row_bytes(&self, body: &mut Vec<String>, k: &str, dst: &str) {
        match self.stored {
            Stored::Elements(dtype) => {
                let bytes = dtype.checked_tile_bytes(1).unwrap_or(1);
                body.push(format!("mul.lo.u32 {dst}, {k}, {bytes};"));
            }
            // Whole groups first: K is a whole number of them (`Stored::depth_rule`).
            Stored::Packed(packing) => packing.emit_bytes_of(body, k, dst),
        }
    }

    /// Whether the read fits the product `req` names: an operand that lies as a whole element type, each
    /// element a lane of FP32, or packed whole groups of its depths (`Packing`), each stream's code an unsigned
    /// lane; a program of those lanes and one output of the product's type, on a product its own elements
    /// scale none of.
    pub fn fits(&self, req: GemmPlanRequest) -> Result<(), String> {
        let made = self
            .program
            .outputs()
            .iter()
            .map(|output| output.dtype)
            .collect::<Vec<_>>();
        let kept = element_type(req.dtype);
        let lanes: Vec<Kind> = match self.stored {
            Stored::Elements(dtype) if element_type(dtype).is_some() => vec![Kind::F32],
            Stored::Packed(packing) if packing.tiles() && req.k.is_multiple_of(packing.group) => {
                packing.planes().map(|_| Kind::U32).collect()
            }
            stored => {
                return Err(format!(
                    "a GEMM operand read through a program lies as {stored:?} over K {}: neither a whole element type \
                     nor whole groups of packed streams within their words",
                    req.k,
                ));
            }
        };
        let read: Vec<Kind> = (0..self.program.lanes()).map(|lane| self.program.lane_kind(lane)).collect();
        if kept.is_none() || read != lanes || made != [kept.unwrap_or(Dtype::F32)] {
            return Err(format!(
                "a GEMM operand's program reads {read:?} and makes {made:?}; its operand hands it {lanes:?} and \
                 its product multiplies one {:?}",
                req.dtype,
            ));
        }
        if req.scale_mode != GemmScaleMode::None {
            return Err(format!(
                "a GEMM operand's program makes the elements a {:?} product scales by blocks it would also make",
                req.scale_mode,
            ));
        }
        Ok(())
    }
}

/// A GEMM's element program, in the role its kernel runs it in.
#[derive(Debug, Clone, Copy)]
pub struct Hooked<'a> {
    pub program: &'a Program,
    pub role: Role,
}

/// Structured match for a pure single-output elementwise residual add `term(Lane(0)) + Side(0)`
/// where `Side(0)` is an `[rows, cols]` buffer of `side_dtype` (`F32`/`Bf16`/`F16`) and the output
/// has `out_dtype` (`F32`/`Bf16`/`F16`), allowing optional pre-scale rounding, scalar constant
/// scale, and pre-add rounding (covering `ResidualAdd`, mixed-dtype `_add_base`, Stage-5 fused
/// `base + gemm`, and LoRA `base + scale * (low @ B)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PureResidualAdd {
    pub side_dtype: Dtype,
    pub round_lane_before_scale: Option<Dtype>,
    pub lane_scale_bits: Option<u32>,
    pub round_term_before_add: Option<Dtype>,
}

impl<'a> Hooked<'a> {
    pub fn of(program: &'a Program, role: Role) -> Self {
        Self { program, role }
    }

    /// The program's sides as the kernel's next arguments (`p_hook_s{i}`, `p_hook_a{i}`, `p_hook_b{i}` by
    /// role) and an epilogue's outputs past the first as its next results (`p_hook_o{j}`), each over `extents`
    /// (`Program::side_specs`; an output the product's shape, of its own type, a summed one `[ceil(cols /
    /// span), rows]` FP32): none where a side's or a summed output's runs are ones the ABI states no divisor
    /// for.
    pub fn declare(&self, declared: &mut Declared<'_>, extents: Extents) -> Result<(), GemmPlanError> {
        let (param, _) = self.role.sides();
        let specs = self
            .program
            .side_specs(extents.rows, extents.cols, extents.groups)
            .ok_or(GemmPlanError::ProgramUnfit)?;
        for (side, spec) in specs.into_iter().enumerate() {
            declared.params.push(PtxParam {
                name: format!("{param}{side}"),
                kind: PtxParamKind::Scalar(PtxType::U64),
            });
            declared
                .param_roles
                .push(FormalParamRole::DeviceArg(declared.arg_specs.len() as u8));
            declared.arg_specs.push(spec);
            declared.scalar_rules.push(ScalarParamRule::Any);
        }
        let (rows, cols) = (extents.rows, extents.cols);
        for (output, made) in self.program.outputs().iter().enumerate().skip(1) {
            declared.params.push(PtxParam {
                name: format!("{}{output}", OUTPUT.0),
                kind: PtxParamKind::Scalar(PtxType::U64),
            });
            declared
                .param_roles
                .push(FormalParamRole::DeviceRet(declared.ret_specs.len() as u8));
            let mut dims = [DimConstraint::AnyPos; 5];
            match made.summed {
                Some(span) => {
                    dims[0] = cols.runs(span).ok_or(GemmPlanError::ProgramUnfit)?;
                    dims[1] = rows.whole();
                }
                None => {
                    dims[0] = rows.whole();
                    dims[1] = cols.whole();
                }
            }
            declared.ret_specs.push(FormalBufferSpec {
                dtype_mask: dtype_bit(made.dtype.buffer()),
                rank: Some(2),
                dims,
                same_dtype_as_arg: None,
            });
            declared.scalar_rules.push(ScalarParamRule::Any);
        }
        Ok(())
    }

    /// Declares an epilogue hook's sides and further outputs and records optional 1:1 element
    /// in-place alias rules whenever `ret[0]` is a raw `DeviceRet(0)` pointer and `!scatter`.
    pub fn declare_epilogue(
        &self,
        declared: &mut Declared<'_>,
        extents: Extents,
        allowed_aliases: &mut Vec<AliasRule>,
        scatter: bool,
    ) -> Result<(), GemmPlanError> {
        let side_arg_start = declared.arg_specs.len() as u8;
        self.declare(declared, extents)?;
        allowed_aliases.extend(self.element_aliases(
            side_arg_start,
            declared.param_roles,
            declared.arg_specs,
            declared.ret_specs,
            scatter,
        ));
        Ok(())
    }

    /// Optional in-place alias rules (`ret[0]` onto epilogue `side[s]`) for sides whose elements
    /// map 1:1 to `ret[0]` with identical rank, dimensions, and dtype.
    ///
    /// Safe whenever each element is stored at its own coordinates (`!scatter`) and `ret[0]` is a
    /// direct raw `DeviceRet(0)` store of output 0 (excluding `TmaOutput(0)`, which XLA's single-slot
    /// `KernelArguments` cannot bind simultaneously as a descriptor and a raw `DeviceArg` pointer).
    pub fn element_aliases(
        &self,
        side_arg_start: u8,
        param_roles: &[FormalParamRole],
        arg_specs: &[FormalBufferSpec],
        ret_specs: &[FormalBufferSpec],
        scatter: bool,
    ) -> Vec<AliasRule> {
        if self.role != Role::Epilogue
            || scatter
            || !param_roles.contains(&FormalParamRole::DeviceRet(0))
        {
            return Vec::new();
        }
        let Some(ret0) = ret_specs.first() else {
            return Vec::new();
        };
        let Some(out0) = self.program.outputs().first() else {
            return Vec::new();
        };
        if out0.summed.is_some() || ret0.dtype_mask != dtype_bit(out0.dtype.buffer()) {
            return Vec::new();
        }
        let expected_index = match ret0.rank {
            Some(2) => Index::ELEMENT,
            Some(3) => Index { group: true, row: Axis::EACH, col: Axis::EACH },
            _ => return Vec::new(),
        };
        self.program
            .sides()
            .iter()
            .enumerate()
            .filter_map(|(s, side)| {
                let arg_index = side_arg_start.checked_add(u8::try_from(s).ok()?)?;
                let spec = arg_specs.get(usize::from(arg_index))?;
                (side.index == expected_index
                    && side.dtype == out0.dtype
                    && spec.rank == ret0.rank
                    && spec.dims == ret0.dims
                    && spec.dtype_mask == ret0.dtype_mask)
                    .then_some(AliasRule { arg_index, ret_index: 0, required: false })
            })
            .collect()
    }

    /// Whether the program fits the product `req` names, as the kernel hands it its lanes and stores its first
    /// output: one lane, or a gated pair's two (the request's fused epilogue then `Plain` or naming that pair
    /// alone), its first output the kernel's own type (FP32 where the kernel quantizes it to blocks).
    pub fn fits(&self, req: GemmPlanRequest) -> Result<(), String> {
        let gated = req.epilogue.is_gated_packed();
        let lanes = if gated { 2 } else { 1 };
        let kept = match req.output_dtype {
            GemmOutputDType::F32 | GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => Dtype::F32,
            GemmOutputDType::Bf16 => Dtype::Bf16,
            GemmOutputDType::F16 => Dtype::F16,
            GemmOutputDType::F8E4M3 => Dtype::F8E4M3,
        };
        let first = self.program.outputs().first().map(|output| output.dtype);
        if self.program.lanes() != lanes || !(gated || req.epilogue == GemmEpilogue::Plain) {
            return Err(format!(
                "a GEMM's element program reads {} lanes beside its {:?} epilogue, which hands it {lanes}",
                self.program.lanes(),
                req.epilogue,
            ));
        }
        if first != Some(kept) {
            return Err(format!(
                "a GEMM's element program's first output is {first:?}, its kernel's {:?} keeps {kept:?}",
                req.output_dtype,
            ));
        }
        Ok(())
    }

    /// Each side's and further output's address, loaded once where the kernel loads its own.
    pub fn loads(&self, body: &mut Vec<String>) {
        let (param, register) = self.role.sides();
        for side in 0..self.program.sides().len() {
            body.push(format!("ld.param.u64 {register}{side}, [{param}{side}];"));
            body.push(format!(
                "cvta.to.global.u64 {register}{side}, {register}{side};"
            ));
        }
        let (param, register) = OUTPUT;
        for output in 1..self.program.outputs().len() {
            body.push(format!(
                "ld.param.u64 {register}{output}, [{param}{output}];"
            ));
            body.push(format!(
                "cvta.to.global.u64 {register}{output}, {register}{output};"
            ));
        }
    }

    /// The program at `element`, its lanes the accumulators `lanes` (one, or a gated pair's two): every
    /// output past the first stored at the element (rows `element.cols` apart), the first's FP32 register
    /// returned for the kernel's own store. A program the element cannot run is the kernel's defect.
    pub fn element(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
    ) -> String {
        self.element_kept(body, lanes, element, accurate, None)
    }

    /// `element`, its further outputs a row store writes kept at `kept` where the kernel stores rows
    /// (`store_kept`), the rest stored at the element.
    pub fn element_kept(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
        kept: Option<Kept>,
    ) -> String {
        self.made(body, lanes, element, accurate, kept, |_| true)
    }

    /// Which of the program's nodes take one value at every element of `run` (`emit::held_over`).
    pub fn held(&self, run: Run) -> Vec<bool> {
        held_over(self.program, run)
    }

    /// The nodes `held` names (`Hooked::held`) at `element`, its run's first, run once: their registers keep
    /// them for `element_held` at each element of the run.
    pub fn hold(&self, body: &mut Vec<String>, lanes: &[&str], element: Element<'_>, accurate: bool, held: &[bool]) {
        let made = self.at_site(lanes, element, accurate, |site| emit_where(body, self.program, site, |at| held[at]));
        if let Err(error) = made {
            defect(body, &error.to_string());
        }
    }

    /// `element` at an element of a run whose held nodes `hold` ran: the rest of the program, reading theirs.
    pub fn element_held(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
        held: &[bool],
    ) -> String {
        self.made(body, lanes, element, accurate, None, |at| !held[at])
    }

    /// Contiguous column-aligned `Node::Side` operands eligible for 128-bit `v4` loads over `length` columns.
    pub fn col_vector_sides(&self, length: u32) -> Vec<(u8, u32)> {
        col_vector_sides(self.program, length)
    }

    /// Load each side at the start of its next hardware vector.
    /// `element` names the current column, before tail clamping.
    pub fn load_col_vector_sides(
        &self,
        body: &mut Vec<String>,
        element: Element<'_>,
        vec_sides: &[(u8, u32)],
        index: u32,
        tag: &str,
    ) {
        if vec_sides.is_empty() { return; }
        self.at_site(&[], element, false, |site| {
            for &(side, base_slot) in vec_sides {
                let length = 16 / self.program.sides()[usize::from(side)].dtype.bytes();
                if index.is_multiple_of(length) {
                    let tag = format!("{tag}_{index}");
                    emit_load_col_side_vec(body, self.program, site, side, length, base_slot, &tag);
                }
            }
        });
    }

    /// `element` at index `elem_idx` of a run whose `held` nodes ran via `hold` and whose `vec_sides` were
    /// preloaded via `load_col_vector_sides`.
    #[allow(clippy::too_many_arguments)]
    pub fn element_held_preloaded(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
        held: &[bool],
        vec_sides: &[(u8, u32)],
        elem_idx: u32,
        kept: Option<Kept>,
    ) -> String {
        self.made_preloaded(body, lanes, element, accurate, kept, |at| !held[at], vec_sides, elem_idx)
    }

    /// The columns a thread walking whole runs of every summed output takes at once (the least common multiple
    /// of their spans), where the program sums any: a site whose threads stride a row's columns walks such
    /// segments in order instead (`summed`).
    pub fn summed_segment(&self) -> Option<u32> {
        self.program
            .outputs()
            .iter()
            .filter_map(|output| output.summed.map(u32::from))
            .reduce(|segment, span| segment / gcd(segment, span) * span)
    }

    /// The register `value`'s node writes (`emit::register`).
    pub fn register(&self, value: Value) -> String {
        register(self.program, value)
    }

    /// `then` at the site of `element`: its lanes `lanes` and the program's sides at their registers.
    fn at_site<T>(&self, lanes: &[&str], element: Element<'_>, accurate: bool, then: impl FnOnce(&Site<'_>) -> T) -> T {
        let (_, register) = self.role.sides();
        let sides: Vec<String> = (0..self.program.sides().len()).map(|side| format!("{register}{side}")).collect();
        let sides: Vec<&str> = sides.iter().map(String::as_str).collect();
        then(&Site {
            lanes,
            row: element.row,
            col: element.col,
            group: element.group,
            rows: element.rows,
            cols: element.cols,
            sides: &sides,
            accurate,
        })
    }

    /// The program's nodes `wanted` names at `element`, every output past the first stored or kept
    /// (`element_kept`), the first's register returned.
    fn made(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
        kept: Option<Kept>,
        wanted: impl Fn(usize) -> bool,
    ) -> String {
        self.made_preloaded(body, lanes, element, accurate, kept, wanted, &[], 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn made_preloaded(
        &self,
        body: &mut Vec<String>,
        lanes: &[&str],
        element: Element<'_>,
        accurate: bool,
        kept: Option<Kept>,
        wanted: impl Fn(usize) -> bool,
        preloaded: &[(u8, u32)],
        elem_idx: u32,
    ) -> String {
        let made = self.at_site(lanes, element, accurate, |site| {
            emit_where_preloaded(body, self.program, site, wanted, preloaded, elem_idx)
        });
        let outputs = match made {
            Ok(outputs) => outputs,
            Err(error) => {
                defect(body, &error.to_string());
                return lanes
                    .first()
                    .map_or_else(String::new, |lane| (*lane).to_string());
            }
        };
        for (output, made) in self.program.outputs().iter().enumerate().skip(1) {
            let base = format!("{}{output}", OUTPUT.1);
            match (made.summed, kept, row_stored(made.dtype)) {
                (Some(span), _, _) => summed(body, output, u32::from(span), &outputs[output], &base, element, kept),
                (None, Some(kept), Some(_)) => body.push(format!(
                    "mov.f32 {KEPT}{}, {};",
                    kept_index(output, kept.width, kept.column),
                    outputs[output]
                )),
                (None, _, _) => store(body, &outputs[output], made.dtype, &base, element),
            }
        }
        outputs[0].clone()
    }

    /// Whether `program` is a pure single-output elementwise residual add `term(Lane(0)) + Side(0)`
    /// (with optional `Round(F32/Bf16/F16)` and scalar constant scale on `Lane(0)`), reading one
    /// `[rows, cols]` side buffer of `F32`/`Bf16`/`F16` and storing `out_dtype` (`F32`/`Bf16`/`F16`).
    /// Shared across `ring.rs`, `persistent.rs`, and `cost.rs`.
    pub fn pure_residual_add_program(
        program: &Program,
        out_dtype: GemmOutputDType,
    ) -> Option<PureResidualAdd> {
        let want = match out_dtype {
            GemmOutputDType::F32 => Dtype::F32,
            GemmOutputDType::Bf16 => Dtype::Bf16,
            GemmOutputDType::F16 => Dtype::F16,
            _ => return None,
        };
        if program.lanes() != 1 || program.sides().len() != 1 || program.outputs().len() != 1 {
            return None;
        }
        let side = program.sides()[0];
        let out = program.outputs()[0];
        if side.index != Index::ELEMENT
            || !matches!(side.dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16)
            || out.summed.is_some()
            || out.dtype != want
        {
            return None;
        }
        let nodes = program.nodes();
        let mut root = out.value;
        if let Node::Round(dt, inner) = nodes[root.index()] {
            if dt != want {
                return None;
            }
            root = inner;
        }
        let Node::Binary(Binary::Add, a, b) = nodes[root.index()] else {
            return None;
        };
        let is_side0 = |v: Value| match nodes[v.index()] {
            Node::Side(0) => true,
            Node::Round(dt, inner) if dt == side.dtype || dt == Dtype::F32 => {
                matches!(nodes[inner.index()], Node::Side(0))
            }
            _ => false,
        };
        let lane_term = if is_side0(a) {
            b
        } else if is_side0(b) {
            a
        } else {
            return None;
        };
        let mut cur = lane_term;
        let mut round_term_before_add = None;
        if let Node::Round(dt, inner) = nodes[cur.index()] {
            if !matches!(dt, Dtype::F32 | Dtype::Bf16 | Dtype::F16) {
                return None;
            }
            round_term_before_add = Some(dt);
            cur = inner;
        }
        let mut lane_scale_bits = None;
        if let Node::Binary(Binary::Mul, x, y) = nodes[cur.index()] {
            match (nodes[x.index()], nodes[y.index()]) {
                (Node::Constant(bits), _) => {
                    lane_scale_bits = Some(bits);
                    cur = y;
                }
                (_, Node::Constant(bits)) => {
                    lane_scale_bits = Some(bits);
                    cur = x;
                }
                _ => return None,
            }
        }
        let mut round_lane_before_scale = None;
        if let Node::Round(dt, inner) = nodes[cur.index()] {
            if !matches!(dt, Dtype::F32 | Dtype::Bf16 | Dtype::F16) {
                return None;
            }
            round_lane_before_scale = Some(dt);
            cur = inner;
        }
        if !matches!(nodes[cur.index()], Node::Lane(0)) {
            return None;
        }
        Some(PureResidualAdd {
            side_dtype: side.dtype,
            round_lane_before_scale,
            lane_scale_bits,
            round_term_before_add,
        })
    }

    /// Whether `program` is a pure elementwise residual add (`pure_residual_add_program`).
    pub fn is_pure_residual_add_program(program: &Program, out_dtype: GemmOutputDType) -> bool {
        Self::pure_residual_add_program(program, out_dtype).is_some()
    }

    /// The underlying elementwise program.
    pub const fn program(&self) -> &'a Program {
        self.program
    }

    /// Whether this epilogue program is a pure elementwise residual add (`is_pure_residual_add_program`).
    pub fn is_pure_residual_add(&self, out_dtype: GemmOutputDType) -> bool {
        Self::is_pure_residual_add_program(self.program, out_dtype)
    }

    /// Whether any further output of this epilogue stores directly to global memory inside the
    /// per-element column loop (row-summed runs or non-row-stored types like masks/E5M2) rather
    /// than being buffered in kept registers and written after the main store.
    pub fn has_inline_stores(&self) -> bool {
        self.program
            .outputs()
            .iter()
            .skip(1)
            .any(|o| o.summed.is_some() || row_stored(o.dtype).is_none())
    }

    /// Whether this epilogue program performs pure register ALU (zero side memory loads) and
    /// routes all extra outputs into kept registers (no inline global stores or row sums).
    /// Such hooks need no per-element bounds branch because `store_kept` and the main store
    /// guard all global memory writes.
    pub fn is_pure_kept(&self) -> bool {
        self.program.sides().is_empty() && !self.has_inline_stores()
    }

    /// Whether this epilogue program writes only its single primary output with zero side memory
    /// loads and zero extra outputs (no global memory access inside `element`).
    pub fn is_pure_single_output(&self) -> bool {
        self.program.sides().is_empty() && self.program.outputs().len() == 1
    }

    /// Whether this epilogue program references element row or column coordinates (`Coordinate` or
    /// `Index` for `Row`/`Col`), requiring per-element `(row, col)` setup.
    pub fn reads_row_or_col(&self) -> bool {
        self.program.nodes().iter().any(|node| {
            matches!(
                node,
                Node::Coordinate(Coordinate::Row | Coordinate::Col)
                    | Node::Index(Coordinate::Row | Coordinate::Col)
            )
        })
    }

    /// Each further output kept over a row of `width` columns (`element_kept`), stored by `stores`, the
    /// kernel's own row store, given the row's registers, the type it writes and the output's address.
    pub fn store_kept(
        &self,
        body: &mut Vec<String>,
        width: u32,
        mut stores: impl FnMut(&mut Vec<String>, &[String], GemmOutputDType, &str),
    ) {
        for (output, made) in self.program.outputs().iter().enumerate().skip(1) {
            if let (None, Some(dtype)) = (made.summed, row_stored(made.dtype)) {
                let row: Vec<String> = (0..width)
                    .map(|column| format!("{KEPT}{}", kept_index(output, width, column)))
                    .collect();
                stores(body, &row, dtype, &format!("{}{output}", OUTPUT.1));
            }
        }
    }

}

/// The kept register of further output `output` (from 1) at `column` of a row of `width`.
const fn kept_index(output: usize, width: u32, column: u32) -> u32 {
    (output as u32 - 1) * width + column
}

/// `value` stored as `dtype` at `element`'s place in a `[rows, cols]` buffer at `base`.
fn store(body: &mut Vec<String>, value: &str, dtype: Dtype, base: &str, element: Element<'_>) {
    emit_stored_address(body, dtype, base, element.stored, element.col, element.cols);
    emit_store(body, value, dtype, "%hkd0");
}

/// `value`, output `output` at `element`, added to its run's sum (`SUM`): runs of `span` of a row's columns,
/// the run's sum stored in FP32 at `[col / span, row]` of the `[ceil(cols / span), rows]` buffer at `base`
/// at its last column inside the output (the run's or the output's last), a column past the output adding
/// nothing. The thread walks each run's columns in order, a row of them kept at `kept` where the kernel keeps
/// rows (`Kept`), else whole runs (`Hooked::summed_segment`): a run's first and last columns are known as the
/// kernel is built where its rows hold whole runs (`width % span == 0`) or its runs whole rows (`span % width
/// == 0`), else found at each column; each sum adds the run's values in column order, the same order every
/// launch.
fn summed(
    body: &mut Vec<String>,
    output: usize,
    span: u32,
    value: &str,
    base: &str,
    element: Element<'_>,
    kept: Option<Kept>,
) {
    let (sum, col, cols) = (format!("{SUM}{output}"), element.col, element.cols);
    // Whether this column starts and ends its run: `Some` where the kernel's layout says so, `None` where its
    // column says so at run time.
    let (starts, ends) = match kept {
        Some(Kept { column, width }) if width.is_multiple_of(span) => {
            (Some(column % span == 0), Some(column % span == span - 1))
        }
        Some(Kept { column, width }) if span.is_multiple_of(width) => {
            ((column != 0).then_some(false), (column + 1 != width).then_some(false))
        }
        _ => (None, None),
    };
    body.push(format!("setp.lt.u32 %hkq0, {col}, {cols};"));
    match starts {
        Some(true) => body.push(format!("mov.f32 {sum}, 0f00000000;")),
        Some(false) => {}
        None => {
            emit_run_place(body, "%hkr0", col, span);
            body.push("setp.eq.u32 %hkq1, %hkr0, 0;".into());
            body.push(format!("@%hkq1 mov.f32 {sum}, 0f00000000;"));
        }
    }
    body.push(format!("@%hkq0 add.f32 {sum}, {sum}, {value};"));
    // Whether the column is its run's last inside the output (`%hkq1`, or the bounds' own where the layout
    // says it is).
    let stores = match ends {
        Some(true) => "%hkq0",
        Some(false) => {
            body.push(format!("add.u32 %hkr1, {col}, 1;"));
            body.push(format!("setp.eq.u32 %hkq1, %hkr1, {cols};"));
            body.push("and.pred %hkq1, %hkq1, %hkq0;".into());
            "%hkq1"
        }
        None => {
            body.push(format!("add.u32 %hkr1, {col}, 1;"));
            emit_run_place(body, "%hkr0", "%hkr1", span);
            body.push("setp.eq.u32 %hkq1, %hkr0, 0;".into());
            body.push(format!("setp.eq.u32 %hkq2, %hkr1, {cols};"));
            body.push("or.pred %hkq1, %hkq1, %hkq2;".into());
            body.push("and.pred %hkq1, %hkq1, %hkq0;".into());
            "%hkq1"
        }
    };
    if span.is_power_of_two() {
        body.push(format!("@{stores} shr.u32 %hkr0, {col}, {};", span.trailing_zeros()));
    } else {
        body.push(format!("@{stores} div.u32 %hkr0, {col}, {span};"));
    }
    body.push(format!("@{stores} mul.wide.u32 %hkd1, %hkr0, {};", element.rows));
    body.push(format!("@{stores} cvt.u64.u32 %hkd2, {};", element.stored));
    body.push(format!("@{stores} add.u64 %hkd1, %hkd1, %hkd2;"));
    body.push(format!("@{stores} shl.b64 %hkd1, %hkd1, 2;"));
    body.push(format!("@{stores} add.u64 %hkd1, %hkd1, {base};"));
    body.push(format!("@{stores} st.global.f32 [%hkd1], {sum};"));
}

const fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `col`'s place in its run of `span` columns (`col % span`) into `dst`.
fn emit_run_place(body: &mut Vec<String>, dst: &str, col: &str, span: u32) {
    if span.is_power_of_two() {
        body.push(format!("and.b32 {dst}, {col}, {};", span - 1));
    } else {
        body.push(format!("rem.u32 {dst}, {col}, {span};"));
    }
}

/// One element of a GEMM's epilogue: the element program where the call gives one (`hook`, its lanes the
/// accumulator or a gated pair's two, then the element's initial accumulator where accumulating; its further
/// outputs kept where the kernel stores rows, `Kept`), else the fused epilogue the request names; the FP32
/// register the kernel stores.
#[allow(clippy::too_many_arguments)]
pub fn epilogue_element(
    body: &mut Vec<String>,
    req: GemmPlanRequest,
    round_pre_act: bool,
    hook: Option<&Hooked<'_>>,
    lanes: &[&str],
    element: Element<'_>,
    kept: Option<Kept>,
    bias_ptr: Option<&str>,
    res_ptr: Option<&str>,
    acc_in_ptr: Option<&str>,
) -> String {
    match (hook, lanes) {
        (Some(hooked), _) => {
            let out = hooked.element_kept(body, lanes, element, req.accurate, kept);
            if let Some(acc_in) = acc_in_ptr {
                emit_accumulated(body, &out, req.output_dtype, acc_in, element.stored, element.col, element.cols);
            }
            out
        }
        (None, [gate, up]) => {
            emit_gated_pair_f32(
                body,
                req.epilogue,
                req.output_dtype,
                gate,
                up,
                "%f_ep_tmp",
                round_pre_act,
                req.accurate,
            );
            "%f_ep_tmp".into()
        }
        (None, _) => {
            // Its sides at the product's row, the output it accumulates into at the row it lies at.
            let reg = lanes.first().copied().unwrap_or("%f_ep_tmp");
            emit_epilogue_elem_f32(
                body,
                reg,
                req.epilogue,
                req.output_dtype,
                req.accurate,
                bias_ptr,
                res_ptr,
                None,
                element.row,
                element.col,
                element.cols,
            );
            if let Some(acc_in) = acc_in_ptr {
                emit_accumulated(body, reg, req.output_dtype, acc_in, element.stored, element.col, element.cols);
            }
            reg.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Packing, Plane};

    #[test]
    fn packing_parse_and_from_planes_enforce_validity_at_boundary() {
        let nvfp4 = Packing::parse("g16 w2 p4.1.0").expect("valid nvfp4 packing");
        assert_eq!(nvfp4.format(), "g16 w2 p4.1.0");
        assert_eq!(
            Packing::from_planes(16, 2, &[Plane { bits: 4, words: 1, offset: 0 }]),
            Some(nvfp4)
        );
        assert!(Packing::parse("g16 w2 p3.1.0").is_none(), "non-divisor bit width must be rejected");
        assert!(Packing::parse("g16 w2").is_none(), "zero-plane packing must be rejected");
        assert!(Packing::from_planes(16, 2, &[]).is_none());
    }
}
