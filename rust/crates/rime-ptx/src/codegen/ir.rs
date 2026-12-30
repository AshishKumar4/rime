//! Structured PTX IR for Rime's All-NVIDIA direct PTX compiler (`rime-ptx`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`). Models PTX modules, kernels, parameter ABIs
//! (including by-value `.param .align 64 .b8 [128]` `CUtensorMap` descriptors), typed virtual
//! registers, explicit SM/PTX ISA headers, and typed bodies (`inst`) across ALL NVIDIA GPU
//! generations (`sm_80`/`sm_86`/`sm_89`, `sm_90a`, `sm_100a`/`sm_103a`, `sm_120a`).

use std::fmt::Write as _;

use rime_facts::TargetSm;

use crate::codegen::inst::{Operand, PtxBody, PtxInst, PtxStmt, Space};
use crate::codegen::pipeline::Defect;
use crate::codegen::ratchet::Emitter;

/// Derives a concise, human-readable, PTX-valid kernel entry symbol (`<prefix>_<hash12>`) from a
/// short descriptive prefix (e.g. `rime_gemm_bf16`, `rime_rows_rmsnorm_fwd_bf16`) and the full
/// canonical specialization key, preserving 48-bit BLAKE3 uniqueness across all kernel variants
/// without multi-flag symbol soup.
pub fn kernel_symbol(prefix: &str, specialization_key: &str) -> String {
    let digest = blake3::hash(specialization_key.as_bytes());
    let b = digest.as_bytes();
    format!(
        "{prefix}_{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5]
    )
}

/// Derives a PTX-valid entry symbol (`{prefix}_{12_hex}`, or `{prefix}_{12_hex}_cutlass` on
/// Blackwell when `use_cutlass_scheduler` selects ptxas's alternative SASS scheduler on verified
/// zero-spill regimes while preserving `starts_with(prefix)`).
pub fn kernel_symbol_for(
    prefix: &str,
    specialization_key: &str,
    target_sm: TargetSm,
    use_cutlass_scheduler: bool,
) -> String {
    let base = kernel_symbol(prefix, specialization_key);
    if use_cutlass_scheduler
        && matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a)
    {
        format!("{base}_cutlass")
    } else {
        base
    }
}

/// PTX scalar storage type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtxType {
    Pred,
    B8,
    B16,
    B32,
    B64,
    B128,
    U8,
    U16,
    U32,
    U64,
    S32,
    S64,
    F16,
    Bf16,
    F32,
    F64,
}

impl PtxType {
    pub const fn as_ptx(self) -> &'static str {
        match self {
            Self::Pred => ".pred",
            Self::B8 => ".b8",
            Self::B16 => ".b16",
            Self::B32 => ".b32",
            Self::B64 => ".b64",
            Self::B128 => ".b128",
            Self::U8 => ".u8",
            Self::U16 => ".u16",
            Self::U32 => ".u32",
            Self::U64 => ".u64",
            Self::S32 => ".s32",
            Self::S64 => ".s64",
            Self::F16 => ".f16",
            Self::Bf16 => ".bf16",
            Self::F32 => ".f32",
            Self::F64 => ".f64",
        }
    }

    /// The storage type `name` spells (`b32`); predicates have none.
    pub fn from_ptx(name: &str) -> Option<Self> {
        [
            Self::B8,
            Self::B16,
            Self::B32,
            Self::B64,
            Self::B128,
            Self::U8,
            Self::U16,
            Self::U32,
            Self::U64,
            Self::S32,
            Self::S64,
            Self::F16,
            Self::Bf16,
            Self::F32,
            Self::F64,
        ]
        .into_iter()
        .find(|ty| &ty.as_ptx()[1..] == name)
    }

    /// Bytes one value takes in memory.
    pub const fn bytes(self) -> u32 {
        match self {
            Self::Pred => 0,
            Self::B8 | Self::U8 => 1,
            Self::B16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::B32 | Self::U32 | Self::S32 | Self::F32 => 4,
            Self::B64 | Self::U64 | Self::S64 | Self::F64 => 8,
            Self::B128 => 16,
        }
    }
}

/// Shared memory swizzle mode matching CUDA `CUtensorMapSwizzle` and WGMMA/tcgen05 descriptors
/// (owned once by `rime-cute`).
pub use rime_cute::SwizzleMode;

/// Kernel `.param` declaration kind (scalar pointer/value or 128-byte aligned `CUtensorMap`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxParamKind {
    Scalar(PtxType),
    /// By-value `CUtensorMap` passed in kernel parameter space (`.align 64 .b8 name[128]`).
    TensorMap,
    /// Arbitrary aligned byte struct in `.param` space (e.g. `HostValue` metadata).
    ByValBytes { align: u32, size: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxParam {
    pub name: String,
    pub kind: PtxParamKind,
}

/// Typed register declaration: either an indexed bank (`.reg .u32 %r<32>;`)
/// or an explicit list of named registers (`.reg .pred %p_leader, %p_acc;`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxRegDecl {
    Bank {
        ty: PtxType,
        prefix: String,
        count: u32,
    },
    Named {
        ty: PtxType,
        names: Vec<String>,
    },
}

impl PtxRegDecl {
    pub fn bank(ty: PtxType, prefix: impl Into<String>, count: u32) -> Self {
        Self::Bank {
            ty,
            prefix: prefix.into(),
            count,
        }
    }

    pub fn named(ty: PtxType, names: &[&str]) -> Self {
        Self::Named {
            ty,
            names: names.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

/// Minimum PTX ISA version required by NVIDIA PTX ISA §12.5 for `.pragma "mma_throughput";`.
pub const PTX_MMA_THROUGHPUT_MIN_VERSION: (u32, u32) = (9, 3);

/// Optional kernel launch-bounds and cluster directives emitted right on `.visible .entry`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KernelDirectives {
    pub reqntid: Option<[u32; 3]>,
    pub maxntid: Option<[u32; 3]>,
    pub minnctapersm: Option<u32>,
    pub reqnctapercluster: Option<[u32; 3]>,
}

/// Tensor-core MMA operand data type supported across NVIDIA generations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmaDType {
    Bf16,
    F16,
    Tf32,
    F8E4M3,
    F8E5M2,
    NvFp4,
    MxFp4,
}

impl MmaDType {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Tf32 => "tf32",
            Self::F8E4M3 => "f8e4m3",
            Self::F8E5M2 => "f8e5m2",
            Self::NvFp4 => "nvfp4",
            Self::MxFp4 => "mxfp4",
        }
    }

    pub const fn ptx_elem(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Tf32 => "tf32",
            Self::F8E4M3 => "e4m3",
            Self::F8E5M2 => "e5m2",
            Self::NvFp4 | Self::MxFp4 => "e2m1",
        }
    }

    pub const fn element_bits(self) -> u32 {
        match self {
            Self::Bf16 | Self::F16 => 16,
            Self::Tf32 => 32,
            Self::F8E4M3 | Self::F8E5M2 => 8,
            Self::NvFp4 | Self::MxFp4 => 4,
        }
    }

    /// Whether this operand dtype requires Blackwell block-scaled FP4 instructions
    /// (`kind::mxf4nvf4.block_scale.scale_vec::4X` or `kind::mxf4.block_scale.scale_vec::2X`).
    pub const fn is_block_scaled_fp4(self) -> bool {
        matches!(self, Self::NvFp4 | Self::MxFp4)
    }

    /// Packed 32-bit unit scale word (four `1.0` scale bytes) for block-scaled FP4:
    /// - `NvFp4` (`ue4m3`, exp bias 7): `0x38` per byte -> `0x3838_3838`
    /// - `MxFp4` (`ue8m0`, exp bias 127): `0x7F` per byte -> `0x7F7F_7F7F`
    pub const fn unit_scale_word(self) -> Option<u32> {
        match self {
            Self::NvFp4 => Some(0x3838_3838),
            Self::MxFp4 => Some(0x7F7F_7F7F),
            _ => None,
        }
    }

    /// Valid PTX `mma.sync.aligned` instruction shape (`m16n8k*`) for this operand dtype.
    pub const fn mma_sync_k(self) -> u32 {
        match self {
            Self::Tf32 => 8,
            Self::Bf16 | Self::F16 => 16,
            Self::F8E4M3 | Self::F8E5M2 => 32,
            Self::NvFp4 | Self::MxFp4 => 64,
        }
    }

    /// Emits a PTX-valid `mma.sync.aligned.m16n8k*` instruction for this dtype across
    /// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) and Blackwell Consumer (`sm_120a`), using the exact
    /// block-scaled `kind::mxf4nvf4`/`kind::mxf4` forms for `m16n8k64` FP4 (verified against
    /// `nvgpu-lean` `mma120.ptx`).
    pub fn mma_sync_instruction(
        self,
        d: &str,
        a: &str,
        b: &str,
        c: &str,
        scale_a: &str,
        scale_b: &str,
    ) -> String {
        match self {
            Self::NvFp4 => format!(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {d}, {a}, {b}, {c}, {scale_a}, {{0, 0}}, {scale_b}, {{0, 0}};"
            ),
            Self::MxFp4 => format!(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {d}, {a}, {b}, {c}, {scale_a}, {{0, 0}}, {scale_b}, {{0, 0}};"
            ),
            _ => {
                let mk = self.mma_sync_k();
                let dt = self.ptx_elem();
                format!("mma.sync.aligned.m16n8k{mk}.row.col.f32.{dt}.{dt}.f32 {d}, {a}, {b}, {c};")
            }
        }
    }

    /// Valid PTX `wgmma.mma_async` instruction K-extent for this operand dtype.
    pub const fn wgmma_k(self) -> u32 {
        match self {
            Self::Tf32 => 8,
            Self::Bf16 | Self::F16 => 16,
            Self::F8E4M3 | Self::F8E5M2 | Self::NvFp4 | Self::MxFp4 => 32,
        }
    }

    /// Exact packed byte count for `elems` elements (`None` on overflow; handles 4-bit FP4 cleanly).
    pub const fn checked_tile_bytes(self, elems: u32) -> Option<u32> {
        let Some(bits) = (elems as u64).checked_mul(self.element_bits() as u64) else {
            return None;
        };
        let bytes = bits.div_ceil(8);
        if bytes <= u32::MAX as u64 {
            Some(bytes as u32)
        } else {
            None
        }
    }

    /// Valid PTX `tcgen05.mma` instruction K-extent for Blackwell (`sm_100a`/`sm_103a`).
    pub const fn tcgen05_k(self) -> u32 {
        match self {
            Self::Tf32 => 8,
            Self::Bf16 | Self::F16 => 16,
            Self::F8E4M3 | Self::F8E5M2 => 32,
            Self::NvFp4 | Self::MxFp4 => 64,
        }
    }

    /// Valid PTX `tcgen05.mma` `.kind::*` modifier for Blackwell (`sm_100a`/`sm_103a`),
    /// including block-scaled FP4 qualifiers verified against `nvgpu-lean` `tc5mx.ptx`.
    pub const fn tcgen05_kind(self) -> &'static str {
        match self {
            Self::Bf16 | Self::F16 => "kind::f16",
            Self::Tf32 => "kind::tf32",
            Self::F8E4M3 | Self::F8E5M2 => "kind::f8f6f4",
            Self::NvFp4 => "kind::mxf4nvf4.block_scale.scale_vec::4X",
            Self::MxFp4 => "kind::mxf4.block_scale.scale_vec::2X",
        }
    }
}

/// Complete PTX kernel entry function.
#[derive(Debug, Clone)]
pub struct PtxKernel {
    pub name: String,
    pub params: Vec<PtxParam>,
    pub directives: KernelDirectives,
    pub extern_shared_sym: Option<String>,
    pub reg_decls: Vec<PtxRegDecl>,
    pub body: PtxBody,
}

/// Complete PTX module targeting one explicit `TargetSm` and exact PTX ISA version.
#[derive(Debug, Clone)]
pub struct PtxModule {
    pub ptx_version: (u32, u32),
    pub target_sm: TargetSm,
    pub kernels: Vec<PtxKernel>,
    /// Emits bare `.pragma "mma_throughput";` inside each `.visible .entry` body (requires `.version >= 9.3`).
    pub mma_throughput: bool,
}

impl PtxModule {
    /// Emits deterministic, `ptxas`-valid PTX text.
    pub fn emit_text(&self) -> Result<String, String> {
        let arch = self
            .target_sm
            .ptx_arch_name()
            .ok_or_else(|| format!("target {} is not a CUDA PTX architecture", self.target_sm))?;
        let mut out = String::with_capacity(4096);
        let _ = writeln!(out, ".version {}.{}", self.ptx_version.0, self.ptx_version.1);
        let _ = writeln!(out, ".target {arch}");
        let _ = writeln!(out, ".address_size 64\n");

        // Dynamic shared memory symbols (`.extern .shared`) MUST be declared at module scope
        // outside `.visible .entry { ... }` per NVIDIA PTX ISA §5.1.4.
        let mut emitted_shared = std::collections::BTreeSet::<&str>::new();
        for kernel in &self.kernels {
            if let Some(ref sym) = kernel.extern_shared_sym
                && emitted_shared.insert(sym.as_str())
            {
                let _ = writeln!(out, ".extern .shared .align 128 .b8 {sym}[];");
            }
        }
        if !emitted_shared.is_empty() {
            out.push('\n');
        }

        for kernel in &self.kernels {
            let _ = writeln!(out, ".visible .entry {}(", kernel.name);
            for (idx, param) in kernel.params.iter().enumerate() {
                let comma = if idx + 1 < kernel.params.len() { "," } else { "" };
                match &param.kind {
                    PtxParamKind::Scalar(ty) => {
                        let _ = writeln!(out, "    .param {} {}{comma}", ty.as_ptx(), param.name);
                    }
                    PtxParamKind::TensorMap => {
                        let _ = writeln!(
                            out,
                            "    .param .align 64 .b8 {}[128]{comma}",
                            param.name
                        );
                    }
                    PtxParamKind::ByValBytes { align, size } => {
                        let _ = writeln!(
                            out,
                            "    .param .align {align} .b8 {}[{size}]{comma}",
                            param.name
                        );
                    }
                }
            }
            out.push(')');
            let stmts = kernel.body.stmts()?;
            if let Some([x, y, z]) = kernel.directives.reqntid {
                let _ = write!(out, "\n.reqntid {x}, {y}, {z}");
            }
            if let Some([x, y, z]) = kernel.directives.maxntid {
                let _ = write!(out, "\n.maxntid {x}, {y}, {z}");
            }
            if let Some(min_ctas) = kernel.directives.minnctapersm {
                // `ptxas` ignores `.minnctapersm` when `.reqntid` is specified without `.maxntid`;
                // for multi-CTA `setmaxnreg` kernels, emit the exact entry `.maxnreg` ceiling so
                // CUDA launches `min_ctas` CTAs/SM before `setmaxnreg` redistributes warpgroup pools.
                if min_ctas >= 2
                    && kernel.directives.maxntid.is_none()
                    && let Some([x, y, z]) = kernel.directives.reqntid
                    && stmts.iter().any(|s| {
                        matches!(s, PtxStmt::Op { inst: crate::codegen::inst::PtxInst::SetMaxNReg { .. }, .. })
                    })
                {
                    let total_thr = x.saturating_mul(y).saturating_mul(z).max(1);
                    let max_r = ((65_536u32 / total_thr.saturating_mul(min_ctas)) & !7).clamp(24, 255);
                    let _ = write!(out, "\n.maxnreg {max_r}");
                }
                let _ = write!(out, "\n.minnctapersm {min_ctas}");
            }
            if let Some([cx, cy, cz]) = kernel.directives.reqnctapercluster {
                let _ = write!(out, "\n.reqnctapercluster {cx}, {cy}, {cz}");
            }
            out.push_str("\n{\n");
            if self.mma_throughput {
                if self.ptx_version < PTX_MMA_THROUGHPUT_MIN_VERSION {
                    return Err(format!(
                        "kernel `{}` requests .pragma \"mma_throughput\" which requires PTX ISA >= {}.{} (module has {}.{})",
                        kernel.name,
                        PTX_MMA_THROUGHPUT_MIN_VERSION.0,
                        PTX_MMA_THROUGHPUT_MIN_VERSION.1,
                        self.ptx_version.0,
                        self.ptx_version.1,
                    ));
                }
                out.push_str("    .pragma \"mma_throughput\";\n");
            }

            for decl in &kernel.reg_decls {
                match decl {
                    PtxRegDecl::Bank { ty, prefix, count } => {
                        let _ = writeln!(out, "    .reg {} {}<{}>;", ty.as_ptx(), prefix, count);
                    }
                    PtxRegDecl::Named { ty, names } => {
                        if !names.is_empty() {
                            let _ = write!(out, "    .reg {} ", ty.as_ptx());
                            for (i, name) in names.iter().enumerate() {
                                if i > 0 {
                                    out.push_str(", ");
                                }
                                out.push_str(name);
                            }
                            out.push_str(";\n");
                        }
                    }
                }
            }
            if !kernel.reg_decls.is_empty() {
                out.push('\n');
            }
            for stmt in stmts {
                let indent = if matches!(stmt, PtxStmt::Label(_)) { "" } else { "    " };
                let _ = writeln!(out, "{indent}{stmt}");
            }
            out.push_str("}\n");
        }
        Ok(out)
    }
}

/// The leading and stride offsets of an unswizzled matrix of rows of `row_bytes`, whose core matrices, 8 rows of 16 bytes,
/// lie 128 bytes apart along the rows and `8 * row_bytes` apart down them. The leading offset is the step along `K`, which
/// the rows run along unless the matrix is `mn_major`.
pub const fn core_matrix_lbo_sbo(row_bytes: u32, mn_major: bool) -> (u32, u32) {
    let (along, down) = (8 * 16, 8 * row_bytes);
    if mn_major { (down, along) } else { (along, down) }
}

/// Shared-memory matrix descriptor and Hopper/Blackwell encoders/decoders (owned once by `rime-cute`).
pub use rime_cute::{
    SmemMatrixDesc, decode_smem_matrix_desc, encode_smem_matrix_desc, encode_tcgen05_smem_desc,
    encode_tcgen05_smem_desc_abs, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};

/// The shape and majors a `tcgen05.mma` instruction descriptor gives, as nvgpu-lean's `IDesc.decode` (and, for the
/// block-scaled kinds, `IDesc.decodeScaled`) read them (`Rime.Ptx.decode_tcgen05_idesc_spec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tcgen05Shape {
    pub m: u32,
    pub n: u32,
    pub a_mn_major: bool,
    pub b_mn_major: bool,
}

/// Reads M, N and the majors of a `tcgen05.mma` instruction descriptor; `scaled` kinds keep M in 128-row units.
pub const fn decode_tcgen05_idesc(idesc: u32, scaled: bool) -> Tcgen05Shape {
    // M is bits 24..29 in 16-row units, or 27..29 in 128-row units for the scaled kinds; N bits 17..23 in 8-column
    // units; the majors bits 15 and 16.
    let m = if scaled { idesc / (1 << 27) % 4 * 128 } else { idesc / (1 << 24) % 32 * 16 };
    Tcgen05Shape {
        m,
        n: idesc / (1 << 17) % 64 * 8,
        a_mn_major: idesc / (1 << 15) % 2 == 1,
        b_mn_major: idesc / (1 << 16) % 2 == 1,
    }
}

fn emit_smem_desc_pack(
    body: &mut Vec<String>,
    desc_reg: &str,
    desc_base_expr: &str,
    src32_reg: &str,
    tmp32_reg: &str,
    tmp64_reg: &str,
) {
    body.extend([
        format!("shr.u32 {tmp32_reg}, {src32_reg}, 4;"),
        format!("and.b32 {tmp32_reg}, {tmp32_reg}, 0x3FFF;"),
        format!("cvt.u64.u32 {tmp64_reg}, {tmp32_reg};"),
        format!("or.b64 {desc_reg}, {tmp64_reg}, {desc_base_expr};"),
    ]);
}

/// Emits one step of an SMEM matrix descriptor sequence whose offsets are 16-byte aligned and
/// non-decreasing within the CTA's `< 256 KiB` shared-memory space. Step 0 forms the full 14-bit
/// masked descriptor via [`emit_smem_desc_pack`]; subsequent steps advance bits `[13:0]` in place
/// via `add.u64 {desc_reg}, {desc_reg}, {(off - prev) >> 4};` with zero carry into LBO bits
/// `[29:16]`, keeping descriptors uniform across unrolled `tcgen05` / `wgmma` K-loops.
pub(crate) fn emit_smem_desc_step(
    body: &mut Vec<String>,
    (desc_reg, desc_base_expr): (&str, &str),
    (base_reg, off, prev_off): (&str, u32, Option<u32>),
    (step_reg, tmp64_reg): (&str, &str),
) {
    debug_assert!(off.is_multiple_of(16), "SMEM descriptor offset {off} must be 16-byte aligned");
    match prev_off {
        None => {
            let src_reg = if off == 0 {
                base_reg
            } else {
                body.push(format!("add.u32 {step_reg}, {base_reg}, {off};"));
                step_reg
            };
            emit_smem_desc_pack(body, desc_reg, desc_base_expr, src_reg, step_reg, tmp64_reg);
        }
        Some(prev) => {
            debug_assert!(off >= prev, "SMEM descriptor offset must be non-decreasing ({off} < {prev})");
            let delta = (off - prev) >> 4;
            if delta != 0 {
                body.push(format!("add.u64 {desc_reg}, {desc_reg}, {delta};"));
            }
        }
    }
}

/// Builds a 64-bit Hopper/Blackwell SMEM matrix descriptor base once per stage from `base_reg`
/// (+ optional `extra_reg` + `base_off`), masked to bits `[13:0]` and OR'd with `template`.
///
/// CTA shared memory on Hopper/Blackwell (`<= 228 KiB < 256 KiB`) keeps `(addr >> 4) < 0x4000`,
/// so advancing from this uniform base with [`emit_smem_desc_offset`] (`add.u64`) never carries
/// into reserved bits `[15:14]` or LBO bits `[29:16]`.
pub(crate) fn emit_smem_desc_base(
    body: &mut Vec<String>,
    dst64: &str,
    tmp32: &str,
    base_reg: &str,
    extra_reg: Option<&str>,
    base_off: u32,
    template: u64,
) {
    let src32 = match extra_reg {
        Some(ex) => {
            body.push(format!("add.u32 {tmp32}, {base_reg}, {ex};"));
            if base_off != 0 {
                body.push(format!("add.u32 {tmp32}, {tmp32}, {base_off};"));
            }
            tmp32
        }
        None if base_off != 0 => {
            body.push(format!("add.u32 {tmp32}, {base_reg}, {base_off};"));
            tmp32
        }
        None => base_reg,
    };
    emit_smem_desc_pack(body, dst64, &template.to_string(), src32, tmp32, dst64);
}

/// Returns the 64-bit SMEM descriptor register for `base64 + (delta_bytes >> 4)`, emitting a
/// single uniform `add.u64` into `dst64` when `delta_bytes > 0` and reusing `base64` directly
/// when `delta_bytes == 0`.
pub(crate) fn emit_smem_desc_offset<'a>(
    body: &mut Vec<String>,
    dst64: &'a str,
    base64: &'a str,
    delta_bytes: u32,
) -> &'a str {
    debug_assert!(delta_bytes.is_multiple_of(16));
    if delta_bytes == 0 {
        base64
    } else {
        body.push(format!("add.u64 {dst64}, {base64}, {};", delta_bytes >> 4));
        dst64
    }
}

/// Emits `%r_cwg_a = %r_cwg * stride_bytes` and returns `Some("%r_cwg_a")` only when a Hopper
/// WGMMA kernel runs multiple cooperative consumer warpgroups with a nonzero A-slice stride;
/// single-warpgroup and ping-pong loops omit the multiply so `%rd_da` stays lane-uniform.
pub(crate) fn emit_hopper_cwg_a_offset(
    body: &mut Vec<String>,
    consumer_wgs: u32,
    stride_bytes: u32,
) -> Option<&'static str> {
    if consumer_wgs > 1 && stride_bytes > 0 {
        body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {stride_bytes};"));
        Some("%r_cwg_a")
    } else {
        None
    }
}

/// Emits `L_PROD_EXIT: ret; L_CONSUMER: setmaxnreg.inc; sub %r_cwg, %r_wg, 1;`, optional
/// cooperative `%r_cwg_a` stride multiply via [`emit_hopper_cwg_a_offset`], and optional WGMMA
/// lane coordinates (`%r_w4`, `%r_ln`, `%r_grp`, `%r_lquad`, `%r_pr`).
pub(crate) fn emit_hopper_consumer_entry(
    body: &mut Vec<String>,
    cons_inc_regs: u32,
    consumer_wgs: u32,
    cwg_a_stride_bytes: u32,
    emit_wgmma_coords: bool,
) -> Option<&'static str> {
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());
    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    let a_cwg_reg = emit_hopper_cwg_a_offset(body, consumer_wgs, cwg_a_stride_bytes);
    if emit_wgmma_coords {
        body.push("shr.u32 %r_w4, %r_twg, 5;".into());
        body.push("and.b32 %r_ln, %r_twg, 31;".into());
        body.push("shr.u32 %r_grp, %r_ln, 2;".into());
        body.push("and.b32 %r_lquad, %r_ln, 3;".into());
        body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    }
    a_cwg_reg
}

/// Builds uniform stage-base descriptors once from `base_reg` (+ optional `a_extra`, e.g.
/// `%r_cwg_a`), then calls `emit_step(body, idx, da_reg, db_reg)` for every `(a_off, b_off)` pair.
/// Monotonically non-decreasing operand sequences step `%rd_da`/`%rd_db` in place (`add.u64`)
/// without holding separate `%rd_da_base`/`%rd_db_base` live across the MMA loop; non-monotonic
/// multi-panel sequences retain the stage base register and offset from it.
pub(crate) fn emit_smem_desc_steps(
    body: &mut Vec<String>,
    base_reg: &str,
    a_extra: Option<&str>,
    templates: (u64, u64),
    offsets: &[(u32, u32)],
    mut emit_step: impl FnMut(&mut Vec<String>, u32, &str, &str),
) {
    let a_mono = offsets.windows(2).all(|w| w[1].0 >= w[0].0);
    let b_mono = offsets.windows(2).all(|w| w[1].1 >= w[0].1);
    let a_base = offsets.iter().map(|&(a, _)| a).min().unwrap_or(0);
    let b_base = offsets.iter().map(|&(_, b)| b).min().unwrap_or(0);
    let a_reg_base = if a_mono { "%rd_da" } else { "%rd_da_base" };
    let b_reg_base = if b_mono { "%rd_db" } else { "%rd_db_base" };
    emit_smem_desc_base(body, a_reg_base, "%r_da", base_reg, a_extra, a_base, templates.0);
    emit_smem_desc_base(body, b_reg_base, "%r_db", base_reg, None, b_base, templates.1);
    let (mut cur_a, mut cur_b) = (a_base, b_base);
    let (mut prev_da, mut prev_db) = (None, None);
    let step_desc = |body: &mut Vec<String>,
                     mono: bool,
                     off: u32,
                     base: u32,
                     cur: &mut u32,
                     prev: &mut Option<u32>,
                     reg: &'static str,
                     base_reg: &'static str|
     -> &'static str {
        if mono {
            let step = off - *cur;
            if step != 0 {
                *cur = off;
                emit_smem_desc_offset(body, reg, reg, step)
            } else {
                reg
            }
        } else {
            let delta = off - base;
            if delta == 0 {
                base_reg
            } else if *prev == Some(delta) {
                reg
            } else {
                *prev = Some(delta);
                emit_smem_desc_offset(body, reg, base_reg, delta)
            }
        }
    };
    for (idx, &(a_off, b_off)) in offsets.iter().enumerate() {
        let da = step_desc(body, a_mono, a_off, a_base, &mut cur_a, &mut prev_da, "%rd_da", "%rd_da_base");
        let db = step_desc(body, b_mono, b_off, b_base, &mut cur_b, &mut prev_db, "%rd_db", "%rd_db_base");
        emit_step(body, idx as u32, da, db);
    }
}

/// Encodes the 32-bit Blackwell `tcgen05.mma` instruction descriptor (`idesc`) for `f32`
/// accumulation across:
/// - unscaled `kind::f16` (`f16=0`, `bf16=1`), `kind::tf32` (`tf32=2`), `kind::f8f6f4` (`e4m3=0`, `e5m2=1`)
///   with `d_f32` at bit 4 and `M >> 4` at bits `24..28`;
/// - block-scaled `kind::mxf4nvf4` (`ab_fmt=1`, `ue4m3=0` at bit 23) and `kind::mxf4` (`ab_fmt=1`,
///   `ue8m0=1` at bit 23) with implicit `f32` D, `idA=idB=0`, and `M >> 7` (`M / 128`) at bits `27..28`
///   per PTX ISA 9.0 Tables 52–53 (verified bit-exact against `nvgpu-lean` `tc5mx.ptx` & `Tcgen05.lean`).
pub const fn encode_tcgen05_idesc_major(
    dtype: MmaDType,
    tile_m: u32,
    tile_n: u32,
    a_mn_major: bool,
    b_mn_major: bool,
) -> u32 {
    let a_maj: u32 = if a_mn_major { 1u32 << 15 } else { 0 };
    let b_maj: u32 = if b_mn_major { 1u32 << 16 } else { 0 };
    let n_bits: u32 = ((tile_n >> 3) & 0x3F) << 17;
    if dtype.is_block_scaled_fp4() {
        // Scaled IDesc: E2M1=1 at bits [9:7] and [11:10]; scale dtype at [24:23] (0=ue4m3, 1=ue8m0);
        // M / 128 at bits [28:27]; idA=0 at [30:29], idB=0 at [5:4].
        let ab_bits: u32 = (1u32 << 7) | (1u32 << 10);
        let scale_fmt: u32 = match dtype {
            MmaDType::NvFp4 => 0u32 << 23,
            MmaDType::MxFp4 => 1u32 << 23,
            _ => 0,
        };
        let m_bits: u32 = ((tile_m >> 7) & 0x3) << 27;
        return ab_bits | a_maj | b_maj | n_bits | scale_fmt | m_bits;
    }
    let ab_fmt: u32 = match dtype {
        MmaDType::F16 | MmaDType::F8E4M3 => 0,
        MmaDType::Bf16 | MmaDType::F8E5M2 => 1,
        MmaDType::Tf32 => 2,
        MmaDType::NvFp4 | MmaDType::MxFp4 => 1,
    };
    let d_f32: u32 = 1u32 << 4;
    let a_bits: u32 = (ab_fmt & 0x7) << 7;
    let b_bits: u32 = (ab_fmt & 0x7) << 10;
    let m_bits: u32 = ((tile_m >> 4) & 0x1F) << 24;
    d_f32 | a_bits | b_bits | a_maj | b_maj | n_bits | m_bits
}

/// Encodes the 32-bit Blackwell `tcgen05.mma` block-scaled instruction descriptor (`idesc`)
/// for `.kind::mxf8f6f4`, `.kind::mxf4`, and `.kind::mxf4nvf4` (PTX ISA Tables 52–53,
/// verified bit-exact against `nvgpu-lean` `IDesc.decodeScaled`):
/// - bits `[5:4]` = `idB = 0` (NOT `d_f32`!), bits `[30:29]` = `idA = 0`
/// - bits `[9:7]` / `[11:10]` = element type (`0 = E4M3`, `1 = E5M2 / E2M1`)
/// - bit `[23]` = scale format (`0 = UE4M3` for NVFP4, `1 = UE8M0` for MXFP8/MXFP4)
/// - bits `[28:27]` = `tile_m / 128`, bits `[22:17]` = `tile_n / 8`.
pub const fn encode_tcgen05_idesc_scaled(
    dtype: MmaDType,
    tile_m: u32,
    tile_n: u32,
    a_mn_major: bool,
    b_mn_major: bool,
) -> u32 {
    let a_maj: u32 = if a_mn_major { 1u32 << 15 } else { 0 };
    let b_maj: u32 = if b_mn_major { 1u32 << 16 } else { 0 };
    let n_bits: u32 = ((tile_n >> 3) & 0x3F) << 17;
    let ab_fmt: u32 = match dtype {
        MmaDType::F8E4M3 => 0,
        MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 => 1,
        _ => 0,
    };
    let ab_bits: u32 = ((ab_fmt & 0x7) << 7) | ((ab_fmt & 0x7) << 10);
    let scale_fmt: u32 = match dtype {
        MmaDType::NvFp4 => 0u32 << 23,
        _ => 1u32 << 23,
    };
    let m_bits: u32 = ((tile_m >> 7) & 0x3) << 27;
    ab_bits | a_maj | b_maj | n_bits | scale_fmt | m_bits
}

/// Encodes the 32-bit Blackwell Ultra (`sm_103a`) K=96 NVFP4 block-scaled instruction descriptor
/// (`kind::mxf4nvf4.block_scale.block16`, PTX 8.8/9.5 + CUTLASS `sm103_blockscaled_mma_warpspecialized`):
/// K-major E2M1 A & B (`0x480`), UE4M3 scales (`bit 23 = 0`), K=96 depth bit (`bit 31 = 1`),
/// `M/128` at `[28:27]`, `N/8` at `[22:17]`, `idA` at `[30:29]`, `idB` at `[5:4]`.
pub const fn encode_tcgen05_idesc_scaled_k96(
    tile_m: u32,
    tile_n: u32,
    id_a: u32,
    id_b: u32,
) -> u32 {
    0x8000_0480u32
        | (((tile_m >> 7) & 0x3) << 27)
        | (((tile_n >> 3) & 0x3F) << 17)
        | ((id_a & 0x3) << 29)
        | ((id_b & 0x3) << 4)
}

/// Encodes the 32-bit Blackwell `tcgen05.mma` instruction descriptor (`idesc`) for K-major A & B.
pub const fn encode_tcgen05_idesc(dtype: MmaDType, tile_m: u32, tile_n: u32) -> u32 {
    encode_tcgen05_idesc_major(dtype, tile_m, tile_n, false, false)
}

/// Emits exact Blackwell `tcgen05` TMEM-lane-to-logical-row mapping for 4-warp (`128`-thread)
/// `tcgen05.ld/st.sync.aligned.32x32b` access (PTX ISA §9.7.16.4.2 Data Path Layout Organization):
/// - `local_m == 128` (Layout D `M=128 cta_group::1` or Layout A `M=256 cta_group::2`):
///   all 128 lanes map 1-to-1 to logical rows `0..127` (`row_dst = tid`, `active_pred = true`).
/// - `local_m == 64` (Layout F `M=64 cta_group::1`, non-`.ws`):
///   all 4 warps STILL execute `.sync.aligned.32x32b` warp-convergently, while only lanes `0..15`
///   of each warp hold valid rows `warp * 16 + lane` (`0..63`); lanes `16..31` are unused
///   (`active_pred = false`) and must predicate off SMEM/global writes without branching around
///   `.sync.aligned` TMEM instructions.
pub(crate) fn emit_tcgen05_local_row_map(
    body: &mut Vec<String>,
    local_m: u32,
    tid_reg: &str,
    warp_reg: &str,
    row_dst: &str,
    active_pred: &str,
    tmp_lane_reg: &str,
) {
    if local_m == 64 {
        body.push(format!("and.b32 {tmp_lane_reg}, {tid_reg}, 31;"));
        body.push(format!("setp.lt.u32 {active_pred}, {tmp_lane_reg}, 16;"));
        body.push(format!("and.b32 {row_dst}, {tmp_lane_reg}, 15;"));
        body.push(format!("mad.lo.u32 {row_dst}, {warp_reg}, 16, {row_dst};"));
    } else {
        body.push(format!("mov.u32 {row_dst}, {tid_reg};"));
        body.push(format!("setp.eq.u32 {active_pred}, {tid_reg}, {tid_reg};"));
    }
}

/// Checked alignment up to a power-of-two `align` (`None` on overflow or non-power-of-two).
pub const fn checked_align_up(val: u32, align: u32) -> Option<u32> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    match val.checked_add(align - 1) {
        Some(v) => Some(v & !(align - 1)),
        None => None,
    }
}

/// Rounds `val` up to the next multiple of power-of-two `align` (saturating on `u32` overflow).
pub const fn align_up(val: u32, align: u32) -> u32 {
    if align <= 1 {
        return val;
    }
    val.saturating_add(align - 1) & !(align - 1)
}

/// Derives Hopper (`sm_90a`) warp-specialized `setmaxnreg.{dec,inc}` register budgets
/// `(prod_dec_regs, cons_inc_regs)` mechanically from the CTA 65,536-register pool (`65536 / (n_wgs * 128)`),
/// clamping `n_wgs` to hardware CTA capacity `[2, 8]` (256..=1024 threads): the entry count at most 248 (`.maxnreg` holds
/// 255, in steps of 8), the consumers' at most 256 (`setmaxnreg`'s range, 24 to 256), always 8-aligned with
/// `prod_dec * 128 * prod_wgs + cons_inc * 128 * cons_wgs <= 65536`.
pub const fn hopper_setmaxnreg_budgets(total_wgs: u32, prod_wgs: u32) -> (u32, u32) {
    let n_wgs = if total_wgs < 2 {
        2
    } else if total_wgs > 8 {
        8
    } else {
        total_wgs
    };
    let p_wgs = if prod_wgs == 0 {
        1
    } else if prod_wgs >= n_wgs {
        n_wgs - 1
    } else {
        prod_wgs
    };
    let c_wgs = n_wgs - p_wgs;
    let raw_entry = (65536 / (n_wgs * 128)) / 8 * 8;
    let entry_regs = if raw_entry > 248 { 248 } else { raw_entry };
    let prod_dec = if entry_regs < 40 {
        if entry_regs < 24 { 24 } else { entry_regs }
    } else {
        40
    };
    let rem = (entry_regs * n_wgs).saturating_sub(prod_dec * p_wgs);
    let raw_cons = (rem / c_wgs) / 8 * 8;
    let cons_inc = if raw_cons > 256 {
        256
    } else if raw_cons < 24 {
        24
    } else {
        raw_cons
    };
    (prod_dec, cons_inc)
}

/// Complete certified PTX kernel artifact shared across all families (GEMM, Attention, Recurrence),
/// ready for `ptxas` assembly and `.nv.info` zero-spill audit.
#[derive(Debug, Clone)]
pub struct GeneratedKernel {
    /// `.visible .entry` symbol of the module's one kernel.
    pub symbol: String,
    pub emitter: Emitter,
    pub plan: crate::codegen::legalize::LegalizedIsaPlan,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub uses_tma: bool,
    pub formal_abi: crate::codegen::abi::FormalKernelAbi,
    pub module: PtxModule,
    pub ptx_text: String,
    /// Overlap rules this kernel breaks, all of them known (`ratchet`).
    pub known_defects: Vec<Defect>,
    /// The most turns a thread takes around loops that walk none of its launch's memory (`certify_kernel_turning`).
    pub turns: u64,
    /// True when cycle validation confirmed `.pragma "mma_throughput";` wins on this
    /// kernel/target so downstream CUDA >= 13.3 (PTX ISA >= 9.3) callers can opt in cleanly.
    pub prefers_mma_throughput: bool,
}

impl GeneratedKernel {
    /// Enables bare `.pragma "mma_throughput";` on this certified kernel, raising `ptx_version`
    /// to at least `(9, 3)` and atomically re-binding `ptx_text` and `formal_abi.ptx_blake3`.
    pub fn with_mma_throughput(mut self) -> Result<Self, String> {
        let target_ver = self.module.ptx_version.max(PTX_MMA_THROUGHPUT_MIN_VERSION);
        self.module.ptx_version = target_ver;
        self.module.mma_throughput = true;
        self.plan.ptx_version = target_ver;
        let ptx_text = self.module.emit_text()?;
        self.formal_abi.ptx_blake3 = crate::codegen::abi::compute_ptx_blake3(&ptx_text);
        crate::codegen::abi::verify_ptx_header_matches_abi(
            &ptx_text,
            &self.symbol,
            &self.formal_abi,
        )?;
        self.ptx_text = ptx_text;
        Ok(self)
    }

    /// Applies `.pragma "mma_throughput";` iff `self.prefers_mma_throughput` is set AND the
    /// downstream assembler/driver PTX ISA ceiling explicitly meets `PTX_MMA_THROUGHPUT_MIN_VERSION`.
    pub fn apply_mma_throughput_if_supported(
        self,
        ptx_isa_ceiling: (u32, u32),
    ) -> Result<Self, String> {
        if self.prefers_mma_throughput && ptx_isa_ceiling >= PTX_MMA_THROUGHPUT_MIN_VERSION {
            self.with_mma_throughput()
        } else {
            Ok(self)
        }
    }
}

/// Validates a PTX entry symbol identifier per NVIDIA PTX ISA §4.4 ("Identifiers"):
/// `followsym = [a-zA-Z0-9_$]`, `identifier = [a-zA-Z]{followsym}* | [_$%]{followsym}+`.
pub const fn is_valid_ptx_symbol(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let first = bytes[0];
    if !first.is_ascii_alphabetic() {
        if first != b'_' && first != b'$' && first != b'%' {
            return false;
        }
        if bytes.len() < 2 {
            return false;
        }
    }
    let mut i = 1usize;
    let mut ok = true;
    while ok && i < bytes.len() {
        let b = bytes[i];
        if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'$') {
            ok = false;
        }
        i += 1;
    }
    ok
}

/// Caps TMA swizzle mode to the largest span `<= swizzle` that evenly divides `local_elems` inner
/// bytes (used on `P`/`dS` tiles, 2-CTA `V` column splits, and MN-major `B[K, N]` GEMM tiles).
pub fn effective_local_swizzle(
    dtype: MmaDType,
    local_elems: u32,
    swizzle: SwizzleMode,
) -> SwizzleMode {
    let local_bytes = dtype.checked_tile_bytes(local_elems).unwrap_or(0);
    let mut candidate = swizzle;
    loop {
        match candidate {
            SwizzleMode::B128 => {
                if local_bytes >= 128 && local_bytes.is_multiple_of(128) {
                    return SwizzleMode::B128;
                }
                candidate = SwizzleMode::B64;
            }
            SwizzleMode::B64 => {
                if local_bytes >= 64 && local_bytes.is_multiple_of(64) {
                    return SwizzleMode::B64;
                }
                candidate = SwizzleMode::B32;
            }
            SwizzleMode::B32 => {
                if local_bytes >= 32 && local_bytes.is_multiple_of(32) {
                    return SwizzleMode::B32;
                }
                return SwizzleMode::None;
            }
            SwizzleMode::None => return SwizzleMode::None,
        }
    }
}

/// Rejects a kernel `ptxas` could not assemble as meant: undeclared or duplicate names, a guarded
/// collective, operands of the wrong kind, a `setmaxnreg` path split it ignores, or no global store
/// at all (which it would compile to nothing).
pub fn audit_kernel_ir(kernel: &PtxKernel) -> Result<(), String> {
    check_kernel(kernel).map_err(|why| format!("kernel {}: {why}", kernel.name))
}

fn check_kernel(kernel: &PtxKernel) -> Result<(), String> {
    if !is_valid_ptx_symbol(&kernel.name) {
        return Err(format!("invalid PTX entry symbol {:?}", kernel.name));
    }
    let mut symbols = std::collections::BTreeSet::<&str>::new();
    for param in &kernel.params {
        if !is_valid_ptx_symbol(&param.name) {
            return Err(format!("invalid PTX param symbol {:?}", param.name));
        }
        if !symbols.insert(&param.name) {
            return Err(format!("duplicate PTX parameter `{}`", param.name));
        }
    }
    symbols.extend(kernel.extern_shared_sym.as_deref());
    let mut declared = std::collections::HashMap::<String, PtxType>::new();
    for decl in &kernel.reg_decls {
        let (ty, names) = match decl {
            PtxRegDecl::Bank { ty, prefix, count } => {
                (*ty, (0..*count).map(|i| format!("{prefix}{i}")).collect::<Vec<_>>())
            }
            PtxRegDecl::Named { ty, names } => (*ty, names.clone()),
        };
        for name in names {
            if declared.contains_key(&name) {
                return Err(format!("duplicate PTX register declaration `{name}`"));
            }
            declared.insert(name, ty);
        }
    }

    let stmts = kernel.body.stmts()?;
    let mut labels = std::collections::HashMap::<&str, usize>::new();
    for (i, stmt) in stmts.iter().enumerate() {
        if let PtxStmt::Label(name) = stmt
            && labels.insert(name, i).is_some()
        {
            return Err(format!("duplicate PTX label `{name}`"));
        }
    }
    let mut stores_globally = false;
    for stmt in stmts {
        let PtxStmt::Op { guard, inst } = stmt else {
            continue;
        };
        let mut undeclared = guard
            .iter()
            .map(|g| &g.pred)
            .find(|reg| !declared.contains_key(reg.as_str()))
            .cloned();
        inst.map_regs(&mut |_, reg| {
            if undeclared.is_none() && !declared.contains_key(reg.as_str()) {
                undeclared = Some(reg.clone());
            }
        });
        if let Some(reg) = undeclared {
            return Err(format!("undeclared PTX register `{reg}` in `{stmt}`"));
        }
        if guard.is_some() && inst.is_collective() {
            return Err(format!(
                "`{stmt}` guards a collective instruction; branch the whole warp instead"
            ));
        }
        let named = match inst {
            PtxInst::Scalar { srcs, .. } => srcs.as_slice(),
            PtxInst::Load { addr, .. } => std::slice::from_ref(&addr.base),
            _ => &[],
        };
        for operand in named {
            if let Operand::Symbol(name) = operand
                && !symbols.contains(name.as_str())
            {
                return Err(format!("undeclared symbol `{name}` in `{stmt}`"));
            }
        }
        match inst {
            PtxInst::Scalar { op, srcs, .. }
                if !matches!(
                    op,
                    crate::codegen::inst::ScalarOp::MovB16
                        | crate::codegen::inst::ScalarOp::MovB32
                        | crate::codegen::inst::ScalarOp::MovB64
                        | crate::codegen::inst::ScalarOp::MovF32
                        | crate::codegen::inst::ScalarOp::MovPred
                        | crate::codegen::inst::ScalarOp::MovS32
                        | crate::codegen::inst::ScalarOp::MovU16
                        | crate::codegen::inst::ScalarOp::MovU32
                        | crate::codegen::inst::ScalarOp::MovU64
                ) && srcs.iter().any(|s| matches!(s, Operand::Special(_))) =>
            {
                return Err(format!("`{stmt}` uses a special register outside `mov`"));
            }
            PtxInst::Scalar { op, srcs, .. }
                if op.is_comparison() && srcs.iter().all(|s| matches!(s, Operand::Imm(_))) =>
            {
                return Err(format!("`{stmt}` compares two immediates"));
            }
            PtxInst::Shfl { dst, src, .. } => {
                for reg in [dst, src] {
                    if declared.get(reg.as_str()) == Some(&PtxType::F32) {
                        return Err(format!("`{stmt}` shuffles the .f32 register `{reg}` as .b32"));
                    }
                }
            }
            PtxInst::Bra { target } if !labels.contains_key(target.as_str()) => {
                return Err(format!("`{stmt}` branches to an undefined label"));
            }
            PtxInst::Store { space: Space::Global, .. }
            | PtxInst::TmaStore { .. }
            | PtxInst::RedGlobal { .. }
            | PtxInst::AtomGlobalCas { .. }
            | PtxInst::AtomGlobalAddU32 { .. }
            | PtxInst::StoreReleaseU32 { .. }
            | PtxInst::TmaReduceAdd { .. } => {
                stores_globally = true;
            }
            _ => {}
        }
    }
    if !stores_globally {
        return Err("no global store, so ptxas would discard the whole body".into());
    }
    check_register_budget_paths(stmts, &labels)
}

/// `ptxas` drops a `setmaxnreg.inc` whose path rejoins one that ran `setmaxnreg.dec` (C7507).
fn check_register_budget_paths(
    stmts: &[PtxStmt],
    labels: &std::collections::HashMap<&str, usize>,
) -> Result<(), String> {
    let reachable_after = |raises: bool| {
        let mut seen = vec![false; stmts.len()];
        let mut queue: Vec<usize> = (0..stmts.len())
            .filter(|&i| {
                matches!(&stmts[i], PtxStmt::Op { inst: PtxInst::SetMaxNReg { raise, .. }, .. }
                    if *raise == raises)
            })
            .collect();
        while let Some(i) = queue.pop() {
            if i >= stmts.len() || std::mem::replace(&mut seen[i], true) {
                continue;
            }
            match &stmts[i] {
                PtxStmt::Op { guard, inst: PtxInst::Bra { target } } => {
                    queue.extend(labels.get(target.as_str()));
                    if guard.is_some() {
                        queue.push(i + 1);
                    }
                }
                PtxStmt::Op { guard: None, inst: PtxInst::Ret } => {}
                _ => queue.push(i + 1),
            }
        }
        seen
    };
    let (lowered, raised) = (reachable_after(false), reachable_after(true));
    match (0..stmts.len()).find(|&i| lowered[i] && raised[i]) {
        Some(i) => Err(format!(
            "paths after setmaxnreg.dec and setmaxnreg.inc rejoin at `{}`",
            stmts[i]
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hopper_setmaxnreg_budgets_never_panics_and_fits_64k_regfile() {
        for total_wgs in [0u32, 1, 2, 3, 4, 6, 8, 16, 32, 512, u32::MAX] {
            for prod_wgs in [0u32, 1, 2, 7, 8, u32::MAX] {
                let (p, c) = hopper_setmaxnreg_budgets(total_wgs, prod_wgs);
                let n_wgs = total_wgs.clamp(2, 8);
                let p_wgs = prod_wgs.clamp(1, n_wgs - 1);
                let c_wgs = n_wgs - p_wgs;
                assert!((24..=40).contains(&p) && p.is_multiple_of(8));
                assert!((24..=256).contains(&c) && c.is_multiple_of(8));
                assert!(p * 128 * p_wgs + c * 128 * c_wgs <= 65536);
            }
        }
    }

    #[test]
    fn checked_tile_bytes_and_align_handle_overflow_and_fp4() {
        assert_eq!(MmaDType::NvFp4.checked_tile_bytes(128 * 64), Some(4096));
        assert_eq!(MmaDType::Tf32.checked_tile_bytes(u32::MAX), None);
        assert_eq!(checked_align_up(u32::MAX, 16), None);
        assert_eq!(checked_align_up(17, 16), Some(32));
        assert_eq!(checked_align_up(17, 3), None);
        // Bit-exact match against nvgpu-lean `tc5mx.ptx` & `IDesc.decodeScaled` (M=128, N=64, idA=idB=0):
        assert_eq!(encode_tcgen05_idesc(MmaDType::NvFp4, 128, 64), 0x0810_0480);
        assert_eq!(encode_tcgen05_idesc(MmaDType::MxFp4, 128, 64), 0x0890_0480);
        assert_eq!(
            encode_tcgen05_idesc_scaled(MmaDType::F8E4M3, 128, 64, false, false),
            0x0890_0000
        );
        assert_eq!(
            encode_tcgen05_idesc_scaled(MmaDType::NvFp4, 128, 64, false, false),
            0x0810_0480
        );
        assert!(MmaDType::NvFp4
            .mma_sync_instruction("{d}", "{a}", "{b}", "{c}", "%sa", "%sb")
            .contains("kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"));
        assert!(MmaDType::MxFp4
            .mma_sync_instruction("{d}", "{a}", "{b}", "{c}", "%sa", "%sb")
            .contains("kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"));
    }

    #[test]
    fn static_audit_rejects_what_ptxas_would_misread() {
        let audit = |body: &[&str]| {
            audit_kernel_ir(&PtxKernel {
                name: "k".into(),
                params: vec![PtxParam {
                    name: "out".into(),
                    kind: PtxParamKind::Scalar(PtxType::U64),
                }],
                directives: KernelDirectives::default(),
                extern_shared_sym: Some("smem".into()),
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p0"]),
                    PtxRegDecl::named(PtxType::U64, &["%rd0"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                    PtxRegDecl::bank(PtxType::U32, "%r", 2),
                ],
                body: body.iter().map(|line| (*line).to_string()).collect::<Vec<_>>().into(),
            })
        };
        let store = "st.global.u64 [%rd0], %rd0;";
        let split = "ld.param.u64 %rd0, [out]; setp.eq.u64 %p0, %rd0, 0; @%p0 bra L_PROD;";
        let consumer = "setmaxnreg.inc.sync.aligned.u32 232; st.global.u64 [%rd0], %rd0;";
        let producer = "L_PROD: setmaxnreg.dec.sync.aligned.u32 40;";
        assert_eq!(audit(&["mov.u64 %rd0, smem;", store, "ret;"]), Ok(()));
        assert_eq!(audit(&[split, consumer, "ret;", producer, "ret;"]), Ok(()));
        for (defect, body) in [
            ("undeclared parameter", vec!["ld.param.u64 %rd0, [missing];", store, "ret;"]),
            ("undeclared symbol", vec!["mov.u64 %rd0, missing;", store, "ret;"]),
            ("undeclared register", vec!["mov.u32 %r2, 0;", store, "ret;"]),
            ("undeclared guard", vec!["@%p1 bra L; L:", store, "ret;"]),
            ("undefined label", vec![store, "bra L_MISSING;"]),
            ("duplicate label", vec!["L: L:", store, "ret;"]),
            ("guarded collective", vec![store, "@%p0 bar.warp.sync 0xffffffff;", "ret;"]),
            ("two immediates compared", vec!["setp.eq.u32 %p0, 0, 1;", store, "ret;"]),
            ("float shuffled as bits", vec![
                "shfl.sync.bfly.b32 %f0, %f0, 1, 31, 0xffffffff;", store, "ret;",
            ]),
            ("no global store", vec!["mov.u32 %r0, 0;", "ret;"]),
            ("register budgets rejoin", vec![split, consumer, producer, "ret;"]),
            ("untyped statement", vec!["membar.cta;", store, "ret;"]),
        ] {
            assert!(audit(&body).is_err(), "{defect}");
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_hopper_setmaxnreg_budgets_all_inputs_sound() {
        let total_wgs: u32 = kani::any();
        let prod_wgs: u32 = kani::any();
        let (p, c) = hopper_setmaxnreg_budgets(total_wgs, prod_wgs);
        let n_wgs = total_wgs.clamp(2, 8);
        let p_wgs = prod_wgs.clamp(1, n_wgs - 1);
        let c_wgs = n_wgs - p_wgs;
        assert!(p >= 24 && p <= 40 && p % 8 == 0);
        assert!(c >= 24 && c <= 256 && c % 8 == 0);
        assert!(p * 128 * p_wgs + c * 128 * c_wgs <= 65536);
    }

    #[kani::proof]
    fn kani_checked_align_up_and_idesc_no_panic() {
        let val: u32 = kani::any();
        let align: u32 = kani::any();
        if let Some(a) = checked_align_up(val, align) {
            assert!(align.is_power_of_two());
            assert!(a >= val && (a & (align - 1)) == 0);
        }
        let tile_m: u32 = kani::any();
        let tile_n: u32 = kani::any();
        kani::assume(tile_m == 64 || tile_m == 128 || tile_m == 256);
        kani::assume(tile_n >= 8 && tile_n <= 256 && tile_n % 8 == 0);
        let desc = encode_tcgen05_idesc_major(MmaDType::Bf16, tile_m, tile_n, false, true);
        assert_eq!((desc >> 17) & 0x3F, tile_n >> 3);
        assert_eq!((desc >> 24) & 0x1F, tile_m >> 4);
    }

    #[kani::proof]
    fn kani_smem_matrix_and_tcgen05_desc_bitfields_disjoint() {
        let start_q: u32 = kani::any();
        let lbo_q: u32 = kani::any();
        let sbo_q: u32 = kani::any();
        let base_off: u8 = kani::any();
        kani::assume(start_q < 0x4000 && lbo_q < 0x4000 && sbo_q < 0x4000 && base_off < 8);
        let swizzle = match kani::any::<u8>() % 4 {
            0 => SwizzleMode::None,
            1 => SwizzleMode::B32,
            2 => SwizzleMode::B64,
            _ => SwizzleMode::B128,
        };
        let hopper = encode_smem_matrix_desc(start_q << 4, lbo_q << 4, sbo_q << 4, base_off, swizzle);
        let blackwell = encode_tcgen05_smem_desc(start_q << 4, lbo_q << 4, sbo_q << 4, base_off, swizzle);
        assert_eq!((hopper >> 46) & 1, 0);
        assert_eq!((blackwell >> 46) & 1, 1);
        assert_eq!(blackwell ^ hopper, 1u64 << 46);
        for d in [hopper, blackwell] {
            assert_eq!(d & 0x3FFF, start_q as u64);
            assert_eq!((d >> 16) & 0x3FFF, lbo_q as u64);
            assert_eq!((d >> 32) & 0x3FFF, sbo_q as u64);
            assert_eq!((d >> 49) & 0x7, base_off as u64);
            assert_eq!((d >> 62) & 0x3, swizzle.desc_code());
        }

        let dtype = match kani::any::<u8>() % 7 {
            0 => MmaDType::Bf16,
            1 => MmaDType::F16,
            2 => MmaDType::Tf32,
            3 => MmaDType::F8E4M3,
            4 => MmaDType::F8E5M2,
            5 => MmaDType::NvFp4,
            _ => MmaDType::MxFp4,
        };
        let a_maj: bool = kani::any();
        let b_maj: bool = kani::any();
        let tile_m = if dtype.is_block_scaled_fp4() {
            if kani::any::<bool>() { 128 } else { 256 }
        } else {
            match kani::any::<u8>() % 3 {
                0 => 64,
                1 => 128,
                _ => 256,
            }
        };
        let n_steps: u32 = kani::any();
        kani::assume(n_steps >= 1 && n_steps <= 32);
        let tile_n = n_steps * 8;
        let id = encode_tcgen05_idesc_major(dtype, tile_m, tile_n, a_maj, b_maj);
        assert_eq!(((id >> 15) & 1) != 0, a_maj);
        assert_eq!(((id >> 16) & 1) != 0, b_maj);
        assert_eq!((id >> 17) & 0x3F, n_steps);
        if dtype.is_block_scaled_fp4() {
            assert_eq!((id >> 27) & 0x3, tile_m >> 7);
            assert_eq!((id >> 23) & 0x3, if dtype == MmaDType::MxFp4 { 1 } else { 0 });
        } else {
            assert_eq!((id >> 4) & 1, 1);
            assert_eq!((id >> 24) & 0x1F, tile_m >> 4);
        }
    }
}

#[cfg(test)]
mod kernel_symbol_tests {
    use super::{
        KernelDirectives, PTX_MMA_THROUGHPUT_MIN_VERSION, PtxKernel, PtxModule, PtxParam,
        PtxParamKind, PtxRegDecl, PtxType, kernel_symbol,
    };
    use rime_facts::TargetSm;

    #[test]
    fn kernel_symbol_is_concise_ptx_valid_and_collision_free() {
        let a = kernel_symbol("rime_gemm_bf16", "rime_gemm_s4_bf16_bf16_plain_none_clc_sm_103a");
        let b = kernel_symbol("rime_gemm_bf16", "rime_gemm_s4_bf16_bf16_swiglu_none_clc_sm_103a");
        assert!(a.starts_with("rime_gemm_bf16_"), "{a}");
        assert_eq!(a.len(), "rime_gemm_bf16_".len() + 12);
        assert!(a.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
        assert_eq!(a, kernel_symbol("rime_gemm_bf16", "rime_gemm_s4_bf16_bf16_plain_none_clc_sm_103a"));
        assert_ne!(a, b);
    }

    #[test]
    fn mma_throughput_pragma_requires_ptx_9_3_and_emits_bare_entry_directive() {
        let mk_mod = |ptx_version, mma_throughput| PtxModule {
            ptx_version,
            target_sm: TargetSm::Sm103a,
            mma_throughput,
            kernels: vec![PtxKernel {
                name: "rime_test_k".into(),
                params: vec![PtxParam { name: "p0".into(), kind: PtxParamKind::Scalar(PtxType::U64) }],
                directives: KernelDirectives {
                    reqntid: Some([32, 1, 1]),
                    ..KernelDirectives::default()
                },
                extern_shared_sym: None,
                reg_decls: vec![PtxRegDecl::named(PtxType::U64, &["%rd0"])],
                body: vec!["ret;".to_string()].into(),
            }],
        };

        // PTX < 9.3 refuses `.pragma "mma_throughput";`.
        assert!(mk_mod((9, 2), true).emit_text().is_err());
        assert!(mk_mod((8, 8), true).emit_text().is_err());

        // Plain kernel omits the pragma completely (never emits `"mma_throughput 0"`).
        let plain = mk_mod((8, 8), false).emit_text().expect("plain emits");
        assert!(!plain.contains("mma_throughput"), "{plain}");

        // PTX >= 9.3 emits bare `.pragma "mma_throughput";` inside `{ ... }` before `.reg`.
        let enabled = mk_mod(PTX_MMA_THROUGHPUT_MIN_VERSION, true)
            .emit_text()
            .expect("ptx 9.3 emits");
        assert!(enabled.starts_with(".version 9.3\n"), "{enabled}");
        let brace = enabled.find("\n{\n").expect("entry body open");
        let pragma = enabled.find("    .pragma \"mma_throughput\";\n").expect("bare pragma");
        let reg = enabled.find("    .reg ").expect("reg decl");
        assert!(brace < pragma && pragma < reg, "{enabled}");
    }
}
