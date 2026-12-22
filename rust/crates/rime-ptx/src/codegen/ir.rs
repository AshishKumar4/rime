//! Structured PTX IR for Rime's All-NVIDIA direct PTX compiler (`rime-ptx`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`). Models PTX modules, kernels, parameter ABIs
//! (including by-value `.param .align 64 .b8 [128]` `CUtensorMap` descriptors), typed virtual
//! registers, explicit SM/PTX ISA headers, and structured instructions across ALL NVIDIA GPU
//! generations (`sm_80`/`sm_86`/`sm_89`, `sm_90a`, `sm_100a`/`sm_103a`, `sm_120a`).

use std::fmt::Write as _;

use rime_facts::TargetSm;

/// PTX scalar storage type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtxType {
    Pred,
    B8,
    B16,
    B32,
    B64,
    B128,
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
}

/// Shared memory swizzle mode matching CUDA `CUtensorMapSwizzle` and WGMMA/tcgen05 descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwizzleMode {
    None,
    B32,
    B64,
    B128,
}

impl SwizzleMode {
    /// Canonical lowercase name accepted by `parse_swizzle` and `parse_tma_swizzle_name`.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::B32 => "b32",
            Self::B64 => "b64",
            Self::B128 => "b128",
        }
    }

    pub const fn bytes(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }

    /// WGMMA / tcgen05 shared-memory descriptor swizzle encoding (`bits [63:62]`).
    pub const fn desc_code(self) -> u64 {
        match self {
            Self::None => 0,
            Self::B128 => 1,
            Self::B64 => 2,
            Self::B32 => 3,
        }
    }

    /// Byte-offset XOR mask for NVIDIA TMA `Swizzle<B, 4, 3>` (`off ^ ((off >> 3) & mask)`).
    pub const fn tma_xor_mask(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 0x10,
            Self::B64 => 0x30,
            Self::B128 => 0x70,
        }
    }
}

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
    /// Structured emitted body statements (indentation-normalized lines, labels, and ops).
    pub body: Vec<String>,
}

/// Complete PTX module targeting one explicit `TargetSm` and exact PTX ISA version.
#[derive(Debug, Clone)]
pub struct PtxModule {
    pub ptx_version: (u32, u32),
    pub target_sm: TargetSm,
    pub kernels: Vec<PtxKernel>,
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
            if let Some([x, y, z]) = kernel.directives.reqntid {
                let _ = write!(out, "\n.reqntid {x}, {y}, {z}");
            }
            if let Some([x, y, z]) = kernel.directives.maxntid {
                let _ = write!(out, "\n.maxntid {x}, {y}, {z}");
            }
            if let Some(min_ctas) = kernel.directives.minnctapersm {
                let _ = write!(out, "\n.minnctapersm {min_ctas}");
            }
            if let Some([cx, cy, cz]) = kernel.directives.reqnctapercluster {
                let _ = write!(out, "\n.reqnctapercluster {cx}, {cy}, {cz}");
            }
            out.push_str("\n{\n");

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
            for item in &kernel.body {
                for line in item.lines() {
                    let trimmed = line.trim();
                    if trimmed.ends_with(':') || trimmed.is_empty() {
                        out.push_str(trimmed);
                        out.push('\n');
                    } else {
                        out.push_str("    ");
                        out.push_str(trimmed);
                        out.push('\n');
                    }
                }
            }
            out.push_str("}\n");
        }
        Ok(out)
    }
}

/// Derives canonical `(leading_dim_bytes, stride_dim_bytes)` for K-major WGMMA / tcgen05
/// shared-memory descriptors per PTX ISA §9.7.14.5.11 (core matrix = 8 rows × 16 bytes).
pub const fn swizzle_lbo_sbo(swizzle: SwizzleMode) -> (u32, u32) {
    match swizzle {
        SwizzleMode::None => (128, 128),
        SwizzleMode::B32 => (16, 256),
        SwizzleMode::B64 => (16, 512),
        SwizzleMode::B128 => (16, 1024),
    }
}

/// Derives canonical `(leading_dim_bytes, stride_dim_bytes)` for MN-major WGMMA / tcgen05
/// shared-memory descriptors (e.g. row-major `V[K, N]` loaded as TMA swizzle atoms along `N`,
/// per PTX ISA §9.7.14.5.11 Table 132).
pub const fn swizzle_mn_major_lbo_sbo(swizzle: SwizzleMode, k_rows: u32) -> (u32, u32) {
    let atom_bytes = match swizzle {
        SwizzleMode::None => 16,
        SwizzleMode::B32 => 32,
        SwizzleMode::B64 => 64,
        SwizzleMode::B128 => 128,
    };
    (k_rows.saturating_mul(atom_bytes), 8 * atom_bytes)
}

/// Encodes a 64-bit Hopper `wgmma` shared-memory matrix descriptor (`bit 46 = 0`)
/// from base SMEM offset, leading/stride byte offsets, and `SwizzleMode` (all in 16-byte units).
pub const fn encode_smem_matrix_desc(
    start_addr_bytes: u32,
    leading_dim_bytes: u32,
    stride_dim_bytes: u32,
    base_offset: u8,
    swizzle: SwizzleMode,
) -> u64 {
    let start_enc = ((start_addr_bytes >> 4) as u64) & 0x3FFF;
    let lbo_enc = ((leading_dim_bytes >> 4) as u64) & 0x3FFF;
    let sbo_enc = ((stride_dim_bytes >> 4) as u64) & 0x3FFF;
    let base_enc = (base_offset as u64) & 0x7;
    let swiz_enc = swizzle.desc_code() & 0x3;
    start_enc | (lbo_enc << 16) | (sbo_enc << 32) | (base_enc << 49) | (swiz_enc << 62)
}

/// Encodes a 64-bit Blackwell `tcgen05` shared-memory matrix descriptor (`bit 46 = 1` per PTX 8.7+
/// and verified against `nvgpu-lean` `tcgen05_gemm.cu`).
pub const fn encode_tcgen05_smem_desc(
    start_addr_bytes: u32,
    leading_dim_bytes: u32,
    stride_dim_bytes: u32,
    base_offset: u8,
    swizzle: SwizzleMode,
) -> u64 {
    encode_smem_matrix_desc(
        start_addr_bytes,
        leading_dim_bytes,
        stride_dim_bytes,
        base_offset,
        swizzle,
    ) | (1u64 << 46)
}

/// Emits a 14-bit masked SMEM matrix descriptor (`((addr >> 4) & 0x3FFF) | desc_base`) per PTX ISA
/// §9.7.14.5.11 so high generic/shared address bits never bleed into LBO bits `[29:16]`.
pub(crate) fn emit_smem_desc_addr(
    body: &mut Vec<String>,
    desc_reg: &str,
    desc_base_expr: &str,
    step_reg: &str,
    tmp64_reg: &str,
) {
    body.extend([
        format!("shr.u32 {step_reg}, {step_reg}, 4;"),
        format!("and.b32 {step_reg}, {step_reg}, 0x3FFF;"),
        format!("cvt.u64.u32 {tmp64_reg}, {step_reg};"),
        format!("or.b64 {desc_reg}, {tmp64_reg}, {desc_base_expr};"),
    ]);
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
/// clamping `n_wgs` to hardware CTA capacity `[2, 8]` (256..=1024 threads),
/// always 8-aligned in `[24, 232]` with `prod_dec * 128 * prod_wgs + cons_inc * 128 * cons_wgs <= 65536`.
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
    let entry_regs = if raw_entry > 240 { 240 } else { raw_entry };
    let prod_dec = if entry_regs < 40 {
        if entry_regs < 24 { 24 } else { entry_regs }
    } else {
        40
    };
    let rem = (entry_regs * n_wgs).saturating_sub(prod_dec * p_wgs);
    let raw_cons = (rem / c_wgs) / 8 * 8;
    let cons_inc = if raw_cons > 232 {
        232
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
    pub plan: crate::codegen::legalize::LegalizedIsaPlan,
    pub smem_bytes: u32,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub uses_tma: bool,
    pub formal_abi: crate::codegen::abi::FormalKernelAbi,
    pub module: PtxModule,
    pub ptx_text: String,
}

fn is_ptx_special_reg(token: &str) -> bool {
    matches!(
        token,
        "%tid"
            | "%ntid"
            | "%ctaid"
            | "%nctaid"
            | "%laneid"
            | "%warpid"
            | "%nwarpid"
            | "%smid"
            | "%nsmid"
            | "%gridid"
            | "%clusterid"
            | "%nclusterid"
            | "%cluster_ctaid"
            | "%cluster_nctaid"
            | "%cluster_ctarank"
            | "%cluster_nctarank"
            | "%clock"
            | "%clock64"
            | "%globaltimer"
    )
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

/// Pure-safe static PTX structural audit: verifies valid kernel entry symbol, every referenced
/// `%reg` in `kernel.body` is declared in `kernel.reg_decls` (or is an architectural special
/// register), forbids invalid 32-bit `cvta.shared.u32` / `cvta.to.shared` on `.shared` symbols in
/// `.address_size 64`, forbids invalid two-immediate `setp` operands, and requires at least one
/// global memory sink so `ptxas` cannot DCE the entire kernel body.
pub fn audit_kernel_ir(kernel: &PtxKernel) -> Result<(), String> {
    if !is_valid_ptx_symbol(&kernel.name) {
        return Err(format!("invalid PTX entry symbol {:?}", kernel.name));
    }
    let mut seen_params = std::collections::BTreeSet::<&str>::new();
    for param in &kernel.params {
        if !is_valid_ptx_symbol(&param.name) {
            return Err(format!(
                "kernel {}: invalid PTX param symbol {:?}",
                kernel.name, param.name
            ));
        }
        if !seen_params.insert(param.name.as_str()) {
            return Err(format!(
                "kernel {}: duplicate PTX parameter `{}`",
                kernel.name, param.name
            ));
        }
    }
    let mut declared = std::collections::BTreeMap::<String, PtxType>::new();
    for decl in &kernel.reg_decls {
        match decl {
            PtxRegDecl::Bank { ty, prefix, count } => {
                for idx in 0..*count {
                    let name = format!("{prefix}{idx}");
                    if declared.insert(name.clone(), *ty).is_some() {
                        return Err(format!(
                            "kernel {}: duplicate PTX register declaration `{name}`",
                            kernel.name
                        ));
                    }
                }
            }
            PtxRegDecl::Named { ty, names } => {
                for name in names {
                    if declared.insert(name.clone(), *ty).is_some() {
                        return Err(format!(
                            "kernel {}: duplicate PTX register declaration `{name}`",
                            kernel.name
                        ));
                    }
                }
            }
        }
    }

    let mut has_global_sink = false;
    let mut has_mbarrier_init = false;
    let mut has_async_proxy_fence = false;
    let mut has_tcgen05_alloc = false;
    let mut has_tcgen05_relinquish = false;
    let mut has_tcgen05_dealloc = false;
    let mut has_tcgen05_mma = false;
    let mut has_tcgen05_commit = false;
    let mut has_tcgen05_ld_st = false;
    let mut has_tcgen05_fence_before = false;
    let mut has_tcgen05_fence_after = false;
    let mut has_wgmma_async = false;
    let mut has_wgmma_fence = false;
    let mut has_wgmma_commit = false;
    let mut has_wgmma_wait = false;
    enum CfgStmt {
        Label,
        Branch { target: String, conditional: bool },
        Ret,
        SetMaxNRegDec,
        SetMaxNRegInc,
        FullCtaBarSync,
        Other,
    }
    let mut cfg_stmts: Vec<(usize, String, CfgStmt)> = Vec::new();
    let mut label_to_idx = std::collections::BTreeMap::<String, usize>::new();
    let mut defined_labels = std::collections::BTreeSet::<String>::new();
    let mut branch_targets: Vec<(usize, String)> = Vec::new();
    let mut line_idx = 0usize;
    for raw_item in &kernel.body {
      for raw in raw_item.lines() {
        line_idx += 1;
        let code = raw.split("//").next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        if let Some(lbl) = code.strip_suffix(':') {
            if lbl.is_empty()
                || !lbl
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
                || lbl.as_bytes()[0].is_ascii_digit()
            {
                return Err(format!(
                    "kernel {} line {line_idx}: invalid PTX label syntax `{lbl}`",
                    kernel.name,
                ));
            }
            if !defined_labels.insert(lbl.to_string()) {
                return Err(format!(
                    "kernel {} line {line_idx}: duplicate PTX label `{lbl}`",
                    kernel.name,
                ));
            }
            let pos = cfg_stmts.len();
            label_to_idx.insert(lbl.to_string(), pos);
            cfg_stmts.push((line_idx, code.to_string(), CfgStmt::Label));
            continue;
        }
        if code.contains("st.global.")
            || code.contains("red.global.")
            || code.contains("atom.global.")
            || code.contains(".global.shared::")
        {
            has_global_sink = true;
        }
        if code.contains("mbarrier.init.") {
            has_mbarrier_init = true;
        }
        if code.contains("fence.proxy.async.shared::cta") {
            has_async_proxy_fence = true;
        }
        if code.starts_with('@') && code.contains(".sync.aligned") {
            return Err(format!(
                "kernel {} line {line_idx}: predicated `.sync.aligned` collective instruction is illegal; use a warp-uniform branch: {code}",
                kernel.name,
            ));
        }
        if code.contains("tcgen05.alloc.") {
            has_tcgen05_alloc = true;
        }
        if code.contains("tcgen05.relinquish_alloc_permit.") {
            has_tcgen05_relinquish = true;
        }
        if code.contains("tcgen05.dealloc.") {
            has_tcgen05_dealloc = true;
        }
        if code.contains("tcgen05.mma.") {
            has_tcgen05_mma = true;
        }
        if code.contains("tcgen05.commit.") {
            has_tcgen05_commit = true;
        }
        if code.contains("tcgen05.ld.") || code.contains("tcgen05.st.") {
            has_tcgen05_ld_st = true;
        }
        if code.contains("tcgen05.fence::before_thread_sync") {
            has_tcgen05_fence_before = true;
        }
        if code.contains("tcgen05.fence::after_thread_sync") {
            has_tcgen05_fence_after = true;
        }
        if code.contains("wgmma.mma_async.") {
            has_wgmma_async = true;
        }
        if code.contains("wgmma.fence.sync.aligned") {
            has_wgmma_fence = true;
        }
        if code.contains("wgmma.commit_group.sync.aligned") {
            has_wgmma_commit = true;
        }
        if code.contains("wgmma.wait_group.sync.aligned") {
            has_wgmma_wait = true;
        }
        if code.contains("mbarrier.try_wait.parity") && !code.contains(".acquire.") {
            return Err(format!(
                "kernel {} line {line_idx}: mbarrier.try_wait.parity requires explicit .acquire memory ordering: {code}",
                kernel.name,
            ));
        }
        if code.contains("cvta.shared.u32") || code.contains("cvta.to.shared.") {
            return Err(format!(
                "kernel {} line {line_idx}: invalid cvta on .shared symbol in 64-bit PTX: {code}",
                kernel.name,
            ));
        }
        let is_predicated = code.starts_with('@');
        let op_part = if is_predicated {
            code.split_once(' ').map_or(code, |(_, rest)| rest.trim())
        } else {
            code
        };
        let cfg_kind = if let Some(rest) = op_part
            .strip_prefix("bra ")
            .or_else(|| op_part.strip_prefix("bra.uni "))
        {
            let target = rest.trim().trim_end_matches(';').trim();
            branch_targets.push((line_idx, target.to_string()));
            CfgStmt::Branch {
                target: target.to_string(),
                conditional: is_predicated,
            }
        } else if op_part == "ret;" && !is_predicated {
            CfgStmt::Ret
        } else if op_part.starts_with("setmaxnreg.dec.") {
            CfgStmt::SetMaxNRegDec
        } else if op_part.starts_with("setmaxnreg.inc.") {
            CfgStmt::SetMaxNRegInc
        } else if op_part.starts_with("bar.sync ") && !op_part.contains(',') {
            CfgStmt::FullCtaBarSync
        } else {
            CfgStmt::Other
        };
        cfg_stmts.push((line_idx, code.to_string(), cfg_kind));
        if op_part.starts_with("mov.u64 ")
            && let Some((_, rhs)) = op_part.split_once(',')
        {
            let src = rhs.trim().trim_end_matches(';').trim();
            let is_num = src.starts_with(|c: char| c.is_ascii_digit());
            let is_reg = src.starts_with('%');
            let is_smem = kernel
                .extern_shared_sym
                .as_deref()
                .is_some_and(|s| s == src);
            if !is_num && !is_reg && !is_smem && !seen_params.contains(src) {
                return Err(format!(
                    "kernel {} line {line_idx}: mov.u64 references undeclared symbol `{src}` in `{code}`",
                    kernel.name,
                ));
            }
        }
        if op_part.starts_with("ld.param.")
            && let Some((_, rhs)) = op_part.split_once('[')
            && let Some((inside, _)) = rhs.split_once(']')
        {
            let sym = inside.split('+').next().unwrap_or("").trim();
            if !seen_params.contains(sym) {
                return Err(format!(
                    "kernel {} line {line_idx}: ld.param references undeclared parameter `{sym}` in `{code}`",
                    kernel.name,
                ));
            }
        }
        if op_part.starts_with("setp.")
            && let Some((_, operands)) = op_part.split_once(' ')
        {
            let parts: Vec<&str> = operands
                .trim_end_matches(';')
                .split(',')
                .map(str::trim)
                .collect();
            if parts.len() == 3 && !parts[1].starts_with('%') && !parts[2].starts_with('%') {
                return Err(format!(
                    "kernel {} line {line_idx}: invalid two-immediate setp operands in `{code}`",
                    kernel.name,
                ));
            }
        }
        if op_part.starts_with("shfl.sync.")
            && op_part.contains(".b32")
            && let Some((_, operands)) = op_part.split_once(' ')
        {
            for operand in operands.trim_end_matches(';').split(',').take(2).map(str::trim) {
                if let Some(PtxType::F32) = declared.get(operand) {
                    return Err(format!(
                        "kernel {} line {line_idx}: shfl.sync.*.b32 requires .b32/.u32/.s32 register, got .f32 `{operand}`",
                        kernel.name,
                    ));
                }
            }
        }
        let bytes = code.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'%' {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
                {
                    i += 1;
                }
                let reg = &code[start..i];
                if !is_ptx_special_reg(reg) && !declared.contains_key(reg) {
                    return Err(format!(
                        "kernel {} line {line_idx}: undeclared PTX register {reg:?} in `{code}`",
                        kernel.name,
                    ));
                }
            } else {
                i += 1;
            }
        }
      }
    }
    for (line_no, target) in branch_targets {
        if !defined_labels.contains(&target) {
            return Err(format!(
                "kernel {} line {}: branch to undefined PTX label `{target}`",
                kernel.name, line_no
            ));
        }
    }
    let dec_seeds: Vec<usize> = cfg_stmts
        .iter()
        .enumerate()
        .filter_map(|(i, (_, _, k))| matches!(k, CfgStmt::SetMaxNRegDec).then_some(i))
        .collect();
    let inc_seeds: Vec<usize> = cfg_stmts
        .iter()
        .enumerate()
        .filter_map(|(i, (_, _, k))| matches!(k, CfgStmt::SetMaxNRegInc).then_some(i))
        .collect();
    if !dec_seeds.is_empty() || !inc_seeds.is_empty() {
        let reachable_from = |seeds: &[usize]| -> Vec<bool> {
            let n = cfg_stmts.len();
            let mut seen = vec![false; n];
            let mut queue = std::collections::VecDeque::new();
            for &s in seeds {
                if seen[s] {
                    continue;
                }
                seen[s] = true;
                queue.push_back(s);
            }
            while let Some(u) = queue.pop_front() {
                let mut push = |v: usize| {
                    if v < n && !seen[v] {
                        seen[v] = true;
                        queue.push_back(v);
                    }
                };
                match &cfg_stmts[u].2 {
                    CfgStmt::Ret => {}
                    CfgStmt::Branch {
                        target,
                        conditional,
                    } => {
                        if let Some(&t) = label_to_idx.get(target) {
                            push(t);
                        }
                        if *conditional {
                            push(u + 1);
                        }
                    }
                    _ => push(u + 1),
                }
            }
            seen
        };
        let reach_dec = reachable_from(&dec_seeds);
        let reach_inc = reachable_from(&inc_seeds);
        for (i, (line_no, stmt, kind)) in cfg_stmts.iter().enumerate() {
            if reach_dec[i] && reach_inc[i] {
                return Err(format!(
                    "kernel {} line {line_no}: setmaxnreg.dec and setmaxnreg.inc paths rejoin at `{stmt}` (triggers ptxas C7507 IGNORED_RAISE)",
                    kernel.name
                ));
            }
            if (reach_dec[i] || reach_inc[i]) && matches!(kind, CfgStmt::FullCtaBarSync) {
                return Err(format!(
                    "kernel {} line {line_no}: full-CTA `{stmt}` inside warp-specialized setmaxnreg region deadlocks; use named/counted bar.sync or mbarrier",
                    kernel.name
                ));
            }
        }
    }
    if has_mbarrier_init && !has_async_proxy_fence {
        return Err(format!(
            "kernel {}: mbarrier.init requires fence.proxy.async.shared::cta visibility fence",
            kernel.name
        ));
    }
    if has_tcgen05_mma && (!has_tcgen05_alloc || !has_tcgen05_commit) {
        return Err(format!(
            "kernel {}: tcgen05.mma requires tcgen05.alloc and tcgen05.commit",
            kernel.name
        ));
    }
    if has_wgmma_async && (!has_wgmma_fence || !has_wgmma_commit || !has_wgmma_wait) {
        return Err(format!(
            "kernel {}: wgmma.mma_async requires wgmma.fence, wgmma.commit_group, and wgmma.wait_group",
            kernel.name
        ));
    }
    if has_tcgen05_alloc && !has_tcgen05_relinquish {
        return Err(format!(
            "kernel {}: tcgen05.alloc requires tcgen05.relinquish_alloc_permit",
            kernel.name
        ));
    }
    if has_tcgen05_alloc && !has_tcgen05_dealloc {
        return Err(format!(
            "kernel {}: tcgen05.alloc requires symmetric tcgen05.dealloc before exit",
            kernel.name
        ));
    }
    if has_tcgen05_mma && has_tcgen05_ld_st && (!has_tcgen05_fence_before || !has_tcgen05_fence_after) {
        return Err(format!(
            "kernel {}: tcgen05.mma + tcgen05.ld/st requires tcgen05.fence::before_thread_sync and tcgen05.fence::after_thread_sync",
            kernel.name
        ));
    }
    if !has_global_sink {
        return Err(format!(
            "kernel {}: body has no global memory store/atomic sink (ptxas would DCE entire kernel)",
            kernel.name
        ));
    }
    Ok(())
}

/// Schedule-derived Rule 4 protocol audit linking an emitter's exact SMEM/TMA/TMEM parameters to
/// BOTH `rime-schedule::verify::verify_schedule` AND `rime-schedule::protocol::verify_protocol_trace`
/// across multiple ring wraps and a masked tail tile, driven directly by the actual emitted typed
/// PTX instructions (copy extents, slot/barrier bindings, predicates, parity, waits, and releases).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedProtocolAudit {
    pub target_sm: rime_facts::TargetSm,
    pub family: rime_schedule::ir::KernelFamily,
    pub stages: u32,
    pub consumers: u32,
    pub in_flight: u32,
    /// Planned transaction bytes expected per ring stage.
    pub stage_tx_bytes: u64,
    /// Optional one-time prologue transaction bytes (e.g. stationary Q or K/V load before the ring loop).
    pub prologue_tx_bytes: Option<u64>,
    /// Declared `(tmap_reg, bytes_per_tma_inst)` table derived from the emitted tile geometry so
    /// each emitted `cp.async.bulk.tensor.*` instruction credits its real hardware byte extent.
    pub tma_loads: Vec<(String, u64)>,
    pub smem_bytes: u32,
    pub threads_per_block: u32,
    pub cluster_ctas: u32,
    pub cta_group: u8,
    pub tmem_columns: u32,
    pub requires_proxy_fence: bool,
    pub requires_wgmma_wait_group: bool,
    pub requires_tcgen05_tmem: bool,
    pub requires_tma: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParityOperand {
    Imm(u32),
    Reg(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PredGuard {
    negated: bool,
    reg: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TypedPtxOp {
    Label(String),
    Branch {
        pred: Option<PredGuard>,
        target: String,
    },
    MovImm {
        pred: Option<PredGuard>,
        dst: String,
        val: u32,
    },
    MovReg {
        pred: Option<PredGuard>,
        dst: String,
        src: String,
    },
    AddImm {
        pred: Option<PredGuard>,
        dst: String,
        src: String,
        imm: u32,
    },
    MadLoImm {
        pred: Option<PredGuard>,
        dst: String,
        mul: String,
        stride: u32,
        base: String,
    },
    XorImm {
        pred: Option<PredGuard>,
        dst: String,
        src: String,
        imm: u32,
    },
    SetpImm {
        cmp: u8, // 0 = eq, 1 = lt, 2 = ge
        dst: String,
        src: String,
        imm: u32,
    },
    AndPred {
        dst: String,
        lhs: String,
        rhs: String,
    },
    MbarInit {
        bar_expr: String,
        arrivals: u32,
    },
    ProxyFence,
    MbarArriveExpectTx {
        pred: Option<PredGuard>,
        bar_expr: String,
        tx_bytes: u64,
    },
    MbarArrive {
        pred: Option<PredGuard>,
        bar_expr: String,
    },
    TmaLoad {
        pred: Option<PredGuard>,
        dst_expr: String,
        tmap_reg: String,
        bar_expr: String,
    },
    MbarWaitParity {
        pred: Option<PredGuard>,
        bar_expr: String,
        parity: ParityOperand,
    },
    WgmmaFence,
    WgmmaMma {
        acc_regs: Vec<String>,
        operand_regs: Vec<String>,
    },
    WgmmaCommit,
    WgmmaWait {
        max_pending: u32,
    },
    OtherRegs {
        pred: Option<PredGuard>,
        regs: Vec<String>,
    },
    Tcgen05Alloc {
        dst_expr: String,
        cols: u32,
        cta_group: u8,
    },
    Tcgen05Relinquish {
        cta_group: u8,
    },
    Tcgen05Mma {
        cta_group: u8,
    },
    Tcgen05Commit {
        bar_expr: String,
        cta_group: u8,
    },
    Tcgen05Dealloc {
        cols: u32,
        cta_group: u8,
    },
    ClusterArrive,
    ClusterWait,
    Ret,
}

fn split_pred_guard(stmt: &str) -> (Option<PredGuard>, &str) {
    let trimmed = stmt.trim();
    if let Some(after_at) = trimmed.strip_prefix('@') {
        let mut parts = after_at.splitn(2, char::is_whitespace);
        if let (Some(tok), Some(rest)) = (parts.next(), parts.next()) {
            let (negated, reg) = match tok.strip_prefix('!') {
                Some(r) => (true, r),
                None => (false, tok),
            };
            return (
                Some(PredGuard {
                    negated,
                    reg: reg.to_string(),
                }),
                rest.trim(),
            );
        }
    }
    (None, trimmed)
}

fn extract_bracket_expr(s: &str) -> Option<String> {
    let open = s.find('[')?;
    let close = s[open + 1..].find(']')? + open + 1;
    Some(s[open + 1..close].trim().to_string())
}

fn extract_last_bracket_expr(s: &str) -> Option<String> {
    let open = s.rfind('[')?;
    let close = s[open + 1..].find(']')? + open + 1;
    Some(s[open + 1..close].trim().to_string())
}

fn extract_all_regs(s: &str) -> Vec<String> {
    let mut regs = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            let reg = &s[start..i];
            if !is_ptx_special_reg(reg) {
                regs.push(reg.to_string());
            }
        } else {
            i += 1;
        }
    }
    regs
}

fn extract_wgmma_brace_regs(s: &str) -> (Vec<String>, Vec<String>) {
    let Some(open1) = s.find('{') else {
        return (Vec::new(), Vec::new());
    };
    let Some(rel_close1) = s[open1 + 1..].find('}') else {
        return (Vec::new(), Vec::new());
    };
    let close1 = open1 + 1 + rel_close1;
    let acc_regs = extract_all_regs(&s[open1 + 1..close1]);
    let rest = &s[close1 + 1..];
    let operand_regs = if let Some(open2) = rest.find('{')
        && let Some(rel_close2) = rest[open2 + 1..].find('}')
    {
        extract_all_regs(&rest[open2 + 1..open2 + 1 + rel_close2])
    } else {
        Vec::new()
    };
    (acc_regs, operand_regs)
}

fn parse_last_u64_operand(code: &str) -> Option<u64> {
    let stmt = code.trim().trim_end_matches(';');
    let last = stmt.rsplit(',').next()?.trim();
    last.parse::<u64>().ok()
}

fn parse_cta_group(code: &str) -> u8 {
    if code.contains("cta_group::2") { 2 } else { 1 }
}

fn parse_typed_ptx_ops(kernel: &PtxKernel) -> Result<Vec<TypedPtxOp>, String> {
    let mut ops = Vec::new();
    for item in &kernel.body {
        for raw in item.lines() {
            let code = raw.split("//").next().unwrap_or("").trim();
            if code.is_empty() {
                continue;
            }
            if let Some(lbl) = code.strip_suffix(':') {
                if !lbl.contains(char::is_whitespace) {
                    ops.push(TypedPtxOp::Label(lbl.to_string()));
                }
                continue;
            }
            let (pred, body) = split_pred_guard(code);
            let body_no_semi = body.trim_end_matches(';').trim();
            let is_wgmma_inst = body_no_semi.starts_with("wgmma.mma_async.")
                || body_no_semi.starts_with("wgmma.commit_group.sync.aligned")
                || body_no_semi.starts_with("wgmma.wait_group.sync.aligned")
                || body_no_semi.starts_with("wgmma.fence.sync.aligned");
            if !is_wgmma_inst {
                let regs = extract_all_regs(body_no_semi);
                if !regs.is_empty() {
                    ops.push(TypedPtxOp::OtherRegs {
                        pred: pred.clone(),
                        regs,
                    });
                }
            }
            if body_no_semi == "ret" {
                ops.push(TypedPtxOp::Ret);
                continue;
            }
            if let Some(target) = body_no_semi.strip_prefix("bra ") {
                ops.push(TypedPtxOp::Branch {
                    pred,
                    target: target.trim().to_string(),
                });
                continue;
            }
            if let Some(rest) = body_no_semi.strip_prefix("mov.u32 ") {
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() == 2 {
                    if let Ok(val) = parts[1].parse::<u32>() {
                        ops.push(TypedPtxOp::MovImm {
                            pred,
                            dst: parts[0].to_string(),
                            val,
                        });
                    } else if parts[1].starts_with('%') {
                        ops.push(TypedPtxOp::MovReg {
                            pred,
                            dst: parts[0].to_string(),
                            src: parts[1].to_string(),
                        });
                    }
                }
                continue;
            }
            if let Some(rest) = body_no_semi.strip_prefix("mad.lo.u32 ") {
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() == 4
                    && let Ok(stride) = parts[2].parse::<u32>()
                {
                    ops.push(TypedPtxOp::MadLoImm {
                        pred,
                        dst: parts[0].to_string(),
                        mul: parts[1].to_string(),
                        stride,
                        base: parts[3].to_string(),
                    });
                }
                continue;
            }
            if let Some(rest) = body_no_semi.strip_prefix("add.u32 ") {
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() == 3
                    && let Ok(imm) = parts[2].parse::<u32>()
                {
                    ops.push(TypedPtxOp::AddImm {
                        pred,
                        dst: parts[0].to_string(),
                        src: parts[1].to_string(),
                        imm,
                    });
                }
                continue;
            }
            if let Some(rest) = body_no_semi.strip_prefix("xor.b32 ") {
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() == 3
                    && let Ok(imm) = parts[2].parse::<u32>()
                {
                    ops.push(TypedPtxOp::XorImm {
                        pred,
                        dst: parts[0].to_string(),
                        src: parts[1].to_string(),
                        imm,
                    });
                }
                continue;
            }
            if body_no_semi.starts_with("setp.eq.u32 ")
                || body_no_semi.starts_with("setp.lt.u32 ")
                || body_no_semi.starts_with("setp.ge.u32 ")
            {
                let cmp = if body_no_semi.starts_with("setp.eq.u32 ") {
                    0
                } else if body_no_semi.starts_with("setp.lt.u32 ") {
                    1
                } else {
                    2
                };
                let rest = &body_no_semi[12..];
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() == 3
                    && let Ok(imm) = parts[2].parse::<u32>()
                {
                    ops.push(TypedPtxOp::SetpImm {
                        cmp,
                        dst: parts[0].to_string(),
                        src: parts[1].to_string(),
                        imm,
                    });
                }
                continue;
            }
            if let Some(rest) = body_no_semi.strip_prefix("and.pred ") {
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() == 3 {
                    ops.push(TypedPtxOp::AndPred {
                        dst: parts[0].to_string(),
                        lhs: parts[1].to_string(),
                        rhs: parts[2].to_string(),
                    });
                }
                continue;
            }
            if body_no_semi.starts_with("mbarrier.init.") {
                let bar_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable mbarrier.init `{body_no_semi}`", kernel.name)
                })?;
                let arrivals = parse_last_u64_operand(body_no_semi).unwrap_or(0) as u32;
                ops.push(TypedPtxOp::MbarInit { bar_expr, arrivals });
                continue;
            }
            if body_no_semi.starts_with("fence.proxy.async.shared::cta") {
                ops.push(TypedPtxOp::ProxyFence);
                continue;
            }
            if body_no_semi.starts_with("mbarrier.arrive.expect_tx.") {
                let bar_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable expect_tx barrier `{body_no_semi}`", kernel.name)
                })?;
                let tx_bytes = parse_last_u64_operand(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable expect_tx operand in `{body_no_semi}`", kernel.name)
                })?;
                ops.push(TypedPtxOp::MbarArriveExpectTx {
                    pred,
                    bar_expr,
                    tx_bytes,
                });
                continue;
            }
            if body_no_semi.starts_with("mbarrier.arrive.") {
                let bar_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable mbarrier.arrive `{body_no_semi}`", kernel.name)
                })?;
                ops.push(TypedPtxOp::MbarArrive { pred, bar_expr });
                continue;
            }
            if body_no_semi.starts_with("cp.async.bulk.tensor.") {
                // Format: `cp.async.bulk.tensor.{2d,3d}... [dst], [%rd_tmap_*, {...}], [bar];`
                let bar_expr = extract_last_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable TMA barrier `{body_no_semi}`", kernel.name)
                })?;
                let dst_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable TMA dst `{body_no_semi}`", kernel.name)
                })?;
                let first_close = body_no_semi.find(']').ok_or_else(|| {
                    format!("kernel {}: unparseable TMA dst `{body_no_semi}`", kernel.name)
                })?;
                let after_dst = &body_no_semi[first_close + 1..];
                let tmap_bracket = extract_bracket_expr(after_dst).ok_or_else(|| {
                    format!("kernel {}: unparseable TMA tensor-map `{body_no_semi}`", kernel.name)
                })?;
                let tmap_reg = tmap_bracket
                    .split(',')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                ops.push(TypedPtxOp::TmaLoad {
                    pred,
                    dst_expr,
                    tmap_reg,
                    bar_expr,
                });
                continue;
            }
            if body_no_semi.starts_with("mbarrier.try_wait.parity") && body_no_semi.contains(".acquire.") {
                let bar_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable mbarrier.try_wait `{body_no_semi}`", kernel.name)
                })?;
                let last_tok = body_no_semi.rsplit(',').next().unwrap_or("").trim();
                let parity = if let Ok(v) = last_tok.parse::<u32>() {
                    ParityOperand::Imm(v)
                } else {
                    ParityOperand::Reg(last_tok.to_string())
                };
                ops.push(TypedPtxOp::MbarWaitParity {
                    pred,
                    bar_expr,
                    parity,
                });
                continue;
            }
            if body_no_semi.starts_with("wgmma.fence.sync.aligned") {
                ops.push(TypedPtxOp::WgmmaFence);
            } else if body_no_semi.starts_with("wgmma.mma_async.") {
                let (acc_regs, operand_regs) = extract_wgmma_brace_regs(body_no_semi);
                ops.push(TypedPtxOp::WgmmaMma {
                    acc_regs,
                    operand_regs,
                });
            } else if body_no_semi.starts_with("wgmma.commit_group.sync.aligned") {
                ops.push(TypedPtxOp::WgmmaCommit);
            } else if body_no_semi.starts_with("wgmma.wait_group.sync.aligned") {
                let raw_n = body_no_semi
                    .split_whitespace()
                    .last()
                    .and_then(|tok| tok.parse::<u32>().ok())
                    .ok_or_else(|| {
                        format!(
                            "kernel {}: unparseable wgmma.wait_group count in `{body_no_semi}`",
                            kernel.name
                        )
                    })?;
                ops.push(TypedPtxOp::WgmmaWait { max_pending: raw_n });
            } else if body_no_semi.starts_with("tcgen05.alloc.") {
                let dst_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable tcgen05.alloc dst `{body_no_semi}`", kernel.name)
                })?;
                let cols = parse_last_u64_operand(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable tcgen05.alloc `{body_no_semi}`", kernel.name)
                })? as u32;
                ops.push(TypedPtxOp::Tcgen05Alloc {
                    dst_expr,
                    cols,
                    cta_group: parse_cta_group(body_no_semi),
                });
            } else if body_no_semi.starts_with("tcgen05.relinquish_alloc_permit.") {
                ops.push(TypedPtxOp::Tcgen05Relinquish {
                    cta_group: parse_cta_group(body_no_semi),
                });
            } else if body_no_semi.starts_with("tcgen05.mma.") {
                ops.push(TypedPtxOp::Tcgen05Mma {
                    cta_group: parse_cta_group(body_no_semi),
                });
            } else if body_no_semi.starts_with("tcgen05.commit.") {
                let bar_expr = extract_bracket_expr(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable tcgen05.commit `{body_no_semi}`", kernel.name)
                })?;
                ops.push(TypedPtxOp::Tcgen05Commit {
                    bar_expr,
                    cta_group: parse_cta_group(body_no_semi),
                });
            } else if body_no_semi.starts_with("tcgen05.dealloc.") {
                let cols = parse_last_u64_operand(body_no_semi).ok_or_else(|| {
                    format!("kernel {}: unparseable tcgen05.dealloc `{body_no_semi}`", kernel.name)
                })? as u32;
                ops.push(TypedPtxOp::Tcgen05Dealloc {
                    cols,
                    cta_group: parse_cta_group(body_no_semi),
                });
            } else if body_no_semi.starts_with("barrier.cluster.arrive") {
                ops.push(TypedPtxOp::ClusterArrive);
            } else if body_no_semi.starts_with("barrier.cluster.wait") {
                ops.push(TypedPtxOp::ClusterWait);
            }
        }
    }
    Ok(ops)
}

#[derive(Default, Clone)]
struct SymbolicRegs {
    regs: std::collections::HashMap<String, u32>,
    preds: std::collections::HashMap<String, bool>,
    smem_addr: std::collections::HashMap<String, (String, u64)>,
}

impl SymbolicRegs {
    fn resolve_smem_expr(&self, expr: &str) -> (String, u64) {
        let trimmed = expr.trim();
        if let Some((lhs, rhs)) = trimmed.split_once('+') {
            let reg = lhs.trim();
            let inline_off = rhs.trim().parse::<u64>().unwrap_or(0);
            if let Some((root, base_off)) = self.smem_addr.get(reg) {
                return (root.clone(), base_off.saturating_add(inline_off));
            }
            return (reg.to_string(), inline_off);
        }
        if let Some((root, base_off)) = self.smem_addr.get(trimmed) {
            return (root.clone(), *base_off);
        }
        (trimmed.to_string(), 0)
    }

    fn guard_active(&self, guard: &Option<PredGuard>) -> bool {
        match guard {
            None => true,
            Some(g) => match self.preds.get(&g.reg).copied() {
                Some(v) => if g.negated { !v } else { v },
                // Unknown runtime thread-id guards (e.g. `@%p_w0`, `@%p_issue`) are treated as
                // executing on the elected issuing lane when stepping protocol events.
                None => true,
            },
        }
    }

    fn eval_parity(&self, p: &ParityOperand) -> Result<u8, String> {
        let v = match p {
            ParityOperand::Imm(v) => *v,
            ParityOperand::Reg(r) => *self
                .regs
                .get(r)
                .ok_or_else(|| format!("uninitialized parity register `{r}`"))?,
        };
        if v > 1 {
            return Err(format!("invalid mbarrier parity value {v} (must be 0 or 1)"));
        }
        Ok(v as u8)
    }

    fn apply_scalar_op(&mut self, op: &TypedPtxOp) {
        match op {
            TypedPtxOp::MovImm { pred, dst, val } if self.guard_active(pred) => {
                self.regs.insert(dst.clone(), *val);
                self.smem_addr.remove(dst);
            }
            TypedPtxOp::MovReg { pred, dst, src } if self.guard_active(pred) => {
                if let Some(&v) = self.regs.get(src) {
                    self.regs.insert(dst.clone(), v);
                } else {
                    self.regs.remove(dst);
                }
                let resolved = self.resolve_smem_expr(src);
                self.smem_addr.insert(dst.clone(), resolved);
            }
            TypedPtxOp::AddImm { pred, dst, src, imm } if self.guard_active(pred) => {
                if let Some(&v) = self.regs.get(src) {
                    self.regs.insert(dst.clone(), v.wrapping_add(*imm));
                }
                if !self.regs.contains_key(src) || self.smem_addr.contains_key(src) {
                    let (root, base_off) = self.resolve_smem_expr(src);
                    self.smem_addr
                        .insert(dst.clone(), (root, base_off.saturating_add(u64::from(*imm))));
                }
            }
            TypedPtxOp::MadLoImm {
                pred,
                dst,
                mul,
                stride,
                base,
            } if self.guard_active(pred) => {
                if let Some(&mval) = self.regs.get(mul) {
                    let (root, base_off) = self.resolve_smem_expr(base);
                    let delta = u64::from(mval).saturating_mul(u64::from(*stride));
                    self.smem_addr
                        .insert(dst.clone(), (root, base_off.saturating_add(delta)));
                } else {
                    self.smem_addr.remove(dst);
                }
            }
            TypedPtxOp::XorImm { pred, dst, src, imm } if self.guard_active(pred) => {
                if let Some(&v) = self.regs.get(src) {
                    self.regs.insert(dst.clone(), v ^ *imm);
                }
                self.smem_addr.remove(dst);
            }
            TypedPtxOp::SetpImm { cmp, dst, src, imm } => {
                if let Some(&v) = self.regs.get(src) {
                    let res = match *cmp {
                        0 => v == *imm,
                        1 => v < *imm,
                        _ => v >= *imm,
                    };
                    self.preds.insert(dst.clone(), res);
                }
            }
            TypedPtxOp::AndPred { dst, lhs, rhs } => {
                if let (Some(&a), Some(&b)) = (self.preds.get(lhs), self.preds.get(rhs)) {
                    self.preds.insert(dst.clone(), a && b);
                }
            }
            _ => {}
        }
    }
}

fn target_capabilities_for_sm(
    sm: rime_facts::TargetSm,
) -> Result<rime_schedule::ir::TargetCapabilities, String> {
    let facts = crate::codegen::legalize::NvidiaTargetFacts::for_sm(sm)
        .map_err(|e| format!("failed to derive hardware capabilities for {sm}: {e:?}"))?;
    Ok(rime_schedule::ir::TargetCapabilities {
        max_smem_bytes: u64::from(facts.max_smem_bytes),
        max_threads_per_block: facts.max_threads_per_block,
        max_regs_per_thread: 255,
        max_sm_registers: 65_536,
        register_step: 8,
        max_cluster_ctas: facts.hw_cluster_ctas.max(1),
        max_tmem_columns: facts.max_tmem_columns,
        supports_tma: facts.supports_tma,
        supports_cta_group_2: matches!(sm, rime_facts::TargetSm::Sm100a | rime_facts::TargetSm::Sm103a),
    })
}

#[derive(Debug, Clone)]
struct ProtocolLoopRegion {
    start: usize,
    end: usize,
    has_arrive_tx: bool,
    has_wait_parity: bool,
}

fn find_innermost_protocol_loops(ops: &[TypedPtxOp]) -> Vec<ProtocolLoopRegion> {
    let mut label_pos: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (idx, op) in ops.iter().enumerate() {
        if let TypedPtxOp::Label(name) = op {
            label_pos.insert(name.as_str(), idx);
        }
    }
    let mut candidates = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        if let TypedPtxOp::Branch { pred: None, target } = op
            && let Some(&start) = label_pos.get(target.as_str())
            && start < idx
        {
            let slice = &ops[start..=idx];
            let has_arrive_tx = slice
                .iter()
                .any(|o| matches!(o, TypedPtxOp::MbarArriveExpectTx { .. }));
            let has_wait_parity = slice
                .iter()
                .any(|o| matches!(o, TypedPtxOp::MbarWaitParity { .. }));
            if has_arrive_tx || has_wait_parity {
                candidates.push(ProtocolLoopRegion {
                    start,
                    end: idx,
                    has_arrive_tx,
                    has_wait_parity,
                });
            }
        }
    }
    // Keep only innermost loops (drop outer loops like `L_GQA_LOOP` that strictly enclose a protocol loop).
    candidates
        .iter()
        .filter(|a| {
            !candidates
                .iter()
                .any(|b| b.start > a.start && b.end < a.end)
        })
        .cloned()
        .collect()
}

fn op_pred(op: &TypedPtxOp) -> Option<&PredGuard> {
    match op {
        TypedPtxOp::Branch { pred, .. }
        | TypedPtxOp::MovImm { pred, .. }
        | TypedPtxOp::MovReg { pred, .. }
        | TypedPtxOp::AddImm { pred, .. }
        | TypedPtxOp::MadLoImm { pred, .. }
        | TypedPtxOp::XorImm { pred, .. }
        | TypedPtxOp::MbarArriveExpectTx { pred, .. }
        | TypedPtxOp::MbarArrive { pred, .. }
        | TypedPtxOp::TmaLoad { pred, .. }
        | TypedPtxOp::MbarWaitParity { pred, .. }
        | TypedPtxOp::OtherRegs { pred, .. } => pred.as_ref(),
        _ => None,
    }
}

fn check_disjoint_smem_span(
    existing: &[(String, u64, u64)],
    root: &str,
    start: u64,
    end: u64,
    ctx: &str,
) -> Result<(), String> {
    for (er, es, ee) in existing {
        if er == root && start < *ee && *es < end {
            return Err(format!(
                "{ctx}: overlapping TMA SMEM spans on `{root}` ([{start}, {end}) vs [{es}, {ee}))"
            ));
        }
    }
    Ok(())
}

fn record_checked_tma_span(
    spans: &mut Vec<(String, u64, u64)>,
    root: String,
    start: u64,
    copy_bytes: u64,
    smem_budget: u64,
    ctx: &str,
) -> Result<(), String> {
    let end = start
        .checked_add(copy_bytes)
        .ok_or_else(|| format!("{ctx}: TMA SMEM span overflow"))?;
    if end > smem_budget {
        return Err(format!(
            "{ctx}: TMA SMEM span [{start}, {end}) exceeds allocated smem_bytes {smem_budget}"
        ));
    }
    check_disjoint_smem_span(spans, &root, start, end, ctx)?;
    spans.push((root, start, end));
    Ok(())
}

fn pred_reachable(
    pred: Option<&PredGuard>,
    sym: &SymbolicRegs,
    assumed: &[(usize, String, bool)],
) -> bool {
    let Some(g) = pred else {
        return true;
    };
    if let Some(&v) = sym.preds.get(&g.reg) {
        return if g.negated { !v } else { v };
    }
    if let Some((_, _, v)) = assumed.iter().rev().find(|(_, r, _)| r == &g.reg) {
        return if g.negated { !*v } else { *v };
    }
    true
}

/// Steps one pass of a slice of typed PTX instructions, honoring known forward skip branches
/// (e.g. `@%p_prefill bra L_PROD_ISSUE` and `@!%p_wrap bra L_NO_WRAP`) AND tracking path-scoped
/// predicate assumptions established by falling through an elected-lane guard (`@!%p1 bra L_WAIT_TMA`
/// establishes `%p1 == true` until `L_WAIT_TMA`, so any `@!%p1`-predicated op inside that block is
/// statically dead and never credited).
fn step_loop_pass<F>(
    ops: &[TypedPtxOp],
    start: usize,
    end: usize,
    sym: &mut SymbolicRegs,
    mut on_op: F,
) -> Result<(), String>
where
    F: FnMut(&TypedPtxOp, &SymbolicRegs) -> Result<(), String>,
{
    let mut labels: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (idx, op) in ops.iter().enumerate().take(end + 1).skip(start) {
        if let TypedPtxOp::Label(name) = op {
            labels.insert(name.as_str(), idx);
        }
    }
    let mut assumed: Vec<(usize, String, bool)> = Vec::new();
    let mut pc = start;
    while pc <= end {
        assumed.retain(|(end_pc, _, _)| pc < *end_pc);
        let op = &ops[pc];
        match op {
            TypedPtxOp::SetpImm { dst, .. } | TypedPtxOp::AndPred { dst, .. } => {
                assumed.retain(|(_, r, _)| r != dst);
            }
            TypedPtxOp::Branch {
                pred: Some(guard),
                target,
            } => {
                if let Some(&dst) = labels.get(target.as_str())
                    && dst > pc
                {
                    if sym.preds.contains_key(&guard.reg) {
                        if sym.guard_active(&Some(guard.clone())) {
                            pc = dst;
                            continue;
                        }
                    } else if let Some((_, _, known_v)) =
                        assumed.iter().rev().find(|(_, r, _)| r == &guard.reg)
                    {
                        let taken = if guard.negated { !*known_v } else { *known_v };
                        if taken {
                            pc = dst;
                            continue;
                        }
                    } else {
                        // Fall through an elected-lane skip branch: establishes `guard == false`
                        // (`reg == guard.negated`) on every instruction up to `dst`.
                        assumed.push((dst, guard.reg.clone(), guard.negated));
                    }
                }
            }
            _ => {}
        }
        let reachable = pred_reachable(op_pred(op), sym, &assumed);
        if reachable {
            if let Some(g) = op_pred(op)
                && matches!(
                    op,
                    TypedPtxOp::MbarArriveExpectTx { .. } | TypedPtxOp::TmaLoad { .. }
                )
                && !sym.preds.contains_key(&g.reg)
                && !assumed.iter().any(|(_, r, _)| r == &g.reg)
            {
                assumed.push((end + 1, g.reg.clone(), !g.negated));
            }
            sym.apply_scalar_op(op);
            on_op(op, sym)?;
        }
        pc += 1;
    }
    Ok(())
}

/// Verifies that emitted PTX `kernel` refines its schedule-derived `EmittedProtocolAudit`:
/// 1. Parses the actual emitted PTX body into typed instructions (`TypedPtxOp`).
/// 2. Symbolically steps the emitted prologue, multi-wrap ring loop(s), and epilogue — computing
///    real per-transfer TMA copy extents, real slot indices, real evaluated barrier wait parities,
///    and real WGMMA/tcgen05/cluster release ordering directly from the emitted instructions.
/// 3. Certifies the instruction-derived `KernelSchedule` against hardware `TargetCapabilities`
///    (strictly from `NvidiaTargetFacts::for_sm`, never widened) via `verify_schedule` AND the
///    instruction-derived `ProtocolAction` trace via `verify_protocol_trace`.
pub fn audit_emitted_protocol(
    kernel: &PtxKernel,
    audit: &EmittedProtocolAudit,
) -> Result<(), String> {
    use rime_schedule::ir::*;
    use rime_schedule::protocol::{ProtocolAction, RingLtsConfig, verify_protocol_trace};
    use rime_schedule::verify::verify_schedule;

    let typed = parse_typed_ptx_ops(kernel)?;
    let caps = target_capabilities_for_sm(audit.target_sm)?;
    if u64::from(audit.smem_bytes) > caps.max_smem_bytes {
        return Err(format!(
            "kernel {}: smem_bytes={} exceeds {} hardware limit {}",
            kernel.name, audit.smem_bytes, audit.target_sm, caps.max_smem_bytes
        ));
    }

    let tma_map: std::collections::HashMap<&str, u64> = audit
        .tma_loads
        .iter()
        .map(|(k, v)| (k.as_str(), *v))
        .collect();

    let mut first_mbar_init: Option<usize> = None;
    let mut mbar_init_count = 0u32;
    let mut first_proxy_fence: Option<usize> = None;
    let mut first_tma: Option<usize> = None;
    let mut last_mbar_wait: Option<usize> = None;
    let mut first_wgmma_fence: Option<usize> = None;
    let mut first_wgmma_commit: Option<usize> = None;
    let mut first_wgmma_wait: Option<usize> = None;
    let mut first_tmem_alloc: Option<usize> = None;
    let mut first_tmem_relinquish: Option<usize> = None;
    let mut first_tmem_commit: Option<usize> = None;
    let mut last_tmem_dealloc: Option<usize> = None;
    let mut tmem_alloc_cols: Vec<u32> = Vec::new();
    let mut tmem_dealloc_cols: Vec<u32> = Vec::new();
    let mut has_cta_group_2 = false;

    for (idx, op) in typed.iter().enumerate() {
        match op {
            TypedPtxOp::MbarInit { .. } => {
                first_mbar_init.get_or_insert(idx);
                mbar_init_count = mbar_init_count.saturating_add(1);
            }
            TypedPtxOp::ProxyFence => {
                first_proxy_fence.get_or_insert(idx);
            }
            TypedPtxOp::TmaLoad { .. } => {
                first_tma.get_or_insert(idx);
            }
            TypedPtxOp::MbarWaitParity { .. } => {
                last_mbar_wait = Some(idx);
            }
            TypedPtxOp::WgmmaFence => {
                first_wgmma_fence.get_or_insert(idx);
            }
            TypedPtxOp::WgmmaCommit => {
                first_wgmma_commit.get_or_insert(idx);
            }
            TypedPtxOp::WgmmaWait { .. } => {
                first_wgmma_wait.get_or_insert(idx);
            }
            TypedPtxOp::Tcgen05Alloc { cols, cta_group, .. } => {
                first_tmem_alloc.get_or_insert(idx);
                tmem_alloc_cols.push(*cols);
                if *cta_group == 2 {
                    has_cta_group_2 = true;
                }
            }
            TypedPtxOp::Tcgen05Relinquish { cta_group }
            | TypedPtxOp::Tcgen05Mma { cta_group }
            | TypedPtxOp::Tcgen05Commit { cta_group, .. } => {
                if matches!(op, TypedPtxOp::Tcgen05Relinquish { .. }) {
                    first_tmem_relinquish.get_or_insert(idx);
                }
                if matches!(op, TypedPtxOp::Tcgen05Commit { .. }) {
                    first_tmem_commit.get_or_insert(idx);
                }
                if *cta_group == 2 {
                    has_cta_group_2 = true;
                }
            }
            TypedPtxOp::Tcgen05Dealloc { cols, cta_group } => {
                last_tmem_dealloc = Some(idx);
                tmem_dealloc_cols.push(*cols);
                if *cta_group == 2 {
                    has_cta_group_2 = true;
                }
            }
            _ => {}
        }
    }

    if audit.requires_proxy_fence && first_proxy_fence.is_none() {
        return Err(format!(
            "kernel {}: protocol requires ProxyFence (`fence.proxy.async.shared::cta`)",
            kernel.name
        ));
    }
    if audit.requires_wgmma_wait_group {
        let (Some(f_i), Some(c_i), Some(w_i)) =
            (first_wgmma_fence, first_wgmma_commit, first_wgmma_wait)
        else {
            return Err(format!(
                "kernel {}: protocol requires WGMMA fence/commit_group/wait_group retirement",
                kernel.name
            ));
        };
        if !(f_i < c_i && c_i < w_i) {
            return Err(format!(
                "kernel {}: WGMMA retirement out of order (fence={f_i}, commit={c_i}, wait={w_i})",
                kernel.name
            ));
        }
    }
    if audit.requires_tcgen05_tmem {
        let (Some(a_i), Some(r_i), Some(c_i), Some(d_i)) = (
            first_tmem_alloc,
            first_tmem_relinquish,
            first_tmem_commit,
            last_tmem_dealloc,
        ) else {
            return Err(format!(
                "kernel {}: protocol requires complete tcgen05 alloc/relinquish/commit/dealloc lifecycle",
                kernel.name
            ));
        };
        if !(a_i < r_i && r_i < c_i && c_i < d_i) {
            return Err(format!(
                "kernel {}: tcgen05 TMEM lifecycle out of order (alloc={a_i}, rel={r_i}, commit={c_i}, dealloc={d_i})",
                kernel.name
            ));
        }
        if tmem_alloc_cols.is_empty()
            || tmem_dealloc_cols.is_empty()
            || tmem_alloc_cols.iter().any(|&c| c != audit.tmem_columns)
            || tmem_dealloc_cols.iter().any(|&c| c != audit.tmem_columns)
        {
            return Err(format!(
                "kernel {}: tcgen05 TMEM columns alloc={:?} dealloc={:?} mismatch planned {}",
                kernel.name, tmem_alloc_cols, tmem_dealloc_cols, audit.tmem_columns
            ));
        }
    }
    if audit.cta_group == 2 && !has_cta_group_2 {
        return Err(format!(
            "kernel {}: cta_group == 2 requires `cta_group::2` instructions",
            kernel.name
        ));
    }

    let ring_scope = if audit.cta_group == 2 && audit.cluster_ctas >= 2 {
        Scope::Cluster
    } else {
        Scope::Cta
    };
    // Identify real TMA protocol loop(s) in the emitted instruction stream before constructing
    // schedule roles so distinct Producer/Consumer roles reflect true two-loop warp specialization.
    let loops = find_innermost_protocol_loops(&typed);
    let (prod_loop, cons_loop): (Option<ProtocolLoopRegion>, Option<ProtocolLoopRegion>) =
        if loops.len() >= 2 {
            let prod = loops.iter().find(|l| l.has_arrive_tx).cloned();
            let cons = loops
                .iter()
                .find(|l| !l.has_arrive_tx && l.has_wait_parity)
                .cloned();
            (prod, cons)
        } else {
            (loops.first().cloned(), None)
        };
    let producer_threads = (audit.threads_per_block / 2)
        .max(32)
        .min(audit.threads_per_block);
    let consumer_threads = (audit.threads_per_block - producer_threads)
        .max(32)
        .min(audit.threads_per_block);
    let roles = if cons_loop.is_some() && audit.threads_per_block >= 256 {
        vec![
            RoleSpec {
                id: 0,
                kind: RoleKind::Producer,
                threads: producer_threads,
                reg_target: None,
            },
            RoleSpec {
                id: 1,
                kind: RoleKind::Consumer,
                threads: consumer_threads,
                reg_target: None,
            },
        ]
    } else {
        vec![RoleSpec {
            id: 0,
            kind: RoleKind::Uniform,
            threads: audit.threads_per_block,
            reg_target: None,
        }]
    };
    let prod_role = 0u32;
    let cons_role = if roles.len() > 1 { 1u32 } else { 0u32 };

    if audit.requires_tma {
        let (Some(init_i), Some(tma_i), Some(wait_i)) = (first_mbar_init, first_tma, last_mbar_wait)
        else {
            return Err(format!(
                "kernel {}: protocol requires TMA (`mbarrier.init` + `cp.async.bulk.tensor.*` + acquire wait)",
                kernel.name
            ));
        };
        if !(init_i < tma_i && tma_i < wait_i) {
            return Err(format!(
                "kernel {}: TMA lifecycle out of order (init={init_i}, tma={tma_i}, wait={wait_i})",
                kernel.name
            ));
        }
        if audit.stage_tx_bytes == 0 || prod_loop.is_none() {
            return Err(format!(
                "kernel {}: TMA protocol requires non-zero stage_tx_bytes and a TMA ring loop",
                kernel.name
            ));
        }
    }

    // Build schedule ops & LTS trace strictly from the actual emitted typed PTX instructions.
    let mut sched_ops: Vec<ScheduleOp> = Vec::new();
    let mut trace: Vec<ProtocolAction> = Vec::new();
    let mut effective_stages = audit.stages.max(1);
    let mut stage_bytes_cap = audit.stage_tx_bytes.max(16);
    let mut emitted_tx_per_tile = 0u64;

    if first_mbar_init.is_some() || !audit.requires_tma {
        sched_ops.push(ScheduleOp::BarrierInit {
            barrier: 0,
            role: prod_role,
        });
        sched_ops.push(ScheduleOp::BarrierInit {
            barrier: 1,
            role: prod_role,
        });
    }

    // Prologue symbolic execution before the first protocol loop.
    let prologue_end = prod_loop.as_ref().map(|l| l.start).unwrap_or(typed.len());
    let mut prologue_sym = SymbolicRegs::default();
    let mut pro_expect_tx: Option<(String, u64)> = None;
    let mut pro_tma_sum = 0u64;
    let mut pro_tma_spans: Vec<(String, u64, u64)> = Vec::new();
    let mut control_spans: Vec<(String, u64, u64)> = Vec::new();
    let mut pro_waited = false;
    if prologue_end > 0 {
        step_loop_pass(&typed, 0, prologue_end - 1, &mut prologue_sym, |op, s| {
            match op {
                TypedPtxOp::MbarInit { bar_expr, .. } => {
                    let (root, start) = s.resolve_smem_expr(bar_expr);
                    record_checked_tma_span(
                        &mut control_spans,
                        root,
                        start,
                        8,
                        u64::from(audit.smem_bytes),
                        &format!("kernel {} mbarrier.init `{bar_expr}`", kernel.name),
                    )?;
                }
                TypedPtxOp::ProxyFence => {
                    sched_ops.push(ScheduleOp::ProxyFence {
                        space: MemorySpace::Smem,
                        scope: Scope::Cta,
                        role: prod_role,
                    });
                    trace.push(ProtocolAction::ProxyFence);
                }
                TypedPtxOp::Tcgen05Alloc {
                    dst_expr,
                    cols,
                    cta_group,
                } => {
                    let (root, start) = s.resolve_smem_expr(dst_expr);
                    record_checked_tma_span(
                        &mut control_spans,
                        root,
                        start,
                        4,
                        u64::from(audit.smem_bytes),
                        &format!("kernel {} tcgen05.alloc `{dst_expr}`", kernel.name),
                    )?;
                    sched_ops.push(ScheduleOp::TmemAlloc {
                        alloc_id: 0,
                        columns: *cols,
                        cta_group: *cta_group,
                        role: cons_role,
                    });
                    trace.push(ProtocolAction::TmemAlloc { columns: *cols });
                }
                TypedPtxOp::Tcgen05Relinquish { .. } => {
                    trace.push(ProtocolAction::TmemRelinquishPermit);
                }
                TypedPtxOp::MbarArriveExpectTx {
                    bar_expr, tx_bytes, ..
                } => {
                    pro_expect_tx = Some((bar_expr.clone(), *tx_bytes));
                }
                TypedPtxOp::TmaLoad {
                    dst_expr,
                    tmap_reg,
                    bar_expr,
                    ..
                } => {
                    let b = tma_map.get(tmap_reg.as_str()).copied().ok_or_else(|| {
                        format!(
                            "kernel {}: undeclared prologue TMA tensor-map `{tmap_reg}`",
                            kernel.name
                        )
                    })?;
                    if dst_expr.is_empty() || dst_expr == bar_expr {
                        return Err(format!(
                            "kernel {}: invalid prologue TMA SMEM destination `{dst_expr}`",
                            kernel.name
                        ));
                    }
                    let (root, start) = s.resolve_smem_expr(dst_expr);
                    let pro_ctx = format!("kernel {} prologue", kernel.name);
                    record_checked_tma_span(
                        &mut pro_tma_spans,
                        root.clone(),
                        start,
                        b,
                        u64::from(audit.smem_bytes),
                        &pro_ctx,
                    )?;
                    check_disjoint_smem_span(&control_spans, &root, start, start + b, &pro_ctx)?;
                    if let Some((ref exp_bar, _)) = pro_expect_tx
                        && exp_bar != bar_expr
                    {
                        return Err(format!(
                            "kernel {}: prologue TMA `{tmap_reg}` targets `{bar_expr}`, expected `{exp_bar}`",
                            kernel.name
                        ));
                    }
                    pro_tma_sum = pro_tma_sum.saturating_add(b);
                }
                TypedPtxOp::MbarWaitParity {
                    bar_expr, parity, ..
                } => {
                    if let Some((ref exp_bar, exp_tx)) = pro_expect_tx
                        && exp_bar == bar_expr
                    {
                        let ph = s.eval_parity(parity)?;
                        if ph != 0 {
                            return Err(format!(
                                "kernel {}: prologue TMA wait on `{bar_expr}` has wrong parity {ph} (expected 0)",
                                kernel.name
                            ));
                        }
                        if pro_tma_sum != exp_tx {
                            return Err(format!(
                                "kernel {}: prologue TMA bytes ({pro_tma_sum} B) != expect_tx ({exp_tx} B)",
                                kernel.name
                            ));
                        }
                        pro_waited = true;
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
    }
    // In warp-specialized kernels (e.g. Hopper Attention), the consumer warpgroup waits on the
    // prologue TMA barrier between `prod_loop.end` and `cons_loop.start`.
    let mut cons_sym = prologue_sym.clone();
    if let (Some(p_loop), Some(c_loop)) = (prod_loop.as_ref(), cons_loop.as_ref()) {
        for op in &typed[p_loop.end + 1..c_loop.start] {
            cons_sym.apply_scalar_op(op);
            if let TypedPtxOp::MbarWaitParity {
                bar_expr, parity, ..
            } = op
                && let Some((ref exp_bar, exp_tx)) = pro_expect_tx
                && exp_bar == bar_expr
            {
                let ph = cons_sym.eval_parity(parity)?;
                if ph != 0 {
                    return Err(format!(
                        "kernel {}: consumer prologue TMA wait on `{bar_expr}` has wrong parity {ph} (expected 0)",
                        kernel.name
                    ));
                }
                if pro_tma_sum != exp_tx {
                    return Err(format!(
                        "kernel {}: prologue TMA bytes ({pro_tma_sum} B) != expect_tx ({exp_tx} B)",
                        kernel.name
                    ));
                }
                pro_waited = true;
            }
        }
    }
    if let Some(exp_pro) = audit.prologue_tx_bytes {
        match pro_expect_tx {
            Some((_, got_tx)) if got_tx == exp_pro && pro_tma_sum == exp_pro && pro_waited => {}
            other => {
                return Err(format!(
                    "kernel {}: prologue TMA mismatch: expected {exp_pro} B + parity-0 wait, got arrive={other:?} copy={pro_tma_sum} waited={pro_waited}",
                    kernel.name
                ));
            }
        }
    }

    let sim_tiles = (audit.stages.max(1) * 2 + 1) as usize;
    let total_tiles = sim_tiles as u64;

    if audit.requires_tma {
        let p_loop = prod_loop.as_ref().ok_or_else(|| {
            format!("kernel {}: missing TMA producer loop", kernel.name)
        })?;
        // Detect whether the TMA barrier inside the loop is static (e.g. `[%r_smem32 + N]`,
        // 1-slot ring as in attention backward) or stage-indexed (`[%r_tma_bar]`, etc.).
        let tma_bar_expr = typed[p_loop.start..=p_loop.end]
            .iter()
            .find_map(|o| match o {
                TypedPtxOp::MbarArriveExpectTx { bar_expr, .. } => Some(bar_expr.clone()),
                _ => None,
            })
            .ok_or_else(|| {
                format!(
                    "kernel {}: TMA loop missing `mbarrier.arrive.expect_tx`",
                    kernel.name
                )
            })?;
        let is_static_single_slot = tma_bar_expr.contains('+');
        if is_static_single_slot {
            effective_stages = 1;
        }
        if mbar_init_count < effective_stages {
            return Err(format!(
                "kernel {}: mbarrier.init count {mbar_init_count} < stages {effective_stages}",
                kernel.name
            ));
        }
        let mut prod_sym = prologue_sym.clone();

        let mut prod_acq_phase = vec![0u8; effective_stages as usize];
        let mut cons_acq_phase = vec![0u8; effective_stages as usize];
        let mut mma_bar_phase: std::collections::HashMap<(String, u32), u8> =
            std::collections::HashMap::new();
        let mut slot_tma_spans: std::collections::HashMap<u32, Vec<(String, u64, u64)>> =
            std::collections::HashMap::new();
        let mut empty_bar_used = false;

        enum ConsEvent {
            FullWait(u8),
            Tcgen05Mma,
            WgmmaMma {
                acc_regs: Vec<String>,
                operand_regs: Vec<String>,
            },
            WgmmaCommit,
            WgmmaWait(u32),
            RegUse(Vec<String>),
            EmptyArrive,
        }

        for tile in 0..sim_tiles {
            let is_last = tile + 1 == sim_tiles;
            let prod_slot = if is_static_single_slot {
                0u32
            } else {
                prod_sym.regs.get("%r_stage").copied().unwrap_or(0)
            };
            if prod_slot >= effective_stages {
                return Err(format!(
                    "kernel {}: producer ring slot {prod_slot} >= stages {effective_stages} on tile {tile}",
                    kernel.name
                ));
            }
            let p_si = prod_slot as usize;

            // Step actual emitted producer loop instructions for tile `tile`.
            // In single-loop kernels (`cons_loop.is_none()`), consumer events are recorded in the
            // same ordered `iter_cons_events` stream so both loop forms share ONE retirement tracker.
            let mut iter_arrive_tx: Option<u64> = None;
            let mut iter_tma_copies: Vec<u64> = Vec::new();
            let mut iter_tma_spans: Vec<(String, u64, u64)> = Vec::new();
            let mut iter_empty_wait_phase: Option<u8> = None;
            let mut iter_mma_bar_waits: Vec<(String, u8)> = Vec::new();
            let mut iter_cons_events: Vec<ConsEvent> = Vec::new();

            step_loop_pass(&typed, p_loop.start, p_loop.end, &mut prod_sym, |op, s| {
                match op {
                    TypedPtxOp::MbarWaitParity {
                        bar_expr, parity, ..
                    } => {
                        let ph = s.eval_parity(parity)?;
                        if *bar_expr == tma_bar_expr {
                            if cons_loop.is_none() {
                                iter_cons_events.push(ConsEvent::FullWait(ph));
                            }
                        } else if bar_expr.contains("empty") {
                            iter_empty_wait_phase = Some(ph);
                            empty_bar_used = true;
                        } else {
                            iter_mma_bar_waits.push((bar_expr.clone(), ph));
                        }
                    }
                    TypedPtxOp::MbarArriveExpectTx {
                        bar_expr, tx_bytes, ..
                    } => {
                        if *bar_expr == tma_bar_expr {
                            iter_arrive_tx = Some(*tx_bytes);
                        }
                    }
                    TypedPtxOp::TmaLoad {
                        dst_expr,
                        tmap_reg,
                        bar_expr,
                        ..
                    } => {
                        let b = tma_map.get(tmap_reg.as_str()).copied().ok_or_else(|| {
                            format!(
                                "kernel {}: undeclared TMA tensor-map `{tmap_reg}` in loop",
                                kernel.name
                            )
                        })?;
                        if dst_expr.is_empty() || dst_expr == bar_expr {
                            return Err(format!(
                                "kernel {}: invalid TMA SMEM destination `{dst_expr}` on tile {tile}",
                                kernel.name
                            ));
                        }
                        let (root, start) = s.resolve_smem_expr(dst_expr);
                        let span_ctx = format!("kernel {} tile {tile} slot {prod_slot}", kernel.name);
                        record_checked_tma_span(
                            &mut iter_tma_spans,
                            root.clone(),
                            start,
                            b,
                            u64::from(audit.smem_bytes),
                            &span_ctx,
                        )?;
                        let end = start + b;
                        check_disjoint_smem_span(&control_spans, &root, start, end, &span_ctx)?;
                        check_disjoint_smem_span(&pro_tma_spans, &root, start, end, &span_ctx)?;
                        for (&other_slot, other_spans) in &slot_tma_spans {
                            if other_slot != prod_slot {
                                check_disjoint_smem_span(
                                    other_spans,
                                    &root,
                                    start,
                                    end,
                                    &span_ctx,
                                )?;
                            }
                        }
                        if *bar_expr != tma_bar_expr {
                            return Err(format!(
                                "kernel {}: TMA `{tmap_reg}` credits `{bar_expr}`, expected `{tma_bar_expr}`",
                                kernel.name
                            ));
                        }
                        iter_tma_copies.push(b);
                    }
                    TypedPtxOp::Tcgen05Mma { .. } => {
                        if cons_loop.is_none() {
                            iter_cons_events.push(ConsEvent::Tcgen05Mma);
                        }
                    }
                    TypedPtxOp::WgmmaMma {
                        acc_regs,
                        operand_regs,
                    } => {
                        if cons_loop.is_none() {
                            iter_cons_events.push(ConsEvent::WgmmaMma {
                                acc_regs: acc_regs.clone(),
                                operand_regs: operand_regs.clone(),
                            });
                        }
                    }
                    TypedPtxOp::WgmmaCommit => {
                        if cons_loop.is_none() {
                            iter_cons_events.push(ConsEvent::WgmmaCommit);
                        }
                    }
                    TypedPtxOp::WgmmaWait { max_pending } => {
                        if cons_loop.is_none() {
                            iter_cons_events.push(ConsEvent::WgmmaWait(*max_pending));
                        }
                    }
                    TypedPtxOp::OtherRegs { regs, .. } => {
                        if cons_loop.is_none() {
                            iter_cons_events.push(ConsEvent::RegUse(regs.clone()));
                        }
                    }
                    TypedPtxOp::MbarArrive { bar_expr, .. }
                        if bar_expr.contains("empty") && cons_loop.is_none() =>
                    {
                        iter_cons_events.push(ConsEvent::EmptyArrive);
                        empty_bar_used = true;
                    }
                    _ => {}
                }
                Ok(())
            })?;
            slot_tma_spans.entry(prod_slot).or_insert(iter_tma_spans);

            // In warp-specialized kernels, step actual consumer loop instructions into the same
            // ordered `iter_cons_events` tracker.
            let cons_slot = if let Some(ref c_loop) = cons_loop {
                let cs = if is_static_single_slot {
                    0u32
                } else {
                    cons_sym.regs.get("%r_stage").copied().unwrap_or(0)
                };
                if cs >= effective_stages {
                    return Err(format!(
                        "kernel {}: consumer ring slot {cs} >= stages {effective_stages} on tile {tile}",
                        kernel.name
                    ));
                }
                step_loop_pass(&typed, c_loop.start, c_loop.end, &mut cons_sym, |op, s| {
                    match op {
                        TypedPtxOp::MbarWaitParity {
                            bar_expr, parity, ..
                        } if *bar_expr == tma_bar_expr => {
                            let ph = s.eval_parity(parity)?;
                            iter_cons_events.push(ConsEvent::FullWait(ph));
                        }
                        TypedPtxOp::Tcgen05Mma { .. } => {
                            iter_cons_events.push(ConsEvent::Tcgen05Mma);
                        }
                        TypedPtxOp::WgmmaMma {
                            acc_regs,
                            operand_regs,
                        } => {
                            iter_cons_events.push(ConsEvent::WgmmaMma {
                                acc_regs: acc_regs.clone(),
                                operand_regs: operand_regs.clone(),
                            });
                        }
                        TypedPtxOp::WgmmaCommit => {
                            iter_cons_events.push(ConsEvent::WgmmaCommit);
                        }
                        TypedPtxOp::WgmmaWait { max_pending } => {
                            iter_cons_events.push(ConsEvent::WgmmaWait(*max_pending));
                        }
                        TypedPtxOp::OtherRegs { regs, .. } => {
                            iter_cons_events.push(ConsEvent::RegUse(regs.clone()));
                        }
                        TypedPtxOp::MbarArrive { bar_expr, .. } if bar_expr.contains("empty") => {
                            iter_cons_events.push(ConsEvent::EmptyArrive);
                            empty_bar_used = true;
                        }
                        _ => {}
                    }
                    Ok(())
                })?;
                cs
            } else {
                prod_slot
            };

            let tx_expected = iter_arrive_tx.ok_or_else(|| {
                format!(
                    "kernel {}: loop iteration {tile} emitted no expect_tx arrival on `{tma_bar_expr}`",
                    kernel.name
                )
            })?;
            if tile == 0 {
                emitted_tx_per_tile = tx_expected;
                stage_bytes_cap = stage_bytes_cap.max(tx_expected);
            } else if tx_expected != emitted_tx_per_tile {
                return Err(format!(
                    "kernel {}: inconsistent expect_tx across tiles ({tx_expected} vs {emitted_tx_per_tile})",
                    kernel.name
                ));
            }
            if tx_expected != audit.stage_tx_bytes {
                return Err(format!(
                    "kernel {}: emitted expect_tx={tx_expected} mismatches planned stage_tx_bytes={}",
                    kernel.name, audit.stage_tx_bytes
                ));
            }

            if let Some(empty_ph) = iter_empty_wait_phase {
                sched_ops.push(ScheduleOp::BarrierWait {
                    barrier: 1,
                    role: prod_role,
                    scope: ring_scope,
                    slot: prod_slot,
                    phase: empty_ph,
                });
            }

            let p_ph = prod_acq_phase[p_si];
            prod_acq_phase[p_si] ^= 1;
            sched_ops.push(ScheduleOp::RingAcquire {
                ring: 0,
                slot: prod_slot,
                phase: p_ph,
                for_producer: true,
                role: prod_role,
            });
            sched_ops.push(ScheduleOp::BarrierArrive {
                barrier: 0,
                role: prod_role,
                scope: ring_scope,
                slot: prod_slot,
                tx_bytes: tx_expected,
                masked_drain: false,
            });
            trace.push(ProtocolAction::ProducerBeginFill { masked: false });

            // Emit ONE AsyncCopy + ONE AsyncCopyCredit per ACTUAL emitted TMA load instruction!
            for &copy_bytes in &iter_tma_copies {
                sched_ops.push(ScheduleOp::AsyncCopy {
                    src: 0,
                    dst: 1,
                    ring: Some(0),
                    slot: prod_slot,
                    bytes: copy_bytes,
                    role: prod_role,
                    multicast_mask: 0,
                });
                trace.push(ProtocolAction::AsyncCopyCredit { bytes: copy_bytes });
            }

            sched_ops.push(ScheduleOp::RingRelease {
                ring: 0,
                slot: prod_slot,
                for_producer: true,
                role: prod_role,
            });

            // Unified ordered consumer ownership + WGMMA FIFO group/accumulator hazard tracker
            // for BOTH warp-specialized and single-loop kernels:
            // - releasing a slot ends consumer ownership immediately until a new acquire;
            // - every WGMMA registers its accumulator & operand registers into the uncommitted
            //   group, `wgmma.commit_group` pushes the group onto the FIFO queue, `wgmma.wait_group N`
            //   retires the oldest groups until at most `N` remain, and any non-WGMMA register
            //   access to an unretired group's registers fails immediately!
            let c_si = cons_slot as usize;
            let mut had_acquire = false;
            let mut acquired = false;
            let mut product_emitted = false;
            let mut saw_wgmma = false;
            let mut uncommitted_wgmma_regs: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut pending_wgmma_groups: Vec<std::collections::HashSet<String>> = Vec::new();
            for ev in &iter_cons_events {
                match ev {
                    ConsEvent::FullWait(wait_ph) => {
                        if acquired {
                            return Err(format!(
                                "kernel {}: duplicate full barrier wait while consumer still owns slot {cons_slot} on tile {tile}",
                                kernel.name
                            ));
                        }
                        sched_ops.push(ScheduleOp::BarrierWait {
                            barrier: 0,
                            role: cons_role,
                            scope: ring_scope,
                            slot: cons_slot,
                            phase: *wait_ph,
                        });
                        let c_ph = cons_acq_phase[c_si];
                        cons_acq_phase[c_si] ^= 1;
                        sched_ops.push(ScheduleOp::RingAcquire {
                            ring: 0,
                            slot: cons_slot,
                            phase: c_ph,
                            for_producer: false,
                            role: cons_role,
                        });
                        for c in 0..audit.consumers.max(1) {
                            trace.push(ProtocolAction::ConsumerAcquire {
                                consumer: c,
                                masked: false,
                            });
                        }
                        had_acquire = true;
                        acquired = true;
                    }
                    ConsEvent::Tcgen05Mma => {
                        if !acquired {
                            return Err(format!(
                                "kernel {}: consumer tcgen05 MMA emitted without active slot ownership on tile {tile}",
                                kernel.name
                            ));
                        }
                        if !product_emitted {
                            sched_ops.push(ScheduleOp::Product {
                                lhs: 0,
                                rhs: 1,
                                acc: 2,
                                m: 16,
                                n: 16,
                                k: 16,
                                cta_group: audit.cta_group,
                                role: cons_role,
                            });
                            product_emitted = true;
                        }
                    }
                    ConsEvent::WgmmaMma {
                        acc_regs,
                        operand_regs,
                    } => {
                        if !acquired {
                            return Err(format!(
                                "kernel {}: consumer WGMMA emitted without active slot ownership (before full wait or after slot release) on tile {tile}",
                                kernel.name
                            ));
                        }
                        for r in acc_regs.iter().chain(operand_regs.iter()) {
                            if pending_wgmma_groups.iter().any(|g| g.contains(r)) {
                                return Err(format!(
                                    "kernel {}: WGMMA accesses register `{r}` from an unretired committed WGMMA group on tile {tile}",
                                    kernel.name
                                ));
                            }
                        }
                        if !product_emitted {
                            sched_ops.push(ScheduleOp::Product {
                                lhs: 0,
                                rhs: 1,
                                acc: 2,
                                m: 16,
                                n: 16,
                                k: 16,
                                cta_group: audit.cta_group,
                                role: cons_role,
                            });
                            product_emitted = true;
                        }
                        saw_wgmma = true;
                        for r in acc_regs.iter().chain(operand_regs.iter()) {
                            uncommitted_wgmma_regs.insert(r.clone());
                        }
                    }
                    ConsEvent::WgmmaCommit => {
                        if !acquired || uncommitted_wgmma_regs.is_empty() {
                            return Err(format!(
                                "kernel {}: wgmma.commit_group emitted without owned pending WGMMA on tile {tile}",
                                kernel.name
                            ));
                        }
                        pending_wgmma_groups.push(std::mem::take(&mut uncommitted_wgmma_regs));
                    }
                    ConsEvent::WgmmaWait(max_pending) => {
                        if !acquired || !saw_wgmma {
                            return Err(format!(
                                "kernel {}: wgmma.wait_group emitted without owned WGMMA on tile {tile}",
                                kernel.name
                            ));
                        }
                        while pending_wgmma_groups.len() > *max_pending as usize {
                            pending_wgmma_groups.remove(0);
                        }
                    }
                    ConsEvent::RegUse(regs) => {
                        if !uncommitted_wgmma_regs.is_empty() || !pending_wgmma_groups.is_empty() {
                            for r in regs {
                                if uncommitted_wgmma_regs.contains(r)
                                    || pending_wgmma_groups.iter().any(|g| g.contains(r))
                                {
                                    return Err(format!(
                                        "kernel {}: instruction accesses WGMMA register `{r}` before its group retired via wgmma.wait_group on tile {tile}",
                                        kernel.name
                                    ));
                                }
                            }
                        }
                    }
                    ConsEvent::EmptyArrive => {
                        if !acquired {
                            return Err(format!(
                                "kernel {}: empty barrier arrival emitted without active slot ownership on tile {tile}",
                                kernel.name
                            ));
                        }
                        if audit.requires_wgmma_wait_group
                            && (!saw_wgmma
                                || !uncommitted_wgmma_regs.is_empty()
                                || !pending_wgmma_groups.is_empty())
                        {
                            return Err(format!(
                                "kernel {}: empty barrier arrival emitted with outstanding WGMMA groups (uncommitted={}, pending={}) on tile {tile}",
                                kernel.name,
                                !uncommitted_wgmma_regs.is_empty(),
                                pending_wgmma_groups.len()
                            ));
                        }
                        for c in 0..audit.consumers.max(1) {
                            trace.push(ProtocolAction::ConsumerWaitGroupRetire { consumer: c });
                            trace.push(ProtocolAction::ConsumerRelease { consumer: c });
                        }
                        sched_ops.push(ScheduleOp::RingRelease {
                            ring: 0,
                            slot: cons_slot,
                            for_producer: false,
                            role: cons_role,
                        });
                        // Ownership ends at release: forbid subsequent reads/MMAs until a new acquire.
                        acquired = false;
                        sched_ops.push(ScheduleOp::BarrierArrive {
                            barrier: 1,
                            role: cons_role,
                            scope: ring_scope,
                            slot: cons_slot,
                            tx_bytes: 0,
                            masked_drain: false,
                        });
                    }
                }
            }
            if !had_acquire {
                return Err(format!(
                    "kernel {}: loop iteration {tile} missing parity wait on `{tma_bar_expr}`",
                    kernel.name
                ));
            }
            if audit.requires_wgmma_wait_group
                && (!saw_wgmma
                    || !uncommitted_wgmma_regs.is_empty()
                    || !pending_wgmma_groups.is_empty())
            {
                return Err(format!(
                    "kernel {}: loop iteration {tile} ended with outstanding WGMMA groups (uncommitted={}, pending={})",
                    kernel.name,
                    !uncommitted_wgmma_regs.is_empty(),
                    pending_wgmma_groups.len()
                ));
            }
            if acquired {
                for c in 0..audit.consumers.max(1) {
                    trace.push(ProtocolAction::ConsumerWaitGroupRetire { consumer: c });
                    trace.push(ProtocolAction::ConsumerRelease { consumer: c });
                }
                sched_ops.push(ScheduleOp::RingRelease {
                    ring: 0,
                    slot: cons_slot,
                    for_producer: false,
                    role: cons_role,
                });
            }
            for (mbar, ph) in iter_mma_bar_waits {
                let key_slot = if mbar.contains('+') { 0 } else { cons_slot };
                let exp = mma_bar_phase.entry((mbar.clone(), key_slot)).or_insert(0);
                if ph != *exp {
                    return Err(format!(
                        "kernel {}: MMA barrier `{mbar}` slot {key_slot} wait parity {ph} != expected {} on tile {tile}",
                        kernel.name, *exp
                    ));
                }
                *exp ^= 1;
            }
            let _ = (is_last, empty_bar_used);
        }
    } else {
        // Non-TMA (Ampere/Ada `cp.async`) schedule: verify target geometry, SMEM, and ring wraps.
        trace.push(ProtocolAction::ProxyFence);
        let mut prod_acq_phase = vec![0u8; effective_stages as usize];
        let mut cons_acq_phase = vec![0u8; effective_stages as usize];
        for tile in 0..sim_tiles {
            let slot = (tile as u32) % effective_stages;
            let si = slot as usize;
            let p_ph = prod_acq_phase[si];
            prod_acq_phase[si] ^= 1;
            sched_ops.push(ScheduleOp::RingAcquire {
                ring: 0,
                slot,
                phase: p_ph,
                for_producer: true,
                role: prod_role,
            });
            sched_ops.push(ScheduleOp::BarrierArrive {
                barrier: 0,
                role: prod_role,
                scope: ring_scope,
                slot,
                tx_bytes: 0,
                masked_drain: false,
            });
            sched_ops.push(ScheduleOp::AsyncCopy {
                src: 0,
                dst: 1,
                ring: Some(0),
                slot,
                bytes: stage_bytes_cap,
                role: prod_role,
                multicast_mask: 0,
            });
            sched_ops.push(ScheduleOp::RingRelease {
                ring: 0,
                slot,
                for_producer: true,
                role: prod_role,
            });
            sched_ops.push(ScheduleOp::BarrierWait {
                barrier: 0,
                role: cons_role,
                scope: ring_scope,
                slot,
                phase: p_ph,
            });
            let c_ph = cons_acq_phase[si];
            cons_acq_phase[si] ^= 1;
            sched_ops.push(ScheduleOp::RingAcquire {
                ring: 0,
                slot,
                phase: c_ph,
                for_producer: false,
                role: cons_role,
            });
            sched_ops.push(ScheduleOp::Product {
                lhs: 0,
                rhs: 1,
                acc: 2,
                m: 16,
                n: 16,
                k: 16,
                cta_group: audit.cta_group,
                role: cons_role,
            });
            sched_ops.push(ScheduleOp::RingRelease {
                ring: 0,
                slot,
                for_producer: false,
                role: cons_role,
            });
            trace.push(ProtocolAction::ProducerBeginFill { masked: false });
            trace.push(ProtocolAction::AsyncCopyCredit { bytes: 0 });
            for c in 0..audit.consumers.max(1) {
                trace.push(ProtocolAction::ConsumerAcquire {
                    consumer: c,
                    masked: false,
                });
                trace.push(ProtocolAction::ConsumerWaitGroupRetire { consumer: c });
                trace.push(ProtocolAction::ConsumerRelease { consumer: c });
            }
        }
    }

    // Epilogue after the last protocol loop: only emit `ClusterPeerRelease` and `TmemDealloc`
    // when the actual emitted instructions perform them in order before exit.
    let epilogue_start = cons_loop
        .as_ref()
        .or(prod_loop.as_ref())
        .map(|l| l.end + 1)
        .unwrap_or(typed.len());
    let mut epi_cluster_arrived = false;
    let mut epi_peer_released = false;
    for op in &typed[epilogue_start..] {
        match op {
            TypedPtxOp::ClusterArrive => {
                epi_cluster_arrived = true;
            }
            TypedPtxOp::ClusterWait => {
                if epi_cluster_arrived && !epi_peer_released && audit.tmem_columns > 0 && audit.cta_group == 2 {
                    sched_ops.push(ScheduleOp::ClusterPeerRelease {
                        alloc_id: 0,
                        scope: Scope::Cluster,
                        role: cons_role,
                    });
                    trace.push(ProtocolAction::TmemPeerRelease);
                    epi_peer_released = true;
                }
            }
            TypedPtxOp::Tcgen05Dealloc { cols, cta_group } => {
                sched_ops.push(ScheduleOp::TmemDealloc {
                    alloc_id: 0,
                    columns: *cols,
                    cta_group: *cta_group,
                    role: cons_role,
                });
                trace.push(ProtocolAction::TmemDealloc { columns: *cols });
            }
            _ => {}
        }
    }

    let schedule = KernelSchedule {
        name: kernel.name.clone(),
        family: audit.family,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: [audit.cluster_ctas.max(1), 1, 1],
        block: [audit.threads_per_block, 1, 1],
        cluster: [audit.cluster_ctas.max(1), 1, 1],
        cta_group: audit.cta_group,
        roles,
        views: vec![
            TensorView {
                id: 0,
                dtype: ScalarDType::Bf16,
                shape: vec![16, 16],
                dim_names: vec!["M".into(), "K".into()],
                major_to_minor: vec![0, 1],
                space: MemorySpace::Gmem,
                swizzle: SwizzleMode::None,
                is_output: false,
                aliased_input: None,
            },
            TensorView {
                id: 1,
                dtype: ScalarDType::Bf16,
                shape: vec![16, 16],
                dim_names: vec!["K".into(), "N".into()],
                major_to_minor: vec![0, 1],
                space: MemorySpace::Gmem,
                swizzle: SwizzleMode::None,
                is_output: false,
                aliased_input: None,
            },
            TensorView {
                id: 2,
                dtype: ScalarDType::F32,
                shape: vec![16, 16],
                dim_names: vec!["M".into(), "N".into()],
                major_to_minor: vec![0, 1],
                space: MemorySpace::Gmem,
                swizzle: SwizzleMode::None,
                is_output: true,
                aliased_input: None,
            },
        ],
        barriers: vec![
            BarrierSpec {
                id: 0,
                scope: ring_scope,
                expected_arrivals: 1,
                track_tx_bytes: audit.requires_tma,
            },
            BarrierSpec {
                id: 1,
                scope: ring_scope,
                expected_arrivals: 1,
                track_tx_bytes: false,
            },
        ],
        rings: vec![RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages: effective_stages,
            bytes_per_stage: stage_bytes_cap,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: prod_role,
            consumer_role: cons_role,
        }],
        ops: sched_ops,
        requires_gradient_barrier: false,
    };

    verify_schedule(&schedule, caps).map_err(|e| {
        format!(
            "kernel {}: Stage 3 verify_schedule rejected instruction-derived schedule: {e:?}",
            kernel.name
        )
    })?;

    let cfg = RingLtsConfig {
        stages: effective_stages,
        consumers: audit.consumers.max(1),
        in_flight: audit.in_flight.min(effective_stages.saturating_sub(1)),
        total_tiles,
        tx_bytes_per_tile: if audit.requires_tma {
            emitted_tx_per_tile
        } else {
            0
        },
        cluster_ctas: audit.cluster_ctas.max(1),
        multicast_mask: 0,
        cta_group: audit.cta_group,
        uses_tmem: audit.tmem_columns > 0,
        tmem_columns: audit.tmem_columns,
    };
    verify_protocol_trace(cfg, &trace).map_err(|e| {
        format!(
            "kernel {}: Stage 3 verify_protocol_trace rejected instruction-derived trace: {e:?}",
            kernel.name
        )
    })?;
    Ok(())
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
                assert!((24..=232).contains(&p) && p.is_multiple_of(8));
                assert!((24..=232).contains(&c) && c.is_multiple_of(8));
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
        // Bit-exact match against nvgpu-lean `tc5mx.ptx` (M=128, N=64, idA=idB=0):
        assert_eq!(encode_tcgen05_idesc(MmaDType::NvFp4, 128, 64), 0x0810_0480);
        assert_eq!(encode_tcgen05_idesc(MmaDType::MxFp4, 128, 64), 0x0890_0480);
        assert!(MmaDType::NvFp4
            .mma_sync_instruction("{d}", "{a}", "{b}", "{c}", "%sa", "%sb")
            .contains("kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"));
        assert!(MmaDType::MxFp4
            .mma_sync_instruction("{d}", "{a}", "{b}", "{c}", "%sa", "%sb")
            .contains("kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"));
    }

    #[test]
    fn audit_kernel_ir_rejects_undeclared_param_symbol_and_uncommitted_mma() {
        let base = || PtxKernel {
            name: "test_k".into(),
            params: vec![PtxParam {
                name: "out_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            }],
            directives: KernelDirectives::default(),
            extern_shared_sym: Some("smem_buf".into()),
            reg_decls: vec![PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1"])],
            body: vec![
                "ld.param.u64 %rd0, [out_ptr];".into(),
                "mov.u64 %rd1, smem_buf;".into(),
                "st.global.u64 [%rd0], %rd1;".into(),
                "ret;".into(),
            ],
        };
        assert!(audit_kernel_ir(&base()).is_ok());

        let mut bad_param = base();
        bad_param.body[0] = "ld.param.u64 %rd0, [missing_ptr];".into();
        assert!(audit_kernel_ir(&bad_param).is_err());

        let mut bad_mov = base();
        bad_mov.body[1] = "mov.u64 %rd1, missing_tmap;".into();
        assert!(audit_kernel_ir(&bad_mov).is_err());

        let mut bad_wgmma = base();
        bad_wgmma.body.insert(2, "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%rd0}, %rd1, %rd1, 1;".into());
        assert!(audit_kernel_ir(&bad_wgmma).is_err());

        // Disjoint producer (`setmaxnreg.dec` -> `ret;`) and consumer (`setmaxnreg.inc` -> `ret;`) passes.
        let disjoint = PtxKernel {
            name: "test_ws_ok".into(),
            params: vec![PtxParam {
                name: "out_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            }],
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: vec![
                PtxRegDecl::named(PtxType::Pred, &["%p0"]),
                PtxRegDecl::named(PtxType::U64, &["%rd0"]),
            ],
            body: vec![
                "ld.param.u64 %rd0, [out_ptr];".into(),
                "setp.eq.u64 %p0, %rd0, 0;".into(),
                "bar.sync 0;".into(),
                "@!%p0 bra L_CONS;".into(),
                "setmaxnreg.dec.sync.aligned.u32 40;".into(),
                "ret;".into(),
                "L_CONS:".into(),
                "setmaxnreg.inc.sync.aligned.u32 232;".into(),
                "bar.sync 1, 128;".into(),
                "st.global.u64 [%rd0], %rd0;".into(),
                "ret;".into(),
            ],
        };
        assert!(audit_kernel_ir(&disjoint).is_ok());

        // Rejoin between `setmaxnreg.dec` and `setmaxnreg.inc` MUST fail (ptxas C7507).
        let mut rejoin = disjoint.clone();
        rejoin.body[5] = "bra L_JOIN;".into();
        rejoin.body.insert(10, "L_JOIN:".into());
        assert!(audit_kernel_ir(&rejoin).is_err());

        // Full-CTA `bar.sync 0;` inside a specialized region MUST fail (deadlock).
        let mut dead_bar = disjoint;
        dead_bar.body[8] = "bar.sync 0;".into();
        assert!(audit_kernel_ir(&dead_bar).is_err());
    }

    #[test]
    fn audit_emitted_protocol_rejects_mutated_expect_tx_tmem_and_cluster_release() {
        use crate::codegen::gemm::{GemmCodegenSpec, emit_gemm_ptx};
        use rime_facts::TargetSm;

        let spec = GemmCodegenSpec {
            symbol: "rime_gemm_mut_test".into(),
            target_sm: TargetSm::Sm100a,
            dtype: MmaDType::Bf16,
            tile_m: 256,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: true,
            uses_pdl: false,
            swizzle: SwizzleMode::B128,
        };
        let generated = emit_gemm_ptx(&spec).expect("valid 2-CTA Blackwell GEMM emits");
        let a_bytes = u64::from(spec.dtype.checked_tile_bytes(128 * 64).unwrap());
        let b_bytes = u64::from(spec.dtype.checked_tile_bytes(64 * 64).unwrap());
        let atom_bytes = crate::codegen::tma::tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k);
        let audit = EmittedProtocolAudit {
            target_sm: spec.target_sm,
            family: rime_schedule::ir::KernelFamily::Gemm,
            stages: spec.stages,
            consumers: 1,
            in_flight: 0,
            stage_tx_bytes: a_bytes + b_bytes,
            prologue_tx_bytes: None,
            tma_loads: vec![
                ("%rd_tmap_a".into(), 128u64 * u64::from(atom_bytes)),
                ("%rd_tmap_b".into(), 64u64 * u64::from(atom_bytes)),
            ],
            smem_bytes: generated.smem_bytes,
            threads_per_block: generated.threads_per_block,
            cluster_ctas: 2,
            cta_group: 2,
            tmem_columns: generated.tmem_columns,
            requires_proxy_fence: true,
            requires_wgmma_wait_group: false,
            requires_tcgen05_tmem: true,
            requires_tma: true,
        };
        let base_kernel = generated.module.kernels[0].clone();
        assert!(audit_emitted_protocol(&base_kernel, &audit).is_ok());

        // Mutation 1: omit ONLY the B TMA transfer (`%rd_tmap_b`) -> barrier expects 24576 B,
        // actual emitted TMA transfers only supply 16384 B -> MUST FAIL!
        let mut missing_b = base_kernel.clone();
        let before_len = missing_b.body.len();
        missing_b
            .body
            .retain(|l| !(l.contains("cp.async.bulk.tensor.") && l.contains("%rd_tmap_b")));
        assert!(missing_b.body.len() < before_len);
        assert!(audit_emitted_protocol(&missing_b, &audit).is_err());

        // Mutation 2a: flip TMA wait parity operand from `%r14` to immediate `1` -> MUST FAIL!
        let mut bad_wait_parity = base_kernel.clone();
        let mut mutated_parity = false;
        for line in &mut bad_wait_parity.body {
            if line.contains("mbarrier.try_wait.parity") && line.contains("[%r_tma_bar]") {
                *line = line.replace(", %r14;", ", 1;");
                mutated_parity = true;
            }
        }
        assert!(mutated_parity);
        assert!(audit_emitted_protocol(&bad_wait_parity, &audit).is_err());

        // Mutation 2b: drop parity wrap flip (`xor.b32 %r14, %r14, 1`) -> fails on wrap tile!
        let mut no_wrap_flip = base_kernel.clone();
        let before_flip = no_wrap_flip.body.len();
        no_wrap_flip
            .body
            .retain(|l| !l.contains("xor.b32 %r14, %r14, 1"));
        assert!(no_wrap_flip.body.len() < before_flip);
        assert!(audit_emitted_protocol(&no_wrap_flip, &audit).is_err());

        // Mutation 3: alter `mbarrier.arrive.expect_tx` immediate byte count -> MUST FAIL!
        let mut bad_tx = base_kernel.clone();
        let mut mutated_tx = false;
        for line in &mut bad_tx.body {
            if line.contains("mbarrier.arrive.expect_tx.") {
                *line = line.replace(&format!("{}", a_bytes + b_bytes), &format!("{}", a_bytes + b_bytes + 64));
                mutated_tx = true;
            }
        }
        assert!(mutated_tx);
        assert!(audit_emitted_protocol(&bad_tx, &audit).is_err());

        // Mutation 4: alter `tcgen05.dealloc` column count -> MUST FAIL!
        let mut bad_tmem = base_kernel.clone();
        let mut mutated_tmem = false;
        for line in &mut bad_tmem.body {
            if line.contains("tcgen05.dealloc.") {
                *line = line.replace(&format!("{}", generated.tmem_columns), "32");
                mutated_tmem = true;
            }
        }
        assert!(mutated_tmem);
        assert!(audit_emitted_protocol(&bad_tmem, &audit).is_err());

        // Mutation 5: strip `barrier.cluster.wait` on 2-CTA kernel -> MUST FAIL!
        let mut bad_cluster = base_kernel.clone();
        bad_cluster.body.retain(|l| !l.contains("barrier.cluster.wait"));
        assert!(audit_emitted_protocol(&bad_cluster, &audit).is_err());

        // Mutation 6: prefix ONLY the B TMA transfer with `@!%p1` inside `@!%p1 bra L_WAIT_TMA;`
        // (unreachable on the elected lane!) -> B never executes -> MUST FAIL!
        let mut dead_pred_b = base_kernel.clone();
        let mut mutated_dead_b = false;
        for line in &mut dead_pred_b.body {
            if line.contains("cp.async.bulk.tensor.") && line.contains("%rd_tmap_b") {
                *line = format!("@!%p1 {line}");
                mutated_dead_b = true;
            }
        }
        assert!(mutated_dead_b);
        assert!(audit_emitted_protocol(&dead_pred_b, &audit).is_err());

        // Mutation 7: point B's TMA destination at A's SMEM slot (`[%r_sbase]`) -> MUST FAIL!
        let mut dup_dst_b = base_kernel.clone();
        let mut mutated_dup_dst = false;
        for line in &mut dup_dst_b.body {
            if line.contains("cp.async.bulk.tensor.") && line.contains("%rd_tmap_b") {
                *line = line.replace("[%r18]", "[%r_sbase]");
                mutated_dup_dst = true;
            }
        }
        assert!(mutated_dup_dst);
        assert!(audit_emitted_protocol(&dup_dst_b, &audit).is_err());

        // Mutation 8: shrink B's SMEM offset (`add.u32 %r18, %r_sbase, 16384` -> `8192`) so B's
        // physical span overlaps A's last 8192 bytes despite distinct operand names -> MUST FAIL!
        let mut overlap_b = base_kernel.clone();
        let mut mutated_overlap = false;
        for line in &mut overlap_b.body {
            if line.contains("add.u32 %r18, %r_sbase, 16384;") {
                *line = line.replace("16384", "8192");
                mutated_overlap = true;
            }
        }
        assert!(mutated_overlap);
        assert!(audit_emitted_protocol(&overlap_b, &audit).is_err());

        // Mutation 8b: widen stage stride (`mad.lo.u32 %r_sbase, %r_stage, 24576, %r6` -> `25600`)
        // so slot 1 stays inside allocated SMEM and disjoint from slot 0, yet its B copy overwrites
        // the live mbarrier arrays at 49152 and TMEM address slot at 49248 -> MUST FAIL!
        let mut clobber_ctrl = base_kernel;
        let mut mutated_stride = false;
        for line in &mut clobber_ctrl.body {
            if line.contains("mad.lo.u32 %r_sbase, %r_stage, 24576, %r6;") {
                *line = line.replace("24576", "25600");
                mutated_stride = true;
            }
        }
        assert!(mutated_stride);
        assert!(audit_emitted_protocol(&clobber_ctrl, &audit).is_err());

        // Mutation 9a: on Hopper `sm_90a` GEMM, move the empty-barrier arrival ABOVE
        // `wgmma.wait_group.sync.aligned 0;` -> MUST FAIL (release before retirement)!
        let hopper_spec = GemmCodegenSpec {
            symbol: "rime_gemm_bf16_sm90_mut".into(),
            target_sm: TargetSm::Sm90a,
            dtype: MmaDType::Bf16,
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            swizzle: SwizzleMode::B128,
        };
        let hopper_gen = emit_gemm_ptx(&hopper_spec).expect("valid Hopper GEMM");
        let h_a_bytes = 128u64 * 64 * 2;
        let h_b_bytes = 128u64 * 64 * 2;
        let h_atom = crate::codegen::tma::tma_atom_bytes(MmaDType::Bf16, SwizzleMode::B128, 64);
        let hopper_audit = EmittedProtocolAudit {
            target_sm: TargetSm::Sm90a,
            family: rime_schedule::ir::KernelFamily::Gemm,
            stages: 2,
            consumers: 2,
            in_flight: 0,
            stage_tx_bytes: h_a_bytes + h_b_bytes,
            prologue_tx_bytes: None,
            tma_loads: vec![
                ("%rd_tmap_a".into(), 128u64 * u64::from(h_atom)),
                ("%rd_tmap_b".into(), 128u64 * u64::from(h_atom)),
            ],
            smem_bytes: hopper_gen.smem_bytes,
            threads_per_block: hopper_gen.threads_per_block,
            cluster_ctas: 1,
            cta_group: 1,
            tmem_columns: 0,
            requires_proxy_fence: true,
            requires_wgmma_wait_group: true,
            requires_tcgen05_tmem: false,
            requires_tma: true,
        };
        assert!(audit_emitted_protocol(&hopper_gen.module.kernels[0], &hopper_audit).is_ok());
        let mut early_empty = hopper_gen.module.kernels[0].clone();
        let wait_pos = early_empty
            .body
            .iter()
            .position(|l| l.contains("wgmma.wait_group.sync.aligned"))
            .expect("wgmma.wait_group");
        let arr_pos = early_empty
            .body
            .iter()
            .position(|l| l.contains("mbarrier.arrive.release") && l.contains("%r_empty_bar"))
            .expect("empty arrive");
        assert!(arr_pos > wait_pos);
        let arr_line = early_empty.body.remove(arr_pos);
        early_empty.body.insert(wait_pos, arr_line);
        assert!(audit_emitted_protocol(&early_empty, &hopper_audit).is_err());

        // Mutation 9b: change ONLY `wgmma.wait_group.sync.aligned 0;` -> `1;` on Hopper GEMM so
        // 1 committed group stays in flight when empty arrival authorizes reuse -> MUST FAIL!
        let mut leaky_wait = hopper_gen.module.kernels[0].clone();
        let mut mutated_wait_n = false;
        for line in &mut leaky_wait.body {
            if line.contains("wgmma.wait_group.sync.aligned 0;") {
                *line = line.replace("0;", "1;");
                mutated_wait_n = true;
            }
        }
        assert!(mutated_wait_n);
        assert!(audit_emitted_protocol(&leaky_wait, &hopper_audit).is_err());

        // Mutation 9c: Forward Hopper Attention — move empty-barrier arrival immediately after
        // the FIRST `wgmma.wait_group 0` (QK) before PV reads V -> MUST FAIL (read after release)!
        let h_attn_spec = crate::codegen::attention::AttentionCodegenSpec {
            symbol: "rime_attn_fwd_sm90_mut".into(),
            target_sm: TargetSm::Sm90a,
            direction: crate::codegen::attention::AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            head_dim: 64,
            block_q: 64,
            block_kv: 64,
            stages: 2,
            gqa_ratio: 1,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: crate::codegen::attention::AttentionMask::Causal,
            softcap: false,
            swizzle: SwizzleMode::B128,
        };
        let h_attn_gen = crate::codegen::attention::emit_attention_ptx(&h_attn_spec)
            .expect("valid Hopper forward attention");
        let kv_atom = crate::codegen::tma::tma_atom_bytes(MmaDType::Bf16, SwizzleMode::B128, 64);
        let q_bytes = 64u64 * 64 * 2;
        let kv_bytes = 64u64 * 64 * 2;
        let h_attn_audit = EmittedProtocolAudit {
            target_sm: TargetSm::Sm90a,
            family: rime_schedule::ir::KernelFamily::Attention,
            stages: 2,
            consumers: 1,
            in_flight: 0,
            stage_tx_bytes: 2 * kv_bytes,
            prologue_tx_bytes: Some(q_bytes),
            tma_loads: vec![
                ("%rd_tmap_q".into(), 64u64 * u64::from(kv_atom)),
                ("%rd_tmap_k".into(), 64u64 * u64::from(kv_atom)),
                ("%rd_tmap_v".into(), 64u64 * u64::from(kv_atom)),
            ],
            smem_bytes: h_attn_gen.smem_bytes,
            threads_per_block: h_attn_gen.threads_per_block,
            cluster_ctas: 1,
            cta_group: 1,
            tmem_columns: 0,
            requires_proxy_fence: true,
            requires_wgmma_wait_group: true,
            requires_tcgen05_tmem: false,
            requires_tma: true,
        };
        assert!(audit_emitted_protocol(&h_attn_gen.module.kernels[0], &h_attn_audit).is_ok());
        let mut early_attn_empty = h_attn_gen.module.kernels[0].clone();
        let first_wait_pos = early_attn_empty
            .body
            .iter()
            .position(|l| l.contains("wgmma.wait_group.sync.aligned"))
            .expect("first wgmma.wait_group");
        let empty_arr_pos = early_attn_empty
            .body
            .iter()
            .position(|l| l.contains("mbarrier.arrive.release") && l.contains("%r_empty_bar"))
            .expect("attention empty arrive");
        assert!(empty_arr_pos > first_wait_pos + 1);
        let empty_line = early_attn_empty.body.remove(empty_arr_pos);
        early_attn_empty.body.insert(first_wait_pos + 1, empty_line);
        assert!(audit_emitted_protocol(&early_attn_empty, &h_attn_audit).is_err());

        // Mutation 9e: Forward Hopper Attention — change ONLY the FIRST `wgmma.wait_group 0` (QK)
        // to `1` while leaving the second PV `wait_group 0` intact -> softmax reads unretired
        // `%f_s*` registers before QK retires -> MUST FAIL!
        let mut leaky_qk_wait = h_attn_gen.module.kernels[0].clone();
        let qk_wait_pos = leaky_qk_wait
            .body
            .iter()
            .position(|l| l.contains("wgmma.wait_group.sync.aligned 0;"))
            .expect("first QK wgmma.wait_group");
        leaky_qk_wait.body[qk_wait_pos] = leaky_qk_wait.body[qk_wait_pos].replace("0;", "1;");
        assert!(audit_emitted_protocol(&leaky_qk_wait, &h_attn_audit).is_err());

        // Mutation 9f: Forward Hopper Attention — insert `xor.b32 %r_p0, %r_p0, 1;` immediately
        // after the PV `wgmma.commit_group` and before its `wgmma.wait_group 0` -> overwrites an
        // in-flight RS operand via a specialized scalar opcode (`XorImm`) -> MUST FAIL!
        let mut clobber_rs_op = h_attn_gen.module.kernels[0].clone();
        let pv_commit_pos = clobber_rs_op
            .body
            .iter()
            .rposition(|l| l.contains("wgmma.commit_group.sync.aligned;"))
            .expect("PV wgmma.commit_group");
        clobber_rs_op
            .body
            .insert(pv_commit_pos + 1, "xor.b32 %r_p0, %r_p0, 1;".into());
        assert!(audit_emitted_protocol(&clobber_rs_op, &h_attn_audit).is_err());

        // Mutation 9d: Backward Hopper Attention (single Q loop) — change ONLY the final dQ
        // `wgmma.wait_group.sync.aligned 0;` -> `1;` -> MUST FAIL (unfinished dQ accumulators)!
        let h_bwd_spec = crate::codegen::attention::AttentionCodegenSpec {
            symbol: "rime_attn_bwd_sm90_mut".into(),
            target_sm: TargetSm::Sm90a,
            direction: crate::codegen::attention::AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            head_dim: 64,
            block_q: 64,
            block_kv: 64,
            stages: 2,
            gqa_ratio: 1,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: crate::codegen::attention::AttentionMask::Causal,
            softcap: false,
            swizzle: SwizzleMode::B128,
        };
        let h_bwd_gen = crate::codegen::attention::emit_attention_ptx(&h_bwd_spec)
            .expect("valid Hopper backward attention");
        let h_bwd_audit = EmittedProtocolAudit {
            target_sm: TargetSm::Sm90a,
            family: rime_schedule::ir::KernelFamily::Attention,
            stages: 2,
            consumers: 1,
            in_flight: 0,
            stage_tx_bytes: 2 * q_bytes,
            prologue_tx_bytes: Some(2 * kv_bytes),
            tma_loads: vec![
                ("%rd_tmap_q".into(), 64u64 * u64::from(kv_atom)),
                ("%rd_tmap_do".into(), 64u64 * u64::from(kv_atom)),
                ("%rd_tmap_k".into(), 64u64 * u64::from(kv_atom)),
                ("%rd_tmap_v".into(), 64u64 * u64::from(kv_atom)),
            ],
            smem_bytes: h_bwd_gen.smem_bytes,
            threads_per_block: h_bwd_gen.threads_per_block,
            cluster_ctas: 1,
            cta_group: 1,
            tmem_columns: 0,
            requires_proxy_fence: true,
            requires_wgmma_wait_group: true,
            requires_tcgen05_tmem: false,
            requires_tma: true,
        };
        assert!(audit_emitted_protocol(&h_bwd_gen.module.kernels[0], &h_bwd_audit).is_ok());
        let mut leaky_bwd_dq = h_bwd_gen.module.kernels[0].clone();
        let last_wait_pos = leaky_bwd_dq
            .body
            .iter()
            .rposition(|l| l.contains("wgmma.wait_group.sync.aligned 0;"))
            .expect("final dQ wgmma.wait_group");
        leaky_bwd_dq.body[last_wait_pos] = leaky_bwd_dq.body[last_wait_pos].replace("0;", "1;");
        assert!(audit_emitted_protocol(&leaky_bwd_dq, &h_bwd_audit).is_err());

        // Mutation 10: target capabilities are NOT widened to the request (exceeding SM100 SMEM fails)!
        let mut over_smem = audit;
        over_smem.smem_bytes = 512 * 1024;
        assert!(audit_emitted_protocol(&generated.module.kernels[0], &over_smem).is_err());
    }
}

#[cfg(test)]
pub(crate) mod hopper_sim {
    use super::PtxKernel;
    use std::collections::{BTreeMap, HashMap};

    #[derive(Debug)]
    pub(crate) struct HopperProducerTrace {
        pub tid0_tx_count: usize,
        pub tid0_tma_count: usize,
        pub tid0_empty_polls: usize,
        pub non_issuer_empty_polls: usize,
        pub retired_non_issuers: usize,
    }

    #[derive(Clone)]
    struct ThreadState {
        tid: u32,
        pc: usize,
        regs: HashMap<String, u32>,
        preds: HashMap<String, bool>,
        hit_dec: bool,
        exited: bool,
    }

    fn eval_u32(tok: &str, regs: &HashMap<String, u32>) -> Result<u32, String> {
        let t = tok.trim();
        if let Some(v) = regs.get(t) {
            return Ok(*v);
        }
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            return u32::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid hex literal {t:?}"));
        }
        t.parse::<u32>()
            .or_else(|_| t.parse::<i64>().map(|v| v as u32))
            .map_err(|_| format!("unresolved u32 operand {t:?}"))
    }

    fn eval_bracket_addr(expr: &str, regs: &HashMap<String, u32>) -> Result<u32, String> {
        let start = expr
            .find('[')
            .ok_or_else(|| format!("missing '[' in {expr:?}"))?;
        let end = expr[start + 1..]
            .find(']')
            .ok_or_else(|| format!("missing ']' in {expr:?}"))?
            + start
            + 1;
        let inner = expr[start + 1..end].trim();
        if let Some((lhs, rhs)) = inner.split_once('+') {
            Ok(eval_u32(lhs, regs)?.wrapping_add(eval_u32(rhs, regs)?))
        } else {
            eval_u32(inner, regs)
        }
    }

    /// Executes the emitted Hopper producer warpgroup (`tid in 0..128`) directly over `kernel.body`
    /// under the adversarial schedule where producer warps `1..3` (`tid != 0`) are delayed right
    /// after `setmaxnreg.dec.sync.aligned.u32` until thread `0` and the consumer warpgroup finish
    /// all tiles (cycling `empty_bar[0]` back to phase `0`). Verifies single-lane issuance,
    /// zero empty-barrier polling by non-issuers, and deadlock-free termination for all 128 lanes.
    pub(crate) fn simulate_hopper_producer_ring(
        kernel: &PtxKernel,
        stages: u32,
        params: &[(&str, u32)],
    ) -> Result<HopperProducerTrace, String> {
        let mut labels: HashMap<&str, usize> = HashMap::new();
        for (i, line) in kernel.body.iter().enumerate() {
            let trimmed = line.trim();
            if let Some(lbl) = trimmed.strip_suffix(':') {
                labels.insert(lbl, i);
            }
        }
        let param_map: HashMap<&str, u32> = params.iter().copied().collect();
        let mut barriers: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
        let mut tid0_tx_count = 0usize;
        let mut tid0_tma_count = 0usize;
        let mut tid0_empty_polls = 0usize;
        let mut non_issuer_empty_polls = 0usize;

        let step_thread = |st: &mut ThreadState,
                           stop_at_dec: bool,
                           barriers: &mut BTreeMap<u32, (u32, u32)>,
                           tx_count: &mut usize,
                           tma_count: &mut usize,
                           empty_polls: &mut usize,
                           non_issuer_polls: &mut usize|
         -> Result<(), String> {
            let max_steps = 8192usize;
            for _ in 0..max_steps {
                if st.pc >= kernel.body.len() {
                    return Err(format!("tid {} fell off end of kernel body", st.tid));
                }
                let raw = kernel.body[st.pc].trim();
                st.pc += 1;
                if raw.is_empty() || raw.ends_with(':') {
                    continue;
                }
                let (pred_opt, stmt) = if let Some(rest) = raw.strip_prefix('@') {
                    let mut parts = rest.splitn(2, char::is_whitespace);
                    let guard = parts.next().unwrap_or("");
                    let body = parts.next().unwrap_or("").trim();
                    let active = if let Some(name) = guard.strip_prefix('!') {
                        !*st.preds
                            .get(name)
                            .ok_or_else(|| format!("tid {} unset pred {name}", st.tid))?
                    } else {
                        *st.preds
                            .get(guard)
                            .ok_or_else(|| format!("tid {} unset pred {guard}", st.tid))?
                    };
                    (Some(active), body)
                } else {
                    (None, raw)
                };
                if pred_opt == Some(false) {
                    continue;
                }
                let stmt = stmt.trim_end_matches(';').trim();
                if stmt == "ret" {
                    st.exited = true;
                    return Ok(());
                }
                if stmt.starts_with("setmaxnreg.dec.") {
                    st.hit_dec = true;
                    if stop_at_dec {
                        return Ok(());
                    }
                    continue;
                }
                if stmt.starts_with("setmaxnreg.inc.") {
                    return Err(format!(
                        "producer tid {} illegally reached consumer setmaxnreg.inc",
                        st.tid
                    ));
                }
                if let Some(target) = stmt.strip_prefix("bra ") {
                    let lbl = target.trim();
                    st.pc = *labels
                        .get(lbl)
                        .ok_or_else(|| format!("unknown branch target {lbl:?}"))?;
                    continue;
                }
                if stmt.starts_with("mbarrier.init.") {
                    if st.tid != 0 {
                        return Err(format!("non-zero tid {} initialized mbarrier", st.tid));
                    }
                    let addr = eval_bracket_addr(stmt, &st.regs)?;
                    let count_str = stmt
                        .rsplit(',')
                        .next()
                        .ok_or_else(|| format!("missing count in {stmt:?}"))?;
                    let count = eval_u32(count_str, &st.regs)?;
                    barriers.insert(addr, (count, 0));
                    continue;
                }
                if stmt.starts_with("mbarrier.arrive.expect_tx.") {
                    if st.tid != 0 {
                        return Err(format!(
                            "non-zero tid {} issued mbarrier.arrive.expect_tx",
                            st.tid
                        ));
                    }
                    let addr = eval_bracket_addr(stmt, &st.regs)?;
                    *tx_count += 1;
                    let empty_addr = addr + stages * 8;
                    if let Some((cnt, phase)) = barriers.get_mut(&empty_addr)
                        && *cnt == 128
                    {
                        // Consumer warpgroup drains this issued tile and toggles empty_bar phase.
                        *phase ^= 1;
                    }
                    continue;
                }
                if stmt.starts_with("cp.async.bulk.tensor.") {
                    if st.tid != 0 {
                        return Err(format!(
                            "non-zero tid {} issued cp.async.bulk.tensor",
                            st.tid
                        ));
                    }
                    *tma_count += 1;
                    continue;
                }
                if stmt.starts_with("mbarrier.try_wait.parity.") {
                    let after_op = stmt
                        .split_once(char::is_whitespace)
                        .map(|(_, r)| r.trim())
                        .ok_or_else(|| format!("malformed try_wait {stmt:?}"))?;
                    let parts: Vec<&str> = after_op.split(',').map(str::trim).collect();
                    if parts.len() != 3 {
                        return Err(format!("malformed try_wait args {stmt:?}"));
                    }
                    let dst_pred = parts[0];
                    let addr = eval_bracket_addr(parts[1], &st.regs)?;
                    let want_phase = eval_u32(parts[2], &st.regs)?;
                    let Some(&(_, cur_phase)) = barriers.get(&addr) else {
                        return Err(format!(
                            "tid {} polled uninitialized barrier addr {addr}",
                            st.tid
                        ));
                    };
                    if st.tid == 0 {
                        *empty_polls += 1;
                    } else {
                        *non_issuer_polls += 1;
                    }
                    st.preds.insert(dst_pred.into(), cur_phase != want_phase);
                    continue;
                }
                if stmt.starts_with("fence.")
                    || stmt.starts_with("bar.sync")
                    || stmt.starts_with("griddepcontrol.")
                    || stmt.starts_with("mov.u64 ")
                    || stmt.starts_with("cvta.")
                    || stmt.starts_with("ld.param.u64 ")
                    || stmt.starts_with("ld.param.f32 ")
                    || stmt.starts_with("mul.f32 ")
                {
                    continue;
                }
                if let Some(rest) = stmt.strip_prefix("cvt.u32.u64 ") {
                    let dst = rest.split(',').next().unwrap_or("").trim();
                    st.regs.insert(dst.into(), 0);
                    continue;
                }
                if let Some(rest) = stmt.strip_prefix("ld.param.u32 ") {
                    let (dst, src) = rest
                        .split_once(',')
                        .ok_or_else(|| format!("malformed ld.param.u32 {stmt:?}"))?;
                    let pname = src.trim().trim_start_matches('[').trim_end_matches(']').trim();
                    let val = *param_map
                        .get(pname)
                        .ok_or_else(|| format!("missing simulated param {pname:?}"))?;
                    st.regs.insert(dst.trim().into(), val);
                    continue;
                }
                if let Some(rest) = stmt.strip_prefix("mov.u32 ") {
                    let (dst, src) = rest
                        .split_once(',')
                        .ok_or_else(|| format!("malformed mov.u32 {stmt:?}"))?;
                    let val = match src.trim() {
                        "%tid.x" => st.tid,
                        "%ctaid.x" | "%ctaid.y" | "%ctaid.z" => 0,
                        other => eval_u32(other, &st.regs)?,
                    };
                    st.regs.insert(dst.trim().into(), val);
                    continue;
                }
                if let Some(rest) = stmt.strip_prefix("setp.") {
                    let (cmp_ty, operands) = rest
                        .split_once(char::is_whitespace)
                        .ok_or_else(|| format!("malformed setp {stmt:?}"))?;
                    let parts: Vec<&str> = operands.split(',').map(str::trim).collect();
                    if parts.len() != 3 {
                        return Err(format!("malformed setp operands {stmt:?}"));
                    }
                    let a = eval_u32(parts[1], &st.regs)?;
                    let b = eval_u32(parts[2], &st.regs)?;
                    let res = match cmp_ty {
                        "eq.u32" => a == b,
                        "ne.u32" => a != b,
                        "lt.u32" => a < b,
                        "le.u32" => a <= b,
                        "gt.u32" => a > b,
                        "ge.u32" => a >= b,
                        other => return Err(format!("unsupported setp {other:?}")),
                    };
                    st.preds.insert(parts[0].into(), res);
                    continue;
                }
                if let Some(rest) = stmt.strip_prefix("and.pred ") {
                    let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                    let a = *st.preds.get(parts[1]).unwrap_or(&false);
                    let b = *st.preds.get(parts[2]).unwrap_or(&false);
                    st.preds.insert(parts[0].into(), a && b);
                    continue;
                }
                if let Some((op, operands)) = stmt.split_once(char::is_whitespace) {
                    let parts: Vec<&str> = operands.split(',').map(str::trim).collect();
                    let res = match op {
                        "add.u32" => eval_u32(parts[1], &st.regs)?
                            .wrapping_add(eval_u32(parts[2], &st.regs)?),
                        "sub.u32" => eval_u32(parts[1], &st.regs)?
                            .wrapping_sub(eval_u32(parts[2], &st.regs)?),
                        "mul.lo.u32" => eval_u32(parts[1], &st.regs)?
                            .wrapping_mul(eval_u32(parts[2], &st.regs)?),
                        "div.u32" => {
                            let d = eval_u32(parts[2], &st.regs)?;
                            eval_u32(parts[1], &st.regs)? / d
                        }
                        "mad.lo.u32" => eval_u32(parts[1], &st.regs)?
                            .wrapping_mul(eval_u32(parts[2], &st.regs)?)
                            .wrapping_add(eval_u32(parts[3], &st.regs)?),
                        "and.b32" => eval_u32(parts[1], &st.regs)? & eval_u32(parts[2], &st.regs)?,
                        "shr.u32" => eval_u32(parts[1], &st.regs)? >> eval_u32(parts[2], &st.regs)?,
                        "shl.b32" => eval_u32(parts[1], &st.regs)? << eval_u32(parts[2], &st.regs)?,
                        "xor.b32" => eval_u32(parts[1], &st.regs)? ^ eval_u32(parts[2], &st.regs)?,
                        "min.u32" => eval_u32(parts[1], &st.regs)?.min(eval_u32(parts[2], &st.regs)?),
                        "max.u32" => eval_u32(parts[1], &st.regs)?.max(eval_u32(parts[2], &st.regs)?),
                        other => return Err(format!("unsupported PTX op in producer sim: {other:?} ({stmt:?})")),
                    };
                    st.regs.insert(parts[0].into(), res);
                    continue;
                }
                return Err(format!("unhandled PTX stmt in producer sim: {stmt:?}"));
            }
            Err(format!("tid {} exceeded {max_steps} steps (deadlock)", st.tid))
        };

        let mut threads: Vec<ThreadState> = (0..128)
            .map(|tid| ThreadState {
                tid,
                pc: 0,
                regs: HashMap::new(),
                preds: HashMap::new(),
                hit_dec: false,
                exited: false,
            })
            .collect();

        // Phase 1: all 128 producer threads execute prologue + collective setmaxnreg.dec.
        for st in &mut threads {
            step_thread(
                st,
                true,
                &mut barriers,
                &mut tid0_tx_count,
                &mut tid0_tma_count,
                &mut tid0_empty_polls,
                &mut non_issuer_empty_polls,
            )?;
            if !st.hit_dec {
                return Err(format!("producer tid {} exited before setmaxnreg.dec", st.tid));
            }
        }
        // Phase 2: thread 0 runs all tiles while warps 1..3 are delayed after setmaxnreg.dec.
        step_thread(
            &mut threads[0],
            false,
            &mut barriers,
            &mut tid0_tx_count,
            &mut tid0_tma_count,
            &mut tid0_empty_polls,
            &mut non_issuer_empty_polls,
        )?;
        if !threads[0].exited {
            return Err("producer tid 0 did not terminate".into());
        }
        // Phase 3: delayed non-issuer threads 1..128 resume after empty_bar[0] wrapped back to 0.
        let mut retired_non_issuers = 0usize;
        for st in &mut threads[1..] {
            step_thread(
                st,
                false,
                &mut barriers,
                &mut tid0_tx_count,
                &mut tid0_tma_count,
                &mut tid0_empty_polls,
                &mut non_issuer_empty_polls,
            )?;
            if !st.exited {
                return Err(format!("non-issuer tid {} did not terminate", st.tid));
            }
            retired_non_issuers += 1;
        }
        Ok(HopperProducerTrace {
            tid0_tx_count,
            tid0_tma_count,
            tid0_empty_polls,
            non_issuer_empty_polls,
            retired_non_issuers,
        })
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
        assert!(p >= 24 && p <= 232 && p % 8 == 0);
        assert!(c >= 24 && c <= 232 && c % 8 == 0);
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
