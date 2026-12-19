//! Vertical Slice #1 BF16 GEMM leaf kernel emitted directly as pure-Rust PTX.
//!
//! Scalar global-load + dynamic SMEM-tiled (`16x16`) + FP32 FMA leaf kernel targeting explicit
//! CUDA SM architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`).
//! Supports row-major / transposed operands, donated in-place accumulation (`C += A @ B`),
//! 2D grid-stride tiling within architectural CUDA grid limits (`grid.x <= 2^31-1`,
//! `grid.y <= 65535`, `grid.z <= 65535`), and a 64-byte aligned by-value `HostValue` metadata
//! struct with full 64-bit dimensions/strides and overflow-free tile iteration
//! (`cluster = (0, 0, 0)`). This leaf qualifies the base XLA FFI launch/dedup/bundle/record ABI
//! across all CUDA SMs; Hopper/Blackwell TMA `CUtensorMap` + cluster launch qualification lives in
//! Stage 4.

use rime_facts::{FactsError, TargetSm};

use crate::PtxError;

/// Entry symbol of the Vertical Slice #1 BF16 GEMM leaf kernel (64-byte `GemmLeafMeta` + 2D
/// grid-stride ABI).
pub const GEMM_BF16_LEAF_SYMBOL: &str = "rime_gemm_bf16_leaf_v2";

/// Tile edge length (`16x16` threads per block = 256 threads, 1024 B dynamic SMEM).
pub const GEMM_LEAF_TILE: u32 = 16;

/// Dynamic shared memory bytes required by `rime_gemm_bf16_leaf_v2` (2 x 16x16 bf16 tiles = 1024 B).
pub const GEMM_LEAF_SMEM_BYTES: u32 = 2 * GEMM_LEAF_TILE * GEMM_LEAF_TILE * 2;

/// Architectural CUDA grid dimension limits shared across `sm_80..sm_120a` (also matching
/// `XLA_FFI_Dim3`'s signed 32-bit fields).
pub const CUDA_MAX_GRID_X: u32 = i32::MAX as u32;
pub const CUDA_MAX_GRID_Y: u32 = 65_535;
pub const CUDA_MAX_GRID_Z: u32 = 65_535;

/// Flag bits in `GemmLeafMeta::flags`.
pub const FLAG_ACCUMULATE_INPLACE: u32 = 1 << 0;
pub const FLAG_TRANSPOSE_A: u32 = 1 << 1;
pub const FLAG_TRANSPOSE_B: u32 = 1 << 2;
/// Rounds `A @ B` to BF16 before adding `C` (matching `add(bf16(A @ B), C)` in XLA residual fusion).
pub const FLAG_ACCUMULATE_BF16_ROUNDED: u32 = 1 << 3;

/// By-value 64-byte host metadata struct passed to `rime_gemm_bf16_leaf_v2` as an XLA FFI
/// `HostValue`.
///
/// Preserves full 64-bit matrix extents and strides (`m`, `n`, `k`, `lda`, `ldb`, `ldc`) so
/// contracting or outer dimensions at or above `2^32` never truncate across the ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct GemmLeafMeta {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lda: u64,
    pub ldb: u64,
    pub ldc: u64,
    pub flags: u32,
    pub _pad: [u32; 3],
}

const _: () = {
    assert!(std::mem::size_of::<GemmLeafMeta>() == 64);
    assert!(std::mem::align_of::<GemmLeafMeta>() == 16);
    assert!(std::mem::offset_of!(GemmLeafMeta, m) == 0);
    assert!(std::mem::offset_of!(GemmLeafMeta, n) == 8);
    assert!(std::mem::offset_of!(GemmLeafMeta, k) == 16);
    assert!(std::mem::offset_of!(GemmLeafMeta, lda) == 24);
    assert!(std::mem::offset_of!(GemmLeafMeta, ldb) == 32);
    assert!(std::mem::offset_of!(GemmLeafMeta, ldc) == 40);
    assert!(std::mem::offset_of!(GemmLeafMeta, flags) == 48);
    assert!(std::mem::offset_of!(GemmLeafMeta, _pad) == 52);
    assert!(
        std::mem::offset_of!(GemmLeafMeta, _pad) + std::mem::size_of::<[u32; 3]>()
            == std::mem::size_of::<GemmLeafMeta>()
    );
};

/// Derives legal CUDA grid dimensions `[grid_x, grid_y, 1]` for an `(m, n)` BF16 GEMM output
/// mapped onto `16x16` tiles with 2D grid-stride iteration.
///
/// Always satisfies `1 <= grid_x <= CUDA_MAX_GRID_X` (`2^31 - 1`) and
/// `1 <= grid_y <= CUDA_MAX_GRID_Y` (`65_535`) so skinny or large matrices (such as
/// `M = 1_048_561, N = 1`) remain legal on every supported CUDA architecture without truncating
/// tiles.
#[inline]
pub const fn gemm_leaf_grid_dims(m: u64, n: u64) -> [u32; 3] {
    if m == 0 || n == 0 {
        return [1, 1, 1];
    }
    let tile = GEMM_LEAF_TILE as u64;
    let tiles_x = m_or_n_tiles(n, tile);
    let tiles_y = m_or_n_tiles(m, tile);
    let gx = if tiles_x > CUDA_MAX_GRID_X as u64 {
        CUDA_MAX_GRID_X
    } else {
        tiles_x as u32
    };
    let gy = if tiles_y > CUDA_MAX_GRID_Y as u64 {
        CUDA_MAX_GRID_Y
    } else {
        tiles_y as u32
    };
    [gx, gy, 1]
}

#[inline]
const fn m_or_n_tiles(extent: u64, tile: u64) -> u64 {
    (extent - 1) / tile + 1
}

/// Returns true iff `symbol` is a legal non-empty ASCII PTX kernel identifier.
pub fn is_valid_ptx_symbol(symbol: &str) -> bool {
    let mut bytes = symbol.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Emits pure-Rust PTX source for `rime_gemm_bf16_leaf_v2` targeting an explicit CUDA `TargetSm`.
pub fn emit_gemm_bf16_leaf_ptx(target: TargetSm) -> Result<String, PtxError> {
    emit_gemm_bf16_leaf_impl(target, GEMM_BF16_LEAF_SYMBOL, None)
}

/// Emits pure-Rust PTX for a shape- and layout-specialized 3-pointer (`param_a, param_b, param_c`)
/// BF16 GEMM kernel suitable for direct `xla::gpu::CustomKernelThunk` execution without a host
/// metadata argument.
pub fn emit_gemm_bf16_leaf_specialized_ptx(
    target: TargetSm,
    symbol: &str,
    meta: GemmLeafMeta,
) -> Result<String, PtxError> {
    if !is_valid_ptx_symbol(symbol) {
        return Err(PtxError::InvalidSymbol(symbol.to_string()));
    }
    const ALLOWED_FLAGS: u32 = FLAG_ACCUMULATE_INPLACE
        | FLAG_TRANSPOSE_A
        | FLAG_TRANSPOSE_B
        | FLAG_ACCUMULATE_BF16_ROUNDED;
    if (meta.flags & !ALLOWED_FLAGS) != 0 {
        return Err(PtxError::InvalidLeafMeta(format!(
            "unsupported flag bits: {:#x}",
            meta.flags
        )));
    }
    if (meta.flags & (FLAG_ACCUMULATE_INPLACE | FLAG_ACCUMULATE_BF16_ROUNDED))
        == (FLAG_ACCUMULATE_INPLACE | FLAG_ACCUMULATE_BF16_ROUNDED)
    {
        return Err(PtxError::InvalidLeafMeta(
            "FLAG_ACCUMULATE_INPLACE and FLAG_ACCUMULATE_BF16_ROUNDED are mutually exclusive"
                .into(),
        ));
    }
    if meta._pad != [0, 0, 0] {
        return Err(PtxError::InvalidLeafMeta(
            "reserved padding words must be zero".into(),
        ));
    }
    emit_gemm_bf16_leaf_impl(target, symbol, Some(meta))
}

fn emit_gemm_bf16_leaf_impl(
    target: TargetSm,
    symbol: &str,
    specialized: Option<GemmLeafMeta>,
) -> Result<String, PtxError> {
    let arch = target
        .ptx_arch_name()
        .ok_or(FactsError::NotCudaTarget { target })?;
    let (isa_major, isa_minor) = target
        .min_ptx_isa()
        .ok_or(FactsError::NotCudaTarget { target })?;

    let (meta_param_decl, meta_load_block) = match specialized {
        None => (
            ",\n    .param .align 16 .b8 param_meta[64]".to_string(),
            "    ld.param.u64 %rd3, [param_meta + 0];   // M\n\
             \x20   ld.param.u64 %rd4, [param_meta + 8];   // N\n\
             \x20   ld.param.u64 %rd5, [param_meta + 16];  // K\n\
             \x20   ld.param.u64 %rd6, [param_meta + 24];  // lda\n\
             \x20   ld.param.u64 %rd7, [param_meta + 32];  // ldb\n\
             \x20   ld.param.u64 %rd8, [param_meta + 40];  // ldc\n\
             \x20   ld.param.u32 %r0,  [param_meta + 48];  // flags"
                .to_string(),
        ),
        Some(meta) => (
            String::new(),
            format!(
                "    mov.u64 %rd3, {m};                    // M\n\
                 \x20   mov.u64 %rd4, {n};                    // N\n\
                 \x20   mov.u64 %rd5, {k};                    // K\n\
                 \x20   mov.u64 %rd6, {lda};                  // lda\n\
                 \x20   mov.u64 %rd7, {ldb};                  // ldb\n\
                 \x20   mov.u64 %rd8, {ldc};                  // ldc\n\
                 \x20   mov.u32 %r0,  {flags};                // flags",
                m = meta.m,
                n = meta.n,
                k = meta.k,
                lda = meta.lda,
                ldb = meta.ldb,
                ldc = meta.ldc,
                flags = meta.flags,
            ),
        ),
    };

    let acc_epilogue_block: &'static str = match specialized {
        None => {
            // Legacy runtime-metadata FFI leaf checks ONLY bit 0 (`FLAG_ACCUMULATE_INPLACE`),
            // matching `rime-ffi::handler`'s donation and CPU accumulation contracts.
            "    and.b32 %r16, %r0, 1;\n\
             \x20   setp.ne.u32 %p10, %r16, 0;\n\
             \x20   @!%p10 bra STORE_OUT;\n\
             \x20   ld.global.u16 %h4, [%rd16];\n\
             \x20   cvt.u32.u16 %r17, %h4;\n\
             \x20   shl.b32 %r17, %r17, 16;\n\
             \x20   mov.b32 %f3, %r17;\n\
             \x20   add.f32 %f0, %f0, %f3;"
        }
        Some(meta) if (meta.flags & FLAG_ACCUMULATE_BF16_ROUNDED) != 0 => {
            // Specialized XLA residual fusion: round `A @ B` to BF16 before adding `C`.
            "    cvt.rn.bf16.f32 %h5, %f0;\n\
             \x20   cvt.u32.u16 %r17, %h5;\n\
             \x20   shl.b32 %r17, %r17, 16;\n\
             \x20   mov.b32 %f0, %r17;\n\
             \x20   ld.global.u16 %h4, [%rd16];\n\
             \x20   cvt.u32.u16 %r17, %h4;\n\
             \x20   shl.b32 %r17, %r17, 16;\n\
             \x20   mov.b32 %f3, %r17;\n\
             \x20   add.f32 %f0, %f0, %f3;"
        }
        Some(meta) if (meta.flags & FLAG_ACCUMULATE_INPLACE) != 0 => {
            // Specialized FP32 in-place accumulation: add `C` in FP32 before rounding.
            "    ld.global.u16 %h4, [%rd16];\n\
             \x20   cvt.u32.u16 %r17, %h4;\n\
             \x20   shl.b32 %r17, %r17, 16;\n\
             \x20   mov.b32 %f3, %r17;\n\
             \x20   add.f32 %f0, %f0, %f3;"
        }
        Some(_) => "",
    };

    // Emit clean SSA-style PTX with 64-bit dimensions/strides, 2D CTA-uniform grid-stride tiling,
    // overflow-free remaining-extent guards on M/N/K, 32-bit shared offsets, strength-reduced tile
    // pointers, zero local memory/spills (`frame_bytes == 0`), and explicit `.maxntid 16, 16, 1`.
    // All arithmetic accumulates in FP32 with a single RN conversion to BF16 on store.
    let ptx = format!(
        r#".version {isa_major}.{isa_minor}
.target {arch}
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {sym}(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c{meta_param_decl}
)
.maxntid 16, 16, 1
{{
    .reg .pred %p<12>;
    .reg .b16 %h<6>;
    .reg .b32 %r<24>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<26>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];

{meta_load_block}

    mov.u32 %r1, %tid.x;                   // tx in [0, 16)
    mov.u32 %r2, %tid.y;                   // ty in [0, 16)
    mov.u32 %r3, %ctaid.x;                 // bx (N tile)
    mov.u32 %r4, %ctaid.y;                 // by (M tile)
    mov.u32 %r18, %nctaid.x;               // gridDim.x
    mov.u32 %r19, %nctaid.y;               // gridDim.y

    cvt.u64.u32 %rd20, %r18;
    shl.b64 %rd20, %rd20, 4;               // step_n = (u64)gridDim.x * 16
    cvt.u64.u32 %rd21, %r19;
    shl.b64 %rd21, %rd21, 4;               // step_m = (u64)gridDim.y * 16

    cvt.u64.u32 %rd22, %r3;
    shl.b64 %rd22, %rd22, 4;               // init_col_base = (u64)bx * 16
    cvt.u64.u32 %rd23, %r4;
    shl.b64 %rd23, %rd23, 4;               // init_row_base = (u64)by * 16

    and.b32 %r5, %r0, 2;                   // transpose_a
    setp.ne.u32 %p1, %r5, 0;
    and.b32 %r6, %r0, 4;                   // transpose_b
    setp.ne.u32 %p2, %r6, 0;

    // 32-bit shared memory base offset (`tile_a` at +0 [512 B], `tile_b` at +512 [512 B]).
    mov.u64 %rd17, smem;
    cvt.u32.u64 %r7, %rd17;                // smem_base (u32)

    // Thread's SMEM write offset: smem_base + (ty * 16 + tx) * 2
    shl.b32 %r8, %r2, 4;
    add.u32 %r8, %r8, %r1;
    shl.b32 %r8, %r8, 1;
    add.u32 %r8, %r7, %r8;                 // wr_a = &smem_a[ty][tx] (wr_b = wr_a + 512)

    // Strength-reduced inner-loop read bases:
    //   rd_a_base = smem_base + ty * 32      (step +2 per kk)
    //   rd_b_base = smem_base + 512 + tx * 2 (step +32 per kk)
    shl.b32 %r9, %r2, 5;
    add.u32 %r9, %r7, %r9;                 // rd_a_base
    shl.b32 %r10, %r1, 1;
    add.u32 %r10, %r7, %r10;
    add.u32 %r10, %r10, 512;               // rd_b_base

    // CTA-uniform 2D grid-stride outer loops over M tiles (`row_base`) and N tiles (`col_base`).
    mov.u64 %rd18, %rd23;                  // row_base = init_row_base
    setp.ge.u64 %p0, %rd18, %rd3;
    @%p0 bra DONE;

LOOP_M:
    sub.u64 %rd24, %rd3, %rd18;            // rem_m = M - row_base (>= 1)
    cvt.u64.u32 %rd10, %r2;                // (u64)ty
    setp.lt.u64 %p8, %rd10, %rd24;         // row_valid = (ty < rem_m)
    add.u64 %rd9, %rd18, %rd10;            // row = row_base + ty (multiple-of-16 base -> no wrap)

    mov.u64 %rd19, %rd22;                  // col_base = init_col_base
    setp.ge.u64 %p0, %rd19, %rd4;
    @%p0 bra LOOP_N_END;

LOOP_N:
    sub.u64 %rd25, %rd4, %rd19;            // rem_n = N - col_base (>= 1)
    cvt.u64.u32 %rd12, %r1;                // (u64)tx
    setp.lt.u64 %p9, %rd12, %rd25;         // col_valid = (tx < rem_n)
    add.u64 %rd11, %rd19, %rd12;           // col = col_base + tx (multiple-of-16 base -> no wrap)

    mov.f32 %f0, 0f00000000;               // acc = 0.0f
    mov.u64 %rd13, 0;                      // k0 = 0
    setp.eq.u64 %p0, %rd5, 0;
    @%p0 bra LOOP_K_END;

LOOP_K:
    // Invariant: k0 < K, so rem_k = K - k0 >= 1 without underflow; comparing lane < rem_k guards
    // k0 + lane < K without ever wrapping even at K == u64::MAX.
    sub.u64 %rd14, %rd5, %rd13;            // rem_k = K - k0

    // Load A[row, k0 + tx] -> smem_a[ty][tx]
    cvt.u64.u32 %rd15, %r1;                // (u64)tx
    setp.lt.u64 %p4, %rd15, %rd14;         // tx < rem_k
    and.pred %p3, %p8, %p4;                // row < M && k0 + tx < K
    mov.b16 %h0, 0;
    @!%p3 bra SKIP_LOAD_A;
    add.u64 %rd15, %rd13, %rd15;           // ka = k0 + tx (< K)
    @%p1 bra A_TRANSPOSED;
    mul.lo.u64 %rd16, %rd9, %rd6;          // row * lda
    add.u64 %rd16, %rd16, %rd15;           // + ka
    bra A_ADDR_DONE;
A_TRANSPOSED:
    mul.lo.u64 %rd16, %rd15, %rd6;         // ka * lda
    add.u64 %rd16, %rd16, %rd9;            // + row
A_ADDR_DONE:
    shl.b64 %rd16, %rd16, 1;               // * sizeof(bf16)
    add.u64 %rd16, %rd0, %rd16;
    ld.global.u16 %h0, [%rd16];
SKIP_LOAD_A:
    st.shared.u16 [%r8], %h0;

    // Load B[k0 + ty, col] -> smem_b[ty][tx]
    cvt.u64.u32 %rd15, %r2;                // (u64)ty
    setp.lt.u64 %p5, %rd15, %rd14;         // ty < rem_k
    and.pred %p5, %p5, %p9;                // k0 + ty < K && col < N
    mov.b16 %h1, 0;
    @!%p5 bra SKIP_LOAD_B;
    add.u64 %rd15, %rd13, %rd15;           // kb = k0 + ty (< K)
    @%p2 bra B_TRANSPOSED;
    mul.lo.u64 %rd16, %rd15, %rd7;         // kb * ldb
    add.u64 %rd16, %rd16, %rd11;           // + col
    bra B_ADDR_DONE;
B_TRANSPOSED:
    mul.lo.u64 %rd16, %rd11, %rd7;         // col * ldb
    add.u64 %rd16, %rd16, %rd15;           // + kb
B_ADDR_DONE:
    shl.b64 %rd16, %rd16, 1;               // * sizeof(bf16)
    add.u64 %rd16, %rd1, %rd16;
    ld.global.u16 %h1, [%rd16];
SKIP_LOAD_B:
    st.shared.u16 [%r8 + 512], %h1;

    bar.sync 0;

    // Inner K-tile dot product: kk in [0, 16), strength-reduced shared pointers (zero address-reg bloat).
    mov.u32 %r11, 0;
    mov.u32 %r12, %r9;                     // cur_a = rd_a_base
    mov.u32 %r13, %r10;                    // cur_b = rd_b_base
LOOP_KK:
    setp.ge.u32 %p7, %r11, 16;
    @%p7 bra LOOP_KK_END;

    ld.shared.u16 %h2, [%r12];
    ld.shared.u16 %h3, [%r13];

    // Exact BF16 -> FP32 bit promotion (shift left 16 bits).
    cvt.u32.u16 %r14, %h2;
    shl.b32 %r14, %r14, 16;
    mov.b32 %f1, %r14;

    cvt.u32.u16 %r15, %h3;
    shl.b32 %r15, %r15, 16;
    mov.b32 %f2, %r15;

    fma.rn.f32 %f0, %f1, %f2, %f0;

    add.u32 %r12, %r12, 2;
    add.u32 %r13, %r13, 32;
    add.u32 %r11, %r11, 1;
    bra LOOP_KK;
LOOP_KK_END:

    bar.sync 0;
    setp.le.u64 %p0, %rd14, 16;            // rem_k <= 16 -> final K-tile finished
    @%p0 bra LOOP_K_END;
    add.u64 %rd13, %rd13, 16;              // k0 += 16 (guaranteed < K <= u64::MAX)
    bra LOOP_K;
LOOP_K_END:

    // Bounds check output C[row, col].
    and.pred %p11, %p8, %p9;
    @!%p11 bra SKIP_STORE;

    mul.lo.u64 %rd16, %rd9, %rd8;          // row * ldc
    add.u64 %rd16, %rd16, %rd11;           // + col
    shl.b64 %rd16, %rd16, 1;               // * sizeof(bf16)
    add.u64 %rd16, %rd2, %rd16;

{acc_epilogue_block}

STORE_OUT:
    cvt.rn.bf16.f32 %h5, %f0;
    st.global.u16 [%rd16], %h5;

SKIP_STORE:
    setp.le.u64 %p0, %rd25, %rd20;         // rem_n <= step_n -> final N-tile finished
    @%p0 bra LOOP_N_END;
    add.u64 %rd19, %rd19, %rd20;           // col_base += step_n (guaranteed < N <= u64::MAX)
    bra LOOP_N;
LOOP_N_END:
    setp.le.u64 %p0, %rd24, %rd21;         // rem_m <= step_m -> final M-tile finished
    @%p0 bra DONE;
    add.u64 %rd18, %rd18, %rd21;           // row_base += step_m (guaranteed < M <= u64::MAX)
    bra LOOP_M;

DONE:
    ret;
}}
"#,
        sym = symbol,
        acc_epilogue_block = acc_epilogue_block
    );
    Ok(ptx)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[inline]
    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    #[inline]
    fn f32_to_bf16_rn(val: f32) -> u16 {
        let bits = val.to_bits();
        if val.is_nan() {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fffu32 + lsb)) >> 16) as u16
    }

    /// Minimal, faithful PTX subset interpreter that parses and executes the ACTUAL string emitted
    /// by `emit_gemm_bf16_leaf_ptx`. Uses checked (panic-on-overflow) `u64` `add`/`sub` so any
    /// wrapping tile advance or index calculation fails the test immediately.
    struct ParsedPtx {
        instrs: Vec<PtxInstr>,
        labels: HashMap<String, usize>,
    }

    #[derive(Debug, Clone)]
    struct PtxInstr {
        guard: Option<(usize, bool)>, // (pred_idx, negated)
        op: String,
        args: Vec<String>,
    }

    fn parse_ptx_body(ptx: &str) -> ParsedPtx {
        let mut instrs = Vec::new();
        let mut labels = HashMap::new();
        let mut in_body = false;
        for raw_line in ptx.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line == "{" {
                in_body = true;
                continue;
            }
            if line == "}" {
                break;
            }
            if !in_body || line.starts_with('.') {
                continue;
            }
            if let Some(label) = line.strip_suffix(':') {
                labels.insert(label.trim().to_string(), instrs.len());
                continue;
            }
            let stmt = line.trim_end_matches(';').trim();
            let (guard, rest) = if let Some(after_at) = stmt.strip_prefix('@') {
                let mut parts = after_at.splitn(2, char::is_whitespace);
                let pred_tok = parts.next().unwrap().trim();
                let rem = parts.next().unwrap().trim();
                let (neg, p_name) = if let Some(stripped) = pred_tok.strip_prefix('!') {
                    (true, stripped)
                } else {
                    (false, pred_tok)
                };
                let pidx: usize = p_name
                    .strip_prefix("%p")
                    .expect("predicate register")
                    .parse()
                    .expect("predicate index");
                (Some((pidx, neg)), rem)
            } else {
                (None, stmt)
            };
            let mut op_and_args = rest.splitn(2, char::is_whitespace);
            let op = op_and_args.next().unwrap().trim().to_string();
            let args = match op_and_args.next() {
                Some(a) => a.split(',').map(|s| s.trim().to_string()).collect(),
                None => Vec::new(),
            };
            instrs.push(PtxInstr { guard, op, args });
        }
        ParsedPtx { instrs, labels }
    }

    #[derive(Clone)]
    struct ThreadState {
        pc: usize,
        done: bool,
        barrier_wait: Option<(u32, Option<u32>)>,
        p: [bool; 16],
        h: [u16; 8],
        r: [u32; 28],
        f: [f32; 8],
        rd: [u64; 28],
        tid: (u32, u32),
        ctaid: (u32, u32),
        nctaid: (u32, u32),
    }

    impl ThreadState {
        fn new(tid: (u32, u32), ctaid: (u32, u32), nctaid: (u32, u32)) -> Self {
            Self {
                pc: 0,
                done: false,
                barrier_wait: None,
                p: [false; 16],
                h: [0; 8],
                r: [0; 28],
                f: [0.0; 8],
                rd: [0; 28],
                tid,
                ctaid,
                nctaid,
            }
        }

        fn reg_idx(tok: &str, prefix: &str) -> usize {
            tok.strip_prefix(prefix)
                .unwrap_or_else(|| panic!("expected register {prefix}*, got {tok:?}"))
                .parse()
                .unwrap()
        }

        fn read_u32(&self, tok: &str) -> u32 {
            match tok {
                "%tid.x" => self.tid.0,
                "%tid.y" => self.tid.1,
                "%ctaid.x" => self.ctaid.0,
                "%ctaid.y" => self.ctaid.1,
                "%nctaid.x" => self.nctaid.0,
                "%nctaid.y" => self.nctaid.1,
                _ if tok.starts_with("%r") => self.r[Self::reg_idx(tok, "%r")],
                _ => tok.parse().unwrap_or_else(|_| panic!("bad u32 operand {tok:?}")),
            }
        }

        fn read_u64(&self, tok: &str) -> u64 {
            match tok {
                "smem" => 0,
                _ if tok.starts_with("%rd") => self.rd[Self::reg_idx(tok, "%rd")],
                _ => tok.parse().unwrap_or_else(|_| panic!("bad u64 operand {tok:?}")),
            }
        }

        fn read_f32(&self, tok: &str) -> f32 {
            if let Some(hex) = tok.strip_prefix("0f") {
                f32::from_bits(u32::from_str_radix(hex, 16).unwrap())
            } else {
                self.f[Self::reg_idx(tok, "%f")]
            }
        }

        fn parse_mem_addr_u32(&self, tok: &str) -> usize {
            let inner = tok.trim_start_matches('[').trim_end_matches(']').trim();
            if let Some((base, off)) = inner.split_once('+') {
                self.read_u32(base.trim())
                    .checked_add(off.trim().parse::<u32>().unwrap())
                    .expect("shared address overflow") as usize
            } else {
                self.read_u32(inner) as usize
            }
        }
    }

    fn meta_to_bytes(meta: &GemmLeafMeta) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..8].copy_from_slice(&meta.m.to_le_bytes());
        out[8..16].copy_from_slice(&meta.n.to_le_bytes());
        out[16..24].copy_from_slice(&meta.k.to_le_bytes());
        out[24..32].copy_from_slice(&meta.lda.to_le_bytes());
        out[32..40].copy_from_slice(&meta.ldb.to_le_bytes());
        out[40..48].copy_from_slice(&meta.ldc.to_le_bytes());
        out[48..52].copy_from_slice(&meta.flags.to_le_bytes());
        for (i, word) in meta._pad.iter().enumerate() {
            let off = 52 + i * 4;
            out[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    struct GlobalMem<'a> {
        a: &'a [u16],
        b: &'a [u16],
        c: &'a mut [u16],
        base_a: u64,
        base_b: u64,
        base_c: u64,
        /// Optional sparse load/store log mode (for testing huge virtual M/N/K up to `u64::MAX`
        /// without allocating memory): intercepts global loads/stores and records `(tag, index)`.
        virtual_loads: Option<Vec<(char, u64)>>,
        virtual_stores: Option<Vec<u64>>,
    }

    impl<'a> GlobalMem<'a> {
        fn load_u16(&mut self, addr: u64, dst_h_reg: usize, k_elem_idx: u64) -> u16 {
            if let Some(log) = &mut self.virtual_loads {
                let tag = match dst_h_reg {
                    0 => 'A',
                    1 => 'B',
                    _ => 'C',
                };
                log.push((tag, k_elem_idx));
                return 0x3f80; // 1.0bf16
            }
            if addr >= self.base_c {
                let off = addr - self.base_c;
                assert_eq!(off % 2, 0);
                self.c[(off / 2) as usize]
            } else if addr >= self.base_b {
                let off = addr - self.base_b;
                assert_eq!(off % 2, 0);
                self.b[(off / 2) as usize]
            } else {
                let off = addr.checked_sub(self.base_a).expect("invalid global A addr");
                assert_eq!(off % 2, 0);
                self.a[(off / 2) as usize]
            }
        }

        fn store_u16(&mut self, addr: u64, val: u16) {
            if let Some(log) = &mut self.virtual_stores {
                let off = addr.checked_sub(self.base_c).expect("invalid global C store");
                assert_eq!(off % 2, 0);
                log.push(off / 2);
                return;
            }
            let off = addr.checked_sub(self.base_c).expect("invalid global C store");
            assert_eq!(off % 2, 0);
            self.c[(off / 2) as usize] = val;
        }
    }

    fn step_thread(
        prog: &ParsedPtx,
        t: &mut ThreadState,
        meta_bytes: &[u8; 64],
        smem: &mut [u8],
        mem: &mut GlobalMem<'_>,
    ) {
        let instr = &prog.instrs[t.pc];
        if let Some((pidx, neg)) = instr.guard {
            let take = if neg { !t.p[pidx] } else { t.p[pidx] };
            if !take {
                t.pc += 1;
                return;
            }
        }
        let op = instr.op.as_str();
        let a = &instr.args;
        match op {
            "ld.param.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                let src = a[1].trim_start_matches('[').trim_end_matches(']').trim();
                t.rd[dst] = match src {
                    "param_a" => mem.base_a,
                    "param_b" => mem.base_b,
                    "param_c" => mem.base_c,
                    _ => {
                        let off: usize = src
                            .strip_prefix("param_meta +")
                            .expect("param_meta offset")
                            .trim()
                            .parse()
                            .unwrap();
                        u64::from_le_bytes(meta_bytes[off..off + 8].try_into().unwrap())
                    }
                };
                t.pc += 1;
            }
            "ld.param.u32" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                let src = a[1].trim_start_matches('[').trim_end_matches(']').trim();
                let off: usize = src
                    .strip_prefix("param_meta +")
                    .expect("param_meta u32 offset")
                    .trim()
                    .parse()
                    .unwrap();
                t.r[dst] = u32::from_le_bytes(meta_bytes[off..off + 4].try_into().unwrap());
                t.pc += 1;
            }
            "mov.u32" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                t.r[dst] = t.read_u32(&a[1]);
                t.pc += 1;
            }
            "mov.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                t.rd[dst] = t.read_u64(&a[1]);
                t.pc += 1;
            }
            "mov.f32" => {
                let dst = ThreadState::reg_idx(&a[0], "%f");
                t.f[dst] = t.read_f32(&a[1]);
                t.pc += 1;
            }
            "mov.b16" => {
                let dst = ThreadState::reg_idx(&a[0], "%h");
                t.h[dst] = a[1].parse().unwrap();
                t.pc += 1;
            }
            "mov.b32" => {
                let dst = ThreadState::reg_idx(&a[0], "%f");
                t.f[dst] = f32::from_bits(t.read_u32(&a[1]));
                t.pc += 1;
            }
            "cvt.u64.u32" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                t.rd[dst] = u64::from(t.read_u32(&a[1]));
                t.pc += 1;
            }
            "cvt.u32.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                t.r[dst] = t.read_u64(&a[1]) as u32;
                t.pc += 1;
            }
            "cvt.u32.u16" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                t.r[dst] = u32::from(t.h[ThreadState::reg_idx(&a[1], "%h")]);
                t.pc += 1;
            }
            "cvt.rn.bf16.f32" => {
                let dst = ThreadState::reg_idx(&a[0], "%h");
                t.h[dst] = f32_to_bf16_rn(t.read_f32(&a[1]));
                t.pc += 1;
            }
            "shl.b64" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                let lhs = t.read_u64(&a[1]);
                let sh = a[2].parse::<u32>().unwrap();
                t.rd[dst] = lhs
                    .checked_shl(sh)
                    .expect("shl.b64 shift overflow");
                t.pc += 1;
            }
            "shl.b32" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                t.r[dst] = t.read_u32(&a[1]) << a[2].parse::<u32>().unwrap();
                t.pc += 1;
            }
            "and.b32" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                t.r[dst] = t.read_u32(&a[1]) & t.read_u32(&a[2]);
                t.pc += 1;
            }
            "and.pred" => {
                let dst = ThreadState::reg_idx(&a[0], "%p");
                t.p[dst] =
                    t.p[ThreadState::reg_idx(&a[1], "%p")] && t.p[ThreadState::reg_idx(&a[2], "%p")];
                t.pc += 1;
            }
            "add.u32" => {
                let dst = ThreadState::reg_idx(&a[0], "%r");
                t.r[dst] = t
                    .read_u32(&a[1])
                    .checked_add(t.read_u32(&a[2]))
                    .expect("u32 add overflow");
                t.pc += 1;
            }
            "add.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                let x = t.read_u64(&a[1]);
                let y = t.read_u64(&a[2]);
                // Checked (non-wrapping!) u64 add: any wrapping loop counter or index fails test!
                t.rd[dst] = x
                    .checked_add(y)
                    .unwrap_or_else(|| panic!("emitted PTX executed wrapping add.u64: {x} + {y}"));
                t.pc += 1;
            }
            "sub.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                let x = t.read_u64(&a[1]);
                let y = t.read_u64(&a[2]);
                t.rd[dst] = x
                    .checked_sub(y)
                    .unwrap_or_else(|| panic!("emitted PTX executed underflowing sub.u64: {x} - {y}"));
                t.pc += 1;
            }
            "mul.lo.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%rd");
                t.rd[dst] = t.read_u64(&a[1]).wrapping_mul(t.read_u64(&a[2]));
                t.pc += 1;
            }
            "add.f32" => {
                let dst = ThreadState::reg_idx(&a[0], "%f");
                t.f[dst] = t.read_f32(&a[1]) + t.read_f32(&a[2]);
                t.pc += 1;
            }
            "fma.rn.f32" => {
                let dst = ThreadState::reg_idx(&a[0], "%f");
                t.f[dst] = t.read_f32(&a[1]).mul_add(t.read_f32(&a[2]), t.read_f32(&a[3]));
                t.pc += 1;
            }
            "setp.eq.u64" | "setp.lt.u64" | "setp.le.u64" | "setp.ge.u64" => {
                let dst = ThreadState::reg_idx(&a[0], "%p");
                let x = t.read_u64(&a[1]);
                let y = t.read_u64(&a[2]);
                t.p[dst] = match op {
                    "setp.eq.u64" => x == y,
                    "setp.lt.u64" => x < y,
                    "setp.le.u64" => x <= y,
                    "setp.ge.u64" => x >= y,
                    _ => unreachable!(),
                };
                t.pc += 1;
            }
            "setp.ne.u32" | "setp.ge.u32" => {
                let dst = ThreadState::reg_idx(&a[0], "%p");
                let x = t.read_u32(&a[1]);
                let y = t.read_u32(&a[2]);
                t.p[dst] = match op {
                    "setp.ne.u32" => x != y,
                    "setp.ge.u32" => x >= y,
                    _ => unreachable!(),
                };
                t.pc += 1;
            }
            "ld.global.u16" => {
                let dst = ThreadState::reg_idx(&a[0], "%h");
                let addr_reg = a[1].trim_start_matches('[').trim_end_matches(']').trim();
                t.h[dst] = mem.load_u16(t.read_u64(addr_reg), dst, t.rd[15]);
                t.pc += 1;
            }
            "st.global.u16" => {
                let addr_reg = a[0].trim_start_matches('[').trim_end_matches(']').trim();
                let val = t.h[ThreadState::reg_idx(&a[1], "%h")];
                mem.store_u16(t.read_u64(addr_reg), val);
                t.pc += 1;
            }
            "st.shared.u16" => {
                let off = t.parse_mem_addr_u32(&a[0]);
                let val = t.h[ThreadState::reg_idx(&a[1], "%h")];
                smem[off..off + 2].copy_from_slice(&val.to_le_bytes());
                t.pc += 1;
            }
            "ld.shared.u16" => {
                let dst = ThreadState::reg_idx(&a[0], "%h");
                let off = t.parse_mem_addr_u32(&a[1]);
                t.h[dst] = u16::from_le_bytes([smem[off], smem[off + 1]]);
                t.pc += 1;
            }
            "bra" => {
                t.pc = prog.labels[&a[0]];
            }
            "bar.sync" => {
                let id = a
                    .first()
                    .expect("bar.sync requires barrier id")
                    .parse::<u32>()
                    .expect("numeric bar.sync id");
                let count = a
                    .get(1)
                    .map(|s| s.parse::<u32>().expect("numeric bar.sync count"));
                t.barrier_wait = Some((id, count));
                t.pc += 1;
            }
            "ret" => {
                t.done = true;
            }
            other => panic!("unsupported PTX instruction in emitted leaf: {other}"),
        }
    }

    fn run_cta(
        prog: &ParsedPtx,
        ctaid: (u32, u32),
        nctaid: (u32, u32),
        meta: &GemmLeafMeta,
        mem: &mut GlobalMem<'_>,
    ) -> Result<(), String> {
        let meta_bytes = meta_to_bytes(meta);
        let mut smem = vec![0u8; GEMM_LEAF_SMEM_BYTES as usize];
        let mut threads: Vec<ThreadState> = Vec::with_capacity(256);
        for ty in 0..GEMM_LEAF_TILE {
            for tx in 0..GEMM_LEAF_TILE {
                threads.push(ThreadState::new((tx, ty), ctaid, nctaid));
            }
        }
        let n_threads = threads.len();
        // Model PTX `bar.sync id[, count]` warp-by-warp so an under-counted barrier (such as
        // `bar.sync 0, 32`) releases warp 0 before warps 1..7 finish writing SMEM instead of
        // silently synchronizing all 256 threads in lockstep.
        loop {
            let mut made_progress = false;
            for warp in 0..(n_threads / 32) {
                let lo = warp * 32;
                let hi = lo + 32;
                for t in &mut threads[lo..hi] {
                    while !t.done && t.barrier_wait.is_none() {
                        step_thread(prog, t, &meta_bytes, &mut smem, mem);
                        made_progress = true;
                    }
                }
                let mut released = false;
                for bid in 0..16u32 {
                    let waiters: Vec<(usize, u32)> = threads
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, t)| {
                            t.barrier_wait.and_then(|(id, cnt)| {
                                (id == bid).then_some((idx, cnt.unwrap_or(n_threads as u32)))
                            })
                        })
                        .collect();
                    if waiters.is_empty() {
                        continue;
                    }
                    let expected = waiters[0].1;
                    if expected == 0 || !expected.is_multiple_of(32) || (expected as usize) > n_threads
                    {
                        return Err(format!(
                            "illegal PTX bar.sync {bid}, {expected} participant count"
                        ));
                    }
                    if !waiters.iter().all(|&(_, c)| c == expected) {
                        return Err(format!(
                            "mismatched bar.sync {bid} participant counts across threads"
                        ));
                    }
                    if waiters.len() >= expected as usize {
                        for &(idx, _) in waiters.iter().take(expected as usize) {
                            threads[idx].barrier_wait = None;
                        }
                        released = true;
                        made_progress = true;
                    }
                }
                if released {
                    break;
                }
            }
            if threads.iter().all(|t| t.done) {
                return Ok(());
            }
            if !made_progress {
                return Err("CTA barrier deadlock or divergence detected in emitted PTX".into());
            }
        }
    }

    #[test]
    fn executes_emitted_ptx_across_grid_stride_barrier_counts_and_u64_boundaries() {
        let p90 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm90a).unwrap();
        assert!(emit_gemm_bf16_leaf_ptx(TargetSm::TpuV6e).is_err());

        let prog = parse_ptx_body(&p90);

        // 1. End-to-end execution of the ACTUAL emitted PTX with forced 2D grid-stride (`grid = (1, 1, 1)`
        // on a 19x21 output -> multiple M and N tiles per CTA), transpose_a/b, and accumulate_inplace.
        for &(trans_a, trans_b, acc) in &[
            (false, false, false),
            (true, false, false),
            (false, true, true),
            (true, true, true),
        ] {
            let (m, n, k) = (19usize, 21usize, 18usize);
            let a_logical: Vec<u16> = (0..m * k)
                .map(|i| f32_to_bf16_rn(((i * 7 + 3) % 13) as f32 * 0.125 - 0.5))
                .collect();
            let b_logical: Vec<u16> = (0..k * n)
                .map(|i| f32_to_bf16_rn(((i * 5 + 1) % 11) as f32 * 0.125 - 0.5))
                .collect();
            let a_buf = if trans_a {
                let mut t = vec![0u16; k * m];
                for r in 0..m {
                    for c in 0..k {
                        t[c * m + r] = a_logical[r * k + c];
                    }
                }
                t
            } else {
                a_logical.clone()
            };
            let b_buf = if trans_b {
                let mut t = vec![0u16; n * k];
                for r in 0..k {
                    for c in 0..n {
                        t[c * k + r] = b_logical[r * n + c];
                    }
                }
                t
            } else {
                b_logical.clone()
            };
            let c_init: Vec<u16> = (0..m * n)
                .map(|i| f32_to_bf16_rn(((i % 9) as f32) * 0.25))
                .collect();
            let mut c_out = c_init.clone();
            let mut flags = 0u32;
            if acc {
                flags |= FLAG_ACCUMULATE_INPLACE;
            }
            if trans_a {
                flags |= FLAG_TRANSPOSE_A;
            }
            if trans_b {
                flags |= FLAG_TRANSPOSE_B;
            }
            let meta = GemmLeafMeta {
                m: m as u64,
                n: n as u64,
                k: k as u64,
                lda: if trans_a { m as u64 } else { k as u64 },
                ldb: if trans_b { k as u64 } else { n as u64 },
                ldc: n as u64,
                flags,
                _pad: [0; 3],
            };
            let mut gmem = GlobalMem {
                a: &a_buf,
                b: &b_buf,
                c: &mut c_out,
                base_a: 0x1000_0000,
                base_b: 0x2000_0000,
                base_c: 0x3000_0000,
                virtual_loads: None,
                virtual_stores: None,
            };
            // Single CTA `(1, 1)` forces grid-stride iteration over both M and N tiles.
            run_cta(&prog, (0, 0), (1, 1), &meta, &mut gmem).unwrap();
            // Also verify the specialized 3-pointer XLA CustomKernelThunk PTX produces bit-exact
            // identical outputs without reading `param_meta`.
            let spec_ptx = emit_gemm_bf16_leaf_specialized_ptx(
                TargetSm::Sm90a,
                "rime_gemm_bf16_xla_test",
                meta,
            )
            .unwrap();
            assert!(!spec_ptx.contains("param_meta"));
            let spec_prog = parse_ptx_body(&spec_ptx);
            let mut spec_c_out = c_init.clone();
            let zero_meta = GemmLeafMeta {
                m: 0,
                n: 0,
                k: 0,
                lda: 0,
                ldb: 0,
                ldc: 0,
                flags: 0,
                _pad: [0; 3],
            };
            let mut spec_gmem = GlobalMem {
                a: &a_buf,
                b: &b_buf,
                c: &mut spec_c_out,
                base_a: 0x1000_0000,
                base_b: 0x2000_0000,
                base_c: 0x3000_0000,
                virtual_loads: None,
                virtual_stores: None,
            };
            run_cta(&spec_prog, (0, 0), (1, 1), &zero_meta, &mut spec_gmem).unwrap();
            assert_eq!(spec_c_out, c_out, "specialized PTX diverged for flags={flags}");
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f32;
                    for kk in 0..k {
                        sum = bf16_to_f32(a_logical[r * k + kk])
                            .mul_add(bf16_to_f32(b_logical[kk * n + c]), sum);
                    }
                    if acc {
                        sum += bf16_to_f32(c_init[r * n + c]);
                    }
                    assert_eq!(
                        c_out[r * n + c],
                        f32_to_bf16_rn(sum),
                        "mismatch at ({r},{c}) for flags={flags}"
                    );
                }
            }
            // Negative barrier-participation mutations on the parsed instruction stream (independent
            // of PTX spelling):
            // (a) mutating the first `bar.sync` to 32 participants triggers a conflicting
            //     barrier-0 participant count race when warp 0 advances to the second barrier;
            // (b) mutating all `bar.sync` instructions to 32 participants releases warp 0 before
            //     warps 1..7 populate SMEM, corrupting the partial-tile GEMM output.
            if !acc && !trans_a && !trans_b {
                let mut single_prog = ParsedPtx {
                    instrs: prog.instrs.clone(),
                    labels: prog.labels.clone(),
                };
                let first_bar = single_prog
                    .instrs
                    .iter_mut()
                    .find(|ins| ins.op == "bar.sync")
                    .expect("emitted PTX must contain bar.sync");
                let bar_id = first_bar.args[0].clone();
                first_bar.args = vec![bar_id.clone(), "32".into()];
                let mut single_c = c_init.clone();
                let mut single_gmem = GlobalMem {
                    a: &a_buf,
                    b: &b_buf,
                    c: &mut single_c,
                    base_a: 0x1000_0000,
                    base_b: 0x2000_0000,
                    base_c: 0x3000_0000,
                    virtual_loads: None,
                    virtual_stores: None,
                };
                assert!(
                    run_cta(&single_prog, (0, 0), (1, 1), &meta, &mut single_gmem).is_err(),
                    "single-site bar.sync 0, 32 mutation must fail barrier participation check"
                );

                let mut all_prog = ParsedPtx {
                    instrs: prog.instrs.clone(),
                    labels: prog.labels.clone(),
                };
                let mut bar_count = 0usize;
                for ins in &mut all_prog.instrs {
                    if ins.op == "bar.sync" {
                        let id = ins.args[0].clone();
                        ins.args = vec![id, "32".into()];
                        bar_count += 1;
                    }
                }
                assert!(bar_count >= 2, "expected at least two bar.sync instructions");
                let mut mutated_c = c_init.clone();
                let mut mutated_gmem = GlobalMem {
                    a: &a_buf,
                    b: &b_buf,
                    c: &mut mutated_c,
                    base_a: 0x1000_0000,
                    base_b: 0x2000_0000,
                    base_c: 0x3000_0000,
                    virtual_loads: None,
                    virtual_stores: None,
                };
                run_cta(&all_prog, (0, 0), (1, 1), &meta, &mut mutated_gmem).unwrap();
                assert_ne!(
                    mutated_c, c_out,
                    "under-counted bar.sync 0, 32 mutation must not match exact partial-tile output"
                );
            }
        }

        // 2. Skinny matrix M = 1_048_561, N = 1, K = 1 -> legal grid (1, 65_535, 1).
        // Verify CTA (0, 0) computes BOTH row 0 AND wrapped-grid-stride row 1_048_560 on emitted PTX!
        let skinny_m = 1_048_561u64;
        let skinny_grid = gemm_leaf_grid_dims(skinny_m, 1);
        assert_eq!(skinny_grid, [1, CUDA_MAX_GRID_Y, 1]);
        let skinny_meta = GemmLeafMeta {
            m: skinny_m,
            n: 1,
            k: 1,
            lda: 1,
            ldb: 1,
            ldc: 1,
            flags: 0,
            _pad: [0; 3],
        };
        let mut empty_c = [];
        let mut gmem_skinny = GlobalMem {
            a: &[],
            b: &[],
            c: &mut empty_c,
            base_a: 0x1000_0000,
            base_b: 0x2000_0000,
            base_c: 0x3000_0000,
            virtual_loads: Some(Vec::new()),
            virtual_stores: Some(Vec::new()),
        };
        run_cta(
            &prog,
            (0, 0),
            (skinny_grid[0], skinny_grid[1]),
            &skinny_meta,
            &mut gmem_skinny,
        )
        .unwrap();
        let stores = gmem_skinny.virtual_stores.as_ref().unwrap();
        let expected_rows: Vec<u64> = (0..16).chain(std::iter::once(1_048_560)).collect();
        assert_eq!(
            stores, &expected_rows,
            "CTA (0, 0) must cover rows 0..16 AND grid-stride row 1_048_560"
        );

        // Distinguish FP32-accumulated in-place `C += A @ B` from BF16-rounded residual
        // `C = bf16(A @ B) + C` on the exact one-term dot A = B = 1.0078125, C = -1.015625:
        //   f32(1.0078125 * 1.0078125) = 1.01568603515625
        //   bf16(1.01568603515625)     = 1.015625
        //   FLAG_ACCUMULATE_INPLACE      -> bf16(1.01568603515625 - 1.015625) = 2^-14
        //   FLAG_ACCUMULATE_BF16_ROUNDED -> bf16(1.015625 - 1.015625)         = 0.0
        let a_one = [f32_to_bf16_rn(1.0078125_f32)];
        let b_one = [f32_to_bf16_rn(1.0078125_f32)];
        let c_neg = f32_to_bf16_rn(-1.015625_f32);
        // Contradictory accumulation bits must be rejected at specialized emission.
        assert!(
            emit_gemm_bf16_leaf_specialized_ptx(
                TargetSm::Sm103a,
                "rime_bad_flags",
                GemmLeafMeta {
                    m: 1,
                    n: 1,
                    k: 1,
                    lda: 1,
                    ldb: 1,
                    ldc: 1,
                    flags: FLAG_ACCUMULATE_INPLACE | FLAG_ACCUMULATE_BF16_ROUNDED,
                    _pad: [0; 3],
                },
            )
            .is_err()
        );
        // Legacy runtime-metadata PTX ignores bit 8 (`FLAG_ACCUMULATE_BF16_ROUNDED`) and reads C
        // ONLY on bit 0 (`FLAG_ACCUMULATE_INPLACE`).
        {
            let mut c_legacy_plain = [c_neg];
            let legacy_meta = GemmLeafMeta {
                m: 1,
                n: 1,
                k: 1,
                lda: 1,
                ldb: 1,
                ldc: 1,
                flags: FLAG_ACCUMULATE_BF16_ROUNDED,
                _pad: [0; 3],
            };
            let mut gmem = GlobalMem {
                a: &a_one,
                b: &b_one,
                c: &mut c_legacy_plain,
                base_a: 0x1000_0000,
                base_b: 0x2000_0000,
                base_c: 0x3000_0000,
                virtual_loads: None,
                virtual_stores: None,
            };
            run_cta(&prog, (0, 0), (1, 1), &legacy_meta, &mut gmem).unwrap();
            assert_eq!(bf16_to_f32(c_legacy_plain[0]), 1.015625_f32);
        }
        // Specialized XLA PTX executes each mode cleanly.
        for (flags, expected) in [
            (FLAG_ACCUMULATE_INPLACE, 2.0_f32.powi(-14)),
            (FLAG_ACCUMULATE_BF16_ROUNDED, 0.0_f32),
        ] {
            let mut c_out = [c_neg];
            let one_meta = GemmLeafMeta {
                m: 1,
                n: 1,
                k: 1,
                lda: 1,
                ldb: 1,
                ldc: 1,
                flags,
                _pad: [0; 3],
            };
            let spec_ptx =
                emit_gemm_bf16_leaf_specialized_ptx(TargetSm::Sm103a, "rime_spec_acc", one_meta)
                    .unwrap();
            let spec_prog = parse_ptx_body(&spec_ptx);
            let mut gmem = GlobalMem {
                a: &a_one,
                b: &b_one,
                c: &mut c_out,
                base_a: 0x1000_0000,
                base_b: 0x2000_0000,
                base_c: 0x3000_0000,
                virtual_loads: None,
                virtual_stores: None,
            };
            run_cta(&spec_prog, (0, 0), (1, 1), &one_meta, &mut gmem).unwrap();
            assert_eq!(bf16_to_f32(c_out[0]), expected, "flags={flags}");
        }

        // 3. Execute the ACTUAL emitted `LOOP_K` transition at the penultimate and final tile bases
        // across u32::MAX, 2^32, 2^32+17, u64::MAX-15, and u64::MAX (checked non-wrapping add.u64).
        let loop_k_pc = prog.labels["LOOP_K"];
        let loop_k_end_pc = prog.labels["LOOP_K_END"];
        let tile = u64::from(GEMM_LEAF_TILE);
        for k in [
            u64::from(u32::MAX),
            1u64 << 32,
            (1u64 << 32) + 17,
            u64::MAX - 15,
            u64::MAX,
        ] {
            let last_base = ((k - 1) / tile) * tile;
            let penult_base = last_base - tile;
            let meta = GemmLeafMeta {
                m: 1,
                n: 1,
                k,
                lda: 0, // zero stride isolates `ka = k0 + tx` address check cleanly
                ldb: 0,
                ldc: 1,
                flags: 0,
                _pad: [0; 3],
            };
            let meta_bytes = meta_to_bytes(&meta);
            let mut smem = vec![0u8; GEMM_LEAF_SMEM_BYTES as usize];
            let mut empty = [];
            let mut gmem = GlobalMem {
                a: &[],
                b: &[],
                c: &mut empty,
                base_a: 0,
                base_b: 0,
                base_c: 0,
                virtual_loads: Some(Vec::new()),
                virtual_stores: Some(Vec::new()),
            };
            // Initialize thread (tx, 0) for every lane 0..16 directly at `LOOP_K` with `k0 = penult_base`,
            // then run the ACTUAL emitted PTX through BOTH penultimate AND final tile transitions until
            // `LOOP_K_END`. If `LOOP_K` ever wraps `k0 + 16` or `k0 + tx`, `step_thread` panics!
            let mut threads: Vec<ThreadState> = (0..GEMM_LEAF_TILE)
                .map(|tx| {
                    let mut t = ThreadState::new((tx, 0), (0, 0), (1, 1));
                    // Run preamble once up to LOOP_K, then position k0 at `penult_base`.
                    while t.pc != loop_k_pc {
                        step_thread(&prog, &mut t, &meta_bytes, &mut smem, &mut gmem);
                    }
                    t.rd[13] = penult_base;
                    t
                })
                .collect();

            let mut visited_bases: Vec<u64> = Vec::new();
            loop {
                visited_bases.push(threads[0].rd[13]);
                for t in &mut threads {
                    assert_eq!(t.rd[13], visited_bases[visited_bases.len() - 1]);
                    while t.pc != loop_k_end_pc && t.barrier_wait.is_none() {
                        step_thread(&prog, t, &meta_bytes, &mut smem, &mut gmem);
                    }
                }
                if threads.iter().all(|t| t.pc == loop_k_end_pc) {
                    break;
                }
                assert!(
                    threads
                        .iter()
                        .all(|t| matches!(t.barrier_wait, Some((0, None | Some(256)))))
                );
                for t in &mut threads {
                    t.barrier_wait = None;
                }
                // Advance past LOOP_KK + second barrier + K-tile exit check.
                for t in &mut threads {
                    while t.pc != loop_k_pc && t.pc != loop_k_end_pc && t.barrier_wait.is_none() {
                        step_thread(&prog, t, &meta_bytes, &mut smem, &mut gmem);
                    }
                }
                if threads
                    .iter()
                    .all(|t| matches!(t.barrier_wait, Some((0, None | Some(256)))))
                {
                    for t in &mut threads {
                        t.barrier_wait = None;
                        while t.pc != loop_k_pc && t.pc != loop_k_end_pc {
                            step_thread(&prog, t, &meta_bytes, &mut smem, &mut gmem);
                        }
                    }
                }
                if threads.iter().all(|t| t.pc == loop_k_end_pc) {
                    break;
                }
                assert!(
                    visited_bases.len() <= 2,
                    "LOOP_K failed to terminate at final tile for k={k}: {visited_bases:?}"
                );
            }
            assert_eq!(
                visited_bases,
                vec![penult_base, last_base],
                "emitted LOOP_K must step penultimate -> final tile and exit for k={k}"
            );
            // Verify every lane loaded in the penultimate + final tile was strictly `< k`
            // and matched the exact count `16 + (k - last_base)`.
            let a_loads: Vec<u64> = gmem
                .virtual_loads
                .as_ref()
                .unwrap()
                .iter()
                .filter(|&&(tag, _)| tag == 'A')
                .map(|&(_, idx)| idx)
                .collect();
            let expected_a_count = (tile + (k - last_base)) as usize;
            assert_eq!(a_loads.len(), expected_a_count, "wrong A load count at k={k}");
            assert!(a_loads.iter().all(|&ka| ka < k));
        }

        // Also check grid dims edge cases.
        assert_eq!(gemm_leaf_grid_dims(0, 0), [1, 1, 1]);
        assert_eq!(gemm_leaf_grid_dims(0, 100), [1, 1, 1]);
        assert_eq!(gemm_leaf_grid_dims(1, 1), [1, 1, 1]);
        assert_eq!(gemm_leaf_grid_dims(u64::MAX, u64::MAX), [CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, 1]);
    }
}
