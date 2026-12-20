//! Unified All-NVIDIA direct PTX GEMM code generator (`rime-ptx::codegen::gemm`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) lowering ONE legalized `GemmCodegenSpec` through
//! `legalize_nvidia_request` into target-native tensor-core PTX across ALL NVIDIA GPU families:
//! - `sm_100a` / `sm_103a` (`BlackwellTcgen05Tmem`): `tcgen05.mma` + TMEM + 1/2-CTA + TMA + PDL
//! - `sm_90a` (`HopperWgmmaTma`): warp-specialized `setmaxnreg` + TMA + `wgmma.mma_async` + `mbarrier`
//! - `sm_120a` (`BlackwellConsumerMmaTma`): TMA + `mbarrier` + `ldmatrix` + `mma.sync` (99 KiB SMEM)
//! - `sm_80` / `sm_86` / `sm_89` (`AmpereAdaMmaSync`): `cp.async.cg` + `ldmatrix` + `mma.sync`
//!
//! Zero unmodeled side-door paths: EVERY emitted kernel passes `legalize_nvidia_request` first
//! and derives exact SMEM, TMEM, thread-block, and cluster budgets mechanically from `spec`.

use rime_facts::TargetSm;

use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxModule, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, align_up, audit_kernel_ir, checked_align_up,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_idesc,
    encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets, swizzle_lbo_sbo,
};
use crate::codegen::legalize::{
    IsaLegalityError, IsaRequest, LegalizedIsaPlan, NvidiaIsaFamily, legalize_nvidia_request,
};
use crate::codegen::tma::{
    check_tma_swizzle_row, target_supports_tma, tma_atom_bytes, tma_atom_subtile_offset,
};

/// Unified GEMM lowering specification shared across ALL NVIDIA generations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemmCodegenSpec {
    pub symbol: String,
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub cluster_ctas: u32,
    pub allow_nonportable_cluster: bool,
    pub uses_cta_group_2: bool,
    pub uses_pdl: bool,
    pub swizzle: SwizzleMode,
}

/// Complete certified PTX artifact ready for `ptxas` assembly and `.nv.info` zero-spill audit.
pub type GeneratedGemmKernel = GeneratedKernel;

impl GemmCodegenSpec {
    /// Derives SMEM, TMEM, and thread counts mechanically from `(target_sm, tile, stages, cta_group)`.
    pub fn to_isa_request(&self) -> Result<(IsaRequest, u32, u32, u32, bool), IsaLegalityError> {
        let cta_div = if self.uses_cta_group_2 { 2 } else { 1 };
        if !self.tile_m.is_multiple_of(cta_div) || !self.tile_n.is_multiple_of(cta_div) {
            return Err(IsaLegalityError::TileAlignmentInvalid {
                tile_m: self.tile_m,
                tile_n: self.tile_n,
                tile_k: self.tile_k,
            });
        }
        let a_elems = (self.tile_m / cta_div)
            .checked_mul(self.tile_k)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let b_elems = (self.tile_n / cta_div)
            .checked_mul(self.tile_k)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let a_stage_bytes = self
            .dtype
            .checked_tile_bytes(a_elems)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let b_stage_bytes = self
            .dtype
            .checked_tile_bytes(b_elems)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let stage_bytes = a_stage_bytes
            .checked_add(b_stage_bytes)
            .and_then(|s| checked_align_up(s, 1024))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        // Reserve space for `2 * stages` mbarriers (full + empty/mma) plus TMEM address slot.
        let trailer_bytes = self
            .stages
            .checked_mul(16)
            .and_then(|v| v.checked_add(128))
            .and_then(|v| checked_align_up(v, 1024))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let smem_bytes = stage_bytes
            .checked_mul(self.stages)
            .and_then(|v| v.checked_add(trailer_bytes))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;

        let is_blackwell_dc = matches!(self.target_sm, TargetSm::Sm100a | TargetSm::Sm103a);
        let is_hopper = matches!(self.target_sm, TargetSm::Sm90a);
        let uses_tma = target_supports_tma(self.target_sm);
        if uses_tma {
            check_tma_swizzle_row(self.target_sm, self.dtype, self.tile_k, self.swizzle)?;
        }
        let tmem_columns = if is_blackwell_dc {
            // Block-scaled FP4 (`mxf4`/`mxf4nvf4`) reserves 8 TMEM columns past `tile_n` for
            // `[sfa]` (4 cols) and `[sfb]` (4 cols) scale factors (verified against `tc5mx.ptx`).
            let needed = if self.dtype.is_block_scaled_fp4() {
                self.tile_n
                    .checked_add(8)
                    .ok_or(IsaLegalityError::ArithmeticOverflow)?
            } else {
                self.tile_n
            };
            needed
                .checked_next_power_of_two()
                .ok_or(IsaLegalityError::ArithmeticOverflow)?
                .max(32)
        } else {
            0
        };
        let threads_per_block = if is_hopper {
            // Warp-specialized: 1 producer warpgroup (128) + `tile_m / 64` consumer warpgroups (128 each).
            // Reject tiles that exceed Hopper's single-WGMMA width (`tile_m > 128` or `tile_n > 256`)
            // rather than silently clamping and dropping elements.
            if self.tile_m == 0 || !self.tile_m.is_multiple_of(64) || self.tile_m > 128 || self.tile_n > 256 {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.tile_m,
                    tile_n: self.tile_n,
                    tile_k: self.tile_k,
                });
            }
            let consumer_wgs = self.tile_m / 64;
            128 * (1 + consumer_wgs)
        } else {
            // 4 warps = 128 threads (Blackwell tcgen05 epilogue / Ampere-Ada-SM120 2x2 warp-grid mma.sync).
            if is_blackwell_dc {
                let local_m = self.tile_m / cta_div;
                let fp4_m_invalid = self.dtype.is_block_scaled_fp4() && local_m != 128;
                // 1-CTA supports Layout D (`M=128`) and Layout F (`M=64`); 2-CTA uses Layout A (`M=256`, `local_m=128`).
                let valid_local_m =
                    local_m == 128 || (local_m == 64 && !self.uses_cta_group_2);
                let n_align = if self.uses_cta_group_2 { 16 } else { 8 };
                if !valid_local_m
                    || fp4_m_invalid
                    || self.tile_n == 0
                    || !self.tile_n.is_multiple_of(n_align)
                {
                    return Err(IsaLegalityError::TileAlignmentInvalid {
                        tile_m: self.tile_m,
                        tile_n: self.tile_n,
                        tile_k: self.tile_k,
                    });
                }
            } else if self.tile_m < 32
                || !self.tile_m.is_multiple_of(32)
                || self.tile_n < 16
                || !self.tile_n.is_multiple_of(16)
                || (self.tile_m as u64)
                    .checked_mul(self.tile_n as u64)
                    .is_none_or(|area| area > 192 * 128)
            {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.tile_m,
                    tile_n: self.tile_n,
                    tile_k: self.tile_k,
                });
            }
            128
        };

        let req = IsaRequest {
            target_sm: self.target_sm,
            mma_dtype: self.dtype,
            tile_m: self.tile_m,
            tile_n: self.tile_n,
            tile_k: self.tile_k,
            stages: self.stages,
            smem_bytes,
            tmem_columns,
            threads_per_block,
            cluster_ctas: self.cluster_ctas,
            allow_nonportable_cluster: self.allow_nonportable_cluster,
            uses_tma,
            uses_mma: true,
            uses_cta_group_2: self.uses_cta_group_2,
            uses_clc: false,
            uses_pdl: self.uses_pdl,
        };
        Ok((req, smem_bytes, tmem_columns, threads_per_block, uses_tma))
    }
}

/// Legalizes `spec` through the certifying ISA legalizer and emits native PTX for its GPU family.
pub fn emit_gemm_ptx(spec: &GemmCodegenSpec) -> Result<GeneratedGemmKernel, String> {
    let (req, smem_bytes, tmem_columns, threads_per_block, uses_tma) = spec
        .to_isa_request()
        .map_err(|e| format!("ISA request derivation failed: {e:?}"))?;
    let plan = legalize_nvidia_request(req)
        .map_err(|e| format!("ISA legality rejected {:?}: {e:?}", spec.target_sm))?;

    let kernel = match plan.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_blackwell_tcgen05_kernel(spec, &plan, tmem_columns, threads_per_block)
        }
        NvidiaIsaFamily::HopperWgmmaTma => build_hopper_wgmma_kernel(spec, threads_per_block),
        NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            build_blackwell_consumer_mma_kernel(spec, threads_per_block)
        }
        NvidiaIsaFamily::AmpereAdaMmaSync => build_ampere_ada_mma_kernel(spec, threads_per_block),
    };

    audit_kernel_ir(&kernel)?;
    let cta_div = plan.cta_group_size;
    let local_m = spec.tile_m / cta_div;
    let local_n = spec.tile_n / cta_div;
    let stage_tx_bytes = u64::from(
        spec.dtype.checked_tile_bytes(local_m * spec.tile_k).unwrap_or(0)
            + spec.dtype.checked_tile_bytes(local_n * spec.tile_k).unwrap_or(0),
    );
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k);
    let tma_loads = if uses_tma {
        vec![
            ("%rd_tmap_a".into(), u64::from(local_m) * u64::from(atom_bytes)),
            ("%rd_tmap_b".into(), u64::from(local_n) * u64::from(atom_bytes)),
        ]
    } else {
        Vec::new()
    };
    let protocol_audit = crate::codegen::ir::EmittedProtocolAudit {
        target_sm: spec.target_sm,
        family: rime_schedule::ir::KernelFamily::Gemm,
        stages: spec.stages,
        consumers: if matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma) {
            (spec.tile_m / 64).max(1)
        } else {
            1
        },
        in_flight: 0,
        stage_tx_bytes,
        prologue_tx_bytes: None,
        tma_loads,
        smem_bytes,
        threads_per_block,
        cluster_ctas: spec.cluster_ctas,
        cta_group: plan.cta_group_size as u8,
        tmem_columns,
        requires_proxy_fence: uses_tma,
        requires_wgmma_wait_group: matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma),
        requires_tcgen05_tmem: matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem),
        requires_tma: uses_tma,
    };
    crate::codegen::ir::audit_emitted_protocol(&kernel, &protocol_audit)?;
    let module = PtxModule {
        ptx_version: plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module.emit_text()?;
    let ptx_blake3 = crate::codegen::abi::compute_ptx_blake3(&ptx_text);
    let formal_abi = build_gemm_formal_abi(
        spec,
        &plan,
        smem_bytes,
        threads_per_block,
        uses_tma,
        ptx_blake3,
    )?;
    crate::codegen::abi::verify_ptx_header_matches_abi(&ptx_text, &spec.symbol, &formal_abi)?;
    Ok(GeneratedGemmKernel {
        plan,
        smem_bytes,
        tmem_columns,
        threads_per_block,
        uses_tma,
        formal_abi,
        module,
        ptx_text,
    })
}

fn build_gemm_formal_abi(
    spec: &GemmCodegenSpec,
    plan: &LegalizedIsaPlan,
    smem_bytes: u32,
    threads_per_block: u32,
    uses_tma: bool,
    ptx_blake3: [u8; 32],
) -> Result<crate::codegen::abi::FormalKernelAbi, String> {
    use crate::codegen::abi::{
        DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
        ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
    };
    use crate::codegen::tma::BufferDType;

    let in_mask = mma_dtype_mask(spec.dtype);
    let d_any = DimConstraint::AnyPos;
    let cta_div = plan.cta_group_size;
    let local_m = spec.tile_m / cta_div;
    let local_n = spec.tile_n / cta_div;
    let (param_roles, tma_expectations) = if uses_tma {
        (
            vec![
                FormalParamRole::TmaInput(0),
                FormalParamRole::TmaInput(1),
                FormalParamRole::DeviceRet(0),
                FormalParamRole::ScalarU32,
                FormalParamRole::ScalarU32,
            ],
            vec![
                derive_expected_tma_spec(0, 2, local_m, spec.tile_k, spec.dtype, spec.swizzle)?,
                derive_expected_tma_spec(1, 2, local_n, spec.tile_k, spec.dtype, spec.swizzle)?,
            ],
        )
    } else {
        (
            vec![
                FormalParamRole::DeviceArg(0),
                FormalParamRole::DeviceArg(1),
                FormalParamRole::DeviceRet(0),
                FormalParamRole::ScalarU32,
                FormalParamRole::ScalarU32,
            ],
            Vec::new(),
        )
    };
    Ok(FormalKernelAbi {
        param_roles,
        scalar_rules: vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::EqArgLogicalDiv {
                arg: 0,
                dim: 1,
                div: spec.tile_k,
            },
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ],
        tma_expectations,
        arg_specs: vec![
            FormalBufferSpec {
                dtype_mask: in_mask,
                rank: Some(2),
                dims: [
                    DimConstraint::MultipleOf(spec.tile_m),
                    DimConstraint::LogicalMultipleOf(spec.tile_k),
                    d_any,
                    d_any,
                ],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: in_mask,
                rank: Some(2),
                dims: [
                    DimConstraint::MultipleOf(spec.tile_n),
                    DimConstraint::EqArgDim { arg: 0, dim: 1 },
                    d_any,
                    d_any,
                ],
                same_dtype_as_arg: Some(0),
            },
        ],
        ret_specs: vec![FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(2),
            dims: [
                DimConstraint::EqArgDim { arg: 0, dim: 0 },
                DimConstraint::EqArgDim { arg: 1, dim: 0 },
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        }],
        allowed_aliases: Vec::new(),
        required_block: [threads_per_block, 1, 1],
        required_cluster: [spec.cluster_ctas.max(1), 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim {
                arg: 1,
                dim: 0,
                div: spec.tile_n,
                mul: plan.cta_group_size,
            },
            GridDimRule::CeilDivArgDim {
                arg: 0,
                dim: 0,
                div: spec.tile_m,
                mul: 1,
            },
            GridDimRule::Fixed(1),
        ],
        smem_bytes,
        subbyte_fp4: spec.dtype.is_block_scaled_fp4(),
        ptx_blake3,
    })
}

/// Emits contiguous swizzle-atom 2D TMA loads for both A `[rows_a, tile_k]` and B `[rows_b, tile_k]`.
/// Advances `k_reg` in place across atoms (`k_reg` is dead immediately after TMA issue).
#[allow(clippy::too_many_arguments)]
fn emit_tma_2d_gemm_atoms(
    body: &mut Vec<String>,
    spec: &GemmCodegenSpec,
    rows_a: u32,
    rows_b: u32,
    a_base_reg: &str,
    b_base_reg: &str,
    k_reg: &str,
    m_reg: &str,
    n_reg: &str,
    bar_reg: &str,
    a_bytes: u32,
) {
    let k_row_bytes = spec.dtype.checked_tile_bytes(spec.tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k);
    let num_atoms = k_row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let atom_elems = spec.tile_k / num_atoms.max(1);
    let a_atom_bytes = rows_a * atom_bytes;
    let b_atom_bytes = rows_b * atom_bytes;
    body.push(format!("add.u32 {b_base_reg}, {a_base_reg}, {a_bytes};"));
    for atom in 0..num_atoms {
        if atom > 0 {
            body.push(format!("add.u32 {k_reg}, {k_reg}, {atom_elems};"));
        }
        let a_off = atom * a_atom_bytes;
        let b_off = atom * b_atom_bytes;
        let a_dst = if a_off == 0 {
            format!("[{a_base_reg}]")
        } else {
            format!("[{a_base_reg} + {a_off}]")
        };
        let b_dst = if b_off == 0 {
            format!("[{b_base_reg}]")
        } else {
            format!("[{b_base_reg} + {b_off}]")
        };
        body.push(format!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {a_dst}, [%rd_tmap_a, {{{k_reg}, {m_reg}}}], [{bar_reg}];"
        ));
        body.push(format!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {b_dst}, [%rd_tmap_b, {{{k_reg}, {n_reg}}}], [{bar_reg}];"
        ));
    }
}

/// Blackwell Datacenter (`sm_100a` / `sm_103a`) `tcgen05.mma` + TMEM + TMA + 1/2-CTA + PDL kernel.
fn build_blackwell_tcgen05_kernel(
    spec: &GemmCodegenSpec,
    plan: &LegalizedIsaPlan,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    let cta_group = plan.cta_group_size;
    let cta_mod = if cta_group == 2 {
        "cta_group::2"
    } else {
        "cta_group::1"
    };
    let local_m = spec.tile_m / cta_group;
    let local_n = spec.tile_n / cta_group;
    let a_bytes = spec
        .dtype
        .checked_tile_bytes(local_m * spec.tile_k)
        .unwrap_or(0);
    let b_bytes = spec
        .dtype
        .checked_tile_bytes(local_n * spec.tile_k)
        .unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = align_up(tx_bytes, 1024);
    let stages = spec.stages;
    let bars_base = stage_stride * stages;
    let mma_bars_base = bars_base + stages * 8;
    let taddr_off = bars_base + stages * 16 + 64;
    let idesc = encode_tcgen05_idesc(spec.dtype, spec.tile_m, spec.tile_n);
    // Base template descriptor derived from `spec.swizzle`; runtime adds `(smem_addr >> 4)`.
    let (lbo, sbo) = swizzle_lbo_sbo(spec.swizzle);
    let desc_template = encode_tcgen05_smem_desc(0, lbo, sbo, 0, spec.swizzle);
    let k_unit = spec.dtype.tcgen05_k();
    let k_subtiles = (spec.tile_k / k_unit).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(k_unit).unwrap_or(16);

    let mut body: Vec<String> = Vec::with_capacity(128);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd0, [out_ptr];".into());
    body.push("cvta.to.global.u64 %rd0, %rd0;".into());
    body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
    body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
    body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    body.push("ld.param.u32 %r0, [k_tiles];".into());
    body.push("ld.param.u32 %r1, [ld_out];".into());
    body.push("mov.u32 %r2, %tid.x;".into());
    body.push("shr.u32 %r3, %r2, 5;".into()); // warp id
    body.push("mov.u32 %r4, %ctaid.x;".into());
    body.push("mov.u32 %r5, %ctaid.y;".into());
    body.push("mov.u64 %rd5, smem_pool;".into());
    body.push("cvt.u32.u64 %r6, %rd5;".into());
    body.push(format!("add.u32 %r7, %r6, {bars_base};")); // mbarrier_tma[0..stages]
    body.push(format!("add.u32 %r8, %r6, {mma_bars_base};")); // mbarrier_mma[0..stages]
    body.push(format!("add.u32 %r9, %r6, {taddr_off};")); // taddr slot

    if cta_group == 2 {
        body.push("mov.u32 %r10, %cluster_ctarank;".into());
        body.push("and.b32 %r11, %r10, 1;".into());
        body.push("setp.eq.u32 %p_leader, %r11, 0;".into());
    } else {
        body.push("mov.u32 %r10, 0;".into());
        body.push("setp.eq.u32 %p_leader, %r10, 0;".into());
    }

    // Warp 0 allocates TMEM columns (`cta_group::1` or `cta_group::2`) and relinquishes alloc permit.
    body.push("setp.eq.u32 %p0, %r3, 0;".into());
    body.push("@!%p0 bra L_AFTER_ALLOC;".into());
    body.push(format!(
        "tcgen05.alloc.{cta_mod}.sync.aligned.shared::cta.b32 [%r9], {tmem_columns};"
    ));
    body.push(format!(
        "tcgen05.relinquish_alloc_permit.{cta_mod}.sync.aligned;"
    ));
    body.push("L_AFTER_ALLOC:".into());

    // Thread 0 initializes all `stages` TMA & MMA mbarriers.
    body.push("setp.eq.u32 %p1, %r2, 0;".into());
    body.push("@!%p1 bra L_AFTER_MBAR;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r7 + {off}], 1;"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r8 + {off}], 1;"));
    }
    body.push("L_AFTER_MBAR:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    if cta_group == 2 {
        body.push("fence.mbarrier_init.release.cluster;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r12, [%r9];".into()); // TMEM base address `d`
    if let Some(unit_sf) = spec.dtype.unit_scale_word() {
        let sfa_off = spec.tile_n;
        let sfb_off = spec.tile_n + 4;
        body.push(format!("add.u32 %r_tmem_sfa, %r12, {sfa_off};"));
        body.push(format!("add.u32 %r_tmem_sfb, %r12, {sfb_off};"));
        body.push("shl.b32 %r_sf_row, %r3, 21;".into());
        body.push("add.u32 %r_sf_row, %r_sf_row, %r12;".into());
        body.push(format!("mov.b32 %r_sf_val, 0x{unit_sf:08X};"));
        body.push(format!("add.u32 %r_sf_col, %r_sf_row, {sfa_off};"));
        body.push(
            "tcgen05.st.sync.aligned.32x32b.x4.b32 [%r_sf_col], {%r_sf_val, %r_sf_val, %r_sf_val, %r_sf_val};"
                .into(),
        );
        body.push(format!("add.u32 %r_sf_col, %r_sf_row, {sfb_off};"));
        body.push(
            "tcgen05.st.sync.aligned.32x32b.x4.b32 [%r_sf_col], {%r_sf_val, %r_sf_val, %r_sf_val, %r_sf_val};"
                .into(),
        );
        body.push("tcgen05.wait::st.sync.aligned;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        if cta_group == 2 {
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
        } else {
            body.push("bar.sync 0;".into());
        }
        body.push("tcgen05.fence::after_thread_sync;".into());
    }

    // Multi-stage K-tile ring (`stage = k_idx % stages`, parity flips on ring wrap).
    // For `cta_group::2`, the 2 CTAs in a cluster cooperate on one `(tile_m, tile_n)` output tile:
    //   cluster_x = %ctaid.x >> 1, peer = %r11 (`0` or `1`)
    //   a_row_base = %ctaid.y * tile_m + peer * local_m  (each CTA loads `tile_m / 2` rows of A)
    //   b_col_base = cluster_x * tile_n + peer * local_n (each CTA loads `tile_n / 2` cols of B)
    //   d_col_base = cluster_x * tile_n                  (each CTA holds all `tile_n` TMEM cols)
    body.push("mov.u32 %r13, 0;".into()); // k_idx
    body.push("mov.u32 %r14, 0;".into()); // parity
    body.push("mov.u32 %r_stage, 0;".into()); // ring slot
    if cta_group == 2 {
        body.push(format!("mul.lo.u32 %r15, %r5, {};", spec.tile_m));
        body.push(format!("mad.lo.u32 %r15, %r11, {local_m}, %r15;")); // a_row_base = d_row_base
        body.push("shr.u32 %r_dcol, %r4, 1;".into());
        body.push(format!("mul.lo.u32 %r_dcol, %r_dcol, {};", spec.tile_n)); // d_col_base
        body.push(format!("mad.lo.u32 %r16, %r11, {local_n}, %r_dcol;")); // b_col_base
    } else {
        body.push(format!("mul.lo.u32 %r15, %r5, {local_m};")); // a_row_base = d_row_base
        body.push(format!("mul.lo.u32 %r_dcol, %r4, {};", spec.tile_n)); // d_col_base
        body.push("mov.u32 %r16, %r_dcol;".into()); // b_col_base
    }
    body.push("L_K_LOOP:".into());
    body.push("setp.ge.u32 %p2, %r13, %r0;".into());
    body.push("@%p2 bra L_K_DONE;".into());

    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r6;"));
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_tma_bar, %r7, %r_boff;".into());
    body.push("add.u32 %r_mma_bar, %r8, %r_boff;".into());

    // Thread 0 arrives expect_tx and issues 2D TMA loads for A and B into `stage` SMEM slot.
    body.push("@!%p1 bra L_WAIT_TMA;".into());
    body.push(format!(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
    ));
    body.push(format!("mul.lo.u32 %r17, %r13, {};", spec.tile_k)); // k coord
    emit_tma_2d_gemm_atoms(
        &mut body,
        spec,
        local_m,
        local_n,
        "%r_sbase",
        "%r18",
        "%r17",
        "%r15",
        "%r16",
        "%r_tma_bar",
        a_bytes,
    );
    body.push("L_WAIT_TMA:".into());
    body.push("L_SPIN_TMA:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r_tma_bar], %r14;".into());
    body.push("@!%p3 bra L_SPIN_TMA;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    }

    // Leader thread 0 issues `tcgen05.mma` across all K subtiles of the stage and commits completion.
    body.push("and.pred %p4, %p1, %p_leader;".into());
    body.push("@!%p4 bra L_WAIT_MMA;".into());
    body.push(format!("mov.u32 %r21, {idesc};"));
    let tc_kind = spec.dtype.tcgen05_kind();
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k);
    for ks in 0..k_subtiles {
        let a_sub_off = tma_atom_subtile_offset(local_m, atom_bytes, k_sub_stride_bytes, ks);
        let b_sub_off = a_bytes + tma_atom_subtile_offset(local_n, atom_bytes, k_sub_stride_bytes, ks);
        if a_sub_off == 0 {
            body.push("shr.u32 %r19, %r_sbase, 4;".into());
        } else {
            body.push(format!("add.u32 %r19, %r_sbase, {a_sub_off};"));
            body.push("shr.u32 %r19, %r19, 4;".into());
        }
        body.push(format!("add.u32 %r20, %r_sbase, {b_sub_off};"));
        body.push("cvt.u64.u32 %rd1, %r19;".into());
        body.push(format!("or.b64 %rd1, %rd1, {desc_template};"));
        body.push("shr.u32 %r20, %r20, 4;".into());
        body.push("cvt.u64.u32 %rd2, %r20;".into());
        body.push(format!("or.b64 %rd2, %rd2, {desc_template};"));
        if ks == 0 {
            body.push("setp.ne.u32 %p_acc, %r13, 0;".into());
        } else {
            body.push("setp.eq.u32 %p_acc, %r10, %r10;".into());
        }
        if spec.dtype.is_block_scaled_fp4() {
            body.push(format!(
                "tcgen05.mma.{cta_mod}.{tc_kind} [%r12], %rd1, %rd2, %r21, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
            ));
        } else {
            body.push(format!(
                "tcgen05.mma.{cta_mod}.{tc_kind} [%r12], %rd1, %rd2, %r21, %p_acc;"
            ));
        }
    }
    if cta_group == 2 {
        body.push("mov.u32 %r26, 3;".into());
        body.push("shl.b32 %r26, %r26, %r10;".into());
        body.push("cvt.u16.u32 %rh0, %r26;".into());
        body.push(format!(
            "tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_mma_bar], %rh0;"
        ));
    } else {
        body.push(format!(
            "tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.b64 [%r_mma_bar];"
        ));
    }
    body.push("L_WAIT_MMA:".into());
    body.push("L_SPIN_MMA:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p5, [%r_mma_bar], %r14;".into());
    body.push("@!%p5 bra L_SPIN_MMA;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r14, %r14, 1;".into());
    body.push("add.u32 %r13, %r13, 1;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("bra L_K_LOOP;".into());

    body.push("L_K_DONE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    // Full-tile TMEM epilogue respecting exact PTX ISA §9.7.16.4.2 Layout D/A (`local_m=128`)
    // and Layout F (`local_m=64`, lanes `0..15` per warp hold rows `warp*16 + lane`); all 4 warps
    // execute `tcgen05.ld.sync.aligned.32x32b` warp-convergently and predicate global stores on `%p_row_ok`.
    emit_tcgen05_local_row_map(&mut body, local_m, "%r2", "%r3", "%r23", "%p_row_ok", "%r22");
    body.push("add.u32 %r23, %r15, %r23;".into()); // global_row = d_row_base + local_row
    body.push("mul.wide.u32 %rd_row, %r23, %r1;".into()); // global_row * ld_out (64-bit)
    body.push("shl.b32 %r25, %r3, 21;".into()); // (32 * warp) << 16 in TMEM row bits
    body.push("add.u32 %r25, %r12, %r25;".into()); // warp base TMEM addr
    // When `k_tiles == 0`, TMEM was never written by `tcgen05.mma`; store exact 0.0 instead of reading TMEM.
    body.push("setp.eq.u32 %p_kzero, %r0, 0;".into());
    for c in 0..16u32 {
        body.push(format!("mov.f32 %f{c}, 0f00000000;"));
    }
    let col_chunks = spec.tile_n / 16;
    for cc in 0..col_chunks {
        let tmem_col_off = cc * 16;
        let out_col_off = cc * 16;
        body.push(format!("@%p_kzero bra L_EP_STORE_{cc};"));
        if tmem_col_off == 0 {
            body.push("mov.u32 %r26, %r25;".into());
        } else {
            body.push(format!("add.u32 %r26, %r25, {tmem_col_off};"));
        }
        body.push(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r26];"
                .into(),
        );
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        body.push(format!("L_EP_STORE_{cc}:"));
        body.push(format!("add.u32 %r27, %r_dcol, {out_col_off};"));
        body.push("cvt.u64.u32 %rd3, %r27;".into());
        body.push("add.u64 %rd3, %rd_row, %rd3;".into());
        body.push("shl.b64 %rd3, %rd3, 2;".into());
        body.push("add.u64 %rd4, %rd0, %rd3;".into());
        for c in 0..16u32 {
            let byte_off = c * 4;
            body.push(format!("@%p_row_ok st.global.f32 [%rd4 + {byte_off}], %f{c};"));
        }
    }
    if spec.tile_n % 16 == 8 {
        let tail_col = col_chunks * 16;
        body.push("@%p_kzero bra L_EP_STORE_TAIL;".into());
        if tail_col == 0 {
            body.push("mov.u32 %r26, %r25;".into());
        } else {
            body.push(format!("add.u32 %r26, %r25, {tail_col};"));
        }
        body.push(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r26];"
                .into(),
        );
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        body.push("L_EP_STORE_TAIL:".into());
        body.push(format!("add.u32 %r27, %r_dcol, {tail_col};"));
        body.push("cvt.u64.u32 %rd3, %r27;".into());
        body.push("add.u64 %rd3, %rd_row, %rd3;".into());
        body.push("shl.b64 %rd3, %rd3, 2;".into());
        body.push("add.u64 %rd4, %rd0, %rd3;".into());
        for c in 0..8u32 {
            let byte_off = c * 4;
            body.push(format!("@%p_row_ok st.global.f32 [%rd4 + {byte_off}], %f{c};"));
        }
    }

    // Symmetric TMEM deallocation after CTA/cluster barrier (required by tcgen05 protocol!).
    body.push("tcgen05.fence::before_thread_sync;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("@!%p0 bra L_EXIT;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!(
        "tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r12, {tmem_columns};"
    ));
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: vec![
            PtxParam {
                name: "tmap_a".into(),
                kind: PtxParamKind::TensorMap,
            },
            PtxParam {
                name: "tmap_b".into(),
                kind: PtxParamKind::TensorMap,
            },
            PtxParam {
                name: "out_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "k_tiles".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
            PtxParam {
                name: "ld_out".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
        ],
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: if spec.cluster_ctas > 1 {
                Some([spec.cluster_ctas, 1, 1])
            } else {
                None
            },
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: vec![
            PtxRegDecl::bank(PtxType::Pred, "%p", 8),
            PtxRegDecl::named(
                PtxType::Pred,
                &["%p_leader", "%p_acc", "%p_wrap", "%p_row_ok", "%p_kzero"],
            ),
            PtxRegDecl::bank(PtxType::U16, "%rh", 2),
            PtxRegDecl::bank(PtxType::B32, "%r", 28),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_stage",
                    "%r_sbase",
                    "%r_boff",
                    "%r_tma_bar",
                    "%r_mma_bar",
                    "%r_dcol",
                    "%r_sf_row",
                    "%r_sf_col",
                ],
            ),
            PtxRegDecl::named(PtxType::B32, &["%r_sf_val", "%r_tmem_sfa", "%r_tmem_sfb"]),
            PtxRegDecl::bank(PtxType::B64, "%rd", 6),
            PtxRegDecl::named(PtxType::U64, &["%rd_tmap_a", "%rd_tmap_b", "%rd_row"]),
            PtxRegDecl::bank(PtxType::F32, "%f", 16),
        ],
        body,
    }
}

/// Hopper (`sm_90a`) warp-specialized `setmaxnreg` + multi-stage TMA ring + `wgmma.mma_async` + `mbarrier`.
fn build_hopper_wgmma_kernel(spec: &GemmCodegenSpec, threads_per_block: u32) -> PtxKernel {
    let a_bytes = spec
        .dtype
        .checked_tile_bytes(spec.tile_m * spec.tile_k)
        .unwrap_or(0);
    let b_bytes = spec
        .dtype
        .checked_tile_bytes(spec.tile_n * spec.tile_k)
        .unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = align_up(tx_bytes, 1024);
    let stages = spec.stages;
    let bars_base = stage_stride * stages;
    let empty_bars_base = bars_base + stages * 8;
    let (lbo, sbo) = swizzle_lbo_sbo(spec.swizzle);
    let desc_template = encode_smem_matrix_desc(0, lbo, sbo, 0, spec.swizzle);
    let wk = spec.dtype.wgmma_k();
    let k_subtiles = (spec.tile_k / wk).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
    // Full-tile WGMMA accumulator width: Hopper natively supports N in 8..=256 (step 8),
    // holding `wgmma_n / 2` FP32 regs/thread per 128-thread consumer warpgroup.
    // For `tile_m == 128`, 2 consumer warpgroups split M (`cwg = wg - 1`, 64 rows each).
    let consumer_wgs = spec.tile_m / 64;
    let consumer_threads = consumer_wgs * 128;
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k);
    let cwg_a_stride_bytes = 64 * atom_bytes;
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let wgmma_n = spec.tile_n;
    let n_acc_regs = wgmma_n / 2;
    let n_groups = wgmma_n / 8;

    let mut body: Vec<String> = Vec::with_capacity(160);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd0, [out_ptr];".into());
    body.push("cvta.to.global.u64 %rd0, %rd0;".into());
    body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
    body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
    body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    body.push("ld.param.u32 %r0, [k_tiles];".into());
    body.push("ld.param.u32 %r_ldo, [ld_out];".into());
    body.push("mov.u32 %r1, %tid.x;".into());
    body.push("shr.u32 %r2, %r1, 7;".into()); // warpgroup id (0 = producer, 1 = consumer)
    body.push("mov.u32 %r3, %ctaid.x;".into());
    body.push("mov.u32 %r4, %ctaid.y;".into());
    body.push("mov.u64 %rd5, smem_pool;".into());
    body.push("cvt.u32.u64 %r5, %rd5;".into());
    body.push(format!("add.u32 %r6, %r5, {bars_base};")); // full mbarrier[0..stages]
    body.push(format!("add.u32 %r7, %r5, {empty_bars_base};")); // empty mbarrier[0..stages]

    body.push("setp.eq.u32 %p0, %r1, 0;".into());
    body.push("@!%p0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r6 + {off}], 1;"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r7 + {off}], {consumer_threads};"
        ));
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p1, %r2, 0;".into());
    body.push("@!%p1 bra L_CONSUMER;".into());

    // Producer warpgroup: shed registers (`setmaxnreg.dec`) and drive `stages`-deep TMA ring.
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"));
    body.push("mov.u32 %r8, 0;".into()); // k_idx
    body.push("mov.u32 %r9, 0;".into()); // empty parity (flips on wrap once k_idx >= stages)
    body.push("mov.u32 %r_stage, 0;".into());
    body.push(format!("mul.lo.u32 %r10, %r4, {};", spec.tile_m));
    body.push(format!("mul.lo.u32 %r11, %r3, {};", spec.tile_n));
    body.push("L_PROD_LOOP:".into());
    body.push("setp.ge.u32 %p2, %r8, %r0;".into());
    body.push("@%p2 bra L_PROD_EXIT;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_full_bar, %r6, %r_boff;".into());
    body.push("add.u32 %r_empty_bar, %r7, %r_boff;".into());
    body.push(format!("setp.lt.u32 %p_prefill, %r8, {stages};"));
    body.push("@%p_prefill bra L_PROD_ISSUE;".into());
    body.push("L_SPIN_EMPTY:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r_empty_bar], %r9;".into());
    body.push("@!%p3 bra L_SPIN_EMPTY;".into());
    body.push("L_PROD_ISSUE:".into());
    body.push("@!%p0 bra L_PROD_NEXT;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r5;"));
    body.push(format!(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_full_bar], {tx_bytes};"
    ));
    body.push(format!("mul.lo.u32 %r12, %r8, {};", spec.tile_k));
    emit_tma_2d_gemm_atoms(
        &mut body,
        spec,
        spec.tile_m,
        spec.tile_n,
        "%r_sbase",
        "%r13",
        "%r12",
        "%r10",
        "%r11",
        "%r_full_bar",
        a_bytes,
    );
    body.push("L_PROD_NEXT:".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("setp.ge.u32 %p_not_pre, %r8, {stages};"));
    body.push("and.pred %p_flip, %p_wrap, %p_not_pre;".into());
    body.push("@%p_flip xor.b32 %r9, %r9, 1;".into());
    body.push("add.u32 %r8, %r8, 1;".into());
    body.push("bra L_PROD_LOOP;".into());
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    // Consumer warpgroup(s): claim derived launch-pool registers and run full-width `wgmma.mma_async`.
    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"));
    body.push("sub.u32 %r_cwg, %r2, 1;".into()); // consumer warpgroup index (0 or 1)
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride_bytes};"));
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    body.push("mov.u32 %r8, 0;".into());
    body.push("mov.u32 %r9, 0;".into()); // full parity (flips on every ring wrap)
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("L_CONS_LOOP:".into());
    body.push("setp.ge.u32 %p2, %r8, %r0;".into());
    body.push("@%p2 bra L_CONS_STORE;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_full_bar, %r6, %r_boff;".into());
    body.push("add.u32 %r_empty_bar, %r7, %r_boff;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r5;"));
    body.push("L_SPIN_FULL:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p4, [%r_full_bar], %r9;".into());
    body.push("@!%p4 bra L_SPIN_FULL;".into());
    body.push("wgmma.fence.sync.aligned;".into());
    let dt = spec.dtype.ptx_elem();
    let acc_list: String = (0..n_acc_regs)
        .map(|i| format!("%f{i}"))
        .collect::<Vec<_>>()
        .join(",");
    for ks in 0..k_subtiles {
        let a_sub_off = tma_atom_subtile_offset(spec.tile_m, atom_bytes, k_sub_stride_bytes, ks);
        let b_sub_off = a_bytes + tma_atom_subtile_offset(spec.tile_n, atom_bytes, k_sub_stride_bytes, ks);
        body.push("add.u32 %r14, %r_sbase, %r_cwg_a;".into());
        if a_sub_off != 0 {
            body.push(format!("add.u32 %r14, %r14, {a_sub_off};"));
        }
        body.push("shr.u32 %r14, %r14, 4;".into());
        body.push(format!("add.u32 %r15, %r_sbase, {b_sub_off};"));
        body.push("cvt.u64.u32 %rd1, %r14;".into());
        body.push(format!("or.b64 %rd1, %rd1, {desc_template};"));
        body.push("shr.u32 %r15, %r15, 4;".into());
        body.push("cvt.u64.u32 %rd2, %r15;".into());
        body.push(format!("or.b64 %rd2, %rd2, {desc_template};"));
        let wgmma_op = match spec.dtype {
            MmaDType::Bf16 | MmaDType::F16 => format!(
                "wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wk}.f32.{dt}.{dt} {{{acc_list}}}, %rd1, %rd2, 1, 1, 1, 0, 0;"
            ),
            _ => format!(
                "wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wk}.f32.{dt}.{dt} {{{acc_list}}}, %rd1, %rd2, 1, 1, 1;"
            ),
        };
        body.push(wgmma_op);
    }
    body.push("wgmma.commit_group.sync.aligned;".into());
    body.push("wgmma.wait_group.sync.aligned 0;".into());
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r9, %r9, 1;".into());
    body.push("add.u32 %r8, %r8, 1;".into());
    body.push("bra L_CONS_LOOP;".into());

    // Exact PTX ISA Table 139 WGMMA accumulator epilogue storing all `64 × wgmma_n` elements:
    // row0 = cta_m + warp*16 + (lane >> 2), row1 = row0 + 8, col = cta_n + 8*g + 2*(lane & 3) + {0,1}.
    body.push("L_CONS_STORE:".into());
    body.push("and.b32 %r10, %r1, 127;".into()); // tid_wg
    body.push("shr.u32 %r11, %r10, 5;".into()); // warp in wg (0..3)
    body.push("and.b32 %r12, %r10, 31;".into()); // lane (0..31)
    body.push("shr.u32 %r13, %r12, 2;".into()); // group (0..7)
    body.push("and.b32 %r14, %r12, 3;".into()); // pair (0..3)
    body.push("shl.b32 %r14, %r14, 1;".into()); // 2 * pair
    body.push("shl.b32 %r11, %r11, 4;".into()); // warp * 16
    body.push("add.u32 %r11, %r11, %r13;".into()); // local_row0 within cwg
    body.push("mad.lo.u32 %r11, %r_cwg, 64, %r11;".into()); // + cwg * 64
    body.push(format!("mad.lo.u32 %r11, %r4, {}, %r11;", spec.tile_m)); // global_row0
    body.push("add.u32 %r15, %r11, 8;".into()); // global_row1 = global_row0 + 8
    body.push(format!("mad.lo.u32 %r16, %r3, {}, %r14;", spec.tile_n)); // global_col_base
    body.push("mul.wide.u32 %rd3, %r11, %r_ldo;".into()); // row0 * ld_out (64-bit)
    body.push("cvt.u64.u32 %rd5, %r16;".into());
    body.push("add.u64 %rd3, %rd3, %rd5;".into());
    body.push("shl.b64 %rd3, %rd3, 2;".into());
    body.push("add.u64 %rd3, %rd0, %rd3;".into()); // row0 base ptr
    body.push("mul.wide.u32 %rd4, %r15, %r_ldo;".into()); // row1 * ld_out (64-bit)
    body.push("add.u64 %rd4, %rd4, %rd5;".into());
    body.push("shl.b64 %rd4, %rd4, 2;".into());
    body.push("add.u64 %rd4, %rd0, %rd4;".into()); // row1 base ptr
    for g in 0..n_groups {
        let base_reg = g * 4;
        let col_byte_off = g * 8 * 4;
        let col_byte_off1 = col_byte_off + 4;
        body.push(format!("st.global.f32 [%rd3 + {col_byte_off}], %f{};", base_reg));
        body.push(format!("st.global.f32 [%rd3 + {col_byte_off1}], %f{};", base_reg + 1));
        body.push(format!("st.global.f32 [%rd4 + {col_byte_off}], %f{};", base_reg + 2));
        body.push(format!("st.global.f32 [%rd4 + {col_byte_off1}], %f{};", base_reg + 3));
    }

    body.push("L_DONE:".into());
    if spec.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: vec![
            PtxParam {
                name: "tmap_a".into(),
                kind: PtxParamKind::TensorMap,
            },
            PtxParam {
                name: "tmap_b".into(),
                kind: PtxParamKind::TensorMap,
            },
            PtxParam {
                name: "out_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "k_tiles".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
            PtxParam {
                name: "ld_out".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
        ],
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: if spec.cluster_ctas > 1 {
                Some([spec.cluster_ctas, 1, 1])
            } else {
                None
            },
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: vec![
            PtxRegDecl::bank(PtxType::Pred, "%p", 6),
            PtxRegDecl::named(
                PtxType::Pred,
                &["%p_prefill", "%p_wrap", "%p_not_pre", "%p_flip"],
            ),
            PtxRegDecl::bank(PtxType::U32, "%r", 18),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_stage",
                    "%r_sbase",
                    "%r_boff",
                    "%r_full_bar",
                    "%r_empty_bar",
                    "%r_ldo",
                    "%r_cwg",
                    "%r_cwg_a",
                ],
            ),
            PtxRegDecl::bank(PtxType::U64, "%rd", 6),
            PtxRegDecl::named(PtxType::U64, &["%rd_tmap_a", "%rd_tmap_b"]),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        ],
        body,
    }
}

/// Shared `2×2` warp-grid `ldmatrix` + `mma.sync.aligned.m16n8` tile body for `sm_80`/`sm_86`/`sm_89`/`sm_120a`.
///
/// Each of the 4 warps (128 threads) owns `(tile_m / 2) × (tile_n / 2)`, stepped in `m16n8` atoms
/// across all `k_subtiles`.
#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_warp_tile(
    body: &mut Vec<String>,
    spec: &GemmCodegenSpec,
    uses_tma: bool,
    a_bytes: u32,
    k_subtiles: u32,
    k_sub_stride_bytes: u32,
    m_atoms: u32,
    n_atoms: u32,
    sbase_reg: &str,
    warp_m_off_reg: &str,
    warp_n_off_reg: &str,
    lane_a_off_reg: &str,
    lane_b_off_reg: &str,
) {
    let row_bytes = spec.dtype.checked_tile_bytes(spec.tile_k).unwrap_or(0);
    let stride_bytes = if uses_tma {
        tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k)
    } else {
        row_bytes
    };
    let swiz_mask = if uses_tma {
        spec.swizzle.tma_xor_mask()
    } else {
        0
    };
    let subtiles_per_atom = (stride_bytes / k_sub_stride_bytes.max(1)).max(1);
    let a_swz_atom_bytes = spec.tile_m * stride_bytes;
    let b_swz_atom_bytes = spec.tile_n * stride_bytes;
    for ks in 0..k_subtiles {
        let atom = ks / subtiles_per_atom;
        let inner = ks % subtiles_per_atom;
        let sub_off = inner * k_sub_stride_bytes;
        let a_blk_off = atom * a_swz_atom_bytes;
        let b_blk_off = atom * b_swz_atom_bytes;
        for mi in 0..m_atoms {
            let a_in_atom = mi * 16 * stride_bytes + sub_off;
            body.push(format!("add.u32 %r_aaddr, {warp_m_off_reg}, {lane_a_off_reg};"));
            if a_in_atom > 0 {
                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in_atom};"));
            }
            if swiz_mask != 0 {
                body.push("shr.u32 %r_swz, %r_aaddr, 3;".into());
                body.push(format!("and.b32 %r_swz, %r_swz, {swiz_mask};"));
                body.push("xor.b32 %r_aaddr, %r_aaddr, %r_swz;".into());
            }
            if a_blk_off > 0 {
                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_blk_off};"));
            }
            body.push(format!("add.u32 %r_aaddr, %r_aaddr, {sbase_reg};"));
            body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
            for ni in 0..n_atoms {
                let b_in_atom = ni * 8 * stride_bytes + sub_off;
                body.push(format!("add.u32 %r_baddr, {warp_n_off_reg}, {lane_b_off_reg};"));
                if b_in_atom > 0 {
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_in_atom};"));
                }
                if swiz_mask != 0 {
                    body.push("shr.u32 %r_swz, %r_baddr, 3;".into());
                    body.push(format!("and.b32 %r_swz, %r_swz, {swiz_mask};"));
                    body.push("xor.b32 %r_baddr, %r_baddr, %r_swz;".into());
                }
                let b_base_off = a_bytes + b_blk_off;
                body.push(format!("add.u32 %r_baddr, %r_baddr, {b_base_off};"));
                body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase_reg};"));
                body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                let fbase = (mi * n_atoms + ni) * 4;
                let (f0, f1, f2, f3) = (fbase, fbase + 1, fbase + 2, fbase + 3);
                let d_reg = format!("{{%f{f0},%f{f1},%f{f2},%f{f3}}}");
                body.push(spec.dtype.mma_sync_instruction(
                    &d_reg,
                    "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                    "{%r_fb0,%r_fb1}",
                    &d_reg,
                    "%r_sfa",
                    "%r_sfb",
                ));
            }
        }
    }
}

/// Shared exact `mma.sync.m16n8` epilogue writing all `(tile_m, tile_n)` elements to `out_ptr`.
#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_epilogue(
    body: &mut Vec<String>,
    spec: &GemmCodegenSpec,
    m_atoms: u32,
    n_atoms: u32,
    out_ptr_reg: &str,
    tid_reg: &str,
    ctax_reg: &str,
    ctay_reg: &str,
    ldo_reg: &str,
) {
    let warp_m = (spec.tile_m / 2).max(16);
    let warp_n = (spec.tile_n / 2).max(8);
    body.push(format!("shr.u32 %r_ep0, {tid_reg}, 5;")); // warp (0..3)
    body.push("shr.u32 %r_ep1, %r_ep0, 1;".into()); // warp_m_id (0..1)
    body.push("and.b32 %r_ep2, %r_ep0, 1;".into()); // warp_n_id (0..1)
    body.push(format!("and.b32 %r_ep3, {tid_reg}, 31;")); // lane
    body.push("shr.u32 %r_ep4, %r_ep3, 2;".into()); // group (0..7)
    body.push("and.b32 %r_ep5, %r_ep3, 3;".into()); // pair (0..3)
    body.push("shl.b32 %r_ep5, %r_ep5, 1;".into()); // 2 * pair
    body.push(format!("mad.lo.u32 %r_ep1, %r_ep1, {warp_m}, %r_ep4;"));
    body.push(format!("mad.lo.u32 %r_ep1, {ctay_reg}, {}, %r_ep1;", spec.tile_m)); // row_base
    body.push(format!("mad.lo.u32 %r_ep2, %r_ep2, {warp_n}, %r_ep5;"));
    body.push(format!("mad.lo.u32 %r_ep2, {ctax_reg}, {}, %r_ep2;", spec.tile_n)); // col_base
    for mi in 0..m_atoms {
        let r0_off = mi * 16;
        let r1_off = r0_off + 8;
        if r0_off == 0 {
            body.push("mov.u32 %r_ep6, %r_ep1;".into());
        } else {
            body.push(format!("add.u32 %r_ep6, %r_ep1, {r0_off};"));
        }
        body.push(format!("add.u32 %r_ep7, %r_ep1, {r1_off};"));
        body.push(format!("mul.wide.u32 %rd_ep0, %r_ep6, {ldo_reg};"));
        body.push("cvt.u64.u32 %rd_ep2, %r_ep2;".into());
        body.push("add.u64 %rd_ep0, %rd_ep0, %rd_ep2;".into());
        body.push("shl.b64 %rd_ep0, %rd_ep0, 2;".into());
        body.push(format!("add.u64 %rd_ep0, {out_ptr_reg}, %rd_ep0;"));
        body.push(format!("mul.wide.u32 %rd_ep1, %r_ep7, {ldo_reg};"));
        body.push("add.u64 %rd_ep1, %rd_ep1, %rd_ep2;".into());
        body.push("shl.b64 %rd_ep1, %rd_ep1, 2;".into());
        body.push(format!("add.u64 %rd_ep1, {out_ptr_reg}, %rd_ep1;"));
        for ni in 0..n_atoms {
            let fbase = (mi * n_atoms + ni) * 4;
            let c_byte = ni * 8 * 4;
            let c_byte1 = c_byte + 4;
            body.push(format!("st.global.f32 [%rd_ep0 + {c_byte}], %f{};", fbase));
            body.push(format!("st.global.f32 [%rd_ep0 + {c_byte1}], %f{};", fbase + 1));
            body.push(format!("st.global.f32 [%rd_ep1 + {c_byte}], %f{};", fbase + 2));
            body.push(format!("st.global.f32 [%rd_ep1 + {c_byte1}], %f{};", fbase + 3));
        }
    }
}

/// Blackwell Consumer (`sm_120a`) multi-stage TMA ring + `mbarrier` + `ldmatrix` + `mma.sync` kernel (99 KiB SMEM).
fn build_blackwell_consumer_mma_kernel(
    spec: &GemmCodegenSpec,
    threads_per_block: u32,
) -> PtxKernel {
    let a_bytes = spec
        .dtype
        .checked_tile_bytes(spec.tile_m * spec.tile_k)
        .unwrap_or(0);
    let b_bytes = spec
        .dtype
        .checked_tile_bytes(spec.tile_n * spec.tile_k)
        .unwrap_or(0);
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.tile_k);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = align_up(tx_bytes, 1024);
    let stages = spec.stages;
    let bar_off = stage_stride * stages;
    let mk = spec.dtype.mma_sync_k();
    let k_subtiles = (spec.tile_k / mk).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let m_atoms = ((spec.tile_m / 2) / 16).max(1);
    let n_atoms = ((spec.tile_n / 2) / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m_bytes = (spec.tile_m / 2) * atom_bytes;
    let warp_n_bytes = (spec.tile_n / 2) * atom_bytes;

    let mut body: Vec<String> = Vec::with_capacity(160);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd0, [out_ptr];".into());
    body.push("cvta.to.global.u64 %rd0, %rd0;".into());
    body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
    body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
    body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    body.push("ld.param.u32 %r0, [k_tiles];".into());
    body.push("ld.param.u32 %r_ldo, [ld_out];".into());
    body.push("mov.u32 %r1, %tid.x;".into());
    body.push("mov.u32 %r2, %ctaid.x;".into());
    body.push("mov.u32 %r3, %ctaid.y;".into());
    body.push("mov.u64 %rd3, smem_pool;".into());
    body.push("cvt.u32.u64 %r4, %rd3;".into());
    body.push(format!("add.u32 %r5, %r4, {bar_off};"));
    body.push("setp.eq.u32 %p0, %r1, 0;".into());
    body.push("@!%p0 bra L_BAR_INIT;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r5 + {off}], 1;"));
    }
    body.push("L_BAR_INIT:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    if let Some(unit_sf) = spec.dtype.unit_scale_word() {
        body.push(format!("mov.b32 %r_sfa, 0x{unit_sf:08X};"));
        body.push(format!("mov.b32 %r_sfb, 0x{unit_sf:08X};"));
    }
    // Precompute warp tile & lane ldmatrix offsets once outside K loop.
    body.push("shr.u32 %r12, %r1, 5;".into()); // warp
    body.push("shr.u32 %r13, %r12, 1;".into()); // warp_m_id
    body.push("and.b32 %r14, %r12, 1;".into()); // warp_n_id
    body.push(format!("mul.lo.u32 %r_wm, %r13, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r14, {warp_n_bytes};"));
    // Exact PTX `ldmatrix.m8n8.x4` (16x16 B16) and `m8n8.x2` (8x16 B16) lane address offsets:
    // A: row = lane & 15, col_bytes = lane & 16; B: row = lane & 7, col_bytes = (lane & 8) << 1.
    body.push("and.b32 %r15, %r1, 15;".into());
    body.push("and.b32 %r16, %r1, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r15, {atom_bytes}, %r16;"));
    body.push("and.b32 %r15, %r1, 7;".into());
    body.push("and.b32 %r16, %r1, 8;".into());
    body.push("shl.b32 %r16, %r16, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r15, {atom_bytes}, %r16;"));

    body.push("mov.u32 %r6, 0;".into()); // k_idx
    body.push("mov.u32 %r7, 0;".into()); // parity
    body.push("mov.u32 %r_stage, 0;".into());
    body.push(format!("mul.lo.u32 %r8, %r3, {};", spec.tile_m));
    body.push(format!("mul.lo.u32 %r9, %r2, {};", spec.tile_n));

    body.push("L_LOOP:".into());
    body.push("setp.ge.u32 %p1, %r6, %r0;".into());
    body.push("@%p1 bra L_STORE;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r4;"));
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_full_bar, %r5, %r_boff;".into());
    body.push("@!%p0 bra L_WAIT;".into());
    body.push(format!(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_full_bar], {tx_bytes};"
    ));
    body.push(format!("mul.lo.u32 %r10, %r6, {};", spec.tile_k));
    emit_tma_2d_gemm_atoms(
        &mut body,
        spec,
        spec.tile_m,
        spec.tile_n,
        "%r_sbase",
        "%r11",
        "%r10",
        "%r8",
        "%r9",
        "%r_full_bar",
        a_bytes,
    );
    body.push("L_WAIT:".into());
    body.push("L_SPIN:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r_full_bar], %r7;".into());
    body.push("@!%p2 bra L_SPIN;".into());
    emit_mma_sync_warp_tile(
        &mut body,
        spec,
        true,
        a_bytes,
        k_subtiles,
        k_sub_stride_bytes,
        m_atoms,
        n_atoms,
        "%r_sbase",
        "%r_wm",
        "%r_wn",
        "%r_la",
        "%r_lb",
    );
    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r7, %r7, 1;".into());
    body.push("add.u32 %r6, %r6, 1;".into());
    body.push("bra L_LOOP;".into());

    body.push("L_STORE:".into());
    emit_mma_sync_epilogue(&mut body, spec, m_atoms, n_atoms, "%rd0", "%r1", "%r2", "%r3", "%r_ldo");
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: vec![
            PtxParam {
                name: "tmap_a".into(),
                kind: PtxParamKind::TensorMap,
            },
            PtxParam {
                name: "tmap_b".into(),
                kind: PtxParamKind::TensorMap,
            },
            PtxParam {
                name: "out_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "k_tiles".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
            PtxParam {
                name: "ld_out".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
        ],
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: vec![
            PtxRegDecl::bank(PtxType::Pred, "%p", 4),
            PtxRegDecl::named(PtxType::Pred, &["%p_wrap"]),
            PtxRegDecl::bank(PtxType::U32, "%r", 18),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_stage", "%r_sbase", "%r_boff", "%r_full_bar", "%r_ldo", "%r_wm", "%r_wn",
                    "%r_la", "%r_lb", "%r_aaddr", "%r_baddr", "%r_swz", "%r_ep0", "%r_ep1",
                    "%r_ep2", "%r_ep3", "%r_ep4", "%r_ep5", "%r_ep6", "%r_ep7",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb"],
            ),
            PtxRegDecl::bank(PtxType::U64, "%rd", 4),
            PtxRegDecl::named(
                PtxType::U64,
                &["%rd_tmap_a", "%rd_tmap_b", "%rd_ep0", "%rd_ep1", "%rd_ep2"],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        ],
        body,
    }
}

/// Ampere/Ada (`sm_80`, `sm_86`, `sm_89`) multi-stage pipelined `cp.async.cg` + `ldmatrix` + `mma.sync`.
fn build_ampere_ada_mma_kernel(spec: &GemmCodegenSpec, threads_per_block: u32) -> PtxKernel {
    let a_bytes = spec
        .dtype
        .checked_tile_bytes(spec.tile_m * spec.tile_k)
        .unwrap_or(0);
    let b_bytes = spec
        .dtype
        .checked_tile_bytes(spec.tile_n * spec.tile_k)
        .unwrap_or(0);
    let row_bytes = spec.dtype.checked_tile_bytes(spec.tile_k).unwrap_or(0);
    let stage_stride = align_up(a_bytes + b_bytes, 1024);
    let stages = spec.stages;
    let wait_groups = stages.saturating_sub(1);
    let mk = spec.dtype.mma_sync_k();
    let k_subtiles = (spec.tile_k / mk).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let m_atoms = ((spec.tile_m / 2) / 16).max(1);
    let n_atoms = ((spec.tile_n / 2) / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m_bytes = (spec.tile_m / 2) * row_bytes;
    let warp_n_bytes = (spec.tile_n / 2) * row_bytes;

    let vec_stride = threads_per_block * 16;
    let a_vecs = a_bytes.div_ceil(vec_stride).max(1);
    let b_vecs = b_bytes.div_ceil(vec_stride).max(1);

    let emit_tile_cp_async = |body: &mut Vec<String>,
                              tag: &str,
                              slot_base_reg: &str,
                              k_tile_reg_or_imm: &str,
                              is_imm_k: bool| {
        if is_imm_k {
            let k_val: u32 = k_tile_reg_or_imm.parse().unwrap_or(0);
            body.push(format!("mov.u32 %r_koff, {};", k_val * row_bytes));
        } else {
            body.push(format!("mul.lo.u32 %r_koff, {k_tile_reg_or_imm}, {row_bytes};"));
        }
        // Load all `a_bytes` of A[cta_y*tile_m .., k_tile*tile_k ..] in 16-byte `cp.async.cg` chunks.
        for v in 0..a_vecs {
            let off_bytes = v * vec_stride;
            if off_bytes == 0 {
                body.push("mov.u32 %r_off, %r3;".into());
            } else {
                body.push(format!("add.u32 %r_off, %r3, {off_bytes};"));
            }
            body.push(format!("setp.lt.u32 %p_v, %r_off, {a_bytes};"));
            body.push(format!("@!%p_v bra L_SKIP_A_{tag}_{v};"));
            if row_bytes.is_power_of_two() {
                let shift = row_bytes.trailing_zeros();
                let mask = row_bytes - 1;
                body.push(format!("shr.u32 %r_lr, %r_off, {shift};"));
                body.push(format!("and.b32 %r_lc, %r_off, {mask};"));
            } else {
                body.push(format!("div.u32 %r_lr, %r_off, {row_bytes};"));
                body.push(format!("rem.u32 %r_lc, %r_off, {row_bytes};"));
            }
            body.push(format!("mad.lo.u32 %r_lr, %r_cy, {}, %r_lr;", spec.tile_m));
            body.push("add.u32 %r_lc, %r_lc, %r_koff;".into());
            body.push("mul.wide.u32 %rd3, %r_lr, %r_lda;".into());
            body.push("cvt.u64.u32 %rd6, %r_lc;".into());
            body.push("add.u64 %rd3, %rd3, %rd6;".into());
            body.push("add.u64 %rd4, %rd0, %rd3;".into());
            body.push(format!("add.u32 %r4, {slot_base_reg}, %r_off;"));
            body.push("cp.async.cg.shared.global [%r4], [%rd4], 16;".into());
            body.push(format!("L_SKIP_A_{tag}_{v}:"));
        }
        // Load all `b_bytes` of B[cta_x*tile_n .., k_tile*tile_k ..] in 16-byte `cp.async.cg` chunks.
        for v in 0..b_vecs {
            let off_bytes = v * vec_stride;
            if off_bytes == 0 {
                body.push("mov.u32 %r_off, %r3;".into());
            } else {
                body.push(format!("add.u32 %r_off, %r3, {off_bytes};"));
            }
            body.push(format!("setp.lt.u32 %p_v, %r_off, {b_bytes};"));
            body.push(format!("@!%p_v bra L_SKIP_B_{tag}_{v};"));
            if row_bytes.is_power_of_two() {
                let shift = row_bytes.trailing_zeros();
                let mask = row_bytes - 1;
                body.push(format!("shr.u32 %r_lr, %r_off, {shift};"));
                body.push(format!("and.b32 %r_lc, %r_off, {mask};"));
            } else {
                body.push(format!("div.u32 %r_lr, %r_off, {row_bytes};"));
                body.push(format!("rem.u32 %r_lc, %r_off, {row_bytes};"));
            }
            body.push(format!("mad.lo.u32 %r_lr, %r_cx, {}, %r_lr;", spec.tile_n));
            body.push("add.u32 %r_lc, %r_lc, %r_koff;".into());
            body.push("mul.wide.u32 %rd3, %r_lr, %r_ldb;".into());
            body.push("cvt.u64.u32 %rd6, %r_lc;".into());
            body.push("add.u64 %rd3, %rd3, %rd6;".into());
            body.push("add.u64 %rd5, %rd1, %rd3;".into());
            body.push(format!("add.u32 %r5, {slot_base_reg}, {a_bytes};"));
            body.push("add.u32 %r5, %r5, %r_off;".into());
            body.push("cp.async.cg.shared.global [%r5], [%rd5], 16;".into());
            body.push(format!("L_SKIP_B_{tag}_{v}:"));
        }
    };

    let mut body: Vec<String> = Vec::with_capacity(224);
    body.push("ld.param.u64 %rd0, [a_ptr];".into());
    body.push("cvta.to.global.u64 %rd0, %rd0;".into());
    body.push("ld.param.u64 %rd1, [b_ptr];".into());
    body.push("cvta.to.global.u64 %rd1, %rd1;".into());
    body.push("ld.param.u64 %rd2, [out_ptr];".into());
    body.push("cvta.to.global.u64 %rd2, %rd2;".into());
    body.push("ld.param.u32 %r0, [k_tiles];".into());
    body.push("ld.param.u32 %r_ldo, [ld_out];".into());
    body.push(format!("mul.lo.u32 %r_lda, %r0, {row_bytes};")); // K * elem_bytes
    body.push("mov.u32 %r_ldb, %r_lda;".into());
    body.push("mov.u32 %r1, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push("mov.u64 %rd3, smem_pool;".into());
    body.push("cvt.u32.u64 %r2, %rd3;".into());
    body.push("shl.b32 %r3, %r1, 4;".into()); // 16-byte cp.async vector per thread

    // Software-pipelined prologue: prime all `stages` ring slots (empty commit when s >= k_tiles
    // so `cp.async.wait_group (stages - 1)` always maintains exact in-flight group depth).
    for s in 0..stages {
        let slot_off = s * stage_stride;
        body.push(format!("setp.gt.u32 %p_pre, %r0, {s};"));
        body.push(format!("@!%p_pre bra L_PRE_COMMIT_{s};"));
        body.push(format!("add.u32 %r_pbase, %r2, {slot_off};"));
        let s_str = s.to_string();
        let tag = format!("pre{s}");
        emit_tile_cp_async(&mut body, &tag, "%r_pbase", &s_str, true);
        body.push(format!("L_PRE_COMMIT_{s}:"));
        body.push("cp.async.commit_group;".into());
    }

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    body.push("shr.u32 %r7, %r1, 5;".into());
    body.push("shr.u32 %r8, %r7, 1;".into());
    body.push("and.b32 %r9, %r7, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r8, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r9, {warp_n_bytes};"));
    body.push("and.b32 %r10, %r1, 15;".into());
    body.push("and.b32 %r11, %r1, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r10, {row_bytes}, %r11;"));
    body.push("and.b32 %r10, %r1, 7;".into());
    body.push("and.b32 %r11, %r1, 8;".into());
    body.push("shl.b32 %r11, %r11, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r10, {row_bytes}, %r11;"));
    body.push("mov.u32 %r6, 0;".into()); // k_idx
    body.push("mov.u32 %r_stage, 0;".into());

    body.push("L_LOOP:".into());
    body.push("setp.ge.u32 %p0, %r6, %r0;".into());
    body.push("@%p0 bra L_DRAIN;".into());
    body.push(format!("cp.async.wait_group {wait_groups};"));
    body.push("bar.sync 0;".into());

    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r2;"));
    emit_mma_sync_warp_tile(
        &mut body,
        spec,
        false,
        a_bytes,
        k_subtiles,
        k_sub_stride_bytes,
        m_atoms,
        n_atoms,
        "%r_sbase",
        "%r_wm",
        "%r_wn",
        "%r_la",
        "%r_lb",
    );
    body.push("bar.sync 0;".into());

    // Refill the just-consumed ring slot with `k_next = k_idx + stages` (always commit group).
    body.push(format!("add.u32 %r_knext, %r6, {stages};"));
    body.push("setp.lt.u32 %p_pre, %r_knext, %r0;".into());
    body.push("@!%p_pre bra L_LOOP_COMMIT;".into());
    emit_tile_cp_async(&mut body, "loop", "%r_sbase", "%r_knext", false);
    body.push("L_LOOP_COMMIT:".into());
    body.push("cp.async.commit_group;".into());

    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("add.u32 %r6, %r6, 1;".into());
    body.push("bra L_LOOP;".into());

    body.push("L_DRAIN:".into());
    body.push("cp.async.wait_group 0;".into());
    emit_mma_sync_epilogue(&mut body, spec, m_atoms, n_atoms, "%rd2", "%r1", "%r_cx", "%r_cy", "%r_ldo");
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: vec![
            PtxParam {
                name: "a_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "b_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "out_ptr".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "k_tiles".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
            PtxParam {
                name: "ld_out".into(),
                kind: PtxParamKind::Scalar(PtxType::U32),
            },
        ],
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: vec![
            PtxRegDecl::bank(PtxType::Pred, "%p", 2),
            PtxRegDecl::named(PtxType::Pred, &["%p_pre", "%p_wrap", "%p_v"]),
            PtxRegDecl::bank(PtxType::U32, "%r", 14),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_stage", "%r_sbase", "%r_pbase", "%r_knext", "%r_koff", "%r_off",
                    "%r_lr", "%r_lc", "%r_lda", "%r_ldb", "%r_ldo", "%r_cx", "%r_cy", "%r_wm",
                    "%r_wn", "%r_la", "%r_lb", "%r_aaddr", "%r_baddr", "%r_ep0", "%r_ep1",
                    "%r_ep2", "%r_ep3", "%r_ep4", "%r_ep5", "%r_ep6", "%r_ep7",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1"],
            ),
            PtxRegDecl::bank(PtxType::U64, "%rd", 8),
            PtxRegDecl::named(PtxType::U64, &["%rd_ep0", "%rd_ep1", "%rd_ep2"]),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        ],
        body,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_all_four_nvidia_families_cleanly() {
        let cases = [
            (
                TargetSm::Sm100a,
                256,
                64,
                32,
                2,
                2,
                true,
                true,
                "tcgen05.mma.cta_group::2",
            ),
            (
                TargetSm::Sm103a,
                64,
                64,
                32,
                2,
                1,
                false,
                true,
                "tcgen05.mma.cta_group::1",
            ),
            (
                TargetSm::Sm90a,
                64,
                64,
                32,
                2,
                1,
                false,
                false,
                "wgmma.mma_async.sync.aligned",
            ),
            (
                TargetSm::Sm120a,
                64,
                64,
                32,
                2,
                1,
                false,
                false,
                "cp.async.bulk.tensor.2d",
            ),
            (
                TargetSm::Sm89,
                64,
                64,
                32,
                2,
                1,
                false,
                false,
                "cp.async.cg.shared.global",
            ),
        ];
        for (sm, m, n, k, stages, cluster, g2, pdl, needle) in cases {
            let spec = GemmCodegenSpec {
                symbol: format!("rime_gemm_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                dtype: MmaDType::Bf16,
                tile_m: m,
                tile_n: n,
                tile_k: k,
                stages,
                cluster_ctas: cluster,
                allow_nonportable_cluster: false,
                uses_cta_group_2: g2,
                uses_pdl: pdl,
                swizzle: if matches!(
                    sm,
                    TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a
                ) {
                    SwizzleMode::B64
                } else {
                    SwizzleMode::None
                },
            };
            let generated = emit_gemm_ptx(&spec).unwrap();
            for k in &generated.module.kernels {
                crate::codegen::ir::audit_kernel_ir(k).unwrap();
            }
            assert!(
                generated.ptx_text.contains(needle),
                "expected {needle} in PTX for {sm:?}:\n{}",
                generated.ptx_text
            );
            assert!(generated.ptx_text.contains(&format!(".target {}", sm.ptx_arch_name().unwrap())));
        }

        // Block-scaled FP4 (`NvFp4` & `MxFp4`) on both `sm_100a` (tcgen05) and `sm_120a` (mma.sync).
        for (sm, dtype, swizzle, needle) in [
            (
                TargetSm::Sm100a,
                MmaDType::NvFp4,
                SwizzleMode::B32,
                "kind::mxf4nvf4.block_scale.scale_vec::4X",
            ),
            (
                TargetSm::Sm100a,
                MmaDType::MxFp4,
                SwizzleMode::B32,
                "kind::mxf4.block_scale.scale_vec::2X",
            ),
            (
                TargetSm::Sm120a,
                MmaDType::NvFp4,
                SwizzleMode::None,
                "kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
            ),
            (
                TargetSm::Sm120a,
                MmaDType::MxFp4,
                SwizzleMode::None,
                "kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0",
            ),
        ] {
            let fp4 = GemmCodegenSpec {
                symbol: format!("rime_gemm_fp4_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                dtype,
                tile_m: 128,
                tile_n: 64,
                tile_k: 64,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle,
            };
            let generated = emit_gemm_ptx(&fp4).unwrap();
            for k in &generated.module.kernels {
                crate::codegen::ir::audit_kernel_ir(k).unwrap();
            }
            assert!(
                generated.ptx_text.contains(needle),
                "missing {needle} in:\n{}",
                generated.ptx_text
            );
        }

        // Negative witness: Hopper WGMMA / Blackwell tcgen05 MUST reject SwizzleMode::None on >16B
        // rows and reject swizzles wider than `k_row_bytes` (which would mismatch hardware SBO).
        for (sm, bad_swizzle) in [
            (TargetSm::Sm90a, SwizzleMode::None),
            (TargetSm::Sm100a, SwizzleMode::None),
            (TargetSm::Sm90a, SwizzleMode::B128),
            (TargetSm::Sm100a, SwizzleMode::B128),
        ] {
            let bad = GemmCodegenSpec {
                symbol: "rime_gemm_bad_swz".into(),
                target_sm: sm,
                dtype: MmaDType::Bf16,
                tile_m: 64,
                tile_n: 64,
                tile_k: 32, // 64B row: incompatible with None (>16B) and B128 (<128B)
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle: bad_swizzle,
            };
            assert!(emit_gemm_ptx(&bad).is_err());
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::codegen::legalize::{
        kani_any_nvidia_target_and_facts, legalize_nvidia_request_with_facts,
    };

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_gemm_spec_to_isa_request_and_legalizer_no_panic_or_overflow() {
        let (target_sm, dtype, swizzle, facts) = kani_any_nvidia_target_and_facts();
        let spec = GemmCodegenSpec {
            symbol: String::new(),
            target_sm,
            dtype,
            tile_m: kani::any(),
            tile_n: kani::any(),
            tile_k: kani::any(),
            stages: kani::any(),
            cluster_ctas: kani::any(),
            allow_nonportable_cluster: kani::any(),
            uses_cta_group_2: kani::any(),
            uses_pdl: kani::any(),
            swizzle,
        };
        let legalized = spec
            .to_isa_request()
            .and_then(|(req, smem, tmem, threads, _)| {
                legalize_nvidia_request_with_facts(req, facts)
                    .map(|plan| (plan, smem, tmem, threads))
            });
        if let Ok((plan, smem, tmem, threads)) = legalized {
            assert!(smem <= plan.max_smem_bytes);
            assert!(tmem <= plan.max_tmem_columns);
            assert!(threads >= 32 && threads <= 1024 && threads % 32 == 0);
            if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                assert!(tmem >= 32 && tmem.is_power_of_two());
                assert!(spec.tile_n <= 256);
                if spec.dtype.is_block_scaled_fp4() {
                    assert!(tmem >= spec.tile_n + 8);
                } else {
                    assert!(tmem >= spec.tile_n);
                }
            } else {
                assert_eq!(tmem, 0);
                if matches!(
                    plan.family,
                    NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
                ) {
                    assert!((spec.tile_m as u64) * (spec.tile_n as u64) <= 192 * 128);
                }
            }
        } else if target_sm == TargetSm::Sm100a
            && dtype == MmaDType::Bf16
            && spec.tile_m == 256
            && spec.tile_n == 128
            && spec.tile_k == 64
            && spec.stages == 2
            && spec.cluster_ctas == 2
            && !spec.allow_nonportable_cluster
            && spec.uses_cta_group_2
            && spec.uses_pdl
            && swizzle == SwizzleMode::B128
        {
            panic!("valid Blackwell 2-CTA BF16 GEMM spec must legalize (non-vacuity witness)");
        }
    }
}
