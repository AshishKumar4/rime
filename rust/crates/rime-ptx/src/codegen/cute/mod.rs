//! Shared CuTe (`rime-cute`) -> PTX lowering seam for `gemm/`, `attention/`, and `recurrence/`.
//!
//! Bridges `rime-cute`'s 100%-Lean-4-verified algebraic types (`ComposedLayout`, `Swizzle`,
//! `SwizzleMode`, `SmemStorage`, `MmaAtom`, `TiledMma`, `DerivedTile`, `CopyAtom`, `TiledCopy`)
//! directly to certified PTX instructions without duplicating descriptor math, swizzle formulas,
//! or instruction formatting across kernel families.

pub mod copy;
pub mod layout;
pub mod mma;

pub use copy::{
    CopyAtom, CopyScope, CopySpace, Tcgen05LdShape, TileRows, TiledCopy, TmaClusterMode, TmaCopy,
    TmaCopyMode, TmaDataType, TmaSwizzle, emit_cp_async, emit_cp_async_commit, emit_cp_async_wait,
    emit_elected_tma_issue, emit_ldmatrix, emit_stmatrix, emit_swizzled_smem_v4,
    emit_tcgen05_cp_32x128b, emit_tcgen05_ld, emit_tcgen05_row_map, emit_tcgen05_st,
    emit_tcgen05_wait_ld, emit_tcgen05_wait_st, emit_tma_copy, emit_tma_expect_tx,
    emit_tma_expect_tx_expr, emit_tma_tile_atoms_offset, emit_vec_global_load,
    emit_vec_global_store,
};
pub use layout::{
    ComposedLayout, FlatLayout, IntTuple, Layout, SmemMatrixDesc, SmemStorage, Swizzle,
    SwizzleMode, composed_atom_bytes, composed_pitch, composed_row_bytes, decode_smem_matrix_desc,
    emit_composed_addr, emit_smem_desc_base, emit_smem_desc_monotonic_step,
    emit_smem_desc_u32_step, encode_smem_matrix_desc, encode_tcgen05_smem_desc,
    encode_tcgen05_smem_desc_abs, row_layout, smem_desc_template, smem_desc_template_abs,
    smem_desc_template_for_layout, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo, tile_layout,
};
pub use mma::{
    DerivedTile, MmaAtom, MmaAtomKind, MmaOperandType, MmaSyncCoordRegs, MmaSyncScale, Tcgen05A,
    Tcgen05Collector, Tcgen05Kind, Tcgen05Operands, TiledMma, WgmmaA, emit_mma_sync_atom,
    emit_mma_sync_coords, emit_mma_sync_warp_tile, emit_tcgen05_commit, emit_tcgen05_mma,
    emit_wgmma_atom, emit_wgmma_commit, emit_wgmma_fence, emit_wgmma_wait, mma_operand_type,
    tcgen05_idesc, wgmma_accum_regs,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::inst::parse_ptx_body;
    use crate::codegen::ir::{
        KernelDirectives, MmaDType, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl,
        PtxType, audit_kernel_ir,
    };
    use crate::codegen::machine::launch::{ParamVal, read_u32s, run_ptx_grid};

    /// Executes `emit_composed_addr` inside the PTX interpreter across 2-mode row-bank and 3-mode
    /// TMA-atom layouts (single-atom, power-of-2 multi-atom, non-power-of-2 multi-atom) and proves
    /// bit-for-bit equality with `rime_cute::ComposedLayout::crd2idx`.
    #[test]
    fn composed_addr_matches_cute_crd2idx_bit_for_bit() {
        let cases: &[(&str, ComposedLayout, u32, u32)] = &[
            ("tma_b128_single", tile_layout(128, SwizzleMode::B128, 128, 64, true), 64, 128),
            ("tma_b128_multi", tile_layout(256, SwizzleMode::B128, 128, 64, true), 64, 256),
            ("tma_b64_multi", tile_layout(192, SwizzleMode::B64, 64, 32, true), 32, 192),
            ("tma_b32_single", tile_layout(32, SwizzleMode::B32, 32, 16, true), 16, 32),
            ("bank_row_64", tile_layout(64, SwizzleMode::None, 0, 32, false), 32, 64),
            ("bank_row_128", tile_layout(128, SwizzleMode::None, 0, 32, false), 32, 128),
            ("bank_row_256", tile_layout(256, SwizzleMode::None, 0, 16, false), 16, 256),
            ("plain_row", row_layout(96, 16), 16, 96),
        ];
        for (tag, layout, rows, row_bytes) in cases {
            assert_eq!(composed_row_bytes(layout), *row_bytes, "{tag}");
            assert_eq!(composed_pitch(layout), *rows, "{tag}");
            let base = 4096u32;
            let cols_16 = row_bytes / 16;
            let total = rows * cols_16;
            let mut body = vec![
                "ld.param.u64 %rd_out, [p_out];".to_string(),
                "cvta.to.global.u64 %rd_out, %rd_out;".into(),
                format!("mov.u32 %r_base, {base};"),
                "mov.u32 %r_i, %tid.x;".into(),
                "L_LOOP:".into(),
                format!("setp.ge.u32 %p_done, %r_i, {total};"),
                "@%p_done bra L_END;".into(),
                format!("div.u32 %r_row, %r_i, {cols_16};"),
                format!("rem.u32 %r_col, %r_i, {cols_16};"),
                "shl.b32 %r_col, %r_col, 4;".into(),
            ];
            emit_composed_addr(
                &mut body,
                layout,
                ("%r_dst", "%r_base"),
                ("%r_row", "%r_col", "%r_ta", "%r_tb"),
            );
            body.extend([
                "mul.wide.u32 %rd_off, %r_i, 4;".into(),
                "add.u64 %rd_p, %rd_out, %rd_off;".into(),
                "st.global.u32 [%rd_p], %r_dst;".into(),
                "add.u32 %r_i, %r_i, 32;".into(),
                "bra L_LOOP;".into(),
                "L_END:".into(),
                "ret;".into(),
            ]);
            let kernel = PtxKernel {
                name: format!("test_cute_{tag}"),
                params: vec![PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) }],
                directives: KernelDirectives {
                    reqntid: Some([32, 1, 1]),
                    maxntid: None,
                    minnctapersm: None,
                    reqnctapercluster: None,
                },
                extern_shared_sym: None,
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::U64, &["%rd_out", "%rd_off", "%rd_p"]),
                    PtxRegDecl::named(
                        PtxType::U32,
                        &["%r_base", "%r_i", "%r_row", "%r_col", "%r_dst", "%r_ta", "%r_tb"],
                    ),
                    PtxRegDecl::named(PtxType::Pred, &["%p_done"]),
                ],
                body: body.into(),
            };
            audit_kernel_ir(&kernel).unwrap_or_else(|e| panic!("{tag}: audit failed: {e}"));
            let ptx = PtxModule {
                ptx_version: (8, 5),
                target_sm: rime_facts::TargetSm::Sm90a,
                kernels: vec![kernel],
                mma_throughput: false,
            }
            .emit_text()
            .unwrap();
            let out = run_ptx_grid(
                &ptx,
                [1, 1],
                32,
                0,
                &[("p_out", ParamVal::Buf(0))],
                vec![vec![0u8; (total as usize) * 4]],
            );
            let got = read_u32s(&out.buffers[0]);
            for r in 0..*rows {
                for c16 in 0..cols_16 {
                    let col = c16 * 16;
                    let idx = u64::from(r) * u64::from(*row_bytes) + u64::from(col);
                    let want = base + layout.crd2idx(idx).unwrap() as u32;
                    assert_eq!(
                        got[(r * cols_16 + c16) as usize],
                        want,
                        "{tag} mismatch at row={r} col={col}"
                    );
                }
            }
        }
    }

    /// Verifies that every MMA, TMA, `ldmatrix`/`stmatrix`, `cp.async`, and `tcgen05.{ld,st,cp}`
    /// lowering emitted by `codegen::cute` round-trips cleanly through `inst::parse_body` and
    /// preserves exact SMEM descriptor templates (`bit 46` / `bit 52`).
    #[test]
    fn all_cute_lowerings_parse_cleanly_through_typed_ptx_ir() {
        let layout_b128 = tile_layout(128, SwizzleMode::B128, 128, 64, true);
        let d_hop = smem_desc_template_for_layout(&layout_b128, false, false);
        let d_bw = smem_desc_template_for_layout(&layout_b128, true, true);
        let d_abs = smem_desc_template_abs(0x2000, SwizzleMode::B128, 64, false);
        assert_eq!(d_hop & (1 << 46), 0);
        assert_ne!(d_bw & (1 << 46), 0);
        assert_ne!(d_abs & (1 << 52), 0);
        let dec_bw = decode_smem_matrix_desc(d_bw);
        assert_eq!(dec_bw.swizzle, SwizzleMode::B128);
        assert_eq!((dec_bw.lbo, dec_bw.sbo), swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64));

        let mut body = Vec::new();
        // 1. Blackwell tcgen05.mma: SS, TS, 2-CTA collector, ashift, block-scaled 1X/2X/4X/K96.
        let tc1 = TiledMma::new(MmaAtom::tcgen05(MmaOperandType::Bf16, 1, 128, 128, 16, false), [1, 1, 1], [1, 1, 4]).unwrap();
        let tc2 = TiledMma::new(MmaAtom::tcgen05(MmaOperandType::Bf16, 2, 256, 128, 16, false), [1, 1, 1], [1, 1, 4]).unwrap();
        let tc_nv = TiledMma::new(MmaAtom::tcgen05(MmaOperandType::NvFp4, 2, 256, 128, 64, true), [1, 1, 1], [1, 1, 1]).unwrap();
        assert_eq!(tcgen05_idesc(tc1.atom, MmaDType::Bf16, false, true, None), crate::codegen::ir::encode_tcgen05_idesc_major(MmaDType::Bf16, 128, 128, false, true));
        assert_eq!(tcgen05_idesc(tc_nv.atom, MmaDType::NvFp4, false, false, Some((1, 2))), crate::codegen::ir::encode_tcgen05_idesc_scaled_k96(256, 128, 1, 2));
        emit_tcgen05_mma(&mut body, tc1, Tcgen05Operands {
            pred: Some("%p_mma"), d_tmem: "%r_td", a: Tcgen05A::SmemDesc("%rd_da"),
            b_desc: "%rd_db", idesc_reg: "%r_id", acc_pred: "%p_acc",
            scale_tmem: None, kind: Tcgen05Kind::F16, collector: Some(Tcgen05Collector::B0Fill), ashift: false,
        });
        emit_tcgen05_mma(&mut body, tc1, Tcgen05Operands {
            pred: None, d_tmem: "%r_td", a: Tcgen05A::TmemAddr("%r_ta"),
            b_desc: "%rd_db", idesc_reg: "%r_id", acc_pred: "%p_acc",
            scale_tmem: None, kind: Tcgen05Kind::F16, collector: Some(Tcgen05Collector::B0Use), ashift: true,
        });
        emit_tcgen05_mma(&mut body, tc2, Tcgen05Operands {
            pred: Some("%p_mma"), d_tmem: "%r_td", a: Tcgen05A::SmemDesc("%rd_da"),
            b_desc: "%rd_db", idesc_reg: "%r_id", acc_pred: "%p_acc",
            scale_tmem: None, kind: Tcgen05Kind::F16, collector: Some(Tcgen05Collector::B0LastUse), ashift: false,
        });
        emit_tcgen05_mma(&mut body, tc_nv, Tcgen05Operands {
            pred: None, d_tmem: "%r_td", a: Tcgen05A::SmemDesc("%rd_da"),
            b_desc: "%rd_db", idesc_reg: "%r_id", acc_pred: "%p_acc",
            scale_tmem: Some(("%r_sfa", "%r_sfb")), kind: Tcgen05Kind::Mxf4Nvf4Block16,
            collector: Some(Tcgen05Collector::B0Discard), ashift: false,
        });
        emit_tcgen05_commit(&mut body, 1, Some("%p_mma"), "%r_bar", None);
        emit_tcgen05_commit(&mut body, 2, Some("%p_mma"), "%r_bar", Some("%rh_mcast"));
        emit_tcgen05_cp_32x128b(&mut body, 2, "%r_td", "%rd_da");
        emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &["%f0", "%f1", "%f2", "%f3"], "%r_td");
        emit_tcgen05_ld(&mut body, Tcgen05LdShape::S16x256b, &["%f0", "%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7"], "%r_td");
        emit_tcgen05_wait_ld(&mut body);
        emit_tcgen05_st(&mut body, Tcgen05LdShape::S16x256b, "%r_td", &["%f0", "%f1", "%f2", "%f3"]);
        emit_tcgen05_wait_st(&mut body);

        // 2. Hopper wgmma SS & RS (BF16 + FP8).
        let wg16 = MmaAtom::wgmma(MmaOperandType::Bf16, 16, 16);
        let wg_fp8 = MmaAtom::wgmma(MmaOperandType::Fp8, 16, 32);
        assert_eq!(wgmma_accum_regs(wg16), 8);
        emit_wgmma_fence(&mut body);
        emit_wgmma_atom(&mut body, wg16, MmaDType::Bf16, WgmmaA::SmemDesc("%rd_da"), "%rd_db", "%f_c", 0, false, false, true);
        emit_wgmma_atom(&mut body, wg16, MmaDType::Bf16, WgmmaA::Regs(["%r_p0", "%r_p1", "%r_p2", "%r_p3"]), "%rd_db", "%f_c", 0, true, false, true);
        emit_wgmma_atom(&mut body, wg_fp8, MmaDType::F8E4M3, WgmmaA::SmemDesc("%rd_da"), "%rd_db", "%f_c", 0, true, false, false);
        emit_wgmma_commit(&mut body);
        emit_wgmma_wait(&mut body, 0);

        // 3. Ampere/Ada/SM120 mma.sync (BF16, TF32, MXFP8, NVFP4) + TiledMma warp tile.
        let ms = TiledMma::new(MmaAtom::mma_sync(MmaOperandType::Bf16), [2, 2, 1], [1, 2, 1]).unwrap();
        emit_mma_sync_warp_tile(&mut body, ms, MmaDType::Bf16, "%f_c", 0, |_| ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], |_| ["%r_b0", "%r_b1"], |_, _| MmaSyncScale::None);
        emit_mma_sync_atom(&mut body, MmaDType::F8E4M3, &["%f0", "%f1", "%f2", "%f3"], &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], &["%r_b0", "%r_b1"], &["%f0", "%f1", "%f2", "%f3"], MmaSyncScale::BlockScaled { sfa: "%r_sfa", sfb: "%r_sfb" });
        emit_mma_sync_atom(&mut body, MmaDType::NvFp4, &["%f0", "%f1", "%f2", "%f3"], &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], &["%r_b0", "%r_b1"], &["%f0", "%f1", "%f2", "%f3"], MmaSyncScale::BlockScaled { sfa: "%r_sfa", sfb: "%r_sfb" });

        // 4. TMA (2D/3D/4D, 1-CTA/2-CTA/multicast/Gather4/Store/ReduceAdd), ldmatrix/stmatrix, cp.async, vec global.
        emit_tma_copy(&mut body, 2, TmaCopyMode::Load { bar: "%r_bar", cluster: TmaClusterMode::Paired2CtaMulticast("%rh_mcast") }, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1"]);
        emit_tma_copy(&mut body, 2, TmaCopyMode::Gather4 { bar: "%r_bar", cta_group: 2 }, "%r_sm", "%rd_tm", &["%r_c0", "%r_y0", "%r_y1", "%r_y2", "%r_y3"]);
        emit_tma_copy(&mut body, 2, TmaCopyMode::Store, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1"]);
        emit_tma_copy(&mut body, 4, TmaCopyMode::ReduceAdd, "%r_sm", "%rd_tm", &["%r_c0", "%r_c1", "%r_c2", "%r_c3"]);
        emit_ldmatrix(&mut body, CopyAtom::LdMatrix { matrices: 4, transpose: true }, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm");
        emit_stmatrix(&mut body, CopyAtom::StMatrix { matrices: 2, transpose: false }, "%r_sm", &["%r_b0", "%r_b1"]);
        emit_cp_async(&mut body, CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_sm", "%rd_g", Some("%r_sz"));
        emit_cp_async(&mut body, CopyAtom::CpAsync { bytes: 16, cache_global: false }, "%r_sm", "%rd_g", Some("%r_sz"));
        emit_cp_async(&mut body, CopyAtom::CpAsync { bytes: 4, cache_global: false }, "%r_sm", "%rd_g", None);
        emit_cp_async_commit(&mut body);
        emit_cp_async_wait(&mut body, 0);
        emit_vec_global_load(&mut body, CopyAtom::LdgVec { bytes: 16 }, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%rd_g", Some("%p_in"));
        emit_vec_global_store(&mut body, CopyAtom::StgVec { bytes: 8 }, "%rd_g", &["%r_b0", "%r_b1"], None);

        parse_ptx_body(&body).expect("every codegen::cute instruction must parse cleanly in inst.rs");
    }
}
