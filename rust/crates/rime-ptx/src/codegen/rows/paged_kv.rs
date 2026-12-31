//! Fused in-place paged KV cache scatter (`rime.paged_kv_write`).
//!
//! Writes `K[N, Hkv, D]` and `V[N, Hkv, Dv]` directly into banked head-major paged pools
//! `k_pool[L, Hkv, num_pages, page_size, D]` and `v_pool[L, Hkv, num_pages, page_size, Dv]`
//! with required pool `AliasRule`s, drop-mode sentinel handling, zero SMEM, zero barriers,
//! and overlapped 128-bit raw bit-copies.

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule,
    dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::check_row_facts;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::RowSpecError;
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_row_exit, finalize_planned_row_kernel, io_to_buffer_dtype,
    plain_row_abi, plan_row_kernel, row_legalize_dtype,
};
use crate::codegen::tma::BufferDType;

/// Compile-time specification for fused in-place paged KV cache scatter (`rime.paged_kv_write`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PagedKvWriteSpec {
    pub target_sm: rime_facts::TargetSm,
    pub io_dtype: ReductionIoDType,
    pub layers: u32,
    pub num_kv_heads: u32,
    pub num_pages: u32,
    pub page_size: u32,
    pub head_dim: u32,
    pub value_dim: u32,
    pub table_rows: u32,
    pub max_pages: u32,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvWriteLayout {
    pub threads: u32,
    pub sub_lanes: u32,
    pub heads_per_pass: u32,
    pub persist_ctas: u32,
    pub vec_k: bool,
    pub vec_v: bool,
}

pub fn paged_kv_write_layout(
    spec: PagedKvWriteSpec,
    facts: NvidiaTargetFacts,
) -> Result<PagedKvWriteLayout, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if spec.layers == 0
        || spec.num_kv_heads == 0
        || spec.num_pages == 0
        || spec.page_size == 0
        || spec.head_dim == 0
        || spec.value_dim == 0
        || spec.table_rows == 0
        || spec.max_pages == 0
    {
        return Err(RowSpecError::ZeroRows);
    }
    let vlen = 16 / spec.io_dtype.element_bytes();
    let vec_k = spec.head_dim.is_multiple_of(vlen);
    let vec_v = spec.value_dim.is_multiple_of(vlen);
    let k_work = if vec_k { spec.head_dim / vlen } else { spec.head_dim };
    let v_work = if vec_v { spec.value_dim / vlen } else { spec.value_dim };
    let sub_lanes = k_work.max(v_work).next_power_of_two().clamp(1, 32);
    let default_threads = spec
        .num_kv_heads
        .saturating_mul(sub_lanes)
        .next_power_of_two()
        .clamp(32, 256.min(facts.max_threads_per_block));
    let threads = if spec.threads_per_block == 0 {
        default_threads
    } else if spec.threads_per_block >= sub_lanes
        && spec.threads_per_block <= facts.max_threads_per_block
        && spec.threads_per_block.is_multiple_of(32)
    {
        spec.threads_per_block
    } else {
        return Err(RowSpecError::InvalidThreadsPerBlock);
    };
    let heads_per_pass = threads / sub_lanes;
    let persist_ctas = facts.multiprocessors.max(1).saturating_mul(16).min(65_535);
    Ok(PagedKvWriteLayout {
        threads,
        sub_lanes,
        heads_per_pass,
        persist_ctas,
        vec_k,
        vec_v,
    })
}

fn plan_paged_kv_write_inner(
    spec: PagedKvWriteSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PagedKvWriteLayout, PlannedRowKernel), RowSpecError> {
    let layout = paged_kv_write_layout(spec, facts)?;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let f = |v: u32| DimConstraint::Fixed(u64::from(v));
    let eq_n = DimConstraint::EqArgDim { arg: 2, dim: 0 };

    let arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(5),
            dims: [f(spec.layers), f(spec.num_kv_heads), f(spec.num_pages), f(spec.page_size), f(spec.head_dim)],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(5),
            dims: [f(spec.layers), f(spec.num_kv_heads), f(spec.num_pages), f(spec.page_size), f(spec.value_dim)],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(3),
            dims: [d_any, f(spec.num_kv_heads), f(spec.head_dim), d_any, d_any],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(3),
            dims: [eq_n, f(spec.num_kv_heads), f(spec.value_dim), d_any, d_any],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(2),
            dims: [f(spec.table_rows), f(spec.max_pages), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [eq_n, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [eq_n, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [f(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];
    let ret_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(5),
            dims: [f(spec.layers), f(spec.num_kv_heads), f(spec.num_pages), f(spec.page_size), f(spec.head_dim)],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(5),
            dims: [f(spec.layers), f(spec.num_kv_heads), f(spec.num_pages), f(spec.page_size), f(spec.value_dim)],
            same_dtype_as_arg: Some(1),
        },
    ];

    let params = vec![
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_table".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_pos".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_layer".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_kpool".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_vpool".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_tokens".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ];
    let param_roles = vec![
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
        FormalParamRole::DeviceArg(4),
        FormalParamRole::DeviceArg(5),
        FormalParamRole::DeviceArg(6),
        FormalParamRole::DeviceArg(7),
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::ScalarU32,
    ];
    let scalar_rules = vec![
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 2, dim: 0 },
    ];
    let mut formal_abi = plain_row_abi(PlainRowAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        threads_per_block: layout.threads,
        grid_rules: [
            GridDimRule::CeilDivArgDimClamped {
                arg: 2,
                dim: 0,
                div: 1,
                mul: 1,
                max: layout.persist_ctas,
            },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: 0,
    });
    formal_abi.allowed_aliases = vec![
        AliasRule { arg_index: 0, ret_index: 0, required: true },
        AliasRule { arg_index: 1, ret_index: 1, required: true },
    ];
    let planned = plan_row_kernel(
        spec.target_sm,
        row_legalize_dtype(spec.io_dtype, &[]),
        layout.threads,
        2,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((layout, planned))
}

/// Plans `rime.paged_kv_write` without emitting PTX.
pub fn plan_paged_kv_write_with_facts(
    spec: PagedKvWriteSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_paged_kv_write_inner(spec, facts).map(|(_, p)| p)
}

/// Emits certified in-place PTX for `rime.paged_kv_write` (zero SMEM, zero CTA barriers,
/// 128-bit coalesced raw bit-copy with overlapped K/V loads and 64-bit pool addressing).
pub fn emit_paged_kv_write_ptx_with_facts(
    spec: PagedKvWriteSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (layout, planned) = plan_paged_kv_write_inner(spec, facts).map_err(EmitError::Plan)?;
    let eb = spec.io_dtype.element_bytes();
    let vlen = 16 / eb;
    let k_row_bytes = u64::from(spec.head_dim) * u64::from(eb);
    let v_row_bytes = u64::from(spec.value_dim) * u64::from(eb);
    let head_stride_slots = u64::from(spec.num_pages) * u64::from(spec.page_size);
    let layer_stride_slots = u64::from(spec.num_kv_heads) * head_stride_slots;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_rows_paged_kv_write_{}_l{}_h{}_p{}_ps{}_d{}_dv{}_tr{}_mp{}_t{}{}_{arch}",
        spec.io_dtype.tag(),
        spec.layers,
        spec.num_kv_heads,
        spec.num_pages,
        spec.page_size,
        spec.head_dim,
        spec.value_dim,
        spec.table_rows,
        spec.max_pages,
        layout.threads,
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rows_paged_kv_write", &spec_key);

    let mut body = Vec::with_capacity(200);
    body.push("// Stage 4 fused in-place paged KV write (zero SMEM, 128-bit raw copy)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (p, r) in [
        ("p_k", "%rd_k"),
        ("p_v", "%rd_v"),
        ("p_table", "%rd_tbl"),
        ("p_rows", "%rd_rows"),
        ("p_pos", "%rd_pos"),
        ("p_layer", "%rd_layer"),
        ("p_kpool", "%rd_kpool"),
        ("p_vpool", "%rd_vpool"),
    ] {
        body.push(format!("ld.param.u64 {r}, [{p}]; cvta.to.global.u64 {r}, {r};"));
    }
    body.extend([
        "ld.param.u32 %r_tokens, [p_tokens];".into(),
        "ld.global.u32 %r_layer, [%rd_layer];".into(),
        format!("setp.ge.u32 %p_drop, %r_layer, {};", spec.layers),
        "@%p_drop bra L_exit;".into(),
        "cvt.u64.u32 %rd_lyr_slots, %r_layer;".into(),
        format!("mul.lo.u64 %rd_lyr_slots, %rd_lyr_slots, {layer_stride_slots};"),
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_tok, %ctaid.x;".into(),
        "mov.u32 %r_stride, %nctaid.x;".into(),
    ]);
    if layout.sub_lanes == 1 {
        body.push("mov.u32 %r_h0, %r_tid;".into());
        body.push("mov.u32 %r_sub, 0;".into());
    } else {
        body.push(format!("shr.u32 %r_h0, %r_tid, {};", layout.sub_lanes.trailing_zeros()));
        body.push(format!("and.b32 %r_sub, %r_tid, {};", layout.sub_lanes - 1));
    }
    body.push("L_tok_loop:".into());
    body.push("setp.ge.u32 %p_done, %r_tok, %r_tokens;".into());
    body.push("@%p_done bra L_exit;".into());
    body.push("mul.wide.u32 %rd_off, %r_tok, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_rows, %rd_off; ld.global.u32 %r_row, [%rd_ptr];".into());
    body.push("add.u64 %rd_ptr, %rd_pos, %rd_off; ld.global.u32 %r_pos, [%rd_ptr];".into());
    body.push(format!("setp.ge.u32 %p_drop, %r_row, {};", spec.table_rows));
    body.push("setp.lt.s32 %p_neg, %r_pos, 0;".into());
    body.push("or.pred %p_drop, %p_drop, %p_neg;".into());
    body.push("@%p_drop bra L_next_tok;".into());
    if spec.page_size.is_power_of_two() {
        let sh = spec.page_size.trailing_zeros();
        body.push(format!("shr.u32 %r_pidx, %r_pos, {sh};"));
        body.push(format!("and.b32 %r_poff, %r_pos, {};", spec.page_size - 1));
    } else {
        body.push(format!("div.u32 %r_pidx, %r_pos, {};", spec.page_size));
        body.push(format!("rem.u32 %r_poff, %r_pos, {};", spec.page_size));
    }
    body.push(format!("setp.ge.u32 %p_drop, %r_pidx, {};", spec.max_pages));
    body.push("@%p_drop bra L_next_tok;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_row, {};", spec.max_pages));
    body.push("cvt.u64.u32 %rd_tmp, %r_pidx;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_tbl, %rd_off; ld.global.u32 %r_phys, [%rd_ptr];".into());
    body.push(format!("setp.ge.u32 %p_drop, %r_phys, {};", spec.num_pages));
    body.push("@%p_drop bra L_next_tok;".into());

    // Precompute `base_slots = layer_slots + phys * page_size + poff`.
    body.push(format!("mul.wide.u32 %rd_slot_base, %r_phys, {};", spec.page_size));
    body.push("cvt.u64.u32 %rd_tmp, %r_poff;".into());
    body.push("add.u64 %rd_slot_base, %rd_slot_base, %rd_tmp;".into());
    body.push("add.u64 %rd_slot_base, %rd_slot_base, %rd_lyr_slots;".into());

    let k_chunks = if layout.vec_k { spec.head_dim / vlen } else { spec.head_dim };
    let v_chunks = if layout.vec_v { spec.value_dim / vlen } else { spec.value_dim };
    let single_step_both = layout.vec_k
        && layout.vec_v
        && k_chunks == layout.sub_lanes
        && v_chunks == layout.sub_lanes;
    let single_head_pass = layout.heads_per_pass >= spec.num_kv_heads;

    body.push("mov.u32 %r_h, %r_h0;".into());
    if !single_head_pass {
        body.push("L_head_loop:".into());
    }
    body.push(format!("setp.ge.u32 %p_hdone, %r_h, {};", spec.num_kv_heads));
    body.push("@%p_hdone bra L_next_tok;".into());
    body.push(format!("mul.wide.u32 %rd_pair, %r_tok, {};", spec.num_kv_heads));
    body.push("cvt.u64.u32 %rd_tmp, %r_h;".into());
    body.push("add.u64 %rd_pair, %rd_pair, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_slot, %rd_tmp, {head_stride_slots};"));
    body.push("add.u64 %rd_slot, %rd_slot, %rd_slot_base;".into());
    body.push(format!("mul.lo.u64 %rd_ksrc, %rd_pair, {k_row_bytes}; add.u64 %rd_ksrc, %rd_k, %rd_ksrc;"));
    body.push(format!("mul.lo.u64 %rd_kdst, %rd_slot, {k_row_bytes}; add.u64 %rd_kdst, %rd_kpool, %rd_kdst;"));
    body.push(format!("mul.lo.u64 %rd_vsrc, %rd_pair, {v_row_bytes}; add.u64 %rd_vsrc, %rd_v, %rd_vsrc;"));
    body.push(format!("mul.lo.u64 %rd_vdst, %rd_slot, {v_row_bytes}; add.u64 %rd_vdst, %rd_vpool, %rd_vdst;"));

    if single_step_both {
        body.push("mul.wide.u32 %rd_off, %r_sub, 16;".into());
        body.push("add.u64 %rd_ksrc, %rd_ksrc, %rd_off;".into());
        body.push("add.u64 %rd_vsrc, %rd_vsrc, %rd_off;".into());
        body.push("add.u64 %rd_kdst, %rd_kdst, %rd_off;".into());
        body.push("add.u64 %rd_vdst, %rd_vdst, %rd_off;".into());
        body.push("ld.global.v4.b32 {%b_k0, %b_k1, %b_k2, %b_k3}, [%rd_ksrc];".into());
        body.push("ld.global.v4.b32 {%b_v0, %b_v1, %b_v2, %b_v3}, [%rd_vsrc];".into());
        body.push("st.global.v4.b32 [%rd_kdst], {%b_k0, %b_k1, %b_k2, %b_k3};".into());
        body.push("st.global.v4.b32 [%rd_vdst], {%b_v0, %b_v1, %b_v2, %b_v3};".into());
    } else {
        let emit_copy = |body: &mut Vec<String>,
                         tag: &str,
                         is_vec: bool,
                         chunks: u32,
                         src_base: &str,
                         dst_base: &str| {
            let elem_stride = if is_vec { 16u32 } else { eb };
            body.push("mov.u32 %r_c, %r_sub;".into());
            body.push(format!("L_cp_{tag}:"));
            body.push(format!("setp.ge.u32 %p_cdone, %r_c, {chunks};"));
            body.push(format!("@%p_cdone bra L_cp_{tag}_done;"));
            body.push(format!("mul.wide.u32 %rd_off, %r_c, {elem_stride};"));
            body.push(format!("add.u64 %rd_ptr, {src_base}, %rd_off;"));
            body.push(format!("add.u64 %rd_tmp, {dst_base}, %rd_off;"));
            if is_vec {
                body.push("ld.global.v4.b32 {%b_k0, %b_k1, %b_k2, %b_k3}, [%rd_ptr];".into());
                body.push("st.global.v4.b32 [%rd_tmp], {%b_k0, %b_k1, %b_k2, %b_k3};".into());
            } else if eb == 2 {
                body.push("ld.global.b16 %h0, [%rd_ptr];".into());
                body.push("st.global.b16 [%rd_tmp], %h0;".into());
            } else {
                body.push("ld.global.u32 %r_tmp, [%rd_ptr];".into());
                body.push("st.global.u32 [%rd_tmp], %r_tmp;".into());
            }
            body.push(format!("add.u32 %r_c, %r_c, {};", layout.sub_lanes));
            body.push(format!("bra L_cp_{tag};"));
            body.push(format!("L_cp_{tag}_done:"));
        };
        emit_copy(&mut body, "k", layout.vec_k, k_chunks, "%rd_ksrc", "%rd_kdst");
        emit_copy(&mut body, "v", layout.vec_v, v_chunks, "%rd_vsrc", "%rd_vdst");
    }

    if !single_head_pass {
        body.push(format!("add.u32 %r_h, %r_h, {};", layout.heads_per_pass));
        body.push("bra L_head_loop;".into());
    }
    body.push("L_next_tok:".into());
    body.push("add.u32 %r_tok, %r_tok, %r_stride;".into());
    body.push("bra L_tok_loop;".into());

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_k", "%rd_v", "%rd_tbl", "%rd_rows", "%rd_pos", "%rd_layer", "%rd_kpool",
                "%rd_vpool", "%rd_lyr_slots", "%rd_off", "%rd_ptr", "%rd_tmp", "%rd_slot_base",
                "%rd_pair", "%rd_slot", "%rd_ksrc", "%rd_kdst", "%rd_vsrc", "%rd_vdst",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_tokens", "%r_layer", "%r_tid", "%r_tok", "%r_stride", "%r_h0", "%r_sub",
                "%r_row", "%r_pos", "%r_pidx", "%r_poff", "%r_phys", "%r_h",
            ],
        ),
        PtxRegDecl::named(PtxType::Pred, &["%p_drop", "%p_done", "%p_neg", "%p_hdone"]),
    ];
    if single_step_both {
        reg_decls.push(PtxRegDecl::named(
            PtxType::B32,
            &["%b_k0", "%b_k1", "%b_k2", "%b_k3", "%b_v0", "%b_v1", "%b_v2", "%b_v3"],
        ));
    } else {
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_c"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_cdone"]));
        if layout.vec_k || layout.vec_v {
            reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_k0", "%b_k1", "%b_k2", "%b_k3"]));
        }
        if (!layout.vec_k || !layout.vec_v) && eb == 2 {
            reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h0"]));
        }
        if (!layout.vec_k || !layout.vec_v) && eb == 4 {
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_tmp"]));
        }
    }

    finalize_planned_row_kernel(
        Emitter::GatherRow,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}
