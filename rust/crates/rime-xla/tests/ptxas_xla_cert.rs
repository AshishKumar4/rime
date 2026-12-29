//! End-to-end `librime_xla.so` C ABI (`rime_xla_plan_region` -> `rime_xla_compile_kernel`)
//! certification with live CUDA `ptxas` across ALL 25 Stage 4/5 composites.
//!
//! Verifies every composite produces an executable ELF64 CUBIN (`\x7fELF`) with `registers > 0`,
//! `frame_bytes == 0` (zero local spills), zero `C7507` notes, exact TMA descriptor counts, exact
//! ordered buffer/scalar argument bindings, exact PDL launch flag, and verified output aliases
//! across Hopper (`sm_90a`), Blackwell (`sm_103a`), and Ampere (`sm_80`).

#![cfg(not(miri))]

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{slice, thread};

use rime_ptx::ptxas::{
    fingerprint_ptxas, ptxas_scratch_dir, ptxas_supports_target,
    require_blackwell_ptxas_if_enforced, resolve_ptxas_from_env,
};
use rime_xla::c_api::{
    RimeXlaBuf, RimeXlaStatus, rime_xla_abi_version, rime_xla_compile_kernel, rime_xla_free_buf,
    rime_xla_plan_region,
};
use rime_xla::stage4_attention::{
    COMPOSITE_ATTENTION_DECODE_DIRECT, COMPOSITE_ATTENTION_DECODE_MERGE,
    COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
};
use rime_xla::stage4_families::{COMPOSITE_ATTENTION, COMPOSITE_REDUCTION};
use rime_xla::stage4_gemm::{
    COMPOSITE_GROUPED_GMM, COMPOSITE_GROUPED_TGMM, COMPOSITE_LINEAR_CE, COMPOSITE_LINEAR_CE_MERGE,
    COMPOSITE_SPLITK_GEMV, COMPOSITE_SPLITK_GEMV_MERGE, COMPOSITE_STAGE4_GEMM,
};
use rime_xla::stage4_gemm_ext::{
    COMPOSITE_BATCHED_GEMM, COMPOSITE_CHAINED_GEMM, COMPOSITE_SYRK,
};
use rime_xla::stage4_recurrence::{
    COMPOSITE_DEPTHWISE_CONV1D_BWD, COMPOSITE_DEPTHWISE_CONV1D_FWD, COMPOSITE_RECURRENCE_BWD,
    COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH, COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
    COMPOSITE_RECURRENCE_STEP, COMPOSITE_RECURRENCE_STEP_POOL,
};
use rime_xla::stage4_rows::{
    COMPOSITE_BLOCK_QUANTIZE, COMPOSITE_CHUNKED_PREFIX_SCAN, COMPOSITE_GATHER_ROW,
    COMPOSITE_MHC_COLLAPSED_NORM, COMPOSITE_MHC_STREAM_MIX, COMPOSITE_MIXED_SOURCES,
    COMPOSITE_ROUTER, COMPOSITE_ROW_CHAIN, COMPOSITE_ROW_MAP, COMPOSITE_ROW_NORM_BWD,
    COMPOSITE_ROW_NORM_FWD, COMPOSITE_SINKHORN, COMPOSITE_SWIGLU, COMPOSITE_TOP_K_MASK,
};
use rime_xla::wire::{
    ArchSuffix, AttrValue, CompileKernelRequest, CompileKernelResponse, CompiledKernelPayload,
    DeviceTarget, Dtype, KernelArgBinding, OutputAlias, RegionPlanRequest, RegionPlanResponse,
    TensorDesc,
};
use rime_xla::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET};

fn target(sm_major: u16, sm_minor: u16, accelerated: bool, smem: u32, sms: u32) -> DeviceTarget {
    DeviceTarget {
        sm_major,
        sm_minor,
        arch_suffix: if accelerated {
            ArchSuffix::Accelerated
        } else {
            ArchSuffix::Base
        },
        sm_count: sms,
        clock_mhz: 2032,
        smem_per_block_optin: smem,
        l2_bytes: 132_120_576,
        driver_ptx_major: 0,
        driver_ptx_minor: 0,
    }
}

fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
    TensorDesc {
        dtype,
        dims: dims.to_vec(),
        minor_to_major: Vec::new(),
    }
}

fn take_buf(buf: RimeXlaBuf) -> Vec<u8> {
    let out = if buf.ptr.is_null() || buf.len == 0 {
        Vec::new()
    } else {
        // SAFETY: `buf` is an owned buffer returned by `librime_xla.so`.
        unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec()
    };
    // SAFETY: Releasing the exact untouched buffer returned by `librime_xla.so`.
    unsafe { rime_xla_free_buf(buf) };
    out
}

#[derive(Clone)]
struct CertCase {
    label: &'static str,
    composite: &'static str,
    target: DeviceTarget,
    operands: Vec<TensorDesc>,
    results: Vec<TensorDesc>,
    attrs: Vec<(String, AttrValue)>,
    has_inplace_accumulator: bool,
    expect_tma: usize,
    expect_pdl: bool,
    expect_aliases: Vec<OutputAlias>,
    /// Every launch's bindings, in launch order.
    expect_bindings: Vec<KernelArgBinding>,
}

/// The recurrence's and the conv's cases, with no tensor copies, that Hopper certifies too, as Dew's sm90 training and
/// decoding launch them: their bindings a Blackwell's (a tensor copy's plan is its target's own). The streamed
/// convs stay Blackwell's alone, their audit a token at a time.
const ON_HOPPER_TOO: [&str; 20] = [
    "rec_step_b300_gdn_pkd_skip",
    "rec_bwd_b300_gdn_dhf_skip",
    "rec_step_pool_b300",
    "rec_chunk_bwd_dq_dh_b300",
    "rec_chunk_bwd_wy_key_b300",
    "recurrence_step_staged_gdn_verify_b300",
    "recurrence_step_staged_gdn_verify_last_b300",
    "recurrence_step_staged_gdn_fold_b300",
    "recurrence_step_staged_mamba2_b300",
    "recurrence_step_staged_rwkv6_b300",
    "recurrence_step_staged_kda_b300",
    "conv1d_fwd_b300_w4_silu_state",
    "conv1d_bwd_b300_w24_dsout",
    "conv1d_fwd_b300_w10_c8192_packed",
    "conv1d_bwd_b300_w10_c8192_packed",
    "conv1d_fwd_b300_w4_c4096_packed_pieces",
    "conv1d_bwd_b300_w4_c4096_packed_pieces",
    "depthwise_conv1d_fwd_gdn_pieces_packed_b300",
    "depthwise_conv1d_fwd_engram_10tap_packed_b300",
    "depthwise_conv1d_fwd_decode_state_b300",
];

fn certify_case(case: &CertCase, ptxas: &Path, scratch: &Path, failures: &mut Vec<String>) {
    let plan_req = RegionPlanRequest {
        composite_name: case.composite.into(),
        composite_version: 1,
        target: case.target,
        operands: case.operands.clone(),
        results: case.results.clone(),
        attrs: case.attrs.clone(),
        has_inplace_accumulator: case.has_inplace_accumulator,
    };
    let req_bytes = match plan_req.encode() {
        Ok(b) => b,
        Err(err) => {
            failures.push(format!("{}: plan encode failed: {err}", case.label));
            return;
        }
    };
    let mut out_plan = RimeXlaBuf::empty();
    let mut out_err = RimeXlaBuf::empty();
    // SAFETY: Valid input byte slice and disjoint writable output descriptors.
    let plan_status = unsafe {
        rime_xla_plan_region(
            req_bytes.as_ptr(),
            req_bytes.len(),
            &mut out_plan,
            &mut out_err,
        )
    };
    let plan_bytes = take_buf(out_plan);
    let plan_err = String::from_utf8_lossy(&take_buf(out_err)).into_owned();
    if plan_status != RimeXlaStatus::Ok as i32 {
        failures.push(format!(
            "{}: rime_xla_plan_region status={plan_status} err={plan_err}",
            case.label
        ));
        return;
    }
    let plan_resp = match RegionPlanResponse::decode(&plan_bytes) {
        Ok(r) => r,
        Err(err) => {
            failures.push(format!("{}: plan decode failed: {err}", case.label));
            return;
        }
    };
    if plan_resp.custom_call_target != RIME_XLA_CUSTOM_CALL_TARGET {
        failures.push(format!(
            "{}: unexpected custom_call_target {:?}",
            case.label, plan_resp.custom_call_target
        ));
        return;
    }
    if plan_resp.output_aliases != case.expect_aliases {
        failures.push(format!(
            "{}: aliases {:?} != expected {:?}",
            case.label, plan_resp.output_aliases, case.expect_aliases
        ));
        return;
    }

    let fin_operands: Vec<TensorDesc> = case
        .operands
        .iter()
        .zip(plan_resp.operand_layouts.iter())
        .map(|(t, layout)| TensorDesc {
            dtype: t.dtype,
            dims: t.dims.clone(),
            minor_to_major: layout.clone(),
        })
        .collect();
    let fin_results: Vec<TensorDesc> = case
        .results
        .iter()
        .zip(plan_resp.result_layouts.iter())
        .map(|(t, layout)| TensorDesc {
            dtype: t.dtype,
            dims: t.dims.clone(),
            minor_to_major: layout.clone(),
        })
        .collect();

    let compile_req = CompileKernelRequest {
        backend_config: plan_resp.backend_config,
        target: case.target,
        operands: fin_operands,
        results: fin_results,
        output_aliases: plan_resp.output_aliases,
        ptxas_path: Some(ptxas.to_string_lossy().into_owned()),
        scratch_dir: Some(scratch.to_string_lossy().into_owned()),
    };
    let creq_bytes = match compile_req.encode() {
        Ok(b) => b,
        Err(err) => {
            failures.push(format!("{}: compile encode failed: {err}", case.label));
            return;
        }
    };
    let mut out_kernel = RimeXlaBuf::empty();
    let mut out_cerr = RimeXlaBuf::empty();
    // SAFETY: Valid input byte slice and disjoint writable output descriptors.
    let compile_status = unsafe {
        rime_xla_compile_kernel(
            creq_bytes.as_ptr(),
            creq_bytes.len(),
            &mut out_kernel,
            &mut out_cerr,
        )
    };
    let kernel_bytes = take_buf(out_kernel);
    let compile_err = String::from_utf8_lossy(&take_buf(out_cerr)).into_owned();
    if compile_status != RimeXlaStatus::Ok as i32 {
        failures.push(format!(
            "{}: rime_xla_compile_kernel status={compile_status} err={compile_err}",
            case.label
        ));
        return;
    }
    let compiled = match CompileKernelResponse::decode(&kernel_bytes) {
        Ok(r) => r,
        Err(err) => {
            failures.push(format!("{}: compile decode failed: {err}", case.label));
            return;
        }
    };

    let Some(launch) = compiled.launches.first() else {
        failures.push(format!("{}: compiled no launch", case.label));
        return;
    };
    for (index, each) in compiled.launches.iter().enumerate() {
        let CompiledKernelPayload::Cubin(ref cubin) = each.payload else {
            failures.push(format!("{}: launch {index} expected CUBIN payload, got PTX", case.label));
            return;
        };
        if !cubin.starts_with(b"\x7fELF") {
            failures.push(format!("{}: launch {index} CUBIN missing ELF magic header", case.label));
            return;
        }
        let Some(metrics) = each.metrics else {
            failures.push(format!("{}: launch {index} CUBIN missing KernelMetrics", case.label));
            return;
        };
        if metrics.registers == 0 || metrics.frame_bytes != 0 {
            failures.push(format!(
                "{}: launch {index} invalid metrics regs={} frame_bytes={}",
                case.label, metrics.registers, metrics.frame_bytes
            ));
            return;
        }
    }
    if launch.tma_descriptors.len() != case.expect_tma {
        failures.push(format!(
            "{}: tma_descriptors len {} != expected {}",
            case.label,
            launch.tma_descriptors.len(),
            case.expect_tma
        ));
        return;
    }
    // Every 4-byte output TMA descriptor (e.g. Hopper backward dQ `cp.reduce.async.bulk.tensor.add`)
    // must carry exact CUDA `Float32` (`7`), never untyped `Uint32` (`2`), across the ABI v6 wire.
    for desc in &launch.tma_descriptors {
        if desc.is_result && desc.element_byte_width == 4 && desc.data_type != 7 {
            failures.push(format!(
                "{}: 4-byte output TMA descriptor carries data_type {} != Float32 (7)",
                case.label, desc.data_type
            ));
            return;
        }
    }
    if launch.use_pdl != case.expect_pdl {
        failures.push(format!(
            "{}: use_pdl {} != expected {}",
            case.label, launch.use_pdl, case.expect_pdl
        ));
        return;
    }
    let bindings: Vec<KernelArgBinding> =
        compiled.launches.iter().flat_map(|each| each.arg_bindings.iter().cloned()).collect();
    if bindings != case.expect_bindings {
        failures.push(format!(
            "{}: arg_bindings {:?} != expected {:?}",
            case.label, bindings, case.expect_bindings
        ));
        return;
    }
    // Pin hardware grid/SMEM footprints on tensor-core attention cases so a silent scalar fallback
    // (identical ABI/aliases/0-TMA) cannot pass certification falsely.
    let expected_tc_launch: Option<([u32; 3], Option<u32>)> = match case.label {
        // On the forward: one tile of a key head's 8 packed query heads, each batch row and key head.
        "attn_decode_direct_tc_gqa8_b300" => Some(([1, 2, 2], None)),
        _ => None,
    };
    if let Some((expect_grid, expect_smem)) = expected_tc_launch {
        if launch.grid_dims != expect_grid {
            failures.push(format!(
                "{}: grid_dims {:?} != expected {:?}",
                case.label, launch.grid_dims, expect_grid
            ));
            return;
        }
        if let Some(smem) = expect_smem
            && launch.shared_memory_bytes != smem
        {
            failures.push(format!(
                "{}: shared_memory_bytes {} != expected {}",
                case.label, launch.shared_memory_bytes, smem
            ));
            return;
        }
    }
    match case.label {
        "gemm_s4_nvfp4_b300_tma"
            if launch.tma_descriptors[0].element_byte_width != 1
                || launch.tma_descriptors[0].box_dims[0] == 0
                || launch.tma_descriptors[0].box_dims[0] > 128
                || !128_u32.is_multiple_of(launch.tma_descriptors[0].box_dims[0])
                || launch.tma_descriptors[0].global_dims[0] != 128 =>
        {
            failures.push(format!(
                "{}: unexpected NVFP4 packed-U8 TMA descriptor {:?}",
                case.label, launch.tma_descriptors[0]
            ));
            return;
        }
        "gemm_nvfp4_2cta_8192x4096x4096_b300"
            if !matches!(launch.cluster_dims, [2 | 4 | 8, 1, 1])
                || launch.tma_descriptors[0].box_dims[..2] != [128, 128]
                || launch.tma_descriptors[1].box_dims[..2] != [128, 128]
                || launch.shared_memory_bytes < 4 * 32_768 =>
        {
            failures.push(format!(
                "{}: expected 2-CTA 256x256x256 >=4-stage NVFP4, got cluster={:?} smem={} tma={:?}",
                case.label,
                launch.cluster_dims,
                launch.shared_memory_bytes,
                launch.tma_descriptors
            ));
            return;
        }
        // Splits along the grid's z sum into a zeroed output; a persistent launch walks its splits along x.
        "gemm_bf16_dw_8192x320x32768_b300"
            if !matches!(launch.cluster_dims, [2 | 4 | 8, 1, 1])
                || launch.tma_descriptors[1].box_dims[1] == 0
                || launch.tma_descriptors[1].box_dims[1] > 128
                || (launch.grid_dims[2] > 1 && launch.zeroed_output_indices != vec![0]) =>
        {
            failures.push(format!(
                "{}: unexpected 2-CTA B300 dW launch cluster={:?} grid={:?} zeroed={:?} tma1={:?}",
                case.label,
                launch.cluster_dims,
                launch.grid_dims,
                launch.zeroed_output_indices,
                launch.tma_descriptors[1]
            ));
            return;
        }
        "gemm_bf16_dw_320x8192x32768_b300"
            if !matches!(launch.cluster_dims, [0, 0, 0] | [2 | 4 | 8, 1, 1])
                || launch.tma_descriptors[0].box_dims[1] == 0
                || launch.tma_descriptors[0].box_dims[1] > 128 =>
        {
            failures.push(format!(
                "{}: unexpected B300 320x8192 dW launch cluster={:?} tma0={:?}",
                case.label, launch.cluster_dims, launch.tma_descriptors[0]
            ));
            return;
        }
        "grouped_gmm_lora_r8_narrow_n_b300"
            if launch.tma_descriptors[1].box_dims[1] != 8 =>
        {
            failures.push(format!(
                "{}: expected zero-waste narrow N=8 TMA box for r=8 LoRA, got {:?}",
                case.label, launch.tma_descriptors[1]
            ));
            return;
        }
        "grouped_gmm_lora_r8_narrow_k_b300"
            if launch.tma_descriptors[0].box_dims[0] != 16
                || launch.tma_descriptors[0].global_dims[0] != 8 =>
        {
            failures.push(format!(
                "{}: expected narrow K=16 TMA OOB zero-fill box for r=8 LoRA, got {:?}",
                case.label, launch.tma_descriptors[0]
            ));
            return;
        }
        "grouped_gmm_2cta_b300" | "grouped_tgmm_2cta_b300"
            if launch.cluster_dims != [2, 1, 1] =>
        {
            failures.push(format!(
                "{}: expected 2-CTA cluster [2, 1, 1], got {:?}",
                case.label, launch.cluster_dims
            ));
            return;
        }
        "syrk_bf16_b300_tma" if launch.grid_dims != [2, 2, 1] => {
            failures.push(format!(
                "{}: expected SYRK grid [2, 2, 1], got {:?}",
                case.label, launch.grid_dims
            ));
            return;
        }
        "batched_gemm_bf16_b300_tma" if launch.grid_dims != [1, 1, 4] => {
            failures.push(format!(
                "{}: expected BatchedGemm grid [1, 1, 4], got {:?}",
                case.label, launch.grid_dims
            ));
            return;
        }
        _ => {}
    }
    // The first launch's, every launch checked above.
    let (registers, frame_bytes) = launch.metrics.map_or((0, 0), |metrics| (metrics.registers, metrics.frame_bytes));
    let cubin_bytes = match &launch.payload {
        CompiledKernelPayload::Cubin(cubin) => cubin.len(),
        CompiledKernelPayload::Ptx(_) => 0,
    };
    eprintln!(
        "[XLA PTXAS OK] {:<32} sm_{}.{} sym={:<40} regs={:>3} frame={}B smem={}B grid={:?} tma={} pdl={} args={} cubin={}B",
        case.label,
        case.target.sm_major,
        case.target.sm_minor,
        launch.entry_symbol,
        registers,
        frame_bytes,
        launch.shared_memory_bytes,
        launch.grid_dims,
        launch.tma_descriptors.len(),
        launch.use_pdl,
        launch.arg_bindings.len(),
        cubin_bytes,
    );
}

const XLA_CERT_PARTS: usize = 4;

#[test]
fn ptxas_certifies_rime_xla_composites_part_1_of_4() {
    certify_rime_xla_composites_part(0, XLA_CERT_PARTS);
}

#[test]
fn ptxas_certifies_rime_xla_composites_part_2_of_4() {
    certify_rime_xla_composites_part(1, XLA_CERT_PARTS);
}

#[test]
fn ptxas_certifies_rime_xla_composites_part_3_of_4() {
    certify_rime_xla_composites_part(2, XLA_CERT_PARTS);
}

#[test]
fn ptxas_certifies_rime_xla_composites_part_4_of_4() {
    certify_rime_xla_composites_part(3, XLA_CERT_PARTS);
}

fn certify_rime_xla_composites_part(part_index: usize, total_parts: usize) {
    use KernelArgBinding::{Operand, Result as Res, ScalarF32Bits, ScalarU32};

    assert_eq!(rime_xla_abi_version(), RIME_XLA_ABI_VERSION);
    let ptxas = resolve_ptxas_from_env()
        .expect("resolve ptxas from env")
        .expect("ptxas not found in DEW_PTXAS or PATH; cannot certify rime-xla C ABI composites");
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_ptxas_if_enforced(fp.version).expect("blackwell ptxas version check");

    let scratch =
        ptxas_scratch_dir(Path::new(env!("CARGO_TARGET_TMPDIR"))).expect("create ptxas scratch");
    let a100 = target(8, 0, false, 166_912, 108);
    let h100 = target(9, 0, true, 232_448, 132);
    let b300 = target(10, 3, true, 232_448, 148);
    let attn_scale_log2e = ((0.125_f64 * std::f64::consts::LOG2_E) as f32).to_bits();

    // Shallow K = 512 on persistent H100 runs directly with TMA output; an explicit
    // split exercises the two-launch FP32 sums + finish ABI alongside it.
    let kn = CertCase {
        label: "gemm_bf16_b_layout_kn_h100",
        composite: COMPOSITE_STAGE4_GEMM,
        target: h100,
        operands: vec![tensor(Dtype::Bf16, &[256, 512]), tensor(Dtype::Bf16, &[512, 256])],
        results: vec![tensor(Dtype::Bf16, &[256, 256])],
        attrs: vec![
            ("output_dtype".into(), AttrValue::Str("bf16".into())),
            ("b_layout".into(), AttrValue::Str("kn".into())),
        ],
        has_inplace_accumulator: false,
        expect_tma: 3,
        expect_pdl: false,
        expect_aliases: Vec::new(),
        expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(256), ScalarU32(256), ScalarU32(512)],
    };
    let mut split = kn.clone();
    split.label = "gemm_bf16_b_layout_kn_h100_split";
    split.attrs.push(("requested_splits".into(), AttrValue::I64(2)));
    split.expect_tma = 2;
    split.expect_bindings = vec![
        Operand(0), Operand(1), KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
        ScalarU32(256), ScalarU32(256), ScalarU32(512),
        KernelArgBinding::Scratch { index: 0, byte_offset: 0 }, Res(0),
        ScalarU32(256), ScalarU32(256), ScalarU32(512),
    ];
    let mut kn_b300 = CertCase {
        label: "gemm_bf16_b_layout_kn_b300",
        target: b300,
        operands: vec![tensor(Dtype::Bf16, &[2048, 512]), tensor(Dtype::Bf16, &[512, 2048])],
        results: vec![tensor(Dtype::Bf16, &[2048, 2048])],
        expect_tma: 3,
        expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(2048), ScalarU32(2048), ScalarU32(512)],
        ..kn.clone()
    };
    kn_b300.attrs.push(("requested_tile_m".into(), AttrValue::I64(256)));
    let mut kn_b300_split = CertCase {
        label: "gemm_bf16_b_layout_kn_b300_split",
        target: b300,
        operands: vec![tensor(Dtype::Bf16, &[512, 1024]), tensor(Dtype::Bf16, &[1024, 256])],
        results: vec![tensor(Dtype::Bf16, &[512, 256])],
        expect_tma: 2,
        expect_bindings: vec![
            Operand(0), Operand(1), KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
            ScalarU32(512), ScalarU32(256), ScalarU32(1024),
            KernelArgBinding::Scratch { index: 0, byte_offset: 0 }, Res(0),
            ScalarU32(512), ScalarU32(256), ScalarU32(1024),
        ],
        ..kn.clone()
    };
    kn_b300_split.attrs.push(("requested_splits".into(), AttrValue::I64(2)));

    let mut cases = vec![
        // 1. Stage 4 dense GEMM: B300 TMA + PDL, H100 SwiGLU TMA, A100 in-place accumulate.
        CertCase {
            label: "gemm_s4_bf16_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 256]),
                tensor(Dtype::Bf16, &[512, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[512, 512])],
            attrs: vec![("uses_pdl".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(512),
                ScalarU32(512),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "gemm_s4_add_base_f32_to_bf16_b300",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[131_072, 64]),
                tensor(Dtype::Bf16, &[64, 2048]),
                tensor(Dtype::F32, &[131_072, 2048]),
            ],
            results: vec![tensor(Dtype::Bf16, &[131_072, 2048])],
            attrs: vec![
                ("b_layout".into(), AttrValue::Str("kn".into())),
                ("hook".into(), AttrValue::Str("h1 l1;s f32 * *;lane 0;side 0;add 0 1;o 2 bf16".into())),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(131_072),
                ScalarU32(2048),
                ScalarU32(64),
                Operand(2),
            ],
        },
        CertCase {
            label: "gemm_s4_swiglu_h100_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::Bf16, &[512, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![("epilogue".into(), AttrValue::Str("swiglu".into()))],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(256),
                ScalarU32(512),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "gemm_s4_accum_a100",
            composite: COMPOSITE_STAGE4_GEMM,
            target: a100,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 128]),
                tensor(Dtype::Bf16, &[256, 128]),
                tensor(Dtype::Bf16, &[256, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![("accumulate".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: true,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(128),
            ],
        },
        // 3. Stage 4 MoE grouped GMM (gathered rows + bias).
        CertCase {
            label: "grouped_gmm_b300",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 256]),
                tensor(Dtype::Bf16, &[8, 256, 256]),
                tensor(Dtype::S32, &[9]),
                tensor(Dtype::S32, &[384]),
                tensor(Dtype::F32, &[8, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[384, 256])],
            attrs: vec![
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("epilogue".into(), AttrValue::Str("bias".into())),
            ],
            has_inplace_accumulator: false,
            expect_tma: 1,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                ScalarU32(8),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(512),
                ScalarU32(384),
            ],
        },
        // 4. Stage 4 MoE grouped TGMM (split along its tokens; pins groups=4, m_tok=16384, m_src=8192).
        CertCase {
            label: "grouped_tgmm_b300_split",
            composite: COMPOSITE_GROUPED_TGMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[16_384, 128]),
                tensor(Dtype::Bf16, &[8_192, 128]),
                tensor(Dtype::S32, &[5]),
                tensor(Dtype::S32, &[16_384]),
            ],
            results: vec![tensor(Dtype::F32, &[4, 128, 128])],
            attrs: vec![("gather_mode".into(), AttrValue::Str("gathered_steps".into()))],
            has_inplace_accumulator: false,
            // `dY`'s rows load as a 2D MN-major TMA tile; gathered `X` uses parallel `cp.async` staging.
            expect_tma: 1,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(4),
                ScalarU32(128),
                ScalarU32(128),
                ScalarU32(16_384),
                ScalarU32(8_192),
            ],
        },
        // 5. Stage 4 attention (B300 fwd 3-TMA + H100 bwd 4-TMA with required dQ alias).
        CertCase {
            label: "attention_fwd_b300_tma",
            composite: COMPOSITE_ATTENTION,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(128)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(256),
                ScalarU32(256),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        // A gated output kept ungated too, over queries normed then turned in their trailing half, kept as multiplied.
        CertCase {
            label: "attention_fwd_gated_prologue_b300_tma",
            composite: COMPOSITE_ATTENTION,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 128, 4, 64]),
                tensor(Dtype::Bf16, &[1, 128, 2, 64]),
                tensor(Dtype::Bf16, &[1, 128, 2, 64]),
                tensor(Dtype::Bf16, &[1, 128, 4, 64]),
                tensor(Dtype::F32, &[64]),
                tensor(Dtype::F32, &[1, 128, 16]),
                tensor(Dtype::F32, &[1, 128, 16]),
            ],
            results: vec![
                tensor(Dtype::F32, &[1, 128, 4, 64]),
                tensor(Dtype::F32, &[1, 4, 128]),
                tensor(Dtype::F32, &[1, 4, 128]),
                tensor(Dtype::F32, &[1, 128, 4, 64]),
                tensor(Dtype::Bf16, &[1, 128, 4, 64]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("gate".into(), AttrValue::Str("sigmoid".into())),
                ("output_scale".into(), AttrValue::F64(0.5)),
                ("keeps_ungated".into(), AttrValue::Bool(true)),
                ("query_norm".into(), AttrValue::Bool(true)),
                ("query_norm_eps".into(), AttrValue::F64(1e-6)),
                ("rope".into(), AttrValue::Str("half".into())),
                ("rotary_dim".into(), AttrValue::I64(32)),
                ("rope_span".into(), AttrValue::Str("trailing".into())),
                ("keeps_prologued".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                Res(4),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                ScalarU32(128),
                ScalarU32(128),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        CertCase {
            label: "attention_bwd_h100_tma",
            composite: COMPOSITE_ATTENTION,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(64)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 5,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 7,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(256),
                ScalarU32(256),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        // An output gradient in fp32 beside BF16 operands (a gate's pullback): its products on `mma.sync`, which take its
        // halves, its tiles loaded by TMA.
        CertCase {
            label: "attention_bwd_fp32_grad_b300_tma",
            composite: COMPOSITE_ATTENTION,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 4,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 7,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(256),
                ScalarU32(256),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        // 7. Stage 4 reduction (H100 RMSNorm + FP8 row-quantize epilogue).
        CertCase {
            label: "reduction_rmsnorm_fp8_h100",
            composite: COMPOSITE_REDUCTION,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256]),
                tensor(Dtype::Bf16, &[256]),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256]),
                tensor(Dtype::F32, &[16]),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("epilogue".into(), AttrValue::Str("fp8_e4m3".into())),
                ("eps".into(), AttrValue::F64(1e-5)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Operand(1),
                Res(1),
                ScalarU32(16),
                ScalarU32(256),
                ScalarF32Bits((1e-5_f32).to_bits()),
            ],
        },
        // 8-17. All 10 Stage 4 rows composites on B300.
        CertCase {
            label: "row_norm_fwd_b300",
            composite: COMPOSITE_ROW_NORM_FWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 2560]),
                tensor(Dtype::Bf16, &[2560]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[512, 2560]),
                tensor(Dtype::F32, &[512]),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Res(1),
                Operand(1),
                ScalarU32(512),
                ScalarU32(2560),
                ScalarF32Bits((1e-6_f32).to_bits()),
            ],
        },
        CertCase {
            label: "row_norm_bwd_b300",
            composite: COMPOSITE_ROW_NORM_BWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 2560]),
                tensor(Dtype::Bf16, &[512, 2560]),
                tensor(Dtype::F32, &[512]),
                tensor(Dtype::Bf16, &[2560]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[512, 2560]),
                tensor(Dtype::F32, &[64, 2560]),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                ScalarU32(512),
                ScalarU32(2560),
            ],
        },
        CertCase {
            label: "swiglu_packed_b300",
            composite: COMPOSITE_SWIGLU,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[256, 4096])],
            results: vec![tensor(Dtype::Bf16, &[256, 2048])],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Res(0), ScalarU32(256), ScalarU32(2048)],
        },
        CertCase {
            label: "mhc_collapsed_norm_b300",
            composite: COMPOSITE_MHC_COLLAPSED_NORM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 256]),
                tensor(Dtype::F32, &[64, 4]),
                tensor(Dtype::Bf16, &[64]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 64]),
                tensor(Dtype::Bf16, &[64, 64]),
                tensor(Dtype::F32, &[64]),
            ],
            attrs: vec![
                ("streams".into(), AttrValue::I64(4)),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(64),
                ScalarU32(64),
                ScalarF32Bits((1e-6_f32).to_bits()),
            ],
        },
        CertCase {
            label: "mhc_stream_mix_b300",
            composite: COMPOSITE_MHC_STREAM_MIX,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256]),
                tensor(Dtype::F32, &[16, 16]),
                tensor(Dtype::F32, &[16, 4]),
                tensor(Dtype::Bf16, &[16, 64]),
            ],
            results: vec![tensor(Dtype::Bf16, &[16, 256])],
            attrs: vec![
                ("kind".into(), AttrValue::Str("mhc_residual_mix".into())),
                ("streams".into(), AttrValue::I64(4)),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(16),
                ScalarU32(64),
            ],
        },
        CertCase {
            label: "sinkhorn_b300",
            composite: COMPOSITE_SINKHORN,
            target: b300,
            operands: vec![tensor(Dtype::F32, &[64, 16])],
            results: vec![tensor(Dtype::F32, &[64, 16])],
            attrs: vec![
                ("dim".into(), AttrValue::I64(4)),
                ("iters".into(), AttrValue::I64(20)),
                ("backward".into(), AttrValue::Bool(false)),
                ("eps".into(), AttrValue::F64(1e-5)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                ScalarU32(64),
                ScalarF32Bits((1e-5_f32).to_bits()),
            ],
        },
        CertCase {
            label: "mixed_sources_b300",
            composite: COMPOSITE_MIXED_SOURCES,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 256]),
                tensor(Dtype::F32, &[64, 64]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![tensor(Dtype::F32, &[64, 64])],
            attrs: vec![
                ("kind".into(), AttrValue::Str("mixture".into())),
                ("sources".into(), AttrValue::I64(4)),
                ("scaled".into(), AttrValue::Bool(false)),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(64),
                ScalarU32(64),
                ScalarF32Bits((1e-6_f32).to_bits()),
            ],
        },
        CertCase {
            label: "block_quantize_mxfp8_b300",
            composite: COMPOSITE_BLOCK_QUANTIZE,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256])],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256]),
                tensor(Dtype::U8, &[128, 8]),
            ],
            attrs: vec![("format".into(), AttrValue::Str("mxfp8".into()))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Res(1),
                ScalarU32(128),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "block_quantize_nvfp4_b300",
            composite: COMPOSITE_BLOCK_QUANTIZE,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256])],
            results: vec![
                tensor(Dtype::U8, &[128, 128]),
                tensor(Dtype::F8E4M3Fn, &[128, 16]),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("nvfp4".into())),
                ("tensor_scale".into(), AttrValue::F64(0.25)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Res(1),
                ScalarU32(128),
                ScalarU32(256),
                ScalarF32Bits((0.25_f32).to_bits()),
            ],
        },
        CertCase {
            label: "router_b300",
            composite: COMPOSITE_ROUTER,
            target: b300,
            operands: vec![tensor(Dtype::F32, &[128, 64])],
            results: vec![
                tensor(Dtype::F32, &[128, 8]),
                tensor(Dtype::S32, &[128, 8]),
                tensor(Dtype::F32, &[128, 64]),
            ],
            attrs: vec![
                ("top_k".into(), AttrValue::I64(8)),
                ("renormalize".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(128),
                ScalarU32(64),
            ],
        },
        CertCase {
            label: "gather_row_sum_b300",
            composite: COMPOSITE_GATHER_ROW,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 128]),
                tensor(Dtype::S32, &[32, 4]),
                tensor(Dtype::F32, &[32, 4]),
            ],
            results: vec![tensor(Dtype::Bf16, &[32, 128])],
            attrs: vec![
                ("kind".into(), AttrValue::Str("gather_sum".into())),
                ("routes".into(), AttrValue::I64(4)),
                ("has_weights".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(64),
                ScalarU32(32),
                ScalarU32(128),
            ],
        },
        // 17b-17d. Stage 4 Theme #8 Rows: top_k_mask, hierarchical chunked_prefix_scan, row_chain.
        CertCase {
            label: "top_k_mask_b300",
            composite: COMPOSITE_TOP_K_MASK,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[32, 4096])],
            results: vec![
                tensor(Dtype::Bf16, &[32, 4096]),
                tensor(Dtype::S32, &[32, 16]),
                tensor(Dtype::Bf16, &[32, 16]),
            ],
            attrs: vec![
                ("top_k".into(), AttrValue::I64(16)),
                ("emit_indices".into(), AttrValue::Bool(true)),
                ("emit_values".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(32),
                ScalarU32(4096),
            ],
        },
        CertCase {
            label: "chunked_prefix_scan_affine_b300",
            composite: COMPOSITE_CHUNKED_PREFIX_SCAN,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 4]),
                tensor(Dtype::F32, &[8, 4]),
            ],
            results: vec![
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 4]),
                tensor(Dtype::F32, &[8, 4]),
            ],
            attrs: vec![
                ("op".into(), AttrValue::Str("affine".into())),
                ("emit_chunk_totals".into(), AttrValue::Bool(true)),
                ("has_carry_in".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                ScalarU32(8),
                ScalarU32(4096),
            ],
        },
        CertCase {
            label: "row_chain_rmsnorm_silu_b300",
            composite: COMPOSITE_ROW_CHAIN,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 1024]),
                tensor(Dtype::Bf16, &[64, 1024]),
                tensor(Dtype::Bf16, &[1024]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 1024]),
                tensor(Dtype::Bf16, &[64, 1024]),
            ],
            attrs: vec![
                ("reduce".into(), AttrValue::Str("rmsnorm".into())),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
                ("pre_ops".into(), AttrValue::Str("add_side:0;tee_aux_out:0".into())),
                (
                    "post_ops".into(),
                    AttrValue::Str("silu;scale_const:0.5;clamp:-2.0,2.0".into()),
                ),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                ScalarU32(64),
                ScalarU32(1024),
            ],
        },
        CertCase {
            label: "row_map_parted_rowsums_b300",
            composite: COMPOSITE_ROW_MAP,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 512]),
                tensor(Dtype::Bf16, &[64, 512]),
                tensor(Dtype::F32, &[64]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 512]),
                tensor(Dtype::F32, &[64, 1]),
            ],
            attrs: vec![
                (
                    "program".into(),
                    AttrValue::Str({
                        use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};
                        let mut b = Builder::new(0);
                        let g = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } }).unwrap();
                        let u = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } }).unwrap();
                        let scale = b.side(HookDtype::F32, Index::ROW).unwrap();
                        let sg = b.unary(Unary::Sigmoid, g).unwrap();
                        let silu = b.binary(Binary::Mul, g, sg).unwrap();
                        let prod = b.binary(Binary::Mul, silu, u).unwrap();
                        let out0 = b.binary(Binary::Mul, prod, scale).unwrap();
                        let out1 = b.binary(Binary::Add, g, u).unwrap();
                        b.output(out0, HookDtype::Bf16).unwrap();
                        b.output(out1, HookDtype::Bf16).unwrap();
                        b.output(prod, HookDtype::F32).unwrap();
                        b.finish().unwrap().canonical()
                    }),
                ),
                ("outputs".into(), AttrValue::Str("parted:2,rowsums:1".into())),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                ScalarU32(64),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "mhc_collapsed_mixed_epilogue_b300",
            composite: COMPOSITE_MHC_COLLAPSED_NORM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[32, 4 * 512]),
                tensor(Dtype::F32, &[32, 4]),
                tensor(Dtype::F32, &[512]),
                tensor(Dtype::F32, &[32, 512]),
            ],
            results: vec![
                tensor(Dtype::F32, &[32, 512]),
                tensor(Dtype::Bf16, &[32, 512]),
                tensor(Dtype::F32, &[32]),
            ],
            attrs: vec![
                ("streams".into(), AttrValue::I64(4)),
                ("backward".into(), AttrValue::Bool(false)),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("out_dtype".into(), AttrValue::Str("f32".into())),
                (
                    "epilogue_hook".into(),
                    AttrValue::Str({
                        use rime_ptx::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index};
                        let mut b = Builder::new(1);
                        let x = b.lane(0).unwrap();
                        let s = b.side(HookDtype::F32, Index::ELEMENT).unwrap();
                        let y = b.binary(Binary::Add, x, s).unwrap();
                        b.output(y, HookDtype::F32).unwrap();
                        b.finish().unwrap().canonical()
                    }),
                ),
                ("eps".into(), AttrValue::F64(1e-6)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(32),
                ScalarU32(512),
                ScalarF32Bits(1e-6_f32.to_bits()),
            ],
        },
        CertCase {
            label: "block_quant_decoded_group4_b300",
            composite: COMPOSITE_BLOCK_QUANTIZE,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[64, 512])],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[64, 512]),
                tensor(Dtype::U8, &[64, 16]),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("scale_group_blocks".into(), AttrValue::I64(4)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Res(0),
                Res(1),
                ScalarU32(64),
                ScalarU32(512),
            ],
        },
        CertCase {
            label: "mixed_sources_table_folded_bwd_b300",
            composite: COMPOSITE_MIXED_SOURCES,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[32, 3 * 512]),
                tensor(Dtype::F32, &[4, 8]),
                tensor(Dtype::F32, &[8, 512]),
                tensor(Dtype::F32, &[4]),
                tensor(Dtype::F32, &[8, 4 * 512]),
                tensor(Dtype::F32, &[8, 4]),
                tensor(Dtype::F32, &[4]),
                tensor(Dtype::Bf16, &[32, 512]),
                tensor(Dtype::Bf16, &[32, 512]),
                tensor(Dtype::Bf16, &[32, 512]),
                tensor(Dtype::Bf16, &[32, 512]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[32, 3 * 512]),
                tensor(Dtype::F32, &[4, 8, 512]),
                tensor(Dtype::F32, &[32, 4]),
                tensor(Dtype::F32, &[4, 8, 4 * 512]),
                tensor(Dtype::F32, &[32, 4]),
                tensor(Dtype::Bf16, &[32, 512]),
                tensor(Dtype::Bf16, &[32, 512]),
                tensor(Dtype::F32, &[32, 8]),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("anchored".into())),
                ("sources".into(), AttrValue::I64(4)),
                ("scaled".into(), AttrValue::Bool(true)),
                ("backward".into(), AttrValue::Bool(true)),
                ("table_rows".into(), AttrValue::I64(8)),
                ("want_dweights".into(), AttrValue::Bool(true)),
                ("has_known".into(), AttrValue::Bool(true)),
                ("has_valid".into(), AttrValue::Bool(true)),
                ("shifted".into(), AttrValue::Bool(true)),
                ("last_partial".into(), AttrValue::Bool(true)),
                ("emit_stream".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Operand(9),
                Operand(10),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                Res(4),
                Res(5),
                Res(6),
                Res(7),
                ScalarU32(32),
                ScalarU32(512),
                ScalarU32(4),
                ScalarF32Bits(1e-6_f32.to_bits()),
            ],
        },
        CertCase {
            label: "mixed_sources_fast_fwd_emit_stats_split_b300",
            composite: COMPOSITE_MIXED_SOURCES,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[1, 1]),
                tensor(Dtype::F32, &[1, 2048]),
                tensor(Dtype::F32, &[6]),
                tensor(Dtype::F32, &[1, 6 * 2048]),
                tensor(Dtype::F32, &[1, 6]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[32_768, 4]),
            ],
            results: vec![
                tensor(Dtype::F32, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[32_768, 6]),
                tensor(Dtype::F32, &[32_768, 2]),
                tensor(Dtype::F32, &[32_768, 2]),
                tensor(Dtype::F32, &[32_768]),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("anchored".into())),
                ("sources".into(), AttrValue::I64(6)),
                ("scaled".into(), AttrValue::Bool(true)),
                ("backward".into(), AttrValue::Bool(false)),
                ("table_rows".into(), AttrValue::I64(1)),
                ("fixed_scores_cols".into(), AttrValue::I64(4)),
                ("has_known".into(), AttrValue::Bool(true)),
                ("shifted".into(), AttrValue::Bool(true)),
                ("last_partial".into(), AttrValue::Bool(true)),
                ("emit_stream".into(), AttrValue::Bool(true)),
                ("emit_stats".into(), AttrValue::Bool(true)),
                ("split_sources".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0), Operand(1), Operand(2), Operand(3), Operand(4),
                Operand(5), Operand(6), Operand(7), Operand(8), Operand(9),
                Operand(10), Operand(11), Operand(12),
                Res(0), Res(1), Res(2), Res(3), Res(4), Res(5),
                ScalarU32(32_768),
                ScalarU32(2048),
                ScalarU32(1),
                ScalarF32Bits(1e-6_f32.to_bits()),
            ],
        },
        CertCase {
            label: "mixed_sources_fast_r1_saved_split_b300",
            composite: COMPOSITE_MIXED_SOURCES,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[1, 1]),
                tensor(Dtype::F32, &[1, 2048]),
                tensor(Dtype::F32, &[6]),
                tensor(Dtype::F32, &[1, 6 * 2048]),
                tensor(Dtype::F32, &[1, 6]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[32_768, 2048]),
                tensor(Dtype::F32, &[32_768, 6]),
                tensor(Dtype::F32, &[32_768, 2]),
                tensor(Dtype::F32, &[32_768, 2]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[296, 1, 2048]),
                tensor(Dtype::F32, &[296, 1, 6 * 2048]),
                tensor(Dtype::F32, &[32_768, 6]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::Bf16, &[32_768, 2048]),
                tensor(Dtype::F32, &[32_768, 4]),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("anchored".into())),
                ("sources".into(), AttrValue::I64(6)),
                ("scaled".into(), AttrValue::Bool(true)),
                ("backward".into(), AttrValue::Bool(true)),
                ("table_rows".into(), AttrValue::I64(1)),
                ("fixed_scores_cols".into(), AttrValue::I64(4)),
                ("has_known".into(), AttrValue::Bool(true)),
                ("shifted".into(), AttrValue::Bool(true)),
                ("last_partial".into(), AttrValue::Bool(true)),
                ("emit_stream".into(), AttrValue::Bool(true)),
                ("stream_f32".into(), AttrValue::Bool(true)),
                ("saved_stats".into(), AttrValue::Bool(true)),
                ("skip_dstarts".into(), AttrValue::Bool(true)),
                ("split_sources".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0), Operand(1), Operand(2), Operand(3), Operand(4),
                Operand(5), Operand(6), Operand(7), Operand(8), Operand(9),
                Operand(10), Operand(11), Operand(12), Operand(13), Operand(14),
                Operand(15), Operand(16),
                Res(0), Res(1), Res(2), Res(3), Res(4),
                Res(5), Res(6), Res(7), Res(8), Res(9), Res(10),
                ScalarU32(32_768),
                ScalarU32(2048),
                ScalarU32(1),
                ScalarF32Bits(1e-6_f32.to_bits()),
            ],
        },
        // 18-21. Stage 4 FlashDecoding (contiguous MLA, paged+sinks+softcap, merge, direct TC +
        //        direct paged MLA) & QSA (MLA + tensor-core fwd & Q-stationary bwd).
        CertCase {
            label: "attn_decode_direct_tc_gqa8_b300",
            composite: COMPOSITE_ATTENTION_DECODE_DIRECT,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128]),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128]),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128]),
                tensor(Dtype::S32, &[2]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128]),
                tensor(Dtype::F32, &[2, 16, 1]),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Operand(3),
                ScalarU32(1),
                ScalarU32(1024),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        CertCase {
            label: "attn_decode_direct_paged_sink_mla_b300",
            composite: COMPOSITE_ATTENTION_DECODE_DIRECT,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 8, 576]),
                tensor(Dtype::Bf16, &[64, 16, 2, 576]),
                tensor(Dtype::Bf16, &[64, 16, 2, 512]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::S32, &[2, 8]),
                tensor(Dtype::F32, &[8]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 8, 512]),
                tensor(Dtype::F32, &[2, 8, 1]),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("page_size".into(), AttrValue::I64(16)),
                ("has_sinks".into(), AttrValue::Bool(true)),
                ("softcap".into(), AttrValue::Bool(true)),
                ("softcap_val".into(), AttrValue::F64(50.0)),
            ],
            has_inplace_accumulator: false,
            // On the forward over the pages, the values in parts of the latent heads (`plan::value_parts`).
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Operand(3),
                Operand(4),
                Operand(5),
                ScalarU32(1),
                ScalarU32(8),
                ScalarF32Bits(attn_scale_log2e),
                ScalarF32Bits((50.0_f32).to_bits()),
                ScalarU32(64),
            ],
        },
        CertCase {
            label: "attn_decode_split_b300_mla",
            composite: COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 16, 576]),
                tensor(Dtype::Bf16, &[1, 1024, 4, 576]),
                tensor(Dtype::Bf16, &[1, 1024, 4, 512]),
                tensor(Dtype::S32, &[1]),
            ],
            results: vec![
                tensor(Dtype::F32, &[16, 1, 4, 512]),
                tensor(Dtype::F32, &[16, 1, 4]),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("requested_splits".into(), AttrValue::I64(4)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            // On the forward over the cache's rows, the values in parts of the latent heads (`plan::value_parts`).
            expect_tma: 3,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Operand(3),
                ScalarU32(1),
                ScalarU32(1024),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        CertCase {
            label: "attn_decode_paged_split_b300",
            composite: COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 8, 128]),
                tensor(Dtype::Bf16, &[64, 16, 2, 128]),
                tensor(Dtype::Bf16, &[64, 16, 2, 128]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::S32, &[2, 8]),
            ],
            results: vec![
                tensor(Dtype::F32, &[16, 1, 4, 128]),
                tensor(Dtype::F32, &[16, 1, 4]),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("page_size".into(), AttrValue::I64(16)),
                ("softcap".into(), AttrValue::Bool(true)),
                ("softcap_val".into(), AttrValue::F64(50.0)),
                ("requested_splits".into(), AttrValue::I64(4)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Operand(3),
                Operand(4),
                ScalarU32(1),
                ScalarU32(8),
                ScalarF32Bits(attn_scale_log2e),
                ScalarF32Bits((50.0_f32).to_bits()),
                ScalarU32(64),
            ],
        },
        CertCase {
            label: "attn_decode_merge_b300_mla",
            composite: COMPOSITE_ATTENTION_DECODE_MERGE,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[16, 1, 4, 512]),
                tensor(Dtype::F32, &[16, 1, 4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[16, 1, 512]),
                tensor(Dtype::F32, &[16, 1]),
            ],
            attrs: vec![("uses_pdl".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                Res(1),
                ScalarU32(16),
                ScalarU32(1),
            ],
        },
        // 22-24. Zero-manual-tile auto-derived prefill attention across B300 (GQA 4x), H100 (bwd),
        //        and A100 (non-TMA swizzle=None).
        CertCase {
            label: "attention_autoderive_gqa4_b300_tma",
            composite: COMPOSITE_ATTENTION,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[8, 256, 64]),
                tensor(Dtype::Bf16, &[2, 256, 64]),
                tensor(Dtype::Bf16, &[2, 256, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[8, 256, 64]),
                tensor(Dtype::F32, &[8, 256]),
                tensor(Dtype::F32, &[8, 256]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(256),
                ScalarU32(256),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        CertCase {
            label: "attention_autoderive_bwd_h100_tma",
            composite: COMPOSITE_ATTENTION,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256, 64]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 5,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 7,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(256),
                ScalarU32(256),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        CertCase {
            label: "attention_autoderive_fwd_a100_no_tma",
            composite: COMPOSITE_ATTENTION,
            target: a100,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256]),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(256),
                ScalarU32(256),
                ScalarF32Bits(attn_scale_log2e),
            ],
        },
        // 25-29. Stage 4 Theme #5 Recurrence (step decode, reverse bwd, conv1d fwd W=4,
        //        conv1d bwd W=24 streaming loop, and zero-manual-tile chunked recurrence).
        CertCase {
            label: "rec_step_b300_gdn_pkd_skip",
            composite: COMPOSITE_RECURRENCE_STEP,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[2, 4, 64, 128]),
                tensor(Dtype::F32, &[2, 4, 64]),
                tensor(Dtype::F32, &[2, 4]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[2, 4, 64, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: vec![OutputAlias {
                result_index: 1,
                operand_index: 3,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Res(0),
                Res(1),
                ScalarU32(2),
            ],
        },
        CertCase {
            label: "rec_bwd_b300_gdn_dhf_skip",
            composite: COMPOSITE_RECURRENCE_BWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 32, 4096]),
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 32]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 32]),
                tensor(Dtype::F32, &[8]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 3,
                operand_index: 5,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                Res(4),
                Res(5),
                Res(6),
                ScalarU32(8),
                ScalarU32(32),
            ],
        },
        CertCase {
            label: "conv1d_fwd_b300_w4_silu_state",
            composite: COMPOSITE_DEPTHWISE_CONV1D_FWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256, 4]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[2, 3, 256]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::Bf16, &[2, 3, 256]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(64),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "conv1d_bwd_b300_w24_dsout",
            composite: COMPOSITE_DEPTHWISE_CONV1D_BWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256, 24]),
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[2, 23, 256]),
                tensor(Dtype::Bf16, &[2, 23, 256]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256, 24]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[2, 23, 256]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The walk to `dx` and `dstate_in`, then the sums to `dw` and `db`, through one scratch.
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Res(0),
                Res(3),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(64),
                ScalarU32(256),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                Res(1),
                Res(2),
            ],
        },
        // Packed conv plans at wide decoder shapes, spill-free: 10 taps over 8192 channels,
        // and a delta rule's 4 taps over 4096 channels in its normalized pieces.
        CertCase {
            label: "conv1d_fwd_b300_w10_c8192_packed",
            composite: COMPOSITE_DEPTHWISE_CONV1D_FWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 4096, 8192]),
                tensor(Dtype::F32, &[8192, 10]),
                tensor(Dtype::F32, &[8192]),
                tensor(Dtype::S32, &[1, 4096]),
            ],
            results: vec![tensor(Dtype::Bf16, &[1, 4096, 8192])],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(1),
                ScalarU32(4096),
                ScalarU32(8192),
            ],
        },
        CertCase {
            label: "conv1d_bwd_b300_w10_c8192_packed",
            composite: COMPOSITE_DEPTHWISE_CONV1D_BWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 4096, 8192]),
                tensor(Dtype::F32, &[8192, 10]),
                tensor(Dtype::Bf16, &[1, 4096, 8192]),
                tensor(Dtype::F32, &[8192]),
                tensor(Dtype::S32, &[1, 4096]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[1, 4096, 8192]),
                tensor(Dtype::F32, &[8192, 10]),
                tensor(Dtype::F32, &[8192]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(1),
                ScalarU32(4096),
                ScalarU32(8192),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                Res(1),
                Res(2),
            ],
        },
        CertCase {
            label: "conv1d_fwd_b300_w4_c4096_packed_pieces",
            composite: COMPOSITE_DEPTHWISE_CONV1D_FWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 4096, 4096]),
                tensor(Dtype::F32, &[4096, 4]),
                tensor(Dtype::F32, &[4096]),
                tensor(Dtype::S32, &[1, 4096]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[1, 4096, 1024]),
                tensor(Dtype::Bf16, &[1, 4096, 1024]),
                tensor(Dtype::Bf16, &[1, 4096, 2048]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
                ("piece_heads".into(), AttrValue::I64List(vec![128, 128, 0])),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(1),
                ScalarU32(4096),
                ScalarU32(4096),
            ],
        },
        CertCase {
            label: "conv1d_bwd_b300_w4_c4096_packed_pieces",
            composite: COMPOSITE_DEPTHWISE_CONV1D_BWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 4096, 4096]),
                tensor(Dtype::F32, &[4096, 4]),
                tensor(Dtype::Bf16, &[1, 4096, 1024]),
                tensor(Dtype::Bf16, &[1, 4096, 1024]),
                tensor(Dtype::Bf16, &[1, 4096, 2048]),
                tensor(Dtype::F32, &[4096]),
                tensor(Dtype::S32, &[1, 4096]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[1, 4096, 4096]),
                tensor(Dtype::F32, &[4096, 4]),
                tensor(Dtype::F32, &[4096]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
                ("piece_heads".into(), AttrValue::I64List(vec![128, 128, 0])),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Res(0),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(1),
                ScalarU32(4096),
                ScalarU32(4096),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                Res(1),
                Res(2),
            ],
        },
        CertCase {
            // A filter of 48 taps, past a thread's registers, streams (`emit_streamed_backward`): normalized
            // query and key pieces, fp32 values, packed documents and a valid mask, compensated sums.
            label: "conv1d_bwd_b300_w48_streamed_pieces",
            composite: COMPOSITE_DEPTHWISE_CONV1D_BWD,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 512, 512]),
                tensor(Dtype::F32, &[512, 48]),
                tensor(Dtype::Bf16, &[2, 512, 128]),
                tensor(Dtype::Bf16, &[2, 512, 128]),
                tensor(Dtype::F32, &[2, 512, 256]),
                tensor(Dtype::F32, &[512]),
                tensor(Dtype::Bf16, &[2, 47, 512]),
                tensor(Dtype::Bf16, &[2, 47, 512]),
                tensor(Dtype::S32, &[2, 512]),
                tensor(Dtype::S32, &[2, 512]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 512, 512]),
                tensor(Dtype::F32, &[512, 48]),
                tensor(Dtype::F32, &[512]),
                tensor(Dtype::Bf16, &[2, 47, 512]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("has_valid".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
                ("piece_heads".into(), AttrValue::I64List(vec![64, 64, 0])),
                ("accurate".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Operand(9),
                Res(0),
                Res(3),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(512),
                ScalarU32(512),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                Res(1),
                Res(2),
            ],
        },
        // 30-34. Stage 5.2 multi-hop fused GEMM / GroupedGmm epilogue C ABI certs on B300.
        CertCase {
            label: "gemm_silu_mxfp8_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::Bf16, &[256, 256]),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256]),
                tensor(Dtype::U8, &[256, 8]),
            ],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("silu".into())),
                ("output_dtype".into(), AttrValue::Str("mxfp8".into())),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                Res(1),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "gemm_swiglu_nvfp4_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::Bf16, &[512, 256]),
            ],
            results: vec![
                tensor(Dtype::U8, &[256, 128]),
                tensor(Dtype::F8E4M3Fn, &[256, 16]),
            ],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("out_tensor_scale".into(), AttrValue::F64(1.5)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                Res(1),
                ScalarU32(256),
                ScalarU32(512),
                ScalarU32(256),
                ScalarF32Bits((1.5_f32).to_bits()),
            ],
        },
        CertCase {
            label: "gemm_relu_sq_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::Bf16, &[256, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![("epilogue".into(), AttrValue::Str("relu_sq".into()))],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(256), ScalarU32(256), ScalarU32(256)],
        },
        CertCase {
            label: "gemm_bias_res_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[256, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![("epilogue".into(), AttrValue::Str("bias_residual_add".into()))],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Operand(2), Operand(3), Res(0), ScalarU32(256), ScalarU32(256), ScalarU32(256)],
        },
        CertCase {
            label: "grouped_gmm_res_b300",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[128, 128]),
                tensor(Dtype::Bf16, &[4, 128, 128]),
                tensor(Dtype::S32, &[5]),
                tensor(Dtype::Bf16, &[128, 128]),
            ],
            results: vec![tensor(Dtype::Bf16, &[128, 128])],
            attrs: vec![("epilogue".into(), AttrValue::Str("residual_add".into()))],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(4),
                ScalarU32(128),
                ScalarU32(128),
                ScalarU32(128),
                ScalarU32(128),
            ],
        },
        // 40-47. Stage 4 Theme #6 GEMM superiority: dual-TMA ungathered grouped GMM GeGLU,
        //        dense GeGLU TMA, Split-K GEMV (dense sp1 + routed sp4 + merge + routed bias/acc),
        //        and vocab-tiled fused Linear-CE (fwd TMA + merge).
        CertCase {
            label: "grouped_gmm_ungathered_b300_2tma",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 256]),
                tensor(Dtype::Bf16, &[8, 512, 256]),
                tensor(Dtype::S32, &[9]),
            ],
            results: vec![tensor(Dtype::Bf16, &[512, 256])],
            attrs: vec![("epilogue".into(), AttrValue::Str("geglu_packed".into()))],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(8),
                ScalarU32(512),
                ScalarU32(256),
                ScalarU32(512),
                ScalarU32(512),
            ],
        },
        CertCase {
            label: "gemm_s4_geglu_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256]),
                tensor(Dtype::Bf16, &[512, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![("epilogue".into(), AttrValue::Str("geglu_packed".into()))],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(256), ScalarU32(512), ScalarU32(256)],
        },
        CertCase {
            label: "splitk_gemv_dense_sp1_geglu_b300",
            composite: COMPOSITE_SPLITK_GEMV,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 1024]),
                tensor(Dtype::Bf16, &[512, 1024]),
            ],
            results: vec![tensor(Dtype::Bf16, &[4, 256])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("geglu_packed".into())),
                ("round_pre_act".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(4),
                ScalarU32(4),
                ScalarU32(512),
                ScalarU32(1024),
                ScalarU32(1),
            ],
        },
        CertCase {
            label: "splitk_gemv_routed_sp4_b300",
            composite: COMPOSITE_SPLITK_GEMV,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 1024]),
                tensor(Dtype::Bf16, &[8, 512, 1024]),
                tensor(Dtype::S32, &[8]),
            ],
            results: vec![tensor(Dtype::F32, &[8, 4, 2, 256])],
            attrs: vec![("epilogue".into(), AttrValue::Str("swiglu_packed".into()))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(4),
                ScalarU32(8),
                ScalarU32(512),
                ScalarU32(1024),
                ScalarU32(8),
            ],
        },
        CertCase {
            label: "splitk_gemv_merge_routed_sp4_b300",
            composite: COMPOSITE_SPLITK_GEMV_MERGE,
            target: b300,
            operands: vec![tensor(Dtype::F32, &[8, 4, 2, 256])],
            results: vec![tensor(Dtype::Bf16, &[8, 256])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("routed".into(), AttrValue::Bool(true)),
                ("round_pre_act".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Res(0), ScalarU32(8), ScalarU32(256)],
        },
        CertCase {
            label: "splitk_gemv_merge_routed_bias_acc_b300",
            composite: COMPOSITE_SPLITK_GEMV_MERGE,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[12, 4, 256]),
                tensor(Dtype::S32, &[12]),
                tensor(Dtype::F32, &[8, 256]),
                tensor(Dtype::Bf16, &[12, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[12, 256])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("bias".into())),
                ("routed".into(), AttrValue::Bool(true)),
                ("groups".into(), AttrValue::I64(8)),
                ("accumulate".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 3,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(12),
                ScalarU32(256),
                ScalarU32(8),
            ],
        },
        CertCase {
            label: "linear_ce_fwd_b300_tma",
            composite: COMPOSITE_LINEAR_CE,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[128, 256]),
                tensor(Dtype::Bf16, &[4096, 256]),
                tensor(Dtype::S32, &[128]),
                tensor(Dtype::F32, &[4096]),
            ],
            results: vec![
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::S32, &[32, 128]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("round_logits".into(), AttrValue::Bool(true)),
                ("emit_best".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                Res(4),
                ScalarU32(128),
                ScalarU32(4096),
                ScalarU32(256),
            ],
        },
        // A head's logits stored beside their terms (`store_logits`): bf16 `[M, V]` after the best columns.
        CertCase {
            label: "linear_ce_fwd_b300_logits",
            composite: COMPOSITE_LINEAR_CE,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[128, 256]),
                tensor(Dtype::Bf16, &[4096, 256]),
                tensor(Dtype::S32, &[128]),
            ],
            results: vec![
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::S32, &[32, 128]),
                tensor(Dtype::Bf16, &[128, 4096]),
            ],
            attrs: vec![
                ("round_logits".into(), AttrValue::Bool(true)),
                ("emit_best".into(), AttrValue::Bool(true)),
                ("store_logits".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                Res(4),
                Res(5),
                ScalarU32(128),
                ScalarU32(4096),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "linear_ce_merge_b300",
            composite: COMPOSITE_LINEAR_CE_MERGE,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::F32, &[32, 128]),
                tensor(Dtype::S32, &[32, 128]),
                tensor(Dtype::S32, &[128]),
            ],
            results: vec![
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::S32, &[128]),
            ],
            attrs: vec![
                ("vocab_size".into(), AttrValue::I64(4096)),
                ("emit_best".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                Res(4),
                ScalarU32(32),
                ScalarU32(128),
                ScalarU32(4096),
            ],
        },
        // Theme #8 recurrence: state-pool decode + chunked GDN backward (`dq_dh` + `wy_key`).
        CertCase {
            label: "rec_step_pool_b300",
            composite: COMPOSITE_RECURRENCE_STEP_POOL,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[16, 4, 64, 128]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::F32, &[2, 4, 64]),
                tensor(Dtype::F32, &[2, 4]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[16, 4, 64, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(16),
            ],
        },
        CertCase {
            label: "rec_chunk_bwd_dq_dh_b300",
            composite: COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::Bf16, &[4, 256, 1, 128]),
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::F32, &[4, 256, 1]),
                tensor(Dtype::F32, &[4, 1, 64, 128]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 1, 4, 64, 128]),
                tensor(Dtype::F32, &[4, 1, 64, 128]),
                tensor(Dtype::Bf16, &[4, 256, 1, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: vec![OutputAlias {
                result_index: 1,
                operand_index: 5,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(4),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "rec_chunk_bwd_wy_key_b300",
            composite: COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::Bf16, &[4, 256, 1, 128]),
                tensor(Dtype::Bf16, &[4, 256, 1, 128]),
                tensor(Dtype::F32, &[4, 1, 4, 64, 128]),
                tensor(Dtype::F32, &[4, 1, 4, 64, 128]),
                tensor(Dtype::Bf16, &[4, 256, 1, 128]),
                tensor(Dtype::F32, &[4, 256, 1]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::Bf16, &[4, 256, 1, 64]),
                tensor(Dtype::F32, &[4, 256, 1]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                ScalarU32(4),
                ScalarU32(256),
            ],
        },
        // Stage 5.4 Gaps #1-#4: NVFP4 packed-U8 TMA, quantized MXFP8/NVFP4 decode GEMV,
        // 2-CTA grouped_gmm/grouped_tgmm, SYRK, Chained QKV, Batched GEMM.
        CertCase {
            label: "gemm_s4_nvfp4_b300_tma",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::U8, &[128, 128]),
                tensor(Dtype::U8, &[192, 128]),
                tensor(Dtype::U8, &[128, 16]),
                tensor(Dtype::U8, &[192, 16]),
            ],
            results: vec![tensor(Dtype::Bf16, &[128, 192])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("requested_tile_n".into(), AttrValue::I64(192)),
                ("persistent".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Operand(2), Operand(3), Res(0), ScalarU32(128), ScalarU32(192), ScalarU32(256)],
        },
        CertCase {
            label: "splitk_gemv_mxfp8_b300",
            composite: COMPOSITE_SPLITK_GEMV,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256]),
                tensor(Dtype::F8E4M3Fn, &[64, 256]),
                tensor(Dtype::U8, &[64, 8]),
            ],
            results: vec![tensor(Dtype::Bf16, &[4, 64])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(4),
                ScalarU32(4),
                ScalarU32(64),
                ScalarU32(256),
                ScalarU32(1),
            ],
        },
        CertCase {
            label: "splitk_gemv_nvfp4_routed_swiglu_b300",
            composite: COMPOSITE_SPLITK_GEMV,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 256]),
                tensor(Dtype::U8, &[8, 64, 128]),
                tensor(Dtype::S32, &[4]),
                tensor(Dtype::U8, &[8, 64, 16]),
            ],
            results: vec![tensor(Dtype::Bf16, &[4, 32])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("w_tensor_scale".into(), AttrValue::F64(0.5)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(2),
                ScalarU32(4),
                ScalarU32(64),
                ScalarU32(256),
                ScalarU32(8),
                ScalarF32Bits((0.5_f32).to_bits()),
            ],
        },
        CertCase {
            label: "grouped_gmm_2cta_b300",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1024, 128]),
                tensor(Dtype::Bf16, &[4, 256, 128]),
                tensor(Dtype::S32, &[5]),
            ],
            results: vec![tensor(Dtype::Bf16, &[1024, 128])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("uses_pdl".into(), AttrValue::Bool(true)),
                ("requested_tile_m".into(), AttrValue::I64(256)),
            ],
            has_inplace_accumulator: false, expect_tma: 2, expect_pdl: true, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Operand(2), Res(0), ScalarU32(4), ScalarU32(256), ScalarU32(128), ScalarU32(1024), ScalarU32(1024)],
        },
        CertCase {
            label: "grouped_tgmm_2cta_b300",
            composite: COMPOSITE_GROUPED_TGMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1024, 256]),
                tensor(Dtype::Bf16, &[1024, 128]),
                tensor(Dtype::S32, &[5]),
            ],
            results: vec![tensor(Dtype::F32, &[4, 256, 128])],
            // A pair asked for: rows that lie take one CTA's tiles unasked.
            attrs: vec![
                ("uses_pdl".into(), AttrValue::Bool(true)),
                ("requested_tile_m".into(), AttrValue::I64(256)),
            ],
            has_inplace_accumulator: false,
            // Both row-major operands load as MN-major TMA tiles (`tgmm_mn_tma_swizzles`).
            expect_tma: 2,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(4),
                ScalarU32(256),
                ScalarU32(128),
                ScalarU32(1024),
                ScalarU32(1024),
            ],
        },
        CertCase {
            label: "syrk_bf16_b300_tma",
            composite: COMPOSITE_SYRK,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 128]),
                tensor(Dtype::Bf16, &[256, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![
                ("accumulate".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
            expect_tma: 1,
            expect_pdl: true,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 1,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(256),
                ScalarU32(128),
            ],
        },
        CertCase {
            label: "chained_qkv_bf16_b300_tma",
            composite: COMPOSITE_CHAINED_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[128, 128]),
                tensor(Dtype::Bf16, &[256, 128]),
                tensor(Dtype::Bf16, &[128, 128]),
                tensor(Dtype::Bf16, &[128, 128]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[128, 256]),
                tensor(Dtype::Bf16, &[128, 128]),
                tensor(Dtype::Bf16, &[128, 128]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 4,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(128),
                ScalarU32(128),
                ScalarU32(256),
                ScalarU32(128),
                ScalarU32(128),
            ],
        },
        CertCase {
            label: "batched_gemm_bf16_b300_tma",
            composite: COMPOSITE_BATCHED_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 128, 128]),
                tensor(Dtype::Bf16, &[4, 128, 128]),
                tensor(Dtype::F32, &[4, 128]),
            ],
            results: vec![tensor(Dtype::Bf16, &[4, 128, 128])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("bias".into())),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: true,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(4),
                ScalarU32(128),
                ScalarU32(128),
                ScalarU32(128),
            ],
        },
        // B300 NVFP4 dense 8192x4096x4096 -> 2-CTA 256x256x256, >=4 stages, batched TMEM scales.
        CertCase {
            label: "gemm_nvfp4_2cta_8192x4096x4096_b300",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::U8, &[8192, 2048]),
                tensor(Dtype::U8, &[4096, 2048]),
                tensor(Dtype::U8, &[8192, 256]),
                tensor(Dtype::U8, &[4096, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[8192, 4096])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("persistent".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Operand(2), Operand(3), Res(0), ScalarU32(8192), ScalarU32(4096), ScalarU32(4096)],
        },
        // B300 dense BF16 dW 8192x320x32768 -> 2-CTA 256x160 halves + Split-K F32 reduce.
        CertCase {
            label: "gemm_bf16_dw_8192x320x32768_b300",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[8192, 32768]),
                tensor(Dtype::Bf16, &[320, 32768]),
            ],
            results: vec![tensor(Dtype::F32, &[8192, 320])],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("f32".into())),
                ("persistent".into(), AttrValue::Bool(true)),
                ("requested_tile_m".into(), AttrValue::I64(256)),
            ],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(8192), ScalarU32(320), ScalarU32(32768)],
        },
        // B300 dense BF16 dW 320x8192x32768 -> exact 5x64 row tiles, 0% row waste.
        CertCase {
            label: "gemm_bf16_dw_320x8192x32768_b300",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[320, 32768]),
                tensor(Dtype::Bf16, &[8192, 32768]),
            ],
            results: vec![tensor(Dtype::F32, &[320, 8192])],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("f32".into())),
                ("persistent".into(), AttrValue::Bool(true)),
                ("requested_tile_m".into(), AttrValue::I64(64)),
            ],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(320), ScalarU32(8192), ScalarU32(32768)],
        },
        // MoE expert LoRA unpadded narrow-N (r=8) grouped_gmm on B300.
        CertCase {
            label: "grouped_gmm_lora_r8_narrow_n_b300",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 2048]),
                tensor(Dtype::Bf16, &[128, 8, 2048]),
                tensor(Dtype::S32, &[129]),
            ],
            results: vec![tensor(Dtype::Bf16, &[512, 8])],
            attrs: vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(128),
                ScalarU32(8),
                ScalarU32(2048),
                ScalarU32(512),
                ScalarU32(512),
            ],
        },
        // MoE expert LoRA unpadded narrow-K (r=8, TMA OOB zero-fill) grouped_gmm on B300.
        CertCase {
            label: "grouped_gmm_lora_r8_narrow_k_b300",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 8]),
                tensor(Dtype::Bf16, &[128, 2048, 8]),
                tensor(Dtype::S32, &[129]),
            ],
            results: vec![tensor(Dtype::Bf16, &[512, 2048])],
            attrs: vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(128),
                ScalarU32(2048),
                ScalarU32(8),
                ScalarU32(512),
                ScalarU32(512),
            ],
        },
        // MoE expert LoRA unpadded narrow-rank dW (r=16) grouped_tgmm on B300.
        CertCase {
            label: "grouped_tgmm_lora_r16_b300",
            composite: COMPOSITE_GROUPED_TGMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[512, 2048]),
                tensor(Dtype::Bf16, &[512, 16]),
                tensor(Dtype::S32, &[129]),
            ],
            results: vec![tensor(Dtype::F32, &[128, 2048, 16])],
            attrs: vec![("output_dtype".into(), AttrValue::Str("f32".into()))],
            has_inplace_accumulator: false,
            // Both row-major operands load as MN-major TMA tiles (`tgmm_mn_tma_swizzles`).
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(128),
                ScalarU32(2048),
                ScalarU32(16),
                ScalarU32(512),
                ScalarU32(512),
            ],
        },
        // GatherRowSpec direct narrowing: F32 routed sum -> BF16 output directly (0 temp buffer).
        CertCase {
            label: "gather_sum_f32_to_bf16_b300",
            composite: COMPOSITE_GATHER_ROW,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[16384, 6656]),
                tensor(Dtype::S32, &[8192, 2]),
            ],
            results: vec![tensor(Dtype::Bf16, &[8192, 6656])],
            attrs: vec![
                ("kind".into(), AttrValue::Str("gather_sum".into())),
                ("routes".into(), AttrValue::I64(2)),
                ("has_weights".into(), AttrValue::Bool(false)),
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(16384),
                ScalarU32(8192),
                ScalarU32(6656),
            ],
        },
        // Single-read dual-orientation MXFP8 `[4, 128, 128]` F32 with live mask + BF16 pre-round + 128x4 tiled scales.
        CertCase {
            label: "block_quantize_dual_mxfp8_batched_live_tiled_b300",
            composite: COMPOSITE_BLOCK_QUANTIZE,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[4, 128, 128]),
                tensor(Dtype::S32, &[1]),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[4, 128, 128]),
                tensor(Dtype::U8, &[4, 1, 1, 512]),
                tensor(Dtype::F8E4M3Fn, &[4, 128, 128]),
                tensor(Dtype::U8, &[4, 1, 1, 512]),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("dual_orientation".into(), AttrValue::Bool(true)),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("tiled_scales_col".into(), AttrValue::Bool(true)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("rounded_to".into(), AttrValue::Str("bf16".into())),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                ScalarU32(4),
                ScalarU32(128),
                ScalarU32(128),
            ],
        },
        // Dynamic-scale NVFP4 `[2, 128, 128]` BF16 with device tensor_scale[1], live[1], and tiled scales.
        CertCase {
            label: "block_quantize_nvfp4_dynamic_scale_b300",
            composite: COMPOSITE_BLOCK_QUANTIZE,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 128, 128]),
                tensor(Dtype::S32, &[1]),
                tensor(Dtype::F32, &[1]),
            ],
            results: vec![
                tensor(Dtype::U8, &[2, 128, 64]),
                tensor(Dtype::F8E4M3Fn, &[2, 1, 2, 512]),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("nvfp4".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("dynamic_tensor_scale".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(128),
            ],
        },
        // O(V) 3-pass SMEM radix-select Top-K (K=2048, V=8192) with U8 keep mask and direct U8 mask output.
        CertCase {
            label: "top_k_mask_radix_k2048_keep_u8_b300",
            composite: COMPOSITE_TOP_K_MASK,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[4, 8192]),
                tensor(Dtype::U8, &[4, 8192]),
            ],
            results: vec![tensor(Dtype::U8, &[4, 8192])],
            attrs: vec![
                ("top_k".into(), AttrValue::I64(2048)),
                ("has_keep".into(), AttrValue::Bool(true)),
                ("mask_output".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Res(0),
                ScalarU32(4),
                ScalarU32(8192),
            ],
        },
        // Zero-copy head-major paged KV direct decode `[Hkv, num_pages, page_size, D]` on B300.
        CertCase {
            label: "decode_direct_head_major_paged_b300",
            composite: COMPOSITE_ATTENTION_DECODE_DIRECT,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128]),
                tensor(Dtype::Bf16, &[2, 32, 16, 128]),
                tensor(Dtype::Bf16, &[2, 32, 16, 128]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::S32, &[2, 16]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128]),
                tensor(Dtype::F32, &[2, 16, 1]),
            ],
            attrs: vec![
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("mask".into(), AttrValue::Str("full".into())),
                ("page_size".into(), AttrValue::I64(16)),
                ("kv_head_major_pages".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 3,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                Operand(3),
                Operand(4),
                ScalarU32(1),
                ScalarU32(16),
                ScalarF32Bits((0.088_388_346_f32 * std::f32::consts::LOG2_E).to_bits()),
                ScalarU32(32),
            ],
        },
        // LinearCeMerge keeping `peak + log(mass)` on out-of-range targets (`keep_oob_logsumexp=true`).
        CertCase {
            label: "linear_ce_merge_keep_oob_lse_b300",
            composite: COMPOSITE_LINEAR_CE_MERGE,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[16, 128]),
                tensor(Dtype::F32, &[16, 128]),
                tensor(Dtype::F32, &[16, 128]),
                tensor(Dtype::F32, &[16, 128]),
                tensor(Dtype::S32, &[128]),
            ],
            results: vec![
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
                tensor(Dtype::F32, &[128]),
            ],
            attrs: vec![
                ("vocab_size".into(), AttrValue::I64(2048)),
                ("keep_oob_logsumexp".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                Res(1),
                Res(2),
                Res(3),
                ScalarU32(16),
                ScalarU32(128),
                ScalarU32(2048),
            ],
        },
        // B300 dense 4096-class BF16 2-CTA 256x256 double-buffered TMEM + 2-CTA persistent CLC multicast.
        CertCase {
            label: "gemm_bf16_4096_2cta_256x256_clc_b300",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4096, 4096]),
                tensor(Dtype::Bf16, &[4096, 4096]),
            ],
            results: vec![tensor(Dtype::Bf16, &[4096, 4096])],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("persistent".into(), AttrValue::Bool(true)),
                ("uses_clc".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Res(0), ScalarU32(4096), ScalarU32(4096), ScalarU32(4096)],
        },
        // B300 dense `b_layout="kn"` (`B[K, N]` zero-copy MN-major TMA + tcgen05), unsplit and
        // pinned `requested_splits=2` split-pair scratch ABI, plus grouped `gmm` KN.
        kn_b300,
        kn_b300_split,
        CertCase {
            label: "grouped_gmm_bf16_swiglu_b_layout_kn_b300",
            composite: COMPOSITE_GROUPED_GMM,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 512]),
                tensor(Dtype::Bf16, &[8, 512, 256]),
                tensor(Dtype::S32, &[9]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 128])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("b_layout".into(), AttrValue::Str("kn".into())),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                ScalarU32(8),
                ScalarU32(256),
                ScalarU32(512),
                ScalarU32(256),
                ScalarU32(256),
            ],
        },
        kn,
        split,
        // B300 NVFP4 dense + traced device-buffer tensor/column/output scales (delayed scaling).
        CertCase {
            label: "gemm_nvfp4_traced_dev_scales_b300",
            composite: COMPOSITE_STAGE4_GEMM,
            target: b300,
            operands: vec![
                tensor(Dtype::U8, &[256, 128]),
                tensor(Dtype::U8, &[256, 128]),
                tensor(Dtype::U8, &[256, 16]),
                tensor(Dtype::U8, &[256, 16]),
                tensor(Dtype::F32, &[1]),
                tensor(Dtype::F32, &[1]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[1]),
            ],
            results: vec![
                tensor(Dtype::U8, &[256, 64]),
                tensor(Dtype::U8, &[256, 8]),
            ],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("output_dtype".into(), AttrValue::Str("nvfp4".into())),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
                ("has_out_tensor_scale_buf".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Res(0),
                Res(1),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "gemm_mxfp8_tiled_in_b300",
            composite: "rime.gemm",
            target: b300,
            operands: vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256]),
                tensor(Dtype::F8E4M3Fn, &[256, 256]),
                tensor(Dtype::U8, &[2, 2, 32, 16]),
                tensor(Dtype::U8, &[2, 2, 32, 16]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 256])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false, expect_tma: 3, expect_pdl: false, expect_aliases: Vec::new(),
            expect_bindings: vec![Operand(0), Operand(1), Operand(2), Operand(3), Res(0), ScalarU32(256), ScalarU32(256), ScalarU32(256)],
        },
        CertCase {
            label: "grouped_gmm_mxfp8_tiled_swiglu_b300",
            composite: "rime.grouped_gmm",
            target: b300,
            operands: vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256]),
                tensor(Dtype::F8E4M3Fn, &[4, 256, 256]),
                tensor(Dtype::S32, &[5]),
                tensor(Dtype::U8, &[2, 2, 32, 16]),
                tensor(Dtype::U8, &[4, 2, 2, 32, 16]),
                tensor(Dtype::F32, &[1]),
                tensor(Dtype::F32, &[1]),
                tensor(Dtype::F32, &[4, 256]),
            ],
            results: vec![tensor(Dtype::Bf16, &[256, 128])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Res(0),
                ScalarU32(4),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "grouped_tgmm_nvfp4_tiled_acc_b300",
            composite: "rime.grouped_tgmm",
            target: b300,
            operands: vec![
                tensor(Dtype::U8, &[256, 256]),
                tensor(Dtype::U8, &[256, 256]),
                tensor(Dtype::S32, &[5]),
                tensor(Dtype::U8, &[2, 8, 32, 16]),
                tensor(Dtype::U8, &[2, 8, 32, 16]),
                tensor(Dtype::F32, &[1]),
                tensor(Dtype::F32, &[1]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 256, 256]),
            ],
            results: vec![tensor(Dtype::F32, &[4, 256, 256])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("accumulate".into(), AttrValue::Bool(true)),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
            expect_tma: 2,
            expect_pdl: false,
            expect_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 8,
            }],
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Res(0),
                ScalarU32(4),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(512),
                ScalarU32(512),
            ],
        },
        CertCase {
            label: "grouped_gmm_skinny_mxfp8_w_swiglu_b300",
            composite: "rime.grouped_gmm",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[32, 256]),
                tensor(Dtype::F8E4M3Fn, &[8, 256, 256]),
                tensor(Dtype::S32, &[9]),
                tensor(Dtype::U8, &[8, 256, 8]),
                tensor(Dtype::S32, &[32]),
            ],
            results: vec![tensor(Dtype::Bf16, &[32, 128])],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8_w".into())),
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("round_pre_act".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                ScalarU32(8),
                ScalarU32(256),
                ScalarU32(256),
                ScalarU32(32),
                ScalarU32(32),
            ],
        },
        CertCase {
            label: "recurrence_step_staged_gdn_verify_b300",
            composite: "rime.recurrence_step_staged",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 1024]),
                tensor(Dtype::Bf16, &[2, 3, 1024]),
                tensor(Dtype::Bf16, &[1024, 4]),
                tensor(Dtype::Bf16, &[1024]),
                tensor(Dtype::Bf16, &[2, 4, 128, 128]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::S32, &[2, 4]),
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[128]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[4, 2, 4, 128, 128]),
                tensor(Dtype::Bf16, &[4, 2, 3, 1024]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("conv_width".into(), AttrValue::I64(4)),
                ("conv_order".into(), AttrValue::Str("vqk".into())),
                ("key_heads".into(), AttrValue::I64(2)),
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_active".into(), AttrValue::Bool(true)),
                ("qk_l2norm".into(), AttrValue::Bool(true)),
                ("has_gated_rmsnorm".into(), AttrValue::Bool(true)),
                ("stochastic_bf16_state".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Operand(9),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(2),
                ScalarU32(4),
            ],
        },
        CertCase {
            label: "recurrence_step_staged_gdn_verify_last_b300",
            composite: "rime.recurrence_step_staged",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 1024]),
                tensor(Dtype::Bf16, &[2, 3, 1024]),
                tensor(Dtype::Bf16, &[1024, 4]),
                tensor(Dtype::Bf16, &[1024]),
                tensor(Dtype::Bf16, &[2, 4, 128, 128]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::S32, &[2, 4]),
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[128]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[2, 4, 128, 128]),
                tensor(Dtype::Bf16, &[2, 3, 1024]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("conv_width".into(), AttrValue::I64(4)),
                ("conv_order".into(), AttrValue::Str("vqk".into())),
                ("key_heads".into(), AttrValue::I64(2)),
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_active".into(), AttrValue::Bool(true)),
                ("qk_l2norm".into(), AttrValue::Bool(true)),
                ("has_gated_rmsnorm".into(), AttrValue::Bool(true)),
                ("stochastic_bf16_state".into(), AttrValue::Bool(true)),
                ("last_only".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Operand(9),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(2),
                ScalarU32(4),
            ],
        },
        CertCase {
            label: "recurrence_step_staged_gdn_fold_b300",
            composite: "rime.recurrence_step_staged",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 1024]),
                tensor(Dtype::Bf16, &[2, 3, 1024]),
                tensor(Dtype::Bf16, &[1024, 4]),
                tensor(Dtype::Bf16, &[1024]),
                tensor(Dtype::Bf16, &[2, 4, 128, 128]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::S32, &[2, 4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 128, 128]),
                tensor(Dtype::Bf16, &[2, 3, 1024]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("conv_width".into(), AttrValue::I64(4)),
                ("conv_order".into(), AttrValue::Str("vqk".into())),
                ("key_heads".into(), AttrValue::I64(2)),
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_active".into(), AttrValue::Bool(true)),
                ("qk_l2norm".into(), AttrValue::Bool(true)),
                ("stochastic_bf16_state".into(), AttrValue::Bool(true)),
                ("last_only".into(), AttrValue::Bool(true)),
                ("has_output".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(4),
            ],
        },
        CertCase {
            label: "recurrence_step_staged_mamba2_b300",
            composite: "rime.recurrence_step_staged",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 512]),
                tensor(Dtype::Bf16, &[2, 3, 512]),
                tensor(Dtype::Bf16, &[512, 4]),
                tensor(Dtype::Bf16, &[512]),
                tensor(Dtype::F32, &[2, 4, 128, 64]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::F32, &[4]),
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),
                tensor(Dtype::Bf16, &[64]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),
                tensor(Dtype::F32, &[4, 2, 4, 128, 64]),
                tensor(Dtype::Bf16, &[4, 2, 3, 512]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(false)),
                ("conv_width".into(), AttrValue::I64(4)),
                ("conv_order".into(), AttrValue::Str("vkq".into())),
                ("key_heads".into(), AttrValue::I64(1)),
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("has_write_gate".into(), AttrValue::Bool(true)),
                ("has_gated_rmsnorm".into(), AttrValue::Bool(true)),
                ("gate_first".into(), AttrValue::Bool(true)),
                ("norm_rounded".into(), AttrValue::Bool(true)),
                ("norm_eps".into(), AttrValue::F64(1e-5)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Operand(8),
                Operand(9),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(2),
                ScalarU32(4),
            ],
        },
        CertCase {
            label: "recurrence_step_staged_rwkv6_b300",
            composite: "rime.recurrence_step_staged",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),
                tensor(Dtype::F32, &[2, 4, 64, 64]),
                tensor(Dtype::F32, &[2, 4, 4, 64]),
                tensor(Dtype::F32, &[4, 64]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 4, 4, 64]),
                tensor(Dtype::F32, &[4, 2, 4, 64, 64]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(false)),
                ("readout".into(), AttrValue::Str("before".into())),
                ("has_own".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(4),
            ],
        },
        CertCase {
            label: "recurrence_step_staged_kda_b300",
            composite: "rime.recurrence_step_staged",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[2, 4, 128, 128]),
                tensor(Dtype::F32, &[2, 4, 4, 128]),
                tensor(Dtype::F32, &[2, 4, 4]),
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::F32, &[128]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),
                tensor(Dtype::Bf16, &[4, 2, 4, 128, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("qk_l2norm".into(), AttrValue::Bool(true)),
                ("has_gated_rmsnorm".into(), AttrValue::Bool(true)),
                ("gate_activation".into(), AttrValue::Str("sigmoid".into())),
                ("stochastic_bf16_state".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(6),
                Operand(7),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(4),
            ],
        },
        CertCase {
            label: "depthwise_conv1d_fwd_gdn_pieces_packed_b300",
            composite: "rime.depthwise_conv1d_fwd",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4096, 8192]),
                tensor(Dtype::F32, &[8192, 4]),
                tensor(Dtype::S32, &[2, 4096]),
                tensor(Dtype::S32, &[2, 4096]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4096, 2048]),
                tensor(Dtype::Bf16, &[2, 4096, 2048]),
                tensor(Dtype::Bf16, &[2, 4096, 4096]),
            ],
            attrs: vec![
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_valid".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
                ("piece_heads".into(), AttrValue::I64List(vec![128, 128, 0])),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                Res(2),
                ScalarU32(2),
                ScalarU32(4096),
                ScalarU32(8192),
            ],
        },
        CertCase {
            label: "depthwise_conv1d_fwd_engram_10tap_packed_b300",
            composite: "rime.depthwise_conv1d_fwd",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 8192, 8192]),
                tensor(Dtype::F32, &[8192, 10]),
                tensor(Dtype::F32, &[8192]),
                tensor(Dtype::S32, &[2, 8192]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 8192, 8192]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                ScalarU32(2),
                ScalarU32(8192),
                ScalarU32(8192),
            ],
        },
        CertCase {
            label: "depthwise_conv1d_fwd_decode_state_b300",
            composite: "rime.depthwise_conv1d_fwd",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 1, 8192]),
                tensor(Dtype::F32, &[8192, 4]),
                tensor(Dtype::Bf16, &[64, 3, 8192]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 1, 8192]),
                tensor(Dtype::Bf16, &[64, 3, 8192]),
            ],
            attrs: vec![
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Res(0),
                Res(1),
                ScalarU32(64),
                ScalarU32(1),
                ScalarU32(8192),
            ],
        },
        CertCase {
            label: "depthwise_conv1d_fwd_long_filter_streamed_b300",
            composite: "rime.depthwise_conv1d_fwd",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 512, 256]),
                tensor(Dtype::F32, &[256, 128]),
                tensor(Dtype::Bf16, &[2, 127, 256]),
                tensor(Dtype::S32, &[2, 512]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 512, 256]),
                tensor(Dtype::Bf16, &[2, 127, 256]),
            ],
            attrs: vec![
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Res(0),
                Res(1),
                ScalarU32(2),
                ScalarU32(512),
                ScalarU32(256),
            ],
        },
        // A preconditioned key moment's diagonal walk (eight key heads of 128 channels, a log decay a head's, fp32,
        // packed documents) at a span of 64 tokens, its backward summing each head's decay's gradient in the walk;
        // and a decay serving all 4,096 channels, whose backward walks each group in parts of a block and sums
        // their partials in a reduction: spill-free on Hopper and Blackwell.
        CertCase {
            label: "diagonal_scan_fwd_h100_f32_gg128_docs",
            composite: "rime.diagonal_scan",
            target: h100,
            operands: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 256, 8]),
                tensor(Dtype::F32, &[2, 1024]),
                tensor(Dtype::S32, &[2, 256]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 1024]),
                tensor(Dtype::F32, &[2, 4, 1024]),
            ],
            attrs: vec![("span_tokens".into(), AttrValue::I64(64))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The summary, the join and the walk, through the maps and the states.
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(3),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(2),
                Res(1),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(0),
                Operand(1),
                Operand(3),
                Res(0),
                Res(2),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
            ],
        },
        CertCase {
            label: "diagonal_scan_bwd_h100_f32_gg128_docs",
            composite: "rime.diagonal_scan_bwd",
            target: h100,
            operands: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 256, 8]),
                tensor(Dtype::F32, &[2, 4, 1024]),
                tensor(Dtype::S32, &[2, 256]),
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 1024]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 256, 8]),
                tensor(Dtype::F32, &[2, 1024]),
            ],
            attrs: vec![("span_tokens".into(), AttrValue::I64(64))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The carries' summary, the join and the walk back, through the maps, the states and the checkpoints.
            expect_bindings: vec![
                Operand(1),
                Operand(3),
                Operand(4),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(5),
                Res(2),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                Res(1),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 2, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
            ],
        },
        CertCase {
            label: "diagonal_scan_fwd_b300_f32_gg128_docs",
            composite: "rime.diagonal_scan",
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 256, 8]),
                tensor(Dtype::F32, &[2, 1024]),
                tensor(Dtype::S32, &[2, 256]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 1024]),
                tensor(Dtype::F32, &[2, 4, 1024]),
            ],
            attrs: vec![("span_tokens".into(), AttrValue::I64(64))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The summary, the join and the walk, through the maps and the states.
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(3),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(2),
                Res(1),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(0),
                Operand(1),
                Operand(3),
                Res(0),
                Res(2),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
            ],
        },
        CertCase {
            label: "diagonal_scan_bwd_b300_f32_gg128_docs",
            composite: "rime.diagonal_scan_bwd",
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 256, 8]),
                tensor(Dtype::F32, &[2, 4, 1024]),
                tensor(Dtype::S32, &[2, 256]),
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 1024]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 256, 1024]),
                tensor(Dtype::F32, &[2, 256, 8]),
                tensor(Dtype::F32, &[2, 1024]),
            ],
            attrs: vec![("span_tokens".into(), AttrValue::I64(64))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The carries' summary, the join and the walk back, through the maps, the states and the checkpoints.
            expect_bindings: vec![
                Operand(1),
                Operand(3),
                Operand(4),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(5),
                Res(2),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                Res(1),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 2, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(1024),
            ],
        },
        CertCase {
            label: "diagonal_scan_bwd_b300_f32_gg4096_parts",
            composite: "rime.diagonal_scan_bwd",
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[2, 256, 4096]),
                tensor(Dtype::F32, &[2, 256, 1]),
                tensor(Dtype::F32, &[2, 4, 4096]),
                tensor(Dtype::S32, &[2, 256]),
                tensor(Dtype::F32, &[2, 256, 4096]),
                tensor(Dtype::F32, &[2, 4096]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 256, 4096]),
                tensor(Dtype::F32, &[2, 256, 1]),
                tensor(Dtype::F32, &[2, 4096]),
            ],
            attrs: vec![("span_tokens".into(), AttrValue::I64(64))],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The carries' summary, the join, the walk back and the reduction of the parts' partials.
            expect_bindings: vec![
                Operand(1),
                Operand(3),
                Operand(4),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(4096),
                Operand(5),
                Res(2),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(4096),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Res(0),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 2, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 3, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(4096),
                Res(1),
                KernelArgBinding::Scratch { index: 3, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(256),
                ScalarU32(4096),
            ],
        },
        // Mamba-1's selective scan as its layer trains it (256 channels of 16 states over two rows of 128 tokens,
        // packed documents, its step biased), at a span of 32 tokens: forward and backward spill-free on Hopper
        // and Blackwell, the backward's turn the one its tokens' predicates and B and C rows leave room for.
        CertCase {
            label: "selective_scan_fwd_h100_s16_biased_docs",
            composite: "rime.selective_scan",
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[256, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[2, 256, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::S32, &[2, 128]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[2, 256, 16]),
                tensor(Dtype::F32, &[2, 4, 256, 16]),
            ],
            attrs: vec![
                ("span_tokens".into(), AttrValue::I64(32)),
                ("biased".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The summary, the join and the walk, through the maps and the states.
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(7),
                Operand(8),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(6),
                Res(1),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(7),
                Operand(8),
                Res(0),
                Res(2),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "selective_scan_bwd_h100_s16_biased_docs",
            composite: "rime.selective_scan_bwd",
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[256, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[2, 4, 256, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::S32, &[2, 128]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[2, 256, 16]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[2, 4, 256, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::F32, &[2, 4, 256]),
                tensor(Dtype::F32, &[2, 256, 16]),
                tensor(Dtype::F32, &[2, 4, 256]),
            ],
            attrs: vec![
                ("span_tokens".into(), AttrValue::I64(32)),
                ("biased".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The carries' summary, the join, the walk back and the reduction of B's and C's partials, through
            // the maps, the states, the checkpoints and the partials.
            expect_bindings: vec![
                Operand(1),
                Operand(2),
                Operand(4),
                Operand(7),
                Operand(8),
                Operand(9),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(10),
                Res(6),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(7),
                Operand(6),
                Operand(8),
                Operand(9),
                Res(0),
                Res(1),
                Res(2),
                Res(5),
                Res(7),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 2, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 3, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Res(3),
                Res(4),
                KernelArgBinding::Scratch { index: 3, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "selective_scan_fwd_b300_s16_biased_docs",
            composite: "rime.selective_scan",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[256, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[2, 256, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::S32, &[2, 128]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[2, 256, 16]),
                tensor(Dtype::F32, &[2, 4, 256, 16]),
            ],
            attrs: vec![
                ("span_tokens".into(), AttrValue::I64(32)),
                ("biased".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The summary, the join and the walk, through the maps and the states.
            expect_bindings: vec![
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(7),
                Operand(8),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(6),
                Res(1),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(7),
                Operand(8),
                Res(0),
                Res(2),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
            ],
        },
        CertCase {
            label: "selective_scan_bwd_b300_s16_biased_docs",
            composite: "rime.selective_scan_bwd",
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[256, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[2, 4, 256, 16]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::S32, &[2, 128]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[2, 256, 16]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::Bf16, &[2, 128, 256]),
                tensor(Dtype::F32, &[2, 4, 256, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::Bf16, &[2, 128, 16]),
                tensor(Dtype::F32, &[2, 4, 256]),
                tensor(Dtype::F32, &[2, 256, 16]),
                tensor(Dtype::F32, &[2, 4, 256]),
            ],
            attrs: vec![
                ("span_tokens".into(), AttrValue::I64(32)),
                ("biased".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
            expect_tma: 0,
            expect_pdl: false,
            expect_aliases: Vec::new(),
            // The carries' summary, the join, the walk back and the reduction of B's and C's partials, through
            // the maps, the states, the checkpoints and the partials.
            expect_bindings: vec![
                Operand(1),
                Operand(2),
                Operand(4),
                Operand(7),
                Operand(8),
                Operand(9),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(10),
                Res(6),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Operand(0),
                Operand(1),
                Operand(2),
                Operand(3),
                Operand(4),
                Operand(5),
                Operand(7),
                Operand(6),
                Operand(8),
                Operand(9),
                Res(0),
                Res(1),
                Res(2),
                Res(5),
                Res(7),
                KernelArgBinding::Scratch { index: 1, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 2, byte_offset: 0 },
                KernelArgBinding::Scratch { index: 3, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
                Res(3),
                Res(4),
                KernelArgBinding::Scratch { index: 3, byte_offset: 0 },
                ScalarU32(2),
                ScalarU32(128),
                ScalarU32(256),
            ],
        },
    ];

    // The same cases at a wide TMA-store tile, whose result a TMA store writes.
    for (base, label, tm, tn) in [
        ("gemm_relu_sq_b300_tma", "gemm_relu_sq_b300_tma_store", 64, 64),
        ("gemm_bias_res_b300_tma", "gemm_bias_res_b300_tma_store", 64, 64),
        ("gemm_mxfp8_tiled_in_b300", "gemm_mxfp8_tiled_in_b300_tma_store", 128, 64),
    ] {
        let mut case = cases.iter().find(|case| case.label == base).unwrap().clone();
        case.label = label;
        case.expect_tma = 3;
        case.attrs.extend([
            ("requested_tile_m".into(), AttrValue::I64(tm)),
            ("requested_tile_n".into(), AttrValue::I64(tn)),
        ]);
        cases.push(case);
    }
    for label in ON_HOPPER_TOO {
        assert!(cases.iter().any(|case| case.label == label), "{label} names no case");
    }
    let shard: Vec<&CertCase> = cases
        .iter()
        .enumerate()
        .filter_map(|(idx, case)| (idx % total_parts == part_index).then_some(case))
        .collect();
    assert!(!shard.is_empty(), "empty xla cert partition {part_index}/{total_parts}");
    // Each core takes the next case in this partition, and Hopper's copy of one it certifies too.
    let next = AtomicUsize::new(0);
    let certify = || {
        let mut failures = Vec::new();
        while let Some(case) = shard.get(next.fetch_add(1, Ordering::Relaxed)).copied() {
            let sm = case.target.to_target_sm().expect("valid TargetSm");
            if !ptxas_supports_target(fp.version, sm) {
                failures.push(format!(
                    "{}: ptxas {} (v{}.{}.{}) does not support target {sm:?}",
                    case.label, ptxas.display(), fp.version.0, fp.version.1, fp.version.2,
                ));
            } else {
                certify_case(case, &ptxas, &scratch, &mut failures);
            }
            if ON_HOPPER_TOO.contains(&case.label) {
                let expect_tma = if case.label == "rec_chunk_bwd_dq_dh_b300" { 4 } else { case.expect_tma };
                let hopper = CertCase { target: h100, expect_tma, ..case.clone() };
                let h_sm = hopper.target.to_target_sm().expect("valid TargetSm");
                if !ptxas_supports_target(fp.version, h_sm) {
                    failures.push(format!(
                        "{}: ptxas {} (v{}.{}.{}) does not support target {h_sm:?}",
                        case.label, ptxas.display(), fp.version.0, fp.version.1, fp.version.2,
                    ));
                } else {
                    let mut found = Vec::new();
                    certify_case(&hopper, &ptxas, &scratch, &mut found);
                    failures.extend(found.into_iter().map(|why| format!("{why} (on sm_90a)")));
                }
            }
        }
        failures
    };
    let failures: Vec<String> = thread::scope(|scope| {
        let cores = thread::available_parallelism().expect("the cores");
        let running: Vec<_> = (0..cores.get().min(shard.len())).map(|_| scope.spawn(certify)).collect();
        running.into_iter().flat_map(|core| core.join().expect("a core's cases")).collect()
    });
    assert!(
        failures.is_empty(),
        "rime-xla C ABI ptxas certification part {}/{total_parts} failed ({} / {} cases):\n{}",
        part_index + 1,
        failures.len(),
        shard.len(),
        failures.join("\n")
    );
}
