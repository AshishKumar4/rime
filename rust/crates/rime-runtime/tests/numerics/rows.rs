//! Emulated/native GPU numerical tests for Row 20094 Stage 4 `rows` kernels:
//! - R1: `RowNormOperands` (mixed io dtypes, supplied `total`, forward/backward `epilogue_hook` + `cotangent_hook`)
//! - R2: `MixedSourcesOptions` (`backward`, `last_partial` `Partial(state, anchor)`, `emit_stream`, `shifted`)
//! - R3: `GatedReadSpec` (forward + interleaved `run_cols` backward with `other` and `parted` cotangent hook)

use std::sync::Arc;

use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeOptions, BlockQuantizeSpec, CollapsedHookOut, CollapsedHooks,
    GateActivation, GateForm, GatedReadHooks, GatedReadSpec, MhcCollapsedNormSpec, MhcCollapsedOptions,
    MixedSourcesKind, MixedSourcesOptions, MixedSourcesSpec, ResidualMode, RowMapOut, RowMapSpec,
    RowNormEpilogue, RowNormKind, RowNormOperands, RowNormSpec,
    emit_block_quantize_ptx_with_options, emit_gated_read_ptx_with_facts,
    emit_mhc_collapsed_norm_ptx_with_options, emit_mixed_sources_ptx_with_options,
    emit_row_map_ptx_with_facts, emit_row_norm_bwd_ptx_with_operands,
    emit_row_norm_fwd_ptx_with_operands,
};
use rime_runtime::cuda_core::{Context, DeviceAllocation, RawDeviceBuffer, sys};
use rime_runtime::{BufferDType, Gpu, Scalar, Stream, Tensor};

use crate::common::load;
use crate::{assert_near, device, upload, values};

fn upload_f32(gpu: &Gpu, stream: &mut Stream, dims: &[u64], data: &[f32]) -> Tensor {
    gpu.from_host(stream, BufferDType::F32, dims, data).unwrap()
}

fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    f32::from_bits(rounded & 0xffff_0000)
}

fn synth(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i * 73 + seed * 37) % 199) as f32 / 99.5 - 1.0;
            x * scale
        })
        .collect()
}

#[test]
fn row_norm_mixed_dtypes_total_and_epilogue_match_truth() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let rows = 4usize;
    let cols = 64usize;
    let eps = 1e-5_f32;

    let x_host: Vec<f32> = synth(rows * cols, 1, 1.5).into_iter().map(bf16_round).collect();
    let w_host: Vec<f32> = synth(cols, 2, 0.4); // F32 weights (mixed with BF16 rows)
    let dy_host: Vec<f32> = synth(rows * cols, 3, 0.8).into_iter().map(bf16_round).collect();
    let res_host: Vec<f32> = synth(rows * cols, 4, 0.5).into_iter().map(bf16_round).collect();

    let x_dev = upload(&gpu, &mut stream, &[rows as u64, cols as u64], &x_host);
    let w_dev = upload_f32(&gpu, &mut stream, &[cols as u64], &w_host);
    let dy_dev = upload(&gpu, &mut stream, &[rows as u64, cols as u64], &dy_host);
    let res_dev = upload(&gpu, &mut stream, &[rows as u64, cols as u64], &res_host);

    let spec = RowNormSpec {
        target_sm: target,
        kind: RowNormKind::RmsNorm,
        io_dtype: ReductionIoDType::Bf16,
        residual: ResidualMode::None,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: true,
        has_bias: false,
        weight_offset: true,
        after_cast: false,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        inject_group_size: 1,
        has_stream_cotangent: false,
        accurate: true,
        uses_pdl: false,
        threads_per_block: 64,
        row_width_hint: cols as u32,
    };

    // 1. Mixed BF16 rows + F32 offset weight forward & supplied-total parity.
    let mixed_ops = RowNormOperands {
        weight_dtype: Some(ReductionIoDType::F32),
        ..Default::default()
    };
    let k_fwd = load(&gpu, &emit_row_norm_fwd_ptx_with_operands(spec, mixed_ops, facts).unwrap());
    let y_out = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    let msq_out = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64]).unwrap();
    stream
        .run(k_fwd.launch(&[&x_dev, &w_dev], &[&y_out, &msq_out], &[Scalar::F32(eps)]).unwrap())
        .unwrap();

    let totals: Vec<f32> = (0..rows)
        .map(|r| x_host[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum::<f32>())
        .collect();
    let tot_dev = upload_f32(&gpu, &mut stream, &[rows as u64], &totals);
    let total_ops = RowNormOperands { has_total: true, ..mixed_ops };
    let k_tot = load(&gpu, &emit_row_norm_fwd_ptx_with_operands(spec, total_ops, facts).unwrap());
    let y_tot = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    let msq_tot = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64]).unwrap();
    stream
        .run(
            k_tot
                .launch(&[&x_dev, &w_dev, &tot_dev], &[&y_tot, &msq_tot], &[Scalar::F32(eps)])
                .unwrap(),
        )
        .unwrap();

    let mut want_y = vec![0.0f64; rows * cols];
    let mut want_msq = vec![0.0f64; rows];
    for r in 0..rows {
        let sq: f64 = x_host[r * cols..(r + 1) * cols]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let msq = sq / (cols as f64) + f64::from(eps);
        want_msq[r] = msq;
        let inv = msq.sqrt().recip();
        for c in 0..cols {
            let w_eff = f64::from(w_host[c]) + 1.0;
            want_y[r * cols + c] = f64::from(x_host[r * cols + c]) * inv * w_eff;
        }
    }
    assert_near("mixed rmsnorm y", &values(&mut stream, &y_out), &want_y, 1e-2);
    assert_near("mixed rmsnorm msq", &values(&mut stream, &msq_out), &want_msq, 1e-5);
    assert_eq!(values(&mut stream, &y_out), values(&mut stream, &y_tot));
    assert_near("supplied-total msq", &values(&mut stream, &msq_tot), &want_msq, 1e-5);

    // 2. Forward activation epilogue (`silu`) + backward epilogue derivative + cotangent hook (`+ res`).
    // silu'(y) = sig(y) * (1 + y * (1 - sig(y)))
    let fwd_ep = {
        let mut b = Builder::new(1);
        let y = b.lane(0).unwrap();
        let o = b.unary(Unary::Silu, y).unwrap();
        b.output(o, HookDtype::F32).unwrap();
        b.finish().unwrap()
    };
    let bwd_ep = {
        let mut b = Builder::new(1);
        let y = b.lane(0).unwrap();
        let s = b.unary(Unary::Sigmoid, y).unwrap();
        let one = b.constant(1.0).unwrap();
        let oms = b.binary(Binary::Sub, one, s).unwrap();
        let y_oms = b.binary(Binary::Mul, y, oms).unwrap();
        let fac = b.binary(Binary::Add, one, y_oms).unwrap();
        let slope = b.binary(Binary::Mul, s, fac).unwrap();
        b.output(slope, HookDtype::F32).unwrap();
        b.finish().unwrap()
    };
    let bwd_cot = {
        let mut b = Builder::new(1);
        let dx = b.lane(0).unwrap();
        let side = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::EACH }).unwrap();
        let sum = b.binary(Binary::Add, dx, side).unwrap();
        b.output(sum, HookDtype::Bf16).unwrap();
        b.finish().unwrap()
    };

    let k_ep_fwd = load(
        &gpu,
        &emit_row_norm_fwd_ptx_with_operands(
            spec,
            RowNormOperands { epilogue_hook: Some(&fwd_ep), ..mixed_ops },
            facts,
        )
        .unwrap(),
    );
    let y_ep = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    let msq_ep = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64]).unwrap();
    stream
        .run(k_ep_fwd.launch(&[&x_dev, &w_dev], &[&y_ep, &msq_ep], &[Scalar::F32(eps)]).unwrap())
        .unwrap();

    let k_ep_bwd = load(
        &gpu,
        &emit_row_norm_bwd_ptx_with_operands(
            spec,
            RowNormOperands {
                epilogue_hook: Some(&bwd_ep),
                cotangent_hook: Some(&bwd_cot),
                ..mixed_ops
            },
            facts,
        )
        .unwrap(),
    );
    let dx_out = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    let dw_part = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    let hook_out = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    stream
        .run(
            k_ep_bwd
                .launch(
                    &[&x_dev, &dy_dev, &msq_ep, &w_dev, &res_dev],
                    &[&dx_out, &dw_part, &hook_out],
                    &[],
                )
                .unwrap(),
        )
        .unwrap();

    let mut want_y_ep = vec![0.0f64; rows * cols];
    let mut want_dx = vec![0.0f64; rows * cols];
    let mut want_hook = vec![0.0f64; rows * cols];
    let mut want_dw = vec![0.0f64; cols];
    for r in 0..rows {
        let inv = want_msq[r].sqrt().recip();
        let mut dot_m_xhat = 0.0f64;
        let mut dy_pre = vec![0.0f64; cols];
        for c in 0..cols {
            let ypre = want_y[r * cols + c];
            let s = 1.0 / (1.0 + (-ypre).exp());
            want_y_ep[r * cols + c] = ypre * s;
            let slope = s * (1.0 + ypre * (1.0 - s));
            let dyp = f64::from(dy_host[r * cols + c]) * slope;
            dy_pre[c] = dyp;
            let w_eff = f64::from(w_host[c]) + 1.0;
            let xhat = f64::from(x_host[r * cols + c]) * inv;
            dot_m_xhat += dyp * w_eff * xhat;
            want_dw[c] += dyp * xhat;
        }
        let corr = -0.5 * dot_m_xhat / (want_msq[r] * cols as f64);
        for c in 0..cols {
            let w_eff = f64::from(w_host[c]) + 1.0;
            let dx = dy_pre[c] * w_eff * inv + 2.0 * f64::from(x_host[r * cols + c]) * corr;
            want_dx[r * cols + c] = dx;
            want_hook[r * cols + c] = dx + f64::from(res_host[r * cols + c]);
        }
    }
    let got_dw_part = values(&mut stream, &dw_part);
    let mut got_dw = vec![0.0f32; cols];
    for r in 0..rows {
        for c in 0..cols {
            got_dw[c] += got_dw_part[r * cols + c];
        }
    }
    assert_near("epilogue fwd y", &values(&mut stream, &y_ep), &want_y_ep, 1.5e-2);
    assert_near("epilogue bwd dx", &values(&mut stream, &dx_out), &want_dx, 2e-2);
    assert_near("epilogue bwd hook_out", &values(&mut stream, &hook_out), &want_hook, 2e-2);
    assert_near("epilogue bwd dw", &got_dw, &want_dw, 2e-2);

    // 3. R1.1: inverse_rounded backward with F32 x and BF16 dy rounds both direct and correction
    //    terms to `out_dtype` (BF16) before joining (Dew norm_swiglu.py:821-824,868).
    let ir_cols = 64usize;
    let ir_x: Vec<f32> = (0..ir_cols).map(|c| if c % 2 == 0 { 1.0 + 1.0 / 256.0 } else { 1.0 - 1.0 / 256.0 }).collect();
    let ir_dy: Vec<f32> = (0..ir_cols).map(|c| bf16_round(if c == 0 { 1.5 } else { 0.5 })).collect();
    let ir_sq: f32 = ir_x.iter().map(|&v| v * v).sum();
    let ir_msq = ir_sq / ir_cols as f32 + eps;
    let ir_inv = ir_msq.sqrt().recip();
    let ir_mult = bf16_round(ir_inv);
    let ir_red: f32 = ir_x.iter().zip(&ir_dy).map(|(&x, &dy)| bf16_round(dy * x)).sum();
    let ir_corr = bf16_round(ir_red) * (-0.5 * (ir_inv / ir_msq)) / (ir_cols as f32);
    let want_ir_dx: Vec<f32> = ir_x
        .iter()
        .zip(&ir_dy)
        .map(|(&x, &dy)| bf16_round(dy * ir_mult) + bf16_round((2.0 * x) * ir_corr))
        .collect();
    let ir_spec = RowNormSpec {
        io_dtype: ReductionIoDType::F32,
        has_weight: false,
        weight_offset: false,
        inverse_rounded: true,
        row_width_hint: ir_cols as u32,
        ..spec
    };
    let ir_ops = RowNormOperands {
        out_dtype: Some(ReductionIoDType::Bf16),
        ..Default::default()
    };
    let k_ir_bwd = load(&gpu, &emit_row_norm_bwd_ptx_with_operands(ir_spec, ir_ops, facts).unwrap());
    let d_ir_x = upload_f32(&gpu, &mut stream, &[1, ir_cols as u64], &ir_x);
    let d_ir_dy = upload(&gpu, &mut stream, &[1, ir_cols as u64], &ir_dy);
    let d_ir_msq = upload_f32(&gpu, &mut stream, &[1], &[ir_msq]);
    let r_ir_dx = gpu.zeros(&mut stream, BufferDType::F32, &[1, ir_cols as u64]).unwrap();
    stream
        .run(k_ir_bwd.launch(&[&d_ir_x, &d_ir_dy, &d_ir_msq], &[&r_ir_dx], &[]).unwrap())
        .unwrap();
    let got_ir_dx = values(&mut stream, &r_ir_dx);
    for (c, (&got, &want)) in got_ir_dx.iter().zip(&want_ir_dx).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5,
            "R1.1 inverse_rounded F32-x/BF16-dy mismatch at c={c}: got={got} want={want}"
        );
    }

    // 4. R1.2: unweighted `after_cast` + `silu` epilogue must NOT round `x * mult` before epilogue
    //    (Dew norm_swiglu.py:725-733,791-796). At `x[0] = 0.5625, x[1..] = 0.25`, `x[0]*inv = 2.18165`
    //    gives `bf16(silu(2.18165)) = 1.9609375`, whereas premature rounding `bf16(2.18165) = 2.1875`
    //    would give `bf16(silu(2.1875)) = 1.96875`.
    let uw_cols = 64usize;
    let uw_x: Vec<f32> = (0..uw_cols).map(|c| if c == 0 { 0.5625 } else { 0.25 }).collect();
    let uw_dy = vec![1.0f32; uw_cols];
    let uw_spec = RowNormSpec {
        io_dtype: ReductionIoDType::F32,
        has_weight: false,
        weight_offset: false,
        after_cast: true,
        row_width_hint: uw_cols as u32,
        ..spec
    };
    let uw_fwd_ops = RowNormOperands {
        out_dtype: Some(ReductionIoDType::F32),
        epilogue_hook: Some(&fwd_ep),
        ..Default::default()
    };
    let uw_bwd_ops = RowNormOperands {
        out_dtype: Some(ReductionIoDType::F32),
        epilogue_hook: Some(&bwd_ep),
        ..Default::default()
    };
    let uw_fwd_bf16_ops = RowNormOperands {
        out_dtype: Some(ReductionIoDType::Bf16),
        epilogue_hook: Some(&fwd_ep),
        ..Default::default()
    };
    let uw_bwd_bf16_ops = RowNormOperands {
        out_dtype: Some(ReductionIoDType::Bf16),
        epilogue_hook: Some(&bwd_ep),
        ..Default::default()
    };
    let d_uw_x = upload_f32(&gpu, &mut stream, &[1, uw_cols as u64], &uw_x);
    let d_uw_dy_f32 = upload_f32(&gpu, &mut stream, &[1, uw_cols as u64], &uw_dy);
    let d_uw_dy_bf16 = upload(&gpu, &mut stream, &[1, uw_cols as u64], &uw_dy);
    let k_uw_f32 = load(&gpu, &emit_row_norm_fwd_ptx_with_operands(uw_spec, uw_fwd_ops, facts).unwrap());
    let k_uw_bf16 = load(&gpu, &emit_row_norm_fwd_ptx_with_operands(uw_spec, uw_fwd_bf16_ops, facts).unwrap());
    let y_uw_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[1, uw_cols as u64]).unwrap();
    let m_uw_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[1]).unwrap();
    let y_uw_bf16 = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, uw_cols as u64]).unwrap();
    let m_uw_bf16 = gpu.zeros(&mut stream, BufferDType::F32, &[1]).unwrap();
    stream.run(k_uw_f32.launch(&[&d_uw_x], &[&y_uw_f32, &m_uw_f32], &[Scalar::F32(eps)]).unwrap()).unwrap();
    stream.run(k_uw_bf16.launch(&[&d_uw_x], &[&y_uw_bf16, &m_uw_bf16], &[Scalar::F32(eps)]).unwrap()).unwrap();
    let got_y_uw_f32 = values(&mut stream, &y_uw_f32);
    let got_y_uw_bf16 = values(&mut stream, &y_uw_bf16);
    assert_eq!(
        got_y_uw_bf16[0], 1.9609375,
        "R1.2 unweighted after_cast epilogue fwd rounded x*mult before silu (got {})",
        got_y_uw_bf16[0]
    );
    for (c, (&yf, &yb)) in got_y_uw_f32.iter().zip(&got_y_uw_bf16).enumerate() {
        assert_eq!(
            yb,
            bf16_round(yf),
            "R1.2 unweighted after_cast epilogue fwd diverged at c={c}: f32={yf} bf16={yb}"
        );
    }
    let k_uw_bwd_f32 = load(&gpu, &emit_row_norm_bwd_ptx_with_operands(uw_spec, uw_bwd_ops, facts).unwrap());
    let k_uw_bwd_bf16 = load(&gpu, &emit_row_norm_bwd_ptx_with_operands(uw_spec, uw_bwd_bf16_ops, facts).unwrap());
    let dx_uw_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[1, uw_cols as u64]).unwrap();
    let dx_uw_bf16 = gpu.zeros(&mut stream, BufferDType::F32, &[1, uw_cols as u64]).unwrap();
    stream.run(k_uw_bwd_f32.launch(&[&d_uw_x, &d_uw_dy_f32, &m_uw_f32], &[&dx_uw_f32], &[]).unwrap()).unwrap();
    stream.run(k_uw_bwd_bf16.launch(&[&d_uw_x, &d_uw_dy_bf16, &m_uw_bf16], &[&dx_uw_bf16], &[]).unwrap()).unwrap();
    let got_uw_f32 = values(&mut stream, &dx_uw_f32);
    let got_uw_bf16 = values(&mut stream, &dx_uw_bf16);
    for (c, (&a, &b)) in got_uw_f32.iter().zip(&got_uw_bf16).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "R1.2 unweighted after_cast epilogue bwd diverged at c={c}: f32_out={a} bf16_out={b}"
        );
    }

    // 5. R1.3: F32 x+output (both 16B-aligned, `cols=64`) with BF16 branch (`can_vec_p1=false,
    //    can_vec_p2=true`) and `Streaming` tier (`stage_cap=0`) paired with a +4B-offset `stream`
    //    buffer: without checking `%rd_stream_row` in `can_vec_p2`, Pass 2 would misalign-fault.
    struct ShiftedAlloc {
        memory: RawDeviceBuffer,
        offset: usize,
        bytes: usize,
    }
    // SAFETY: `memory` stays alive for the lifetime of `ShiftedAlloc` and `offset + bytes <= memory.len_bytes()`.
    unsafe impl DeviceAllocation for ShiftedAlloc {
        fn device_ptr(&self) -> sys::CUdeviceptr {
            self.memory.cu_deviceptr() + self.offset as u64
        }
        fn len_bytes(&self) -> usize {
            self.bytes
        }
        fn context(&self) -> Arc<Context> {
            self.memory.context().clone()
        }
    }
    let st_rows = 2usize;
    let st_cols = 64usize;
    let st_x = synth(st_rows * st_cols, 7, 1.0);
    let st_br: Vec<f32> = synth(st_rows * st_cols, 8, 0.5).into_iter().map(bf16_round).collect();
    let st_spec = RowNormSpec {
        io_dtype: ReductionIoDType::F32,
        residual: ResidualMode::Add,
        has_weight: false,
        weight_offset: false,
        row_width_hint: 65536, // forces Streaming tier (stage_cap=0) so Pass 2 reads `%rd_stream_row`
        ..spec
    };
    let st_ops = RowNormOperands {
        branch_dtype: Some(ReductionIoDType::Bf16),
        ..Default::default()
    };
    let k_st = load(&gpu, &emit_row_norm_fwd_ptx_with_operands(st_spec, st_ops, facts).unwrap());
    let d_st_x = upload_f32(&gpu, &mut stream, &[st_rows as u64, st_cols as u64], &st_x);
    let d_st_br = upload(&gpu, &mut stream, &[st_rows as u64, st_cols as u64], &st_br);
    let y_st = gpu.zeros(&mut stream, BufferDType::F32, &[st_rows as u64, st_cols as u64]).unwrap();
    let s_backing = gpu.zeros(&mut stream, BufferDType::F32, &[(st_rows * st_cols + 1) as u64]).unwrap();
    let s_bytes = st_rows * st_cols * 4;
    let s_storage = RawDeviceBuffer::foreign(
        Arc::new(ShiftedAlloc {
            memory: s_backing.storage().clone(),
            offset: 4,
            bytes: s_bytes,
        }),
        s_bytes,
    );
    // SAFETY: `s_storage` owns a live 4B-aligned sub-slice of zeroed `s_backing` unused elsewhere.
    let s_st = unsafe { Tensor::from_storage(BufferDType::F32, &[st_rows as u64, st_cols as u64], s_storage) }.unwrap();
    assert_eq!(d_st_x.storage().cu_deviceptr() % 16, 0);
    assert_eq!(y_st.storage().cu_deviceptr() % 16, 0);
    assert_eq!(s_st.storage().cu_deviceptr() % 16, 4);
    let m_st = gpu.zeros(&mut stream, BufferDType::F32, &[st_rows as u64]).unwrap();
    stream
        .run(k_st.launch(&[&d_st_x, &d_st_br], &[&y_st, &s_st, &m_st], &[Scalar::F32(eps)]).unwrap())
        .unwrap();
    let want_s_st: Vec<f64> = st_x.iter().zip(&st_br).map(|(&a, &b)| f64::from(a + b)).collect();
    let mut want_y_st = vec![0.0f64; st_rows * st_cols];
    for r in 0..st_rows {
        let sq: f64 = want_s_st[r * st_cols..(r + 1) * st_cols].iter().map(|&v| v * v).sum();
        let inv = (sq / st_cols as f64 + f64::from(eps)).sqrt().recip();
        for c in 0..st_cols {
            want_y_st[r * st_cols + c] = want_s_st[r * st_cols + c] * inv;
        }
    }
    assert_near("R1.3 unaligned F32+BF16 stream", &values(&mut stream, &s_st), &want_s_st, 1e-5);
    assert_near("R1.3 unaligned F32+BF16 y", &values(&mut stream, &y_st), &want_y_st, 1e-5);
}

#[test]
fn mixed_sources_partial_stream_and_backward_match_truth() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let rows = 3usize;
    let cols = 64usize;
    let n = 4usize;
    let exp_n = n - 1;
    let eps = 1e-5_f32;

    let src_host = synth(rows * exp_n * cols, 11, 1.2);
    let q_host = synth(rows * cols, 12, 0.7);
    let starts_host = vec![0.25_f32, -0.15, 0.4, 0.5];
    let bias_host = synth(rows * n * cols, 13, 0.3);
    let known_host = synth(rows * n, 14, 0.4);
    let valid_host = vec![1.0_f32, 0.0, 1.0, 1.0];
    let state_host = synth(rows * cols, 15, 1.1);
    let anch_host = synth(rows * cols, 16, 0.9);
    let dout_host = synth(rows * cols, 17, 0.6);
    let dstr_host = synth(rows * cols, 18, 0.5);

    let spec = MixedSourcesSpec {
        target_sm: target,
        io_dtype: ReductionIoDType::F32,
        kind: MixedSourcesKind::Anchored,
        sources: n as u32,
        scaled: true,
        has_known: true,
        has_valid: true,
        shifted: true,
        accurate: true,
        uses_pdl: false,
        threads_per_block: 64,
        row_width_hint: cols as u32,
    };
    let fwd_opts = MixedSourcesOptions {
        backward: false,
        last_partial: true,
        emit_stream: true,
        ..Default::default()
    };
    let bwd_opts = MixedSourcesOptions {
        backward: true,
        last_partial: true,
        emit_stream: true,
        ..Default::default()
    };

    let d_src = upload_f32(&gpu, &mut stream, &[rows as u64, (exp_n * cols) as u64], &src_host);
    let d_q = upload_f32(&gpu, &mut stream, &[rows as u64, cols as u64], &q_host);
    let d_st = upload_f32(&gpu, &mut stream, &[n as u64], &starts_host);
    let d_bias = upload_f32(&gpu, &mut stream, &[rows as u64, (n * cols) as u64], &bias_host);
    let d_kn = upload_f32(&gpu, &mut stream, &[rows as u64, n as u64], &known_host);
    let d_val = upload_f32(&gpu, &mut stream, &[n as u64], &valid_host);
    let d_state = upload_f32(&gpu, &mut stream, &[rows as u64, cols as u64], &state_host);
    let d_anch = upload_f32(&gpu, &mut stream, &[rows as u64, cols as u64], &anch_host);
    let d_dout = upload_f32(&gpu, &mut stream, &[rows as u64, cols as u64], &dout_host);
    let d_dstr = upload_f32(&gpu, &mut stream, &[rows as u64, cols as u64], &dstr_host);

    let k_fwd = load(&gpu, &emit_mixed_sources_ptx_with_options(spec, fwd_opts, facts).unwrap());
    let out_t = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    let str_t = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    stream
        .run(
            k_fwd
                .launch(
                    &[&d_src, &d_q, &d_st, &d_bias, &d_kn, &d_val, &d_state, &d_anch],
                    &[&out_t, &str_t],
                    &[Scalar::F32(eps)],
                )
                .unwrap(),
        )
        .unwrap();

    let k_bwd = load(&gpu, &emit_mixed_sources_ptx_with_options(spec, bwd_opts, facts).unwrap());
    let r_dsrc = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, (exp_n * cols) as u64]).unwrap();
    let r_dq = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    let r_dst = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, n as u64]).unwrap();
    let r_dbias = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, (n * cols) as u64]).unwrap();
    let r_dkn = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, n as u64]).unwrap();
    let r_dstate = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    let r_danch = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    stream
        .run(
            k_bwd
                .launch(
                    &[&d_src, &d_q, &d_st, &d_bias, &d_kn, &d_val, &d_state, &d_anch, &d_dout, &d_dstr],
                    &[&r_dsrc, &r_dq, &r_dst, &r_dbias, &r_dkn, &r_dstate, &r_danch],
                    &[Scalar::F32(eps)],
                )
                .unwrap(),
        )
        .unwrap();

    // Pure FP64 forward evaluation helper for both forward truth and central finite-difference VJP check.
    let eval_fwd = |src: &[f64], q: &[f64], st: &[f64], bias: &[f64], kn: &[f64], state: &[f64], anch: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let mut out = vec![0.0f64; rows * cols];
        let mut sout = vec![0.0f64; rows * cols];
        let fac = (cols as f64).sqrt().recip();
        for r in 0..rows {
            let mut v = vec![vec![0.0f64; cols]; n];
            for s in 0..exp_n {
                for c in 0..cols {
                    v[s][c] = src[(r * exp_n + s) * cols + c];
                }
            }
            for c in 0..cols {
                v[n - 1][c] = state[r * cols + c] - anch[r * cols + c];
            }
            let mut scores = vec![f64::NEG_INFINITY; n];
            let mut vcnt = 0.0f64;
            for s in 0..n {
                if valid_host[s] > 0.0 {
                    vcnt += 1.0;
                    let sq: f64 = v[s].iter().map(|&x| x * x).sum();
                    let inv = (sq / cols as f64 + f64::from(eps)).sqrt().recip();
                    let dot: f64 = (0..cols).map(|c| v[s][c] * q[r * cols + c]).sum();
                    scores[s] = dot * inv * fac + kn[r * n + s];
                }
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&sc| (sc - mx).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let shares: Vec<f64> = exps.iter().map(|&e| e * vcnt / sum_e).collect();
            for c in 0..cols {
                let mut dep = 0.0f64;
                let mut str_v = 0.0f64;
                for s in 0..n {
                    let b = bias[(r * n + s) * cols + c];
                    dep += (shares[s] * (st[s] + b) - st[s]) * v[s][c];
                    str_v += st[s] * v[s][c];
                }
                out[r * cols + c] = state[r * cols + c] + dep;
                sout[r * cols + c] = str_v;
            }
        }
        (out, sout)
    };

    let f64_vec = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
    let (src64, q64, st64, bias64, kn64, state64, anch64) = (
        f64_vec(&src_host),
        f64_vec(&q_host),
        f64_vec(&starts_host),
        f64_vec(&bias_host),
        f64_vec(&known_host),
        f64_vec(&state_host),
        f64_vec(&anch_host),
    );
    let (want_out, want_str) = eval_fwd(&src64, &q64, &st64, &bias64, &kn64, &state64, &anch64);
    assert_near("mixed_sources fwd out", &values(&mut stream, &out_t), &want_out, 1e-4);
    assert_near("mixed_sources fwd stream", &values(&mut stream, &str_t), &want_str, 1e-4);

    // Directional finite-difference VJP proof across ALL 7 differentiable inputs simultaneously!
    let loss_at = |d_src: &[f64], d_q: &[f64], d_st: &[f64], d_bias: &[f64], d_kn: &[f64], d_state: &[f64], d_anch: &[f64], h: f64| -> f64 {
        let step = |a: &[f64], d: &[f64]| -> Vec<f64> { a.iter().zip(d).map(|(&x, &dx)| x + h * dx).collect() };
        let (o, s) = eval_fwd(
            &step(&src64, d_src),
            &step(&q64, d_q),
            &step(&st64, d_st),
            &step(&bias64, d_bias),
            &step(&kn64, d_kn),
            &step(&state64, d_state),
            &step(&anch64, d_anch),
        );
        o.iter().zip(&dout_host).map(|(&x, &g)| x * f64::from(g)).sum::<f64>()
            + s.iter().zip(&dstr_host).map(|(&x, &g)| x * f64::from(g)).sum::<f64>()
    };
    let (p_src, p_q, p_st, p_bias, p_kn, p_state, p_anch) = (
        f64_vec(&synth(src_host.len(), 21, 1.0)),
        f64_vec(&synth(q_host.len(), 22, 1.0)),
        f64_vec(&synth(starts_host.len(), 23, 1.0)),
        f64_vec(&synth(bias_host.len(), 24, 1.0)),
        f64_vec(&synth(known_host.len(), 25, 1.0)),
        f64_vec(&synth(state_host.len(), 26, 1.0)),
        f64_vec(&synth(anch_host.len(), 27, 1.0)),
    );
    let h = 1e-6;
    let fd_vjp = (loss_at(&p_src, &p_q, &p_st, &p_bias, &p_kn, &p_state, &p_anch, h)
        - loss_at(&p_src, &p_q, &p_st, &p_bias, &p_kn, &p_state, &p_anch, -h))
        / (2.0 * h);

    let g_src = values(&mut stream, &r_dsrc);
    let g_q = values(&mut stream, &r_dq);
    let g_st_rows = values(&mut stream, &r_dst);
    let mut g_st = vec![0.0f64; n];
    for r in 0..rows {
        for s in 0..n {
            g_st[s] += f64::from(g_st_rows[r * n + s]);
        }
    }
    let g_bias = values(&mut stream, &r_dbias);
    let g_kn = values(&mut stream, &r_dkn);
    let g_state = values(&mut stream, &r_dstate);
    let g_anch = values(&mut stream, &r_danch);
    let dot = |g: &[f32], p: &[f64]| -> f64 { g.iter().zip(p).map(|(&x, &y)| f64::from(x) * y).sum() };
    let got_vjp = dot(&g_src, &p_src)
        + dot(&g_q, &p_q)
        + g_st.iter().zip(&p_st).map(|(&x, &y)| x * y).sum::<f64>()
        + dot(&g_bias, &p_bias)
        + dot(&g_kn, &p_kn)
        + dot(&g_state, &p_state)
        + dot(&g_anch, &p_anch);
    let rel_err = (got_vjp - fd_vjp).abs() / fd_vjp.abs().max(1.0);
    assert!(
        rel_err < 2e-4,
        "mixed_sources backward VJP mismatch: got={got_vjp} fd={fd_vjp} rel={rel_err}"
    );

    // R2.1: Shifted BF16 single-partial (`sources=1, last_partial=true, shifted=true, emit_stream=true`)
    // casts BOTH `out`/`d_out` and `stream_out`/`d_stream` to BF16 (Dew mixed_sources.py:662,1021).
    let sp_rows = 2usize;
    let sp_cols = 64usize;
    let sp_q = synth(sp_rows * sp_cols, 41, 0.5);
    let sp_starts = vec![0.75_f32];
    let sp_state: Vec<f32> = synth(sp_rows * sp_cols, 42, 1.1).into_iter().map(bf16_round).collect();
    let sp_anch: Vec<f32> = synth(sp_rows * sp_cols, 43, 0.7).into_iter().map(bf16_round).collect();
    let sp_dout: Vec<f32> = synth(sp_rows * sp_cols, 44, 0.6).into_iter().map(bf16_round).collect();
    let sp_dstr: Vec<f32> = synth(sp_rows * sp_cols, 45, 0.4).into_iter().map(bf16_round).collect();
    let sp_spec = MixedSourcesSpec {
        target_sm: target,
        io_dtype: ReductionIoDType::Bf16,
        kind: MixedSourcesKind::Mixture,
        sources: 1,
        scaled: true,
        has_known: false,
        has_valid: false,
        shifted: true,
        accurate: true,
        uses_pdl: false,
        threads_per_block: 64,
        row_width_hint: sp_cols as u32,
    };
    let d_sp_q = upload_f32(&gpu, &mut stream, &[sp_rows as u64, sp_cols as u64], &sp_q);
    let d_sp_st = upload_f32(&gpu, &mut stream, &[1], &sp_starts);
    let d_sp_state = upload(&gpu, &mut stream, &[sp_rows as u64, sp_cols as u64], &sp_state);
    let d_sp_anch = upload(&gpu, &mut stream, &[sp_rows as u64, sp_cols as u64], &sp_anch);
    let d_sp_dout = upload(&gpu, &mut stream, &[sp_rows as u64, sp_cols as u64], &sp_dout);
    let d_sp_dstr = upload(&gpu, &mut stream, &[sp_rows as u64, sp_cols as u64], &sp_dstr);
    let k_sp_fwd = load(&gpu, &emit_mixed_sources_ptx_with_options(sp_spec, fwd_opts, facts).unwrap());
    let sp_out = gpu.zeros(&mut stream, BufferDType::Bf16, &[sp_rows as u64, sp_cols as u64]).unwrap();
    let sp_str = gpu.zeros(&mut stream, BufferDType::Bf16, &[sp_rows as u64, sp_cols as u64]).unwrap();
    stream
        .run(
            k_sp_fwd
                .launch(&[&d_sp_q, &d_sp_st, &d_sp_state, &d_sp_anch], &[&sp_out, &sp_str], &[Scalar::F32(eps)])
                .unwrap(),
        )
        .unwrap();
    let want_sp_out: Vec<f64> = (0..sp_rows * sp_cols)
        .map(|i| {
            let v = bf16_round(sp_state[i] - sp_anch[i]);
            f64::from(bf16_round(sp_state[i] + (1.0 - sp_starts[0]) * v))
        })
        .collect();
    let want_sp_str: Vec<f64> = (0..sp_rows * sp_cols)
        .map(|i| f64::from(bf16_round(sp_starts[0] * bf16_round(sp_state[i] - sp_anch[i]))))
        .collect();
    assert_near("R2.1 single-partial bf16 out", &values(&mut stream, &sp_out), &want_sp_out, 1e-5);
    assert_near("R2.1 single-partial bf16 stream", &values(&mut stream, &sp_str), &want_sp_str, 1e-5);

    let k_sp_bwd = load(&gpu, &emit_mixed_sources_ptx_with_options(sp_spec, bwd_opts, facts).unwrap());
    let sp_dq = gpu.zeros(&mut stream, BufferDType::F32, &[sp_rows as u64, sp_cols as u64]).unwrap();
    let sp_dst = gpu.zeros(&mut stream, BufferDType::F32, &[sp_rows as u64, 1]).unwrap();
    let sp_dstate = gpu.zeros(&mut stream, BufferDType::Bf16, &[sp_rows as u64, sp_cols as u64]).unwrap();
    let sp_danch = gpu.zeros(&mut stream, BufferDType::Bf16, &[sp_rows as u64, sp_cols as u64]).unwrap();
    stream
        .run(
            k_sp_bwd
                .launch(
                    &[&d_sp_q, &d_sp_st, &d_sp_state, &d_sp_anch, &d_sp_dout, &d_sp_dstr],
                    &[&sp_dq, &sp_dst, &sp_dstate, &sp_danch],
                    &[Scalar::F32(eps)],
                )
                .unwrap(),
        )
        .unwrap();
    // Single-source softmax has share=1, d_score=0, so dv = dout*(1 - starts[0]) + dstr*starts[0],
    // d_state = dout + dv, d_anchor = -dv.
    let want_sp_dstate: Vec<f64> = (0..sp_rows * sp_cols)
        .map(|i| {
            let dv = sp_dout[i] * (1.0 - sp_starts[0]) + sp_dstr[i] * sp_starts[0];
            f64::from(bf16_round(sp_dout[i] + dv))
        })
        .collect();
    let want_sp_danch: Vec<f64> = (0..sp_rows * sp_cols)
        .map(|i| {
            let dv = sp_dout[i] * (1.0 - sp_starts[0]) + sp_dstr[i] * sp_starts[0];
            f64::from(bf16_round(-dv))
        })
        .collect();
    assert_near("R2.1 single-partial bf16 d_state", &values(&mut stream, &sp_dstate), &want_sp_dstate, 1e-2);
    assert_near("R2.1 single-partial bf16 d_anchor", &values(&mut stream, &sp_danch), &want_sp_danch, 1e-2);

    // R2.2: Fast anchored equal scores with 41 valid sources -> exact unit shares & zero departure
    // (Dew mixed_sources.py:992 `total == count` guard).
    let eq_n = 48usize;
    let eq_cols = 32usize;
    let eq_src = synth(eq_n * eq_cols, 46, 1.0);
    let eq_q = vec![0.0f32; eq_cols];
    let eq_starts: Vec<f32> = (0..eq_n).map(|s| if s < 41 { 0.25 } else { 0.0 }).collect();
    let eq_bias = vec![0.0f32; eq_n * eq_cols];
    let eq_valid: Vec<f32> = (0..eq_n).map(|s| if s < 41 { 1.0 } else { 0.0 }).collect();
    let eq_spec = MixedSourcesSpec {
        target_sm: target,
        io_dtype: ReductionIoDType::F32,
        kind: MixedSourcesKind::Anchored,
        sources: eq_n as u32,
        scaled: true,
        has_known: false,
        has_valid: true,
        shifted: false,
        accurate: false, // fast path: reciprocal rounding would break without `total == count`
        uses_pdl: false,
        threads_per_block: 64,
        row_width_hint: eq_cols as u32,
    };
    let k_eq = load(
        &gpu,
        &emit_mixed_sources_ptx_with_options(eq_spec, MixedSourcesOptions::default(), facts).unwrap(),
    );
    let d_eq_src = upload_f32(&gpu, &mut stream, &[1, (eq_n * eq_cols) as u64], &eq_src);
    let d_eq_q = upload_f32(&gpu, &mut stream, &[1, eq_cols as u64], &eq_q);
    let d_eq_st = upload_f32(&gpu, &mut stream, &[eq_n as u64], &eq_starts);
    let d_eq_bias = upload_f32(&gpu, &mut stream, &[1, (eq_n * eq_cols) as u64], &eq_bias);
    let d_eq_val = upload_f32(&gpu, &mut stream, &[eq_n as u64], &eq_valid);
    let eq_out = gpu.zeros(&mut stream, BufferDType::F32, &[1, eq_cols as u64]).unwrap();
    stream
        .run(
            k_eq.launch(&[&d_eq_src, &d_eq_q, &d_eq_st, &d_eq_bias, &d_eq_val], &[&eq_out], &[Scalar::F32(eps)])
                .unwrap(),
        )
        .unwrap();
    let got_eq = values(&mut stream, &eq_out);
    assert!(
        got_eq.iter().all(|&v| v == 0.0),
        "R2.2 fast anchored 41-valid equal scores must give exact 0 departure, got {got_eq:?}"
    );
}

#[test]
fn gated_read_interleaved_forward_and_reverse_match_truth() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let rows = 4usize;
    let ways = 4usize;
    let cols = 64usize;
    let run_cols = 16usize;

    let up_host: Vec<f32> = synth(rows * ways * cols, 31, 2.0).into_iter().map(bf16_round).collect();
    let st_host: Vec<f32> = synth(rows * ways * cols, 32, 1.5).into_iter().map(bf16_round).collect();
    let dr_host: Vec<f32> = synth(rows * cols, 33, 0.9).into_iter().map(bf16_round).collect();
    let oth_host: Vec<f32> = synth(rows * ways * cols, 34, 0.6).into_iter().map(bf16_round).collect();

    let d_up = upload(&gpu, &mut stream, &[rows as u64, (ways * cols) as u64], &up_host);
    let d_st = upload(&gpu, &mut stream, &[rows as u64, (ways * cols) as u64], &st_host);
    let d_dr = upload(&gpu, &mut stream, &[rows as u64, cols as u64], &dr_host);
    let d_oth = upload(&gpu, &mut stream, &[rows as u64, (ways * cols) as u64], &oth_host);

    let fwd_spec = GatedReadSpec {
        target_sm: target,
        io_dtype: ReductionIoDType::Bf16,
        up_dtype: ReductionIoDType::Bf16,
        out_dtype: ReductionIoDType::Bf16,
        ways: ways as u32,
        run_cols: run_cols as u32,
        backward: false,
        has_other: false,
        accurate: true,
        uses_pdl: false,
        threads_per_block: 64,
        row_width_hint: cols as u32,
    };
    let k_fwd = load(
        &gpu,
        &emit_gated_read_ptx_with_facts(fwd_spec, GatedReadHooks::default(), facts).unwrap(),
    );
    let out_t = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    stream.run(k_fwd.launch(&[&d_up, &d_st], &[&out_t], &[]).unwrap()).unwrap();

    let bwd_spec = GatedReadSpec {
        backward: true,
        has_other: true,
        ..fwd_spec
    };
    let k_bwd = load(
        &gpu,
        &emit_gated_read_ptx_with_facts(bwd_spec, GatedReadHooks::default(), facts).unwrap(),
    );
    let r_dup = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, (ways * cols) as u64]).unwrap();
    let r_dst = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, (ways * cols) as u64]).unwrap();
    stream
        .run(k_bwd.launch(&[&d_up, &d_st, &d_dr, &d_oth], &[&r_dup, &r_dst], &[]).unwrap())
        .unwrap();

    let hook = {
        let mut b = Builder::new(ways as u8);
        for s in 0..ways as u16 {
            let lane = b.lane(s as u8).unwrap();
            let side = b
                .side(
                    HookDtype::Bf16,
                    Index {
                        group: false,
                        row: Axis::EACH,
                        col: Axis::Part { at: s, count: ways as u16 },
                    },
                )
                .unwrap();
            let sum = b.binary(Binary::Add, lane, side).unwrap();
            b.output(sum, HookDtype::Bf16).unwrap();
        }
        b.finish().unwrap()
    };
    let outs = [CollapsedHookOut::Parted(HookDtype::Bf16)];
    let k_bwd_hk = load(
        &gpu,
        &emit_gated_read_ptx_with_facts(
            GatedReadSpec { has_other: false, ..bwd_spec },
            GatedReadHooks { streams_prologue: None, cotangent: Some((&hook, &outs)) },
            facts,
        )
        .unwrap(),
    );
    let r_dup2 = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, (ways * cols) as u64]).unwrap();
    let r_hk = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, (ways * cols) as u64]).unwrap();
    stream
        .run(
            k_bwd_hk
                .launch(&[&d_up, &d_st, &d_dr, &d_oth, &d_oth, &d_oth, &d_oth], &[&r_dup2, &r_hk], &[])
                .unwrap(),
        )
        .unwrap();

    let mut want_out = vec![0.0f64; rows * cols];
    let mut want_dup = vec![0.0f64; rows * ways * cols];
    let mut want_dst = vec![0.0f64; rows * ways * cols];
    let up_idx = |r: usize, s: usize, c: usize| -> usize {
        r * ways * cols + ((c / run_cols) * ways + s) * run_cols + (c % run_cols)
    };
    for r in 0..rows {
        for c in 0..cols {
            let mut sum = 0.0f64;
            let sc = f64::from(dr_host[r * cols + c]) / ways as f64;
            for s in 0..ways {
                let ui = up_idx(r, s, c);
                let si = (r * ways + s) * cols + c;
                let g = 1.0 / (1.0 + (-f64::from(up_host[ui])).exp());
                let gp = g * (1.0 - g);
                sum += g * f64::from(st_host[si]);
                want_dup[ui] = sc * f64::from(st_host[si]) * gp;
                want_dst[si] = sc * g + f64::from(oth_host[si]);
            }
            want_out[r * cols + c] = sum / ways as f64;
        }
    }
    assert_near("gated_read fwd out", &values(&mut stream, &out_t), &want_out, 1.5e-2);
    assert_near("gated_read bwd d_up", &values(&mut stream, &r_dup), &want_dup, 2e-2);
    assert_near("gated_read bwd d_streams", &values(&mut stream, &r_dst), &want_dst, 2e-2);
    assert_near("gated_read hooked d_up", &values(&mut stream, &r_dup2), &want_dup, 2e-2);
    assert_near("gated_read hooked d_streams", &values(&mut stream, &r_hk), &want_dst, 2e-2);

    // R3 contiguous (`run_cols=0`) vs interleaved (`run_cols=16`) exact Dew rounding contrast:
    // Dew `gated_read.py:156-162,183` rounds `logistic(up)` to `up.dtype` and `g * stream` to
    // `result_type(up, streams)` before summing (and differentiates those casts), whereas
    // interleaved `_arithmetic` (`:277-282`) intentionally computes in unrounded FP32.
    // Witness: BF16 ways=2, up=(1.0, 0.0), streams=(1.0, -1.4609375), d_read=18.0 (d_prod=9.0).
    let c_cols = 16usize;
    let mut c_up = vec![0.0f32; 2 * c_cols];
    let mut c_st = vec![0.0f32; 2 * c_cols];
    let mut il_up = vec![0.0f32; 2 * c_cols];
    for c in 0..c_cols {
        c_up[c] = 1.0;
        c_up[c_cols + c] = 0.0;
        c_st[c] = 1.0;
        c_st[c_cols + c] = -1.4609375;
        // Interleaved run_cols=16 with cols=16 has identical layout to contiguous!
        il_up[c] = 1.0;
        il_up[c_cols + c] = 0.0;
    }
    let c_dr = vec![18.0f32; c_cols];
    let d_c_up = upload(&gpu, &mut stream, &[1, (2 * c_cols) as u64], &c_up);
    let d_c_st = upload(&gpu, &mut stream, &[1, (2 * c_cols) as u64], &c_st);
    let d_c_dr = upload(&gpu, &mut stream, &[1, c_cols as u64], &c_dr);
    let d_il_up = upload(&gpu, &mut stream, &[1, (2 * c_cols) as u64], &il_up);

    let contig_fwd_spec = GatedReadSpec {
        ways: 2,
        run_cols: 0,
        backward: false,
        has_other: false,
        row_width_hint: c_cols as u32,
        ..fwd_spec
    };
    let contig_bwd_spec = GatedReadSpec { backward: true, ..contig_fwd_spec };
    let il_fwd_spec = GatedReadSpec { run_cols: c_cols as u32, ..contig_fwd_spec };
    let il_bwd_spec = GatedReadSpec { run_cols: c_cols as u32, ..contig_bwd_spec };

    let k_cf = load(&gpu, &emit_gated_read_ptx_with_facts(contig_fwd_spec, GatedReadHooks::default(), facts).unwrap());
    let k_cb = load(&gpu, &emit_gated_read_ptx_with_facts(contig_bwd_spec, GatedReadHooks::default(), facts).unwrap());
    let k_if = load(&gpu, &emit_gated_read_ptx_with_facts(il_fwd_spec, GatedReadHooks::default(), facts).unwrap());
    let k_ib = load(&gpu, &emit_gated_read_ptx_with_facts(il_bwd_spec, GatedReadHooks::default(), facts).unwrap());

    let c_out = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, c_cols as u64]).unwrap();
    let i_out = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, c_cols as u64]).unwrap();
    let c_dup = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, (2 * c_cols) as u64]).unwrap();
    let c_dst = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, (2 * c_cols) as u64]).unwrap();
    let i_dup = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, (2 * c_cols) as u64]).unwrap();
    let i_dst = gpu.zeros(&mut stream, BufferDType::Bf16, &[1, (2 * c_cols) as u64]).unwrap();
    stream.run(k_cf.launch(&[&d_c_up, &d_c_st], &[&c_out], &[]).unwrap()).unwrap();
    stream.run(k_if.launch(&[&d_il_up, &d_c_st], &[&i_out], &[]).unwrap()).unwrap();
    stream.run(k_cb.launch(&[&d_c_up, &d_c_st, &d_c_dr], &[&c_dup, &c_dst], &[]).unwrap()).unwrap();
    stream.run(k_ib.launch(&[&d_il_up, &d_c_st, &d_c_dr], &[&i_dup, &i_dst], &[]).unwrap()).unwrap();

    let got_c_out = values(&mut stream, &c_out);
    let got_i_out = values(&mut stream, &i_out);
    let got_c_dst = values(&mut stream, &c_dst);
    let got_i_dst = values(&mut stream, &i_dst);
    let got_c_dup = values(&mut stream, &c_dup);
    // Contiguous forward gives EXACT 0.0 (`bf16(sig(1)) = 0.73046875`, `0.5 * -1.4609375 = -0.73046875`).
    assert_eq!(got_c_out[0], 0.0, "contiguous gated_read forward must match Dew _tile exact 0.0");
    // Interleaved unrounded FP32 gives ~0.000295 (`bf16` = 0.00029563904).
    assert!(got_i_out[0] > 2e-4, "interleaved gated_read forward should remain unrounded FP32, got {}", got_i_out[0]);
    // Contiguous VJP uses rounded `g_r = 0.73046875`: `bf16(9.0 * 0.73046875) = bf16(6.57421875) = 6.5625`,
    // whereas interleaved `_arithmetic` uses unrounded `sig(1.0) = 0.7310586`: `bf16(9.0 * 0.7310586) = 6.59375`.
    assert_eq!(got_c_dst[0], 6.5625, "contiguous gated_read bwd d_streams must use rounded logistic(up)");
    assert_eq!(got_i_dst[0], 6.59375, "interleaved gated_read bwd d_streams must use FP32 logistic(up)");
    let sig1 = 1.0f32 / (1.0 + (-1.0f32).exp());
    let slope1 = sig1 * (1.0f32 / (1.0 + 1.0f32.exp()));
    let want_c_dup0 = bf16_round(bf16_round(9.0 * 1.0) * slope1);
    assert_eq!(got_c_dup[0], want_c_dup0, "contiguous gated_read bwd d_up must match Dew VJP");
}

#[test]
fn extended_mhc_row_map_block_quant_and_table_mixed_sources_match_truth() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();

    // 1. MhcCollapsedNorm BF16 streams + F32 weight + F32 output + epilogue hook.
    let rows = 4usize;
    let cols = 64usize;
    let streams = 4usize;
    let eps = 1e-5_f32;
    let st_host: Vec<f32> = synth(rows * streams * cols, 51, 1.1).into_iter().map(bf16_round).collect();
    let pre_host = vec![0.25f32; rows * streams];
    let w_host = synth(cols, 52, 0.5);
    let side_host = synth(rows * cols, 53, 0.3);
    let d_st = upload(&gpu, &mut stream, &[rows as u64, (streams * cols) as u64], &st_host);
    let d_pre = upload_f32(&gpu, &mut stream, &[rows as u64, streams as u64], &pre_host);
    let d_w = upload_f32(&gpu, &mut stream, &[cols as u64], &w_host);
    let d_side = upload_f32(&gpu, &mut stream, &[rows as u64, cols as u64], &side_host);
    let ep_fwd = {
        let mut b = Builder::new(1);
        let x = b.lane(0).unwrap();
        let s = b.side(HookDtype::F32, Index::ELEMENT).unwrap();
        let y = b.binary(Binary::Add, x, s).unwrap();
        b.output(y, HookDtype::F32).unwrap();
        b.finish().unwrap()
    };
    let k_mhc = load(
        &gpu,
        &emit_mhc_collapsed_norm_ptx_with_options(
            MhcCollapsedNormSpec {
                target_sm: target,
                io_dtype: ReductionIoDType::Bf16,
                streams: streams as u32,
                has_weight: true,
                weight_offset: false,
                after_cast: false,
                backward: false,
                has_read_cotangent: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 64,
                row_width_hint: cols as u32,
            },
            MhcCollapsedOptions {
                out_dtype: Some(ReductionIoDType::F32),
                weight_dtype: Some(ReductionIoDType::F32),
                weight_first: false,
                inverse_rounded: false,
            },
            CollapsedHooks { formed: None, epilogue: Some(&ep_fwd), cotangent: None },
            facts,
        )
        .unwrap(),
    );
    let mhc_y = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    let mhc_rd = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    let mhc_msq = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64]).unwrap();
    stream
        .run(
            k_mhc
                .launch(&[&d_st, &d_pre, &d_w, &d_side], &[&mhc_y, &mhc_rd, &mhc_msq], &[Scalar::F32(eps)])
                .unwrap(),
        )
        .unwrap();
    let mut want_mhc_y = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let mut rd = vec![0.0f64; cols];
        for c in 0..cols {
            let mut acc = 0.0f64;
            for s in 0..streams {
                acc += f64::from(pre_host[r * streams + s]) * f64::from(st_host[(r * streams + s) * cols + c]);
            }
            // `collapse_by` rounds the collapsed stream to `io_dtype` (BF16) before normalizing.
            rd[c] = f64::from(bf16_round(acc as f32));
        }
        let inv = (rd.iter().map(|v| v * v).sum::<f64>() / cols as f64 + f64::from(eps)).sqrt().recip();
        for c in 0..cols {
            want_mhc_y[r * cols + c] = rd[c] * inv * f64::from(w_host[c]) + f64::from(side_host[r * cols + c]);
        }
    }
    assert_near("mhc_collapsed mixed+epilogue", &values(&mut stream, &mhc_y), &want_mhc_y, 1e-4);

    // 2. rime.row_map (Parted + RowSums).
    let rm_prog = {
        let mut b = Builder::new(0);
        let a = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } }).unwrap();
        let c = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } }).unwrap();
        let sg = b.unary(Unary::Sigmoid, a).unwrap();
        let p = b.binary(Binary::Mul, sg, c).unwrap();
        b.output(p, HookDtype::F32).unwrap();
        b.output(p, HookDtype::F32).unwrap();
        b.finish().unwrap()
    };
    let rm_outs = RowMapOut::parse_list(Some("row,rowsums:1"), &rm_prog).unwrap();
    let k_rm = load(
        &gpu,
        &emit_row_map_ptx_with_facts(
            RowMapSpec { target_sm: target, accurate: true, uses_pdl: false, threads_per_block: 64, row_width_hint: cols as u32 },
            &rm_prog,
            &rm_outs,
            facts,
        )
        .unwrap(),
    );
    let rm_x_host: Vec<f32> = synth(rows * 2 * cols, 54, 1.2).into_iter().map(bf16_round).collect();
    let d_rm_x = upload(&gpu, &mut stream, &[rows as u64, (2 * cols) as u64], &rm_x_host);
    let rm_out = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
    let rm_sum = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, 1]).unwrap();
    stream
        .run(k_rm.launch(&[&d_rm_x, &d_rm_x], &[&rm_out, &rm_sum], &[]).unwrap())
        .unwrap();
    let mut want_rm_out = vec![0.0f64; rows * cols];
    let mut want_rm_sum = vec![0.0f64; rows];
    for r in 0..rows {
        for c in 0..cols {
            let av = f64::from(rm_x_host[(r * 2) * cols + c]);
            let cv = f64::from(rm_x_host[(r * 2 + 1) * cols + c]);
            let v = (1.0 / (1.0 + (-av).exp())) * cv;
            want_rm_out[r * cols + c] = v;
            want_rm_sum[r] += v;
        }
    }
    assert_near("row_map row out", &values(&mut stream, &rm_out), &want_rm_out, 1e-4);
    assert_near("row_map rowsums", &values(&mut stream, &rm_sum), &want_rm_sum, 1e-3);

    // 3. BlockQuantize FP8 prologue (2-part transpose + kept_dtype), decoded_dtype,
    //    and scale_group_blocks=4 (FP8-capable targets only: sm_89+).
    if facts.supports_fp8 {
        let q_rows = 32usize;
        let q_cols = 128usize;
        let bq_base = BlockQuantizeSpec {
            target_sm: target,
            io_dtype: ReductionIoDType::Bf16,
            format: BlockQuantFormat::MxFp8,
            transpose: false,
            tiled_scales: false,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: false,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
        };
        // 3a. decoded_dtype=F32 on normal values + subnormal-scale (stored==0, 2^-127) row!
        let mut dec_in: Vec<f32> = synth(q_rows * q_cols, 55, 1.5).into_iter().map(bf16_round).collect();
        // Put subnormal-scale values (`1e-38` -> stored E8M0 == 0!) in block 0 of row 0.
        dec_in[..32].fill(0.0);
        dec_in[0] = f32::from_bits(0x0080_0000); // 2^-126 -> scale 2^-127 (stored==0)
        let d_dec_in = upload(&gpu, &mut stream, &[q_rows as u64, q_cols as u64], &dec_in);
        let k_dec = load(
            &gpu,
            &emit_block_quantize_ptx_with_options(
                bq_base,
                BlockQuantizeOptions { decoded_dtype: Some(ReductionIoDType::F32), ..Default::default() },
                facts,
            )
            .unwrap(),
        );
        let dec_out = gpu.zeros(&mut stream, BufferDType::F32, &[q_rows as u64, q_cols as u64]).unwrap();
        stream.run(k_dec.launch(&[&d_dec_in], &[&dec_out], &[]).unwrap()).unwrap();
        let got_dec = values(&mut stream, &dec_out);
        assert!(
            (got_dec[0] - f32::from_bits(0x0080_0000)).abs() <= 1e-40,
            "decoded_dtype must preserve stored==0 subnormal-scale value (no FTZ flush), got {:e}",
            got_dec[0]
        );
        // Normal block (row 1): decoded must stay within MXFP8 quantization tolerance (~10%).
        for c in 0..q_cols {
            let orig = dec_in[q_cols + c];
            let got = got_dec[q_cols + c];
            assert!(
                (got - orig).abs() <= 0.15 * orig.abs().max(0.25),
                "decoded_dtype normal col {c}: got={got} orig={orig}"
            );
        }

        // 3b. scale_group_blocks=4 (128-element DeepGEMM power-of-2 scale replicated 4x).
        let mut g4_in = vec![0.0f32; 2 * 128];
        g4_in[0] = 2.0;      // block 0 peak 2.0, block 3 peak 16.0 -> group peak 16.0!
        g4_in[96] = 16.0;
        g4_in[128 + 32] = 0.0; // zero row -> floor 1e-4 / 448 -> ceil_pow2!
        let d_g4_in = upload(&gpu, &mut stream, &[2, 128], &g4_in);
        let k_g4 = load(
            &gpu,
            &emit_block_quantize_ptx_with_options(
                bq_base,
                BlockQuantizeOptions { scale_group_blocks: 4, ..Default::default() },
                facts,
            )
            .unwrap(),
        );
        let g4_codes = gpu.zeros(&mut stream, BufferDType::F8E4M3Fn, &[2, 128]).unwrap();
        let g4_scales = gpu.zeros(&mut stream, BufferDType::U8, &[2, 4]).unwrap();
        stream.run(k_g4.launch(&[&d_g4_in], &[&g4_codes, &g4_scales], &[]).unwrap()).unwrap();
        let sc_host = g4_scales.to_host::<u8>(&mut stream).unwrap();
        // Row 0 peak = 16.0: ceil_pow2(16.0 / 448.0) = ceil_pow2(0.035714...) = 2^-4 -> E8M0 = 123.
        assert_eq!(&sc_host[0..4], &[123u8; 4], "group-4 scales must replicate 128-elem peak scale 4x");
        // Row 1 peak = 0.0: floor 1e-4 / 448 = 2.2321e-7 -> ceil_pow2 = 2^-22 -> E8M0 = 105.
        assert_eq!(&sc_host[4..8], &[105u8; 4], "group-4 zero row must use 1e-4/448 floor scale");
    }

    // 4. MixedSources table-folded (`table_rows=6, want_dweights=true`) on real/emulated GPU.
    let ms_rows = 4usize;
    let ms_wrows = 2usize;
    let ms_r = 6usize;
    let ms_n = 3usize;
    let ms_exp_n = 2usize;
    let ms_cols = 64usize;
    let ms_g = 2usize;
    let ms_src = synth(ms_rows * ms_exp_n * ms_cols, 61, 0.7);
    let ms_w = vec![
        0.0f32, 0.65, 0.0, 0.0, 0.35, 0.0,
        0.45, 0.0, 0.0, 0.0, 0.0, 0.55,
    ];
    let ms_q = synth(ms_r * ms_cols, 62, 0.5);
    let ms_st = vec![0.4f32, 0.35, 0.25];
    let ms_bias = synth(ms_r * ms_n * ms_cols, 63, 0.4);
    let ms_kn = synth(ms_r * ms_n, 64, 0.2);
    let ms_val = vec![1.0f32, 1.0, 1.0];
    let ms_state = synth(ms_rows * ms_cols, 65, 0.8);
    let ms_anch = synth(ms_rows * ms_cols, 66, 0.6);
    let ms_dout = synth(ms_rows * ms_cols, 67, 0.7);

    let ms_spec = MixedSourcesSpec {
        target_sm: target,
        io_dtype: ReductionIoDType::F32,
        kind: MixedSourcesKind::Anchored,
        sources: ms_n as u32,
        scaled: true,
        has_known: true,
        has_valid: true,
        shifted: true,
        accurate: true,
        uses_pdl: false,
        threads_per_block: 64,
        row_width_hint: ms_cols as u32,
    };
    let k_ms_b = load(
        &gpu,
        &emit_mixed_sources_ptx_with_options(
            ms_spec,
            MixedSourcesOptions {
                backward: true,
                last_partial: true,
                emit_stream: false,
                table_rows: ms_r as u32,
                want_dweights: true,
                ..Default::default()
            },
            facts,
        )
        .unwrap(),
    );
    let d_ms_src = upload_f32(&gpu, &mut stream, &[ms_rows as u64, (ms_exp_n * ms_cols) as u64], &ms_src);
    let d_ms_w = upload_f32(&gpu, &mut stream, &[ms_wrows as u64, ms_r as u64], &ms_w);
    let d_ms_q = upload_f32(&gpu, &mut stream, &[ms_r as u64, ms_cols as u64], &ms_q);
    let d_ms_st = upload_f32(&gpu, &mut stream, &[ms_n as u64], &ms_st);
    let d_ms_b = upload_f32(&gpu, &mut stream, &[ms_r as u64, (ms_n * ms_cols) as u64], &ms_bias);
    let d_ms_kn = upload_f32(&gpu, &mut stream, &[ms_r as u64, ms_n as u64], &ms_kn);
    let d_ms_val = upload_f32(&gpu, &mut stream, &[ms_n as u64], &ms_val);
    let d_ms_ste = upload_f32(&gpu, &mut stream, &[ms_rows as u64, ms_cols as u64], &ms_state);
    let d_ms_anc = upload_f32(&gpu, &mut stream, &[ms_rows as u64, ms_cols as u64], &ms_anch);
    let d_ms_do = upload_f32(&gpu, &mut stream, &[ms_rows as u64, ms_cols as u64], &ms_dout);

    let r_dsrc = gpu.zeros(&mut stream, BufferDType::F32, &[ms_rows as u64, (ms_exp_n * ms_cols) as u64]).unwrap();
    let r_dq = gpu.zeros(&mut stream, BufferDType::F32, &[ms_g as u64, ms_r as u64, ms_cols as u64]).unwrap();
    let r_dst = gpu.zeros(&mut stream, BufferDType::F32, &[ms_rows as u64, ms_n as u64]).unwrap();
    let r_db = gpu.zeros(&mut stream, BufferDType::F32, &[ms_g as u64, ms_r as u64, (ms_n * ms_cols) as u64]).unwrap();
    let r_dkn = gpu.zeros(&mut stream, BufferDType::F32, &[ms_rows as u64, ms_n as u64]).unwrap();
    let r_dste = gpu.zeros(&mut stream, BufferDType::F32, &[ms_rows as u64, ms_cols as u64]).unwrap();
    let r_danc = gpu.zeros(&mut stream, BufferDType::F32, &[ms_rows as u64, ms_cols as u64]).unwrap();
    let r_dw = gpu.zeros(&mut stream, BufferDType::F32, &[ms_rows as u64, ms_r as u64]).unwrap();
    stream
        .run(
            k_ms_b
                .launch(
                    &[&d_ms_src, &d_ms_w, &d_ms_q, &d_ms_st, &d_ms_b, &d_ms_kn, &d_ms_val, &d_ms_ste, &d_ms_anc, &d_ms_do],
                    &[&r_dsrc, &r_dq, &r_dst, &r_db, &r_dkn, &r_dste, &r_danc, &r_dw],
                    &[Scalar::F32(eps)],
                )
                .unwrap(),
        )
        .unwrap();
    let dw_rows = values(&mut stream, &r_dw);
    let mut dw_k2 = 0.0f64;
    for r in 0..2 {
        dw_k2 += f64::from(dw_rows[r * ms_r + 2]);
    }
    let eval_loss_w2 = |delta: f64| -> f64 {
        let mut w64: Vec<f64> = ms_w.iter().map(|&x| f64::from(x)).collect();
        w64[2] += delta;
        let fac = (ms_cols as f64).sqrt().recip();
        let mut total = 0.0f64;
        for row in 0..ms_rows {
            let wr = row / 2;
            let mut v = vec![vec![0.0f64; ms_cols]; ms_n];
            for s in 0..ms_exp_n {
                for c in 0..ms_cols {
                    v[s][c] = f64::from(ms_src[(row * ms_exp_n + s) * ms_cols + c]);
                }
            }
            for c in 0..ms_cols {
                v[ms_n - 1][c] = f64::from(ms_state[row * ms_cols + c]) - f64::from(ms_anch[row * ms_cols + c]);
            }
            let mut q_row = vec![0.0f64; ms_cols];
            for k in 0..ms_r {
                for c in 0..ms_cols {
                    q_row[c] += w64[wr * ms_r + k] * f64::from(ms_q[k * ms_cols + c]);
                }
            }
            let mut scores = vec![0.0f64; ms_n];
            for s in 0..ms_n {
                let sq: f64 = v[s].iter().map(|x| x * x).sum();
                let inv = (sq / ms_cols as f64 + f64::from(eps)).sqrt().recip();
                let dot: f64 = (0..ms_cols).map(|c| v[s][c] * q_row[c]).sum();
                let kn_eff: f64 = (0..ms_r).map(|k| w64[wr * ms_r + k] * f64::from(ms_kn[k * ms_n + s])).sum();
                scores[s] = dot * inv * fac + kn_eff;
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&sc| (sc - mx).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let shares: Vec<f64> = exps.iter().map(|&e| e * (ms_n as f64) / sum_e).collect();
            for c in 0..ms_cols {
                let mut dep = 0.0f64;
                for s in 0..ms_n {
                    let b_eff: f64 = (0..ms_r).map(|k| w64[wr * ms_r + k] * f64::from(ms_bias[(k * ms_n + s) * ms_cols + c])).sum();
                    dep += (shares[s] * (f64::from(ms_st[s]) + b_eff) - f64::from(ms_st[s])) * v[s][c];
                }
                total += (f64::from(ms_state[row * ms_cols + c]) + dep) * f64::from(ms_dout[row * ms_cols + c]);
            }
        }
        total
    };
    let fd_w2 = (eval_loss_w2(1e-6) - eval_loss_w2(-1e-6)) / 2e-6;
    assert!(
        (dw_k2 - fd_w2).abs() < 5e-4,
        "GPU table-folded mixed_sources zero-knot d_weights mismatch: got={dw_k2} fd={fd_w2}"
    );
}
