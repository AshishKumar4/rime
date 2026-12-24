//! Emulated/native GPU numerical tests for Row 20094 Stage 4 `rows` kernels:
//! - R1: `RowNormOperands` (mixed io dtypes, supplied `total`, forward/backward `epilogue_hook` + `cotangent_hook`)
//! - R2: `MixedSourcesOptions` (`backward`, `last_partial` `Partial(state, anchor)`, `emit_stream`, `shifted`)
//! - R3: `GatedReadSpec` (forward + interleaved `run_cols` backward with `other` and `parted` cotangent hook)

use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    CollapsedHookOut, GateActivation, GateForm, GatedReadSpec, MixedSourcesKind,
    MixedSourcesOptions, MixedSourcesSpec, ResidualMode, RowNormEpilogue, RowNormKind,
    RowNormOperands, RowNormSpec, emit_gated_read_ptx_with_facts,
    emit_mixed_sources_ptx_with_options, emit_row_norm_bwd_ptx_with_operands,
    emit_row_norm_fwd_ptx_with_operands,
};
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
    };
    let bwd_opts = MixedSourcesOptions {
        backward: true,
        last_partial: true,
        emit_stream: true,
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
    let k_fwd = load(&gpu, &emit_gated_read_ptx_with_facts(fwd_spec, None, facts).unwrap());
    let out_t = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
    stream.run(k_fwd.launch(&[&d_up, &d_st], &[&out_t], &[]).unwrap()).unwrap();

    let bwd_spec = GatedReadSpec {
        backward: true,
        has_other: true,
        ..fwd_spec
    };
    let k_bwd = load(&gpu, &emit_gated_read_ptx_with_facts(bwd_spec, None, facts).unwrap());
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
            Some((&hook, &outs)),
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
}
