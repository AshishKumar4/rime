    #[test]
    #[ignore = "scratch parent-vs-head B200/H100 emulated cycle A/B probe"]
    fn ab_half_scatter_probe() {
        use std::env;
        use std::fs;
        use std::path::PathBuf;
        use rime_pjrt::Element;
        use rime_pjrt::client::Client;
        use rime_pjrt::compile::{Action, Target, compile};
        use rime_pjrt::host::Host;
        use rime_pjrt::options::Options;
        use rime_pjrt::program::{Program, Shape, Space};

        let tag = env::var("AB_TAG").unwrap_or_else(|_| "head".into());
        let out_dir = PathBuf::from(env::var("AB_OUT_DIR").expect("AB_OUT_DIR"));
        let run_gpu = env::var("AB_RUN_GPU").as_deref() == Ok("1");
        let dump_offline = env::var("AB_DUMP_PTX").as_deref() == Ok("1");
        let only_case = env::var("AB_CASE").ok();
        let want_case = |name: &str| only_case.as_deref().is_none_or(|c| c == name);

        let scatter_mlir = |ty: &str, rows: usize, tokens: usize, cols: usize| -> String {
            format!(
                r#""builtin.module"() ({{
  "func.func"() <{{function_type = (tensor<{tokens}x{cols}x{ty}>, tensor<{tokens}x1xi32>) -> tensor<{rows}x{cols}x{ty}>, sym_name = "main", sym_visibility = "public"}}> ({{
  ^bb0(%upd: tensor<{tokens}x{cols}x{ty}>, %idx: tensor<{tokens}x1xi32>):
    %z = "stablehlo.constant"() <{{value = dense<0.0> : tensor<{rows}x{cols}x{ty}>}}> : () -> tensor<{rows}x{cols}x{ty}>
    %out = "stablehlo.scatter"(%z, %idx, %upd) <{{
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1],
      inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}}> ({{
      ^bb0(%a: tensor<{ty}>, %b: tensor<{ty}>):
        %s = "stablehlo.add"(%a, %b) : (tensor<{ty}>, tensor<{ty}>) -> tensor<{ty}>
        "stablehlo.return"(%s) : (tensor<{ty}>) -> ()
    }}) : (tensor<{rows}x{cols}x{ty}>, tensor<{tokens}x1xi32>, tensor<{tokens}x{cols}x{ty}>) -> tensor<{rows}x{cols}x{ty}>
    "func.return"(%out) : (tensor<{rows}x{cols}x{ty}>) -> ()
  }}) : () -> ()
}}) : () -> ()"#
            )
        };
        let pointwise_bf16_mlir = |tokens: usize, cols: usize| -> String {
            format!(
                r#""builtin.module"() ({{
  "func.func"() <{{function_type = (tensor<{tokens}x{cols}xbf16>, tensor<{tokens}x{cols}xbf16>) -> tensor<{tokens}x{cols}xbf16>, sym_name = "main", sym_visibility = "public"}}> ({{
  ^bb0(%a: tensor<{tokens}x{cols}xbf16>, %b: tensor<{tokens}x{cols}xbf16>):
    %c = "stablehlo.add"(%a, %b) : (tensor<{tokens}x{cols}xbf16>, tensor<{tokens}x{cols}xbf16>) -> tensor<{tokens}x{cols}xbf16>
    "func.return"(%c) : (tensor<{tokens}x{cols}xbf16>) -> ()
  }}) : () -> ()
}}) : () -> ()"#
            )
        };
        let gemm_chain_mlir = r#""builtin.module"() ({
  "func.func"() <{sym_name = "main", function_type = (tensor<128x64xbf16>, tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>}> ({
  ^bb0(%a: tensor<128x64xbf16>, %w1: tensor<64x64xbf16>, %w2: tensor<64x64xbf16>):
    %h_f32 = "stablehlo.dot_general"(%a, %w1) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
    %h_bf16 = "stablehlo.convert"(%h_f32) : (tensor<128x64xf32>) -> tensor<128x64xbf16>
    %y = "stablehlo.dot_general"(%h_bf16, %w2) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
    "func.return"(%y) : (tensor<128x64xf32>) -> ()
  }) : () -> ()
}) : () -> ()"#;
        let gemm_silu_gemm_mlir = r#""builtin.module"() ({
  "func.func"() <{sym_name = "main", function_type = (tensor<128x64xbf16>, tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>}> ({
  ^bb0(%a: tensor<128x64xbf16>, %w1: tensor<64x64xbf16>, %w2: tensor<64x64xbf16>):
    %h_f32 = "stablehlo.dot_general"(%a, %w1) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
    %sig = "stablehlo.logistic"(%h_f32) : (tensor<128x64xf32>) -> tensor<128x64xf32>
    %silu = "stablehlo.multiply"(%h_f32, %sig) : (tensor<128x64xf32>, tensor<128x64xf32>) -> tensor<128x64xf32>
    %h_bf16 = "stablehlo.convert"(%silu) : (tensor<128x64xf32>) -> tensor<128x64xbf16>
    %y = "stablehlo.dot_general"(%h_bf16, %w2) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
    "func.return"(%y) : (tensor<128x64xf32>) -> ()
  }) : () -> ()
}) : () -> ()"#;
        let attn_gemm_mlir = r#""builtin.module"() ({
  "func.func"() <{sym_name = "main", function_type = (tensor<1x64x2x64xbf16>, tensor<1x64x2x64xbf16>, tensor<1x64x2x64xbf16>, tensor<128x64xbf16>) -> tensor<64x64xf32>}> ({
  ^bb0(%q: tensor<1x64x2x64xbf16>, %k: tensor<1x64x2x64xbf16>, %v: tensor<1x64x2x64xbf16>, %wo: tensor<128x64xbf16>):
    %o:3 = "stablehlo.composite"(%q, %k, %v) <{
      composite_attributes = {direction = "forward", layout = "bshd", mask = "causal", scale = 0.125 : f64, heads = 2 : i64},
      decomposition = @att_fb, name = "rime.attention", version = 1 : i32
    }> : (tensor<1x64x2x64xbf16>, tensor<1x64x2x64xbf16>, tensor<1x64x2x64xbf16>) -> (tensor<1x64x2x64xbf16>, tensor<1x2x64xf32>, tensor<1x2x64xf32>)
    %o2 = "stablehlo.reshape"(%o#0) : (tensor<1x64x2x64xbf16>) -> tensor<64x128xbf16>
    %y = "stablehlo.dot_general"(%o2, %wo) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<64x128xbf16>, tensor<128x64xbf16>) -> tensor<64x64xf32>
    "func.return"(%y) : (tensor<64x64xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "att_fb", function_type = (tensor<1x64x2x64xbf16>, tensor<1x64x2x64xbf16>, tensor<1x64x2x64xbf16>) -> (tensor<1x64x2x64xbf16>, tensor<1x2x64xf32>, tensor<1x2x64xf32>), sym_visibility = "private"}> ({
  ^bb0(%q: tensor<1x64x2x64xbf16>, %k: tensor<1x64x2x64xbf16>, %v: tensor<1x64x2x64xbf16>):
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<1x2x64xf32>}> : () -> tensor<1x2x64xf32>
    "func.return"(%q, %z, %z) : (tensor<1x64x2x64xbf16>, tensor<1x2x64xf32>, tensor<1x2x64xf32>) -> ()
  }) : () -> ()
}) : () -> ()"#;
        let bhsd_attn_gemm_mlir = r#""builtin.module"() ({
  "func.func"() <{sym_name = "main", function_type = (tensor<2x4x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<256x64xbf16>) -> tensor<128x64xf32>}> ({
  ^bb0(%q: tensor<2x4x64x64xbf16>, %k: tensor<2x2x64x64xbf16>, %v: tensor<2x2x64x64xbf16>, %wo: tensor<256x64xbf16>):
    %o:2 = "stablehlo.composite"(%q, %k, %v) <{
      composite_attributes = {direction = "forward", layout = "bhsd", mask = "sliding_window", window_size = 32 : i64, scale = 0.125 : f64, softcap = true, softcap_val = 30.0 : f64},
      decomposition = @att_bhsd_fb, name = "rime.attention", version = 1 : i32
    }> : (tensor<2x4x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<2x2x64x64xbf16>) -> (tensor<2x4x64x64xbf16>, tensor<2x4x64xf32>)
    %ot = "stablehlo.transpose"(%o#0) <{permutation = array<i64: 0, 2, 1, 3>}> : (tensor<2x4x64x64xbf16>) -> tensor<2x64x4x64xbf16>
    %o2 = "stablehlo.reshape"(%ot) : (tensor<2x64x4x64xbf16>) -> tensor<128x256xbf16>
    %y = "stablehlo.dot_general"(%o2, %wo) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<128x256xbf16>, tensor<256x64xbf16>) -> tensor<128x64xf32>
    "func.return"(%y) : (tensor<128x64xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "att_bhsd_fb", function_type = (tensor<2x4x64x64xbf16>, tensor<2x2x64x64xbf16>, tensor<2x2x64x64xbf16>) -> (tensor<2x4x64x64xbf16>, tensor<2x4x64xf32>), sym_visibility = "private"}> ({
  ^bb0(%q: tensor<2x4x64x64xbf16>, %k: tensor<2x2x64x64xbf16>, %v: tensor<2x2x64x64xbf16>):
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<2x4x64xf32>}> : () -> tensor<2x4x64xf32>
    "func.return"(%q, %z) : (tensor<2x4x64x64xbf16>, tensor<2x4x64xf32>) -> ()
  }) : () -> ()
}) : () -> ()"#;
        let chunk_o_gemm_mlir = r#""builtin.module"() ({
  "func.func"() <{sym_name = "main", function_type = (tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x1x2x64x64xf32>, tensor<64x64xbf16>) -> tensor<128x64xf32>}> ({
  ^bb0(%q: tensor<1x128x1x64xbf16>, %k: tensor<1x128x1x64xbf16>, %v: tensor<1x128x1x64xbf16>, %h: tensor<1x1x2x64x64xf32>, %wo: tensor<64x64xbf16>):
    %o = "stablehlo.composite"(%q, %k, %v, %h) <{
      composite_attributes = {decay = "none", delta_rule = false},
      decomposition = @rec_fb, name = "rime.recurrence_chunk_o", version = 1 : i32
    }> : (tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x1x2x64x64xf32>) -> tensor<1x128x1x64xbf16>
    %o2 = "stablehlo.reshape"(%o) : (tensor<1x128x1x64xbf16>) -> tensor<128x64xbf16>
    %y = "stablehlo.dot_general"(%o2, %wo) <{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
    }> : (tensor<128x64xbf16>, tensor<64x64xbf16>) -> tensor<128x64xf32>
    "func.return"(%y) : (tensor<128x64xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "rec_fb", function_type = (tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x128x1x64xbf16>, tensor<1x1x2x64x64xf32>) -> tensor<1x128x1x64xbf16>, sym_visibility = "private"}> ({
  ^bb0(%q: tensor<1x128x1x64xbf16>, %k: tensor<1x128x1x64xbf16>, %v: tensor<1x128x1x64xbf16>, %h: tensor<1x1x2x64x64xf32>):
    "func.return"(%v) : (tensor<1x128x1x64xbf16>) -> ()
  }) : () -> ()
}) : () -> ()"#;

        let f32_to_bf16 = |v: f32| -> u16 {
            let b = v.to_bits();
            let round = 0x7fffu32 + ((b >> 16) & 1);
            ((b.wrapping_add(round)) >> 16) as u16
        };
        let bf16_to_f32 = |bits: u16| -> f32 { f32::from_bits(u32::from(bits) << 16) };
        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let frac = bits & 0x7fffff;
            if exp <= 0 { return sign; }
            if exp >= 31 { return sign | 0x7c00; }
            sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
        };
        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = u32::from(bits & 0x8000) << 16;
            let exp = u32::from((bits >> 10) & 0x1f);
            let frac = u32::from(bits & 0x3ff);
            if exp == 0 { return f32::from_bits(sign); }
            f32::from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
        };

        if dump_offline {
            let dump_ptx = |case: &str, mlir: &str| {
                for (arch_name, spec) in [("sm_90a", "h100:1"), ("sm_100a", "b200:1"), ("sm_103a", "b300:1")] {
                    let tgt = Target::cuda_offline(spec, &[]).unwrap();
                    let prog = Program::read(mlir.as_bytes()).unwrap();
                    let comp = compile(prog, &Options::default(), &tgt).unwrap();
                    let mut idx = 0usize;
                    let mut syms = Vec::new();
                    for step in &comp.steps {
                        if let Action::Launch(k) = &step.action {
                            for l in &k.launches {
                                let p = out_dir.join(format!("{tag}_{case}_{arch_name}_{idx}_{}.ptx", l.code.symbol));
                                fs::write(&p, &l.code.ptx).unwrap();
                                syms.push(l.code.symbol.clone());
                                idx += 1;
                            }
                        }
                    }
                    println!("OFFLINE {tag} {case} {arch_name} launches={idx} workspace={} syms={syms:?}", comp.workspace);
                }
            };
            dump_ptx("bf16_scatter", &scatter_mlir("bf16", 8, 512, 256));
            dump_ptx("f16_scatter", &scatter_mlir("f16", 8, 512, 256));
            dump_ptx("f32_scatter", &scatter_mlir("f32", 8, 512, 256));
            dump_ptx("bf16_add", &pointwise_bf16_mlir(512, 256));
            dump_ptx("gemm_chain", gemm_chain_mlir);
            dump_ptx("gemm_silu_gemm", gemm_silu_gemm_mlir);
            dump_ptx("attn_gemm", attn_gemm_mlir);
            dump_ptx("bhsd_attn_gemm", bhsd_attn_gemm_mlir);
            dump_ptx("chunk_o_gemm", chunk_o_gemm_mlir);
        }

        if !run_gpu {
            return;
        }
        let host = Client::new(Box::new(Host::new(1)));
        let cuda = Client::new(Box::new(Cuda::open().unwrap()));
        let (rows, tokens, cols) = (8usize, 512usize, 256usize);
        for (case, ty, elem) in [("bf16_scatter", "bf16", Element::Bf16), ("f16_scatter", "f16", Element::F16)] {
            if !want_case(case) {
                continue;
            }
            let mlir = scatter_mlir(ty, rows, tokens, cols);
            let upd_bytes: Vec<u8> = (0..tokens * cols)
                .flat_map(|i| {
                    let v = (((i * 17 + 3) % 19) as f32 - 9.0) * 0.0625;
                    match elem {
                        Element::Bf16 => f32_to_bf16(v).to_le_bytes().to_vec(),
                        Element::F16 => f32_to_f16(v).to_le_bytes().to_vec(),
                        _ => unreachable!(),
                    }
                })
                .collect();
            let idx_bytes: Vec<u8> = (0..tokens)
                .flat_map(|i| (((i * 5 + 1) % rows) as i32).to_le_bytes())
                .collect();

            eprintln!("=== BEGIN_SIM {tag} {case} ===");
            let h_prog = host.compile(mlir.as_bytes(), &[]).unwrap();
            let c_prog = cuda.compile(mlir.as_bytes(), &[]).unwrap();
            let h_upd = host.buffer(0, Space::Device, Shape { element: elem, dims: vec![tokens as u64, cols as u64] }, &upd_bytes).unwrap();
            let h_idx = host.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![tokens as u64, 1] }, &idx_bytes).unwrap();
            let (h_out, h_done) = h_prog.execute(&[&h_upd, &h_idx], &[], &[]).unwrap().remove(0);
            h_done.wait().unwrap();
            let mut want = vec![0u8; rows * cols * elem.bytes()];
            h_out[0].read(0, &mut want).unwrap();

            let c_upd = cuda.buffer(0, Space::Device, Shape { element: elem, dims: vec![tokens as u64, cols as u64] }, &upd_bytes).unwrap();
            let c_idx = cuda.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![tokens as u64, 1] }, &idx_bytes).unwrap();
            let (c_out, c_done) = c_prog.execute(&[&c_upd, &c_idx], &[], &[]).unwrap().remove(0);
            c_done.wait().unwrap();
            let mut got = vec![0u8; rows * cols * elem.bytes()];
            c_out[0].read(0, &mut got).unwrap();
            eprintln!("=== END_SIM {tag} {case} ===");

            let mut max_err = 0.0f32;
            for i in 0..rows * cols {
                let (g, w) = match elem {
                    Element::Bf16 => (
                        bf16_to_f32(u16::from_le_bytes(got[2 * i..2 * i + 2].try_into().unwrap())),
                        bf16_to_f32(u16::from_le_bytes(want[2 * i..2 * i + 2].try_into().unwrap())),
                    ),
                    Element::F16 => (
                        f16_to_f32(u16::from_le_bytes(got[2 * i..2 * i + 2].try_into().unwrap())),
                        f16_to_f32(u16::from_le_bytes(want[2 * i..2 * i + 2].try_into().unwrap())),
                    ),
                    _ => unreachable!(),
                };
                max_err = max_err.max((g - w).abs());
            }
            println!("PARITY {tag} {case} max_err={max_err:.6}");
            assert!(max_err <= 0.15, "{tag} {case}: max_err={max_err} too large");
        }

        // Emulated fused production chains on nvgpu-lean (`gemm_chain`, `gemm_silu_gemm`,
        // `attn_gemm`, `chunk_o_gemm`): compare parent unfused vs head fused cycles + parity.
        let mk_bf16 = |n: usize, val: f32| -> Vec<u8> {
            let b = f32_to_bf16(val).to_le_bytes();
            (0..n).flat_map(|_| b).collect()
        };
        for (case, mlir) in [("gemm_chain", gemm_chain_mlir), ("gemm_silu_gemm", gemm_silu_gemm_mlir)] {
            if !want_case(case) {
                continue;
            }
            let a_b = mk_bf16(128 * 64, 0.5);
            let w1_b = mk_bf16(64 * 64, 0.25);
            let w2_b = mk_bf16(64 * 64, 0.125);
            eprintln!("=== BEGIN_SIM {tag} {case} ===");
            let h_prog = host.compile(mlir.as_bytes(), &[]).unwrap();
            let c_prog = cuda.compile(mlir.as_bytes(), &[]).unwrap();
            let ha = host.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![128, 64] }, &a_b).unwrap();
            let hw1 = host.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![64, 64] }, &w1_b).unwrap();
            let hw2 = host.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![64, 64] }, &w2_b).unwrap();
            let (ho, hd) = h_prog.execute(&[&ha, &hw1, &hw2], &[], &[]).unwrap().remove(0);
            hd.wait().unwrap();
            let mut want = vec![0u8; 128 * 64 * 4];
            ho[0].read(0, &mut want).unwrap();

            let ca = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![128, 64] }, &a_b).unwrap();
            let cw1 = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![64, 64] }, &w1_b).unwrap();
            let cw2 = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![64, 64] }, &w2_b).unwrap();
            let (co, cd) = c_prog.execute(&[&ca, &cw1, &cw2], &[], &[]).unwrap().remove(0);
            cd.wait().unwrap();
            let mut got = vec![0u8; 128 * 64 * 4];
            co[0].read(0, &mut got).unwrap();
            eprintln!("=== END_SIM {tag} {case} ===");

            let mut max_err = 0.0f32;
            for i in 0..128 * 64 {
                let g = f32::from_le_bytes(got[4 * i..4 * i + 4].try_into().unwrap());
                let w = f32::from_le_bytes(want[4 * i..4 * i + 4].try_into().unwrap());
                max_err = max_err.max((g - w).abs());
            }
            println!("PARITY {tag} {case} max_err={max_err:.6}");
            assert!(max_err <= 0.05, "{tag} {case}: max_err={max_err}");
        }

        // `attn_gemm` & `chunk_o_gemm` emulated execution + deterministic output checksums.
        if want_case("attn_gemm") {
            let q_b = mk_bf16(2 * 64 * 64, 0.25);
            let k_b = mk_bf16(2 * 64 * 64, 0.25);
            let v_b = mk_bf16(2 * 64 * 64, 0.5);
            let wo_b = mk_bf16(128 * 64, 0.125);
            eprintln!("=== BEGIN_SIM {tag} attn_gemm ===");
            let c_prog = cuda.compile(attn_gemm_mlir.as_bytes(), &[]).unwrap();
            let cq = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![1, 64, 2, 64] }, &q_b).unwrap();
            let ck = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![1, 64, 2, 64] }, &k_b).unwrap();
            let cv = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![1, 64, 2, 64] }, &v_b).unwrap();
            let cwo = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![128, 64] }, &wo_b).unwrap();
            let (co, cd) = c_prog.execute(&[&cq, &ck, &cv, &cwo], &[], &[]).unwrap().remove(0);
            cd.wait().unwrap();
            let mut got = vec![0u8; 64 * 64 * 4];
            co[0].read(0, &mut got).unwrap();
            eprintln!("=== END_SIM {tag} attn_gemm ===");
            let y0 = f32::from_le_bytes(got[0..4].try_into().unwrap());
            let y_last = f32::from_le_bytes(got[64 * 64 * 4 - 4..].try_into().unwrap());
            println!("PARITY {tag} attn_gemm y0={y0:.6} y_last={y_last:.6}");
            assert!((y0 - 8.0).abs() < 1e-3 && (y_last - 8.0).abs() < 1e-3, "{tag} attn_gemm: y0={y0} y_last={y_last}");
        }
        if want_case("bhsd_attn_gemm") {
            let q_b = mk_bf16(2 * 4 * 64 * 64, 0.25);
            let k_b = mk_bf16(2 * 2 * 64 * 64, 0.25);
            let v_b = mk_bf16(2 * 2 * 64 * 64, 0.5);
            let wo_b = mk_bf16(256 * 64, 0.125);
            eprintln!("=== BEGIN_SIM {tag} bhsd_attn_gemm ===");
            let c_prog = cuda.compile(bhsd_attn_gemm_mlir.as_bytes(), &[]).unwrap();
            let cq = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![2, 4, 64, 64] }, &q_b).unwrap();
            let ck = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![2, 2, 64, 64] }, &k_b).unwrap();
            let cv = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![2, 2, 64, 64] }, &v_b).unwrap();
            let cwo = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![256, 64] }, &wo_b).unwrap();
            let (co, cd) = c_prog.execute(&[&cq, &ck, &cv, &cwo], &[], &[]).unwrap().remove(0);
            cd.wait().unwrap();
            let mut got = vec![0u8; 128 * 64 * 4];
            co[0].read(0, &mut got).unwrap();
            eprintln!("=== END_SIM {tag} bhsd_attn_gemm ===");
            let y0 = f32::from_le_bytes(got[0..4].try_into().unwrap());
            let y_last = f32::from_le_bytes(got[128 * 64 * 4 - 4..].try_into().unwrap());
            println!("PARITY {tag} bhsd_attn_gemm y0={y0:.6} y_last={y_last:.6}");
            assert!((y0 - 16.0).abs() < 1e-2 && (y_last - 16.0).abs() < 1e-2, "{tag} bhsd_attn_gemm: y0={y0} y_last={y_last}");
        }
        if want_case("chunk_o_gemm") {
            let q_b = mk_bf16(128 * 64, 1.0);
            let z_b = vec![0u8; 128 * 64 * 2];
            let mut h_vals = vec![0.0f32; 2 * 64 * 64];
            for i in 0..64 {
                h_vals[64 * 64 + i * 64 + i] = 1.0;
            }
            let h_b: Vec<u8> = h_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut wo_vals = vec![0u16; 64 * 64];
            for i in 0..64 {
                wo_vals[i * 64 + i] = 0x3f80;
            }
            let wo_b: Vec<u8> = wo_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            eprintln!("=== BEGIN_SIM {tag} chunk_o_gemm ===");
            let c_prog = cuda.compile(chunk_o_gemm_mlir.as_bytes(), &[]).unwrap();
            let cq = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![1, 128, 1, 64] }, &q_b).unwrap();
            let ck = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![1, 128, 1, 64] }, &z_b).unwrap();
            let cv = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![1, 128, 1, 64] }, &z_b).unwrap();
            let ch = cuda.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![1, 1, 2, 64, 64] }, &h_b).unwrap();
            let cwo = cuda.buffer(0, Space::Device, Shape { element: Element::Bf16, dims: vec![64, 64] }, &wo_b).unwrap();
            let (co, cd) = c_prog.execute(&[&cq, &ck, &cv, &ch, &cwo], &[], &[]).unwrap().remove(0);
            cd.wait().unwrap();
            let mut got = vec![0u8; 128 * 64 * 4];
            co[0].read(0, &mut got).unwrap();
            eprintln!("=== END_SIM {tag} chunk_o_gemm ===");
            let y0 = f32::from_le_bytes(got[0..4].try_into().unwrap());
            let y1 = f32::from_le_bytes(got[64 * 64 * 4..64 * 64 * 4 + 4].try_into().unwrap());
            println!("PARITY {tag} chunk_o_gemm y0={y0:.6} y1={y1:.6}");
            assert_eq!(y0, 0.0, "{tag} chunk_o_gemm chunk 0 must be 0");
            assert_eq!(y1, 1.0, "{tag} chunk_o_gemm chunk 1 must be 1");
        }
    }
}
