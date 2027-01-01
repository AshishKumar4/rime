    #[test]
    #[ignore = "scratch parent-vs-head B200 emulated cycle A/B probe"]
    fn ab_half_scatter_probe() {
        use std::env;
        use std::fs;
        use std::path::PathBuf;
        use rime_pjrt::Element;
        use rime_pjrt::client::{Client, Space};
        use rime_pjrt::compile::{Action, Target, compile};
        use rime_pjrt::host::Host;
        use rime_pjrt::options::Options;
        use rime_pjrt::program::{Program, Shape};

        let tag = env::var("AB_TAG").unwrap_or_else(|_| "head".into());
        let out_dir = PathBuf::from(env::var("AB_OUT_DIR").expect("AB_OUT_DIR"));
        let run_gpu = env::var("AB_RUN_GPU").as_deref() == Ok("1");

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

        let dump_ptx = |case: &str, mlir: &str| {
            for (arch_name, spec) in [("sm_90a", "h100:1"), ("sm_100a", "b200:1"), ("sm_103a", "b300:1")] {
                let tgt = Target::cuda_offline(spec, &[]).unwrap();
                let prog = Program::read(mlir.as_bytes()).unwrap();
                let comp = compile(prog, &Options::default(), &tgt).unwrap();
                let mut idx = 0usize;
                for step in &comp.steps {
                    if let Action::Launch(k) = &step.action {
                        for l in &k.launches {
                            let p = out_dir.join(format!("{tag}_{case}_{arch_name}_{idx}_{}.ptx", l.code.symbol));
                            fs::write(&p, &l.code.ptx).unwrap();
                            idx += 1;
                        }
                    }
                }
                if arch_name == "sm_100a" {
                    println!("OFFLINE {tag} {case} launches={idx} workspace={}", comp.workspace);
                }
            }
        };

        dump_ptx("bf16_scatter", &scatter_mlir("bf16", 8, 512, 256));
        dump_ptx("f16_scatter", &scatter_mlir("f16", 8, 512, 256));
        dump_ptx("f32_scatter", &scatter_mlir("f32", 8, 512, 256));
        dump_ptx("bf16_add", &pointwise_bf16_mlir(512, 256));

        if !run_gpu {
            return;
        }
        let host = Client::new(Box::new(Host::new(1)));
        let cuda = Client::new(Box::new(Cuda::open().unwrap()));
        let (rows, tokens, cols) = (8usize, 512usize, 256usize);
        for (case, ty, elem) in [("bf16_scatter", "bf16", Element::Bf16), ("f16_scatter", "f16", Element::F16)] {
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
    }
}
