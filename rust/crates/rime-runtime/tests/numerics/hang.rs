//! One attention backward on the device the process sees, of the case the environment names, to the end of its launch:
//! which ends and which never does on silicon (`cargo test --release --test numerics -- --ignored --nocapture
//! hang::one_backward`). `DTYPE` is `bf16` or `tf32`, `MASK` `full` or `causal`, `TILE` `block_q,block_kv,ctas,stages`,
//! `SHAPE` `heads,queries,keys,head_dim`, the layout `[BH, S, D]`; `TARGET` `sm80` takes Ampere's PTX on a later GPU.
//! `SPINS` `1`: each `mbarrier` wait gives up after two seconds, which its thread notes in `dQ` (whose adds it drops),
//! with the step it was at, so that the kernel ends and tells which waits never ended. `DIRECTION` `fwd` takes the
//! forward of the same tile instead.

/// The PTX with each `mbarrier` wait loop given up after two seconds: a thread that gives up sets its wait's bit in a
/// word it stores at `dQ[tid]` as it returns, with the step (`%r_kidx`) of its first one plus one at `dQ[blockDim + tid]`,
/// where it leaves `dQ`'s adds. The waits' labels, in the order of their bits.
fn give_up_spins(ptx: &str, threads: u32, dq_base: Option<&str>) -> (String, Vec<String>) {
    let lines: Vec<&str> = ptx.lines().collect();
    let mut out = Vec::with_capacity(lines.len() + 64);
    let mut labels = Vec::new();
    let mut opened = false;
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if !opened && t == "{" && i > 0 && lines[..i].iter().rev().take(40).any(|l| l.contains(".entry")) {
            out.push(line.to_string());
            out.extend([
                ".reg .u32 %r_dbg, %r_dbg_k, %r_dbg_at;".to_string(),
                ".reg .u64 %rd_dbg_t, %rd_dbg_now, %rd_dbg_a, %rd_dbg_w0, %rd_dbg_w1, %rd_dbg_w2;".into(),
                "mov.u64 %rd_dbg_w0, 0;".into(),
                "mov.u64 %rd_dbg_w1, 0;".into(),
                "mov.u64 %rd_dbg_w2, 0;".into(),
                ".reg .pred %p_dbg;".into(),
                "mov.u32 %r_dbg, 0;".into(),
                "mov.u32 %r_dbg_k, 0;".into(),
                "mov.u64 %rd_dbg_t, %globaltimer;".into(),
            ]);
            opened = true;
            continue;
        }
        if dq_base.is_some() && t.starts_with("red.global.add") {
            continue;
        }
        if t == "ret;" || t.ends_with(" ret;") {
            if let Some(base) = dq_base {
                out.extend([
                    "mov.u32 %r_dbg_at, %tid.x;".to_string(),
                    "mul.wide.u32 %rd_dbg_a, %r_dbg_at, 4;".into(),
                    format!("add.u64 %rd_dbg_a, {base}, %rd_dbg_a;"),
                    "st.global.u32 [%rd_dbg_a], %r_dbg;".into(),
                    format!("st.global.u32 [%rd_dbg_a + {}], %r_dbg_k;", 4 * threads),
                    // Each wait's barrier as its thread last saw it, as it left the wait: 6 words a thread from `2 * threads`.
                    "mul.wide.u32 %rd_dbg_a, %r_dbg_at, 24;".into(),
                    format!("add.u64 %rd_dbg_a, {base}, %rd_dbg_a;"),
                    format!("st.global.u64 [%rd_dbg_a + {}], %rd_dbg_w0;", 8 * threads),
                    format!("st.global.u64 [%rd_dbg_a + {}], %rd_dbg_w1;", 8 * threads + 8),
                    format!("st.global.u64 [%rd_dbg_a + {}], %rd_dbg_w2;", 8 * threads + 16),
                ]);
            }
            out.push(line.to_string());
            continue;
        }
        // `@!%p bra L;` closing a loop from label `L` that waits on an mbarrier.
        if let Some(rest) = t.strip_prefix("@!") {
            if let Some((pred, target)) = rest.split_once(" bra ") {
                let target = target.trim_end_matches(';').trim();
                let from = lines[..i].iter().rposition(|l| l.trim() == format!("{target}:"));
                if let Some(from) = from.filter(|from| i - from < 12 && lines[*from..i].iter().any(|l| l.contains("mbarrier.try_wait") || l.contains("mbarrier.test_wait"))) {
                    let wait = lines[from..i].iter().find(|l| l.contains("mbarrier.try_wait") || l.contains("mbarrier.test_wait")).unwrap();
                    let addr = wait.split('[').nth(1).and_then(|rest| rest.split(']').next()).unwrap().to_string();
                    let bit = labels.len() as u32;
                    labels.push(target.to_string());
                    let ok = format!("{target}_DBG_OK{bit}");
                    out.extend([
                        format!("@{pred} bra {ok};"),
                        "mov.u64 %rd_dbg_now, %globaltimer;".to_string(),
                        "sub.u64 %rd_dbg_now, %rd_dbg_now, %rd_dbg_t;".into(),
                        "setp.lt.u64 %p_dbg, %rd_dbg_now, 2000000000;".into(),
                        format!("@%p_dbg bra {target};"),
                        "setp.eq.u32 %p_dbg, %r_dbg, 0;".into(),
                        "@%p_dbg add.u32 %r_dbg_k, %r_kidx, 1;".into(),
                        format!("or.b32 %r_dbg, %r_dbg, {};", 1u32 << bit.min(31)),
                        format!("{ok}:"),
                    ]);
                    if bit < 3 {
                        out.push(format!("ld.shared.u64 %rd_dbg_w{bit}, [{addr}];"));
                    }
                    continue;
                }
            }
        }
        out.push(line.to_string());
    }
    assert!(opened, "no entry body");
    (out.join("\n"), labels)
}

use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionSurface, emit_attention_ptx, products_family,
};
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::MmaDType;
use rime_facts::TargetSm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_runtime::{BufferDType, Scalar};

use crate::common::load;
use crate::device;

fn numbers(name: &str) -> Vec<u32> {
    std::env::var(name).unwrap().split(',').map(|n| n.trim().parse().unwrap()).collect()
}

#[test]
#[ignore = "one case of a backward on silicon"]
fn one_backward() {
    let (gpu, mut stream, target) = device();
    let target = if std::env::var("TARGET").is_ok_and(|target| target == "sm80") { TargetSm::Sm80 } else { target };
    let dtype = if std::env::var("DTYPE").unwrap() == "tf32" { MmaDType::Tf32 } else { MmaDType::Bf16 };
    let mask = if std::env::var("MASK").unwrap() == "causal" { AttentionMask::Causal } else { AttentionMask::Full };
    let [block_q, block_kv, cluster_ctas, stages] = numbers("TILE")[..] else { panic!("TILE") };
    let [heads, queries, keys, head_dim] = numbers("SHAPE")[..] else { panic!("SHAPE") };
    let family = products_family(NvidiaTargetFacts::for_sm(target).unwrap().family, dtype);
    let forward = std::env::var("DIRECTION").is_ok_and(|direction| direction == "fwd");
    let mut kernel = emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "hang".into(),
        target_sm: target,
        direction: if forward { AttentionDirection::Forward } else { AttentionDirection::BackwardDkvDq },
        dtype,
        block_q,
        block_kv,
        head_dim,
        value_dim: head_dim,
        stages,
        cluster_ctas,
        allow_nonportable_cluster: false,
        uses_cta_group_2: cluster_ctas == 2,
        uses_pdl: false,
        mask,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, dtype, head_dim),
        // `HIGHEST` `1`: TF32's products split in three, its staged tiles left as they land.
        surface: AttentionSurface { highest: std::env::var("HIGHEST").is_ok_and(|highest| highest == "1"), ..AttentionSurface::default() },
        kv_splits: 1,
        packed_heads: 1,
    })
    .unwrap();
    eprintln!("case {dtype:?} {mask:?} tile {block_q}x{block_kv} x{stages} shape {heads},{queries},{keys},{head_dim}: {} threads, {} bytes",
        kernel.threads_per_block, kernel.smem_bytes);
    let spins = std::env::var("SPINS").is_ok_and(|spins| spins == "1");
    let mut labels = Vec::new();
    if spins {
        let base = if forward { None } else { Some("%rd_dq_base") };
        let (ptx, waits) = give_up_spins(&kernel.ptx_text, kernel.threads_per_block, base);
        kernel.ptx_text = ptx;
        kernel.formal_abi.ptx_blake3 = rime_ptx::codegen::abi::compute_ptx_blake3(&kernel.ptx_text);
        labels = waits;
        eprintln!("waits that give up: {labels:?}");
    }
    // `KVLATE` `1`: the key tile's loads issued after the queries' first; `INITFENCE` `1`: `fence.mbarrier_init` after the
    // barriers' initialization; `KVBAR` `1`: the key tile's barrier at byte 512 of shared memory rather than 0.
    let variant = |name: &str| std::env::var(name).is_ok_and(|on| on == "1");
    if variant("KVLATE") {
        let lines: Vec<String> = kernel.ptx_text.lines().map(str::to_string).collect();
        let first = lines.iter().position(|l| l.contains("mbarrier.arrive.expect_tx") && l.contains("[%r_smem32]")).unwrap();
        let mut last = first;
        while lines[last + 1].contains("cp.async.bulk.tensor") && lines[last + 1].trim_end().ends_with("[%r_smem32];") {
            last += 1;
        }
        let moved: Vec<String> = lines[first..=last].to_vec();
        let mut rest: Vec<String> = lines[..first].iter().chain(&lines[last + 1..]).cloned().collect();
        let at = rest.iter().position(|l| l.trim() == "L_PREFILLED:").unwrap() + 1;
        rest.splice(at..at, moved);
        kernel.ptx_text = rest.join("\n");
        eprintln!("keys issued late: {} lines", last + 1 - first);
    }
    if variant("INITFENCE") {
        let lines: Vec<String> = kernel.ptx_text.lines().map(str::to_string).collect();
        let init = lines.iter().rposition(|l| l.contains("mbarrier.init")).unwrap();
        let fence = init + lines[init..].iter().position(|l| l.contains("fence.proxy.async")).unwrap();
        let mut out = lines.clone();
        out.insert(fence + 1, "fence.mbarrier_init.release.cluster;".into());
        kernel.ptx_text = out.join("\n");
        eprintln!("mbarrier_init fence");
    }
    if variant("KVBAR") {
        let text = kernel.ptx_text.replace("[%r_smem32], 1;", "[%r_smem32 + 512], 1;")
            .replace("[%r_smem32], 16384;", "[%r_smem32 + 512], 16384;")
            .replace("], [%r_smem32];", "], [%r_smem32 + 512];")
            .replace("[%r_smem32], 0;", "[%r_smem32 + 512], 0;");
        eprintln!("key barrier at 512: {} uses", text.matches("[%r_smem32 + 512]").count());
        kernel.ptx_text = text;
    }
    // `INVAL` `1`: the CTA meets before it returns, and thread 0 invalidates the barriers it initialized.
    if variant("INVAL") {
        let inits: Vec<String> = kernel
            .ptx_text
            .lines()
            .filter(|l| l.contains("mbarrier.init"))
            .filter_map(|l| l.split('[').nth(1).and_then(|rest| rest.split(']').next()).map(str::to_string))
            .collect();
        let mut out = Vec::new();
        for line in kernel.ptx_text.lines() {
            if line.trim() == "ret;" {
                out.push("bar.sync 0;".to_string());
                out.extend(inits.iter().map(|at| format!("@%p_w0 mbarrier.inval.shared::cta.b64 [{at}];")));
            }
            out.push(line.to_string());
        }
        kernel.ptx_text = out.join("\n");
        eprintln!("barriers invalidated before the return: {inits:?}");
    }
    // `UNALIGNED` `1`: every `bar.sync` as `barrier.sync`, which warps may reach at instructions of their own.
    if std::env::var("UNALIGNED").is_ok_and(|unaligned| unaligned == "1") {
        kernel.ptx_text = kernel.ptx_text.replace("bar.sync 0;", "barrier.sync 0;");
        eprintln!("barriers unaligned");
    }
    kernel.formal_abi.ptx_blake3 = rime_ptx::codegen::abi::compute_ptx_blake3(&kernel.ptx_text);
    let threads = kernel.threads_per_block as usize;
    // `CUBIN` `1`: machine code from the ptxas `DEW_PTXAS` names, rather than the driver's own compile of the PTX.
    let kernel = if std::env::var("CUBIN").is_ok_and(|cubin| cubin == "1") {
        let image = crate::common::image(&kernel);
        eprintln!("cubin of {}", std::env::var("DEW_PTXAS").unwrap_or_default());
        // SAFETY: rime-ptx emitted the PTX and its ABI together, and ptxas compiled that PTX.
        unsafe { rime_runtime::Kernel::load(&gpu, &image) }.unwrap()
    } else {
        load(&gpu, &kernel)
    };
    eprintln!("loaded");
    // `JITONLY` `1`: the driver's compile of the PTX alone, into its cache (`CUDA_CACHE_PATH`), with no launch.
    if std::env::var("JITONLY").is_ok_and(|only| only == "1") {
        eprintln!("compiled, not launched");
        return;
    }
    let dims = |count: u32| [u64::from(heads), u64::from(count), u64::from(head_dim)];
    let values = |count: u32, seed: usize| -> Vec<f32> {
        (0..(heads * count * head_dim) as usize).map(|i| ((i * 37 + i / 64 * 11 + seed) % 23) as f32 / 8.0 - 1.375).collect()
    };
    let mut upload = |count: u32, seed: usize| {
        let values = values(count, seed);
        if dtype == MmaDType::Tf32 {
            gpu.from_host(&mut stream, BufferDType::F32, &dims(count), &values).unwrap()
        } else {
            let bf16: Vec<u16> = values.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            gpu.from_host(&mut stream, BufferDType::Bf16, &dims(count), &bf16).unwrap()
        }
    };
    let [q, k, v, d_out] = [(queries, 1), (keys, 2), (keys, 5), (queries, 7)].map(|(count, seed)| upload(count, seed));
    let stats = [u64::from(heads), u64::from(queries)];
    // Each row's LSE (base 2) above its every score, so that no probability passes 1.
    let lse = gpu.from_host(&mut stream, BufferDType::F32, &stats, &vec![30.0f32; (heads * queries) as usize]).unwrap();
    let [tail, d_row] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &stats).unwrap());
    let dq = gpu.zeros(&mut stream, BufferDType::F32, &dims(queries)).unwrap();
    let [dk, dv] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &dims(keys)).unwrap());
    let scale = Scalar::F32(std::f32::consts::LOG2_E / (head_dim as f32).sqrt());
    if forward {
        let output = gpu.zeros(&mut stream, if dtype == MmaDType::Tf32 { BufferDType::F32 } else { BufferDType::Bf16 }, &dims(queries)).unwrap();
        let launch = kernel.launch(&[&q, &k, &v], &[&output, &lse, &tail], &[scale]).unwrap();
        eprintln!("launching");
        stream.run(launch).unwrap();
        stream.synchronize().unwrap();
        eprintln!("ended");
        return;
    }
    let launch = kernel.launch(&[&q, &k, &v, &d_out, &lse, &tail, &d_row, &dq], &[&dq, &dk, &dv], &[scale]).unwrap();
    eprintln!("launching");
    stream.run(launch).unwrap();
    stream.synchronize().unwrap();
    eprintln!("ended");
    if spins {
        let words: Vec<u32> = dq.to_host::<f32>(&mut stream).unwrap().into_iter().map(f32::to_bits).collect();
        let mut seen = std::collections::BTreeMap::<(u32, u32), Vec<usize>>::new();
        for tid in 0..threads {
            seen.entry((words[tid], words[threads + tid])).or_default().push(tid);
        }
        for ((bits, step), tids) in seen {
            let waits: Vec<&String> = labels.iter().enumerate().filter(|(i, _)| bits >> i & 1 == 1).map(|(_, l)| l).collect();
            eprintln!("threads {}..={} ({}): gave up {waits:?} first at step {}", tids[0], tids[tids.len() - 1], tids.len(), i64::from(step) - 1);
        }
        let mut raw = std::collections::BTreeMap::<Vec<u64>, Vec<usize>>::new();
        for tid in 0..threads {
            let at = 2 * threads + 6 * tid;
            let word = |w: usize| u64::from(words[at + 2 * w]) | u64::from(words[at + 2 * w + 1]) << 32;
            raw.entry((0..3).map(word).collect()).or_default().push(tid);
        }
        for (seen, tids) in raw {
            let shown: Vec<String> = seen.iter().map(|w| format!("{w:#018x}")).collect();
            eprintln!("threads {}..={} ({}): barriers as left {:?} = {shown:?}", tids[0], tids[tids.len() - 1], tids.len(), &labels[..labels.len().min(3)]);
        }
    }
}

/// Scratch: the waits `give_up_spins` finds in the TF32 backward of 32x32 tiles on Hopper, and its text about them.
#[test]
fn spins_give_up_where_they_wait() {
    let target = TargetSm::Sm90a;
    let family = products_family(NvidiaTargetFacts::for_sm(target).unwrap().family, MmaDType::Tf32);
    let kernel = emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "hang".into(),
        target_sm: target,
        direction: AttentionDirection::BackwardDkvDq,
        dtype: MmaDType::Tf32,
        block_q: 32,
        block_kv: 32,
        head_dim: 64,
        value_dim: 64,
        stages: 2,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_cta_group_2: false,
        uses_pdl: false,
        mask: AttentionMask::Full,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, MmaDType::Tf32, 64),
        surface: AttentionSurface::default(),
        kv_splits: 1,
        packed_heads: 1,
    })
    .unwrap();
    let (ptx, labels) = give_up_spins(&kernel.ptx_text, kernel.threads_per_block, Some("%rd_dq_base"));
    assert_eq!(labels.len(), 3, "{labels:?}");
    assert!(ptx.contains("%rd_dbg_t, %globaltimer"));
    // Each line that moves an mbarrier or a bulk copy, as a token: `E` expects bytes, `T` copies a box, `I` inits, `W`
    // waits, `A` arrives; with each map's box and swizzle, and the shared memory's alignment.
    let short = |text: &str| text.replace("%r_smem32", "s").replace("%r_", "").replace("%rd_", "");
    let tokens: Vec<String> = kernel
        .ptx_text
        .lines()
        .map(str::trim)
        .filter_map(|l| {
            let operands = l.split_once(' ').map_or("", |(_, rest)| rest).trim_end_matches(';');
            let brackets: Vec<&str> = operands.split('[').skip(1).map(|b| b.split(']').next().unwrap_or("")).collect();
            if l.contains("expect_tx") {
                Some(format!("E{}[{}]", operands.rsplit(',').next().unwrap_or("").trim(), short(brackets.first().copied().unwrap_or(""))))
            } else if l.contains("cp.async.bulk.tensor") {
                let map = brackets.get(1).and_then(|b| b.split(',').next()).unwrap_or("");
                Some(format!("T{}[{}]", short(map), short(brackets.last().copied().unwrap_or(""))))
            } else if l.contains("mbarrier.init") {
                Some(format!("I[{}]{}", short(brackets.first().copied().unwrap_or("")), operands.rsplit(',').next().unwrap_or("").trim()))
            } else if l.contains("mbarrier.try_wait") || l.contains("mbarrier.test_wait") {
                Some(format!("W[{}]", short(brackets.first().copied().unwrap_or(""))))
            } else if l.contains("mbarrier.arrive") {
                Some(format!("A[{}]", short(brackets.first().copied().unwrap_or(""))))
            } else if l.contains(".shared") && l.contains(".align") && !l.starts_with("ld") && !l.starts_with("st") {
                Some(format!("S({l})"))
            } else {
                None
            }
        })
        .collect();
    let boxes: Vec<String> = kernel
        .formal_abi
        .tma_expectations
        .iter()
        .map(|e| format!("p{}:{:?}x{}x{}:{:?}", e.param_index, e.data_type, e.box_dim[0], e.box_dim[1], e.swizzle))
        .collect();
    panic!("{} | {} | {}", boxes.join(" "), kernel.threads_per_block, tokens.join(" "));
}

/// The kernel of the TF32 backward of 32x32 tiles on Hopper for heads `head_dim` wide.
fn tf32_backward(head_dim: u32) -> rime_ptx::codegen::ir::GeneratedKernel {
    let target = TargetSm::Sm90a;
    let family = products_family(NvidiaTargetFacts::for_sm(target).unwrap().family, MmaDType::Tf32);
    emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "hang".into(),
        target_sm: target,
        direction: AttentionDirection::BackwardDkvDq,
        dtype: MmaDType::Tf32,
        block_q: 32,
        block_kv: 32,
        head_dim,
        value_dim: head_dim,
        stages: 2,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_cta_group_2: false,
        uses_pdl: false,
        mask: AttentionMask::Full,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, MmaDType::Tf32, head_dim),
        surface: AttentionSurface::default(),
        kv_splits: 1,
        packed_heads: 1,
    })
    .unwrap()
}

/// Of a kernel's text, each `bar.sync` (and warp-collective op) that some threads may not reach with the rest: inside a
/// forward branch, or a loop, whose predicate is made of the thread's index. With the branch's line and text.
fn barriers_apart(ptx: &str) -> Vec<String> {
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
    let regs = |text: &str| -> Vec<String> {
        text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '%' || c == '_' || c == '.'))
            .filter(|t| t.starts_with('%'))
            .map(|t| t.trim_end_matches('.').to_string())
            .collect()
    };
    let mut varying: std::collections::HashSet<String> = ["%tid.x", "%tid", "%laneid", "%warpid"].iter().map(|s| s.to_string()).collect();
    let mut grew = true;
    while grew {
        grew = false;
        for line in &lines {
            if line.ends_with(':') || line.starts_with('.') || line.starts_with("//") || line.contains(" bra ") || line.starts_with("bra") {
                continue;
            }
            let body = line.strip_prefix('@').map_or(*line, |rest| rest.split_once(' ').map_or("", |(_, r)| r));
            let Some((op, operands)) = body.split_once(' ') else { continue };
            if op.starts_with("st.") || op.starts_with("red.") || op.starts_with("bar") || op.starts_with("mbarrier") || op.starts_with("cp.") || op.starts_with("fence") {
                continue;
            }
            let mut all = regs(operands);
            if all.is_empty() {
                continue;
            }
            let dst = all.remove(0);
            // The destinations an mma or a vector load writes are their own; only those of plain instructions spread.
            if op.starts_with("mma") || op.starts_with("ld.shared") || op.starts_with("ld.global") || op.starts_with("ldmatrix") {
                continue;
            }
            if !varying.contains(&dst) && all.iter().any(|r| varying.contains(r) || r.starts_with("%tid")) {
                varying.insert(dst);
                grew = true;
            }
        }
    }
    let label_at: std::collections::HashMap<&str, usize> =
        lines.iter().enumerate().filter_map(|(i, l)| l.strip_suffix(':').map(|name| (name, i))).collect();
    let mut found = Vec::new();
    for (b, line) in lines.iter().enumerate() {
        let Some(rest) = line.strip_prefix('@') else { continue };
        let Some((pred, target)) = rest.split_once(" bra ") else { continue };
        let pred = pred.trim_start_matches('!');
        if !varying.contains(pred) {
            continue;
        }
        let target = target.trim_end_matches(';').trim();
        let Some(&t) = label_at.get(target) else { continue };
        let range = if t > b { b + 1..t } else { t..b };
        for i in range {
            let l = lines[i];
            if l.starts_with("bar.") || l.starts_with("barrier.") || l.contains("shfl.sync") || l.contains("vote.sync") || l.contains(".sync.aligned") && !l.starts_with("mma") && !l.starts_with("ldmatrix") {
                found.push(format!("{i}: `{l}` under {b}: `{line}` -> {t}"));
            }
        }
    }
    found
}

/// Scratch: the barriers of the TF32 backward that threads may reach apart, for heads 32, 64 and 128 wide.
#[test]
fn barriers_threads_reach_apart() {
    let mut report = Vec::new();
    for head_dim in [32, 64, 128] {
        let kernel = tf32_backward(head_dim);
        let apart = barriers_apart(&kernel.ptx_text);
        let bars = kernel.ptx_text.lines().filter(|l| l.trim().starts_with("bar.sync")).count();
        report.push(format!("D{head_dim}: {bars} bars, {} apart: {}", apart.len(), apart.iter().take(6).cloned().collect::<Vec<_>>().join(" ;; ")));
    }
    panic!("{}", report.join(" ## "));
}

/// Scratch: the shapes of instruction (numbers as `#`) the TF32 backward of heads 64 wide has and those of heads 32 and
/// 128 wide do not, with their counts.
#[test]
fn shapes_heads_64_alone_have() {
    let shapes = |head_dim: u32| -> std::collections::BTreeMap<String, usize> {
        let mut counts = std::collections::BTreeMap::new();
        for line in tf32_backward(head_dim).ptx_text.lines().map(str::trim) {
            let shape: String = line
                .chars()
                .map(|c| if c.is_ascii_digit() { '#' } else { c })
                .collect::<String>()
                .split('#')
                .filter(|p| !p.is_empty())
                .collect::<Vec<_>>()
                .join("#");
            *counts.entry(shape).or_insert(0) += 1;
        }
        counts
    };
    let (narrow, sixty_four, wide) = (shapes(32), shapes(64), shapes(128));
    let alone: Vec<String> = sixty_four
        .iter()
        .filter(|(shape, _)| !narrow.contains_key(*shape) && !wide.contains_key(*shape))
        .map(|(shape, n)| format!("{n}x `{shape}`"))
        .collect();
    let missing: Vec<String> = narrow
        .keys()
        .filter(|shape| wide.contains_key(*shape) && !sixty_four.contains_key(*shape))
        .map(|shape| format!("`{shape}`"))
        .collect();
    panic!("alone {}: {} ## missing {}: {}", alone.len(), alone.join(" ; "), missing.len(), missing.join(" ; "));
}

/// The SASS of the TF32 backward of heads 64 wide (`HIGHEST` its products split), by the ptxas `DEW_PTXAS` names and
/// an `nvdisasm` installed beside it: its registers, and its instructions from the start to the second wait on a barrier
/// (the queries', then the keys'), each `SYNCS`, `UTMALDG`, `BAR` and branch in full, the rest by opcode.
fn sass_before_keys(highest: bool, retries: bool) -> String {
    sass_of(highest, retries, None)
}

/// Window `window` of 11 whole instructions from the kernel's first `BAR.SYNC` on, with their indices.
fn sass_window(highest: bool, window: usize) -> String {
    sass_of(highest, false, Some(window))
}

fn sass_of(highest: bool, retries: bool, window: Option<usize>) -> String {
    let target = TargetSm::Sm90a;
    let family = products_family(NvidiaTargetFacts::for_sm(target).unwrap().family, MmaDType::Tf32);
    let kernel = emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "hang".into(),
        target_sm: target,
        direction: AttentionDirection::BackwardDkvDq,
        dtype: MmaDType::Tf32,
        block_q: 32,
        block_kv: 32,
        head_dim: 64,
        value_dim: 64,
        stages: 2,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_cta_group_2: false,
        uses_pdl: false,
        mask: AttentionMask::Full,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, MmaDType::Tf32, 64),
        surface: AttentionSurface { highest, ..AttentionSurface::default() },
        kv_splits: 1,
        packed_heads: 1,
    })
    .unwrap();
    let ptxas = std::path::PathBuf::from(std::env::var_os("DEW_PTXAS").expect("DEW_PTXAS"));
    let venv = ptxas.ancestors().nth(7).unwrap().to_path_buf();
    let dir = std::env::temp_dir().join(format!("rc55-sass-{highest}-{retries}-{window:?}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k.ptx"), &kernel.ptx_text).unwrap();
    let built = std::process::Command::new(&ptxas)
        .args(["-arch=sm_90a", "-v", "-o"])
        .arg(dir.join("k.cubin"))
        .arg(dir.join("k.ptx"))
        .output()
        .unwrap();
    let verbose = String::from_utf8_lossy(&built.stderr).to_string();
    assert!(built.status.success(), "ptxas: {verbose}");
    let regs = verbose.lines().find(|l| l.contains("registers")).unwrap_or("").trim().to_string();
    let pip = std::process::Command::new(venv.join("bin/pip"))
        .args(["install", "-q", "--disable-pip-version-check", "--no-deps", "nvidia-cuda-nvdisasm>=13,<14"])
        .output()
        .unwrap();
    assert!(pip.status.success(), "pip at {venv:?}: {}", String::from_utf8_lossy(&pip.stderr));
    let found = std::process::Command::new("find").arg(&venv).args(["-name", "nvdisasm", "-type", "f"]).output().unwrap();
    let nvdisasm = String::from_utf8_lossy(&found.stdout).lines().next().expect("nvdisasm").to_string();
    let sass = std::process::Command::new(&nvdisasm).arg("-c").arg(dir.join("k.cubin")).output().unwrap();
    let text = String::from_utf8_lossy(&sass.stdout).to_string();
    let code_of = |line: &str| -> Option<String> {
        let code = line.split("*/").nth(1)?.trim().trim_end_matches(" ;").trim_end_matches(';').trim().to_string();
        (!code.is_empty()).then_some(code)
    };
    if window == Some(99) {
        // Every instruction before the first barrier wait that writes a uniform register the key tile's copies read.
        let codes: Vec<String> = text.lines().filter_map(code_of).collect();
        let end = codes.iter().position(|c| c.contains("PHASECHK")).unwrap();
        let wanted = ["UR4,", "UR5,", "UR12,", "UR32,", "UR33,", "UR40,", "UR41,", "UR42,", "UR43,", "UR44,", "UP0,", "UR6,", "UR7,"];
        return codes[..end]
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                let words: Vec<&str> = c.split_whitespace().filter(|w| !w.starts_with('@')).collect();
                words.get(1).is_some_and(|dst| wanted.contains(dst)) || c.contains("VOTEU") || c.contains("S2UR")
            })
            .map(|(i, c)| format!("{i}: {}", c.split_whitespace().collect::<Vec<_>>().join(" ")))
            .collect::<Vec<_>>()
            .join(" | ");
    }
    if let Some(window) = window {
        let codes: Vec<String> = text.lines().filter_map(code_of).collect();
        // Windows from 50 on reach back before the barrier: 50 the 33 instructions before it, in three.
        let bar = codes.iter().position(|c| c.contains("BAR.SYNC")).unwrap();
        let from = if window >= 50 { bar - 33 + 11 * (window - 50) } else { bar + 11 * window };
        return codes[from..(from + 11).min(codes.len())]
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{}: {}", from + i, c.split_whitespace().collect::<Vec<_>>().join(" ")))
            .collect::<Vec<_>>()
            .join(" | ");
    }
    if retries {
        // Each barrier wait's instruction with the three after it, wherever ptxas put it.
        let codes: Vec<String> = text.lines().filter_map(code_of).collect();
        let mut seen = Vec::new();
        for (i, code) in codes.iter().enumerate() {
            if code.contains("PHASECHK") {
                let after: Vec<String> = codes[i + 1..(i + 4).min(codes.len())].iter().map(|c| c.replace("  ", " ")).collect();
                seen.push(format!("{i}: {} -> {}", code.replace("SYNCS.", "S."), after.join(" ; ")));
            }
        }
        return seen.join(" || ");
    }
    let mut waits = 0;
    let mut shown = Vec::new();
    let mut met = false;
    for line in text.lines() {
        let Some(code) = line.split("*/").nth(1).map(str::trim) else { continue };
        let code = code.trim_end_matches(" ;").trim_end_matches(';').trim();
        if code.is_empty() {
            continue;
        }
        let op = code.split_whitespace().find(|t| !t.starts_with('@')).unwrap_or("");
        met |= op.starts_with("SYNCS.PHASECHK") || op.starts_with("SYNCS.ARRIVE") && waits > 0;
        if op.starts_with("SYNCS.PHASECHK") && waits == 0 {
            shown.push("##".into());
        }
        if !met {
            continue;
        }
        let full = op.starts_with("SYNCS") || op.starts_with("BAR") || op.starts_with("BRA") || op.starts_with("FENCE") || op.starts_with("ISETP") || op.starts_with("NANOSLEEP")
            || op.starts_with("UBLKCP") || op.starts_with("UTMALDG") || op.starts_with("WARPSYNC") || op.starts_with("ELECT");
        shown.push(if full { code.replace("  ", " ").replace("SYNCS.", "S.").replace("DEFER_BLOCKING", "") } else { op.to_string() });
        if op.starts_with("SYNCS.PHASECHK") {
            waits += 1;
        }
        if waits >= 2 && shown.len() > 60 {
            break;
        }
    }
    // Opcodes alone run together: `IMAD*3`.
    let mut runs: Vec<(String, usize)> = Vec::new();
    for each in shown {
        match runs.last_mut() {
            Some((last, n)) if *last == each => *n += 1,
            _ => runs.push((each, 1)),
        }
    }
    let body: Vec<String> = runs.into_iter().map(|(each, n)| if n > 1 { format!("{each}*{n}") } else { each }).collect();
    format!("{regs} || {}", body.join(" | "))
}

/// Scratch: the SASS of the waits of the TF32 backward of heads 64 wide that never ends on an H100.
#[test]
fn sass_before_keys_rounded() {
    panic!("{}", sass_before_keys(false, false));
}

/// Scratch: the same of the one whose products split, which ends.
#[test]
fn sass_before_keys_split() {
    panic!("{}", sass_before_keys(true, false));
}

/// Scratch: every barrier wait of the one that never ends, with what follows it.
#[test]
fn sass_before_keys_rounded_retries() {
    panic!("{}", sass_before_keys(false, true));
}

/// Scratch: the same of the one that ends.
#[test]
fn sass_before_keys_split_retries() {
    panic!("{}", sass_before_keys(true, true));
}

/// Scratch: window 0 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_0() {
    panic!("{}", sass_window(false, 0));
}

/// Scratch: window 1 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_1() {
    panic!("{}", sass_window(false, 1));
}

/// Scratch: window 2 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_2() {
    panic!("{}", sass_window(false, 2));
}

/// Scratch: window 3 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_3() {
    panic!("{}", sass_window(false, 3));
}

/// Scratch: window 4 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_4() {
    panic!("{}", sass_window(false, 4));
}

/// Scratch: window 5 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_5() {
    panic!("{}", sass_window(false, 5));
}

/// Scratch: window 6 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_6() {
    panic!("{}", sass_window(false, 6));
}

/// Scratch: window 7 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_7() {
    panic!("{}", sass_window(false, 7));
}

/// Scratch: window 8 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_8() {
    panic!("{}", sass_window(false, 8));
}

/// Scratch: window 9 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_9() {
    panic!("{}", sass_window(false, 9));
}

/// Scratch: window 10 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_10() {
    panic!("{}", sass_window(false, 10));
}

/// Scratch: window 11 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_11() {
    panic!("{}", sass_window(false, 11));
}

/// Scratch: window 12 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_12() {
    panic!("{}", sass_window(false, 12));
}

/// Scratch: window 13 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_13() {
    panic!("{}", sass_window(false, 13));
}

/// Scratch: window 14 of the SASS of the TF32 backward that never ends, from its first barrier.
#[test]
fn sass_window_rounded_14() {
    panic!("{}", sass_window(false, 14));
}

/// Scratch: what writes the registers the key tile's copies read, in the TF32 backward that never ends.
#[test]
fn sass_window_rounded_regs() {
    panic!("{}", sass_window(false, 99));
}

/// Scratch: window 50 of the SASS of the TF32 backward that never ends, before its first barrier.
#[test]
fn sass_window_rounded_50() {
    panic!("{}", sass_window(false, 50));
}

/// Scratch: window 50 of the SASS of the TF32 backward whose products split, which ends.
#[test]
fn sass_window_split_50() {
    panic!("{}", sass_window(true, 50));
}

/// Scratch: window 51 of the SASS of the TF32 backward that never ends, before its first barrier.
#[test]
fn sass_window_rounded_51() {
    panic!("{}", sass_window(false, 51));
}

/// Scratch: window 51 of the SASS of the TF32 backward whose products split, which ends.
#[test]
fn sass_window_split_51() {
    panic!("{}", sass_window(true, 51));
}

/// Scratch: window 52 of the SASS of the TF32 backward that never ends, before its first barrier.
#[test]
fn sass_window_rounded_52() {
    panic!("{}", sass_window(false, 52));
}

/// Scratch: window 52 of the SASS of the TF32 backward whose products split, which ends.
#[test]
fn sass_window_split_52() {
    panic!("{}", sass_window(true, 52));
}

/// Scratch: window 0 of the SASS of the TF32 backward whose products split, which ends.
#[test]
fn sass_window_split_0() {
    panic!("{}", sass_window(true, 0));
}

/// Scratch: window 1 of the SASS of the TF32 backward whose products split, which ends.
#[test]
fn sass_window_split_1() {
    panic!("{}", sass_window(true, 1));
}

/// Scratch: window 2 of the SASS of the TF32 backward whose products split, which ends.
#[test]
fn sass_window_split_2() {
    panic!("{}", sass_window(true, 2));
}
