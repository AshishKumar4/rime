//! Scratch: every tile `time_attention` sweeps by default, emitted for sm_103a and assembled by ptxas.
use std::path::PathBuf;

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{AttentionCodegenSpec, AttentionDirection, AttentionMask, emit_attention_ptx};
use rime_ptx::codegen::ir::{MmaDType, SwizzleMode};
use rime_ptx::ptxas::assemble_ptx;

#[test]
fn sweep() {
    let ptxas = PathBuf::from(std::env::var("DEW_PTXAS").unwrap());
    let scratch = PathBuf::from(std::env::var("RUNNER_TEMP").unwrap()).join("sweep");
    std::fs::create_dir_all(&scratch).unwrap();
    let sm = TargetSm::Sm103a;
    for head_dim in [64u32, 128] {
        for mask in [AttentionMask::Full, AttentionMask::Causal] {
            for [block_q, ctas] in [[64u32, 1u32], [128, 1], [256, 1], [256, 2]] {
                for block_kv in [64u32, 128, 256] {
                    for stages in [2u32, 3] {
                        let spec = AttentionCodegenSpec {
                            symbol: format!("attention_{block_q}_{block_kv}_{ctas}_{stages}"),
                            target_sm: sm,
                            direction: AttentionDirection::Forward,
                            dtype: MmaDType::Bf16,
                            block_q,
                            block_kv,
                            head_dim,
                            stages,
                            cluster_ctas: ctas,
                            allow_nonportable_cluster: false,
                            uses_cta_group_2: ctas == 2,
                            uses_pdl: false,
                            mask,
                            softcap: false,
                            gqa_ratio: 1,
                            swizzle: SwizzleMode::B128,
                        };
                        let at = format!("hd{head_dim} {mask:?} {block_q}/{block_kv}/{ctas}/{stages}");
                        let started = std::time::Instant::now();
                        match emit_attention_ptx(&spec) {
                            Err(why) => println!("SWEEP {at} skip: {why}"),
                            Ok(kernel) => match assemble_ptx(&kernel.ptx_text, sm, &ptxas, &scratch, &[]) {
                                Ok(done) => println!(
                                    "SWEEP {at} ok {:.1}s {:?} notes {:?}",
                                    started.elapsed().as_secs_f64(),
                                    done.info.kernels,
                                    done.notes
                                ),
                                Err(why) => println!("SWEEP {at} PTXAS FAILED: {why}"),
                            },
                        }
                    }
                }
            }
        }
    }
}
