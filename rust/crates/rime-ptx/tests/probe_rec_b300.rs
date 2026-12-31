use rime_facts::TargetSm;
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::chunk_fwd::emit_recurrence_chunk_fwd_h_ptx_with_facts;
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, RecurrenceKernelKind, RecurrencePlanRequest,
    emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts,
};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::cubin::audit_sass;
use rime_ptx::ptxas::{
    assemble_ptx, ptxas_scratch_dir, resolve_nvdisasm_beside, resolve_ptxas_from_env,
};
use std::path::Path;

fn make_spec(
    sm: TargetSm,
    kind: RecurrenceKernelKind,
    decay: DecayKind,
    vb: u32,
    token_tape: bool,
) -> ChunkRecurrenceBwdSpec {
    let mut spec = ChunkRecurrenceBwdSpec::plain(
        sm,
        ReductionIoDType::Bf16,
        RecurrencePlanRequest {
            kind,
            dtype: MmaDType::Bf16,
            decay,
            delta_rule: true,
            batch: 2,
            seq_len: 32768,
            num_heads: 32,
            key_dim: 128,
            value_dim: 128,
            conv_width: 0,
            has_skip: false,
            has_state_in: false,
            has_state_out: false,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: false,
            requested_chunk_size: 64,
            requested_value_block: vb,
        },
    );
    spec.requested_key_heads = 16;
    spec.token_tape = token_tape;
    spec
}

#[test]
fn probe_mpf42_recurrence_ptxas_and_sass() {
    let ptxas = resolve_ptxas_from_env().unwrap().expect("DEW_PTXAS required");
    let nvdisasm = resolve_nvdisasm_beside(&ptxas).unwrap();
    let scratch = ptxas_scratch_dir(Path::new(env!("CARGO_TARGET_TMPDIR"))).unwrap();

    let sms = [
        TargetSm::Sm80,
        TargetSm::Sm86,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ];

    println!("=== cfwd_h & cbwd_dqdh probe (B=2, T=32768, Hk=16, Hv=32, Dk=128, Dv=128, bf16, delta=true) ===");
    for sm in sms {
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        for (label, kind, decay, vb) in [
            ("cfwd_h auto", RecurrenceKernelKind::ChunkState, DecayKind::PerHead, 0),
            ("cfwd_h bv64 phd", RecurrenceKernelKind::ChunkState, DecayKind::PerHead, 64),
            ("cfwd_h bv32 phd", RecurrenceKernelKind::ChunkState, DecayKind::PerHead, 32),
            ("cfwd_h bv64 nod", RecurrenceKernelKind::ChunkState, DecayKind::None, 64),
            ("cbwd_dqdh auto", RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerHead, 0),
            ("cbwd_dqdh bv64 phd", RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerHead, 64),
            ("cbwd_dqdh bv32 phd", RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerHead, 32),
            ("cbwd_dqdh bv64 nod", RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::None, 64),
        ] {
            let spec = make_spec(sm, kind, decay, vb, true);
            let res = match kind {
                RecurrenceKernelKind::ChunkState => emit_recurrence_chunk_fwd_h_ptx_with_facts(spec, facts),
                RecurrenceKernelKind::ChunkBwdDqDh => emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(spec, facts),
                _ => unreachable!(),
            };
            let Ok(k) = res else {
                println!("{sm:?}\t{label}\tERR={:?}", res.err());
                continue;
            };
            let ptx = k.module.render();
            let has_carry_regs = ptx.contains("%f_carry0");
            let n_bar = ptx.matches("bar.sync 0;").count();
            let n_fence = ptx.matches("fence.proxy.async").count();
            let asm = assemble_ptx(&ptxas, sm, &ptx, &scratch, &[], &k.module.kernels[0].name).unwrap();
            let sass_str = if let Some(ref dis) = nvdisasm {
                let rep = audit_sass(dis, &asm.cubin, sm).unwrap();
                format!(
                    "ur_spill={}/{} wgmma={}/{} insns={}",
                    rep.ur_spill_stores, rep.ur_spill_loads, rep.wgmma_insns, rep.wgmma_depbars, rep.total_insns
                )
            } else {
                "no_nvdisasm".into()
            };
            let max_ctas_smem = facts.smem_per_sm / (k.smem_bytes + facts.reserved_smem_per_cta);
            println!(
                "{sm:?}\t{label:<18}\tbv={:?}\tcarry_reg={has_carry_regs}\tsmem={:<6}\tctas_smem={max_ctas_smem}\tregs={:<3}\tspill={}/{}\tframe={}\tbars={n_bar}\tfences={n_fence}\t{sass_str}",
                k.formal_abi.grid_rules[0],
                k.smem_bytes,
                asm.stats.registers_per_thread,
                asm.stats.spill_stores_bytes,
                asm.stats.spill_loads_bytes,
                asm.stats.stack_frame_bytes,
            );
        }
    }
}
