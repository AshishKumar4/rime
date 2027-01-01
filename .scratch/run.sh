#!/bin/bash
set -euo pipefail
out=$PWD/.scratch/out
mkdir -p "$out"
export OUT=$out NVGPU_LEAN_WORKERS=$(nproc)
status=0
sha=48ce67a0616b3f987b987b7902124453681d55e9
git fetch -q --depth=1 origin "$sha"
git worktree add --detach "$RUNNER_TEMP/candidate" "$sha"
cd "$RUNNER_TEMP/candidate"
uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps nvidia-cuda-nvcc==13.4.92 nvidia-cuda-runtime==13.4.92
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-ptx -p rime-pjrt --lib --no-fail-fast -- \
    codegen::opt::tests:: a_deterministic_backward_gathers_a_shared_bias_gradient \
    a_split_pairs_finish_takes_the_epilogue_from_its_parts_sums_behavioral_ptx_eval \
    a_wy_key_launch_reserves_its_copies_tiles_only_where_it_copies_ahead \
    a_diagonal_walk_at_a_training_shape_certifies_on_its_whole_grid \
    k_major_unbatched_dots_use_single_group_tgmm_or_keep_b_kn > "$out/targeted.txt" 2>&1 || status=$?
python3 - <<'PY'
from pathlib import Path
p=Path('rust/crates/rime-ptx/src/codegen/opt/mod.rs')
s=p.read_text()
start=s.index('    memory::idle_barriers')
end=s.index('    code.lower',start)
body='''    let report = |stage: &str, code: &cfg::Function| {
        let mut snapshot = kernel.clone();
        code.lower(&mut snapshot);
        let module = crate::codegen::ir::PtxModule {
            ptx_version: (9, 0), target_sm: facts.target_sm,
            kernels: vec![snapshot], mma_throughput: false,
        };
        let path = format!("{}/{}-{}.ptx", std::env::var("OUT").unwrap(), kernel.name, stage);
        std::fs::write(path, module.emit_text().unwrap()).unwrap();
    };
    report("entry", &code);
'''
for line in s[start:end].splitlines():
    body+=line+'\n'
    body+='    report("'+line.split('::')[-1].split('(')[0]+'", &code);\n'
p.write_text(s[:start]+body+s[end:])
cfg=p.with_name('cfg.rs')
cfg.write_text(cfg.read_text().replace('pub fn lower(self,', 'pub fn lower(&self,').replace('for block in self.blocks {','for block in self.blocks.iter().cloned() {').replace('#[derive(Default)]','#[derive(Clone, Default)]'))
case=Path('rust/crates/rime-ptx/tests/ptxas_codegen_cert.rs').read_text()
attention=case[case.index('        let kind = if dir ==',case.index('// Blackwell `cta_group::2` single-pass 128x128 backward')):]
attention=attention[:attention.index('        check_clean_cubin(')]
sort=case[case.index('                let nodes = [0, 1].map(|input|',case.index('("sort_large",')):]
sort=sort[:sort.index('                check_clean_cubin(')]
Path('rust/crates/rime-ptx/tests/profile.rs').write_text(case[:case.index('fn resolve_ptxas()')]+'''
#[test] fn record() {
 let (sm,dir,bq,bkv,hd,st,cg2,split_grads)=(TargetSm::Sm90a,AttentionDirection::BackwardDkvDq,64u32,128u32,128u32,2u32,false,true);
'''+attention+'''
 let sm=TargetSm::Sm120a;
 let facts=NvidiaTargetFacts::for_sm(sm).unwrap(); let label="sort";
 let of=vec![Ty::U8]; let lines=1u64; let left=3u64<<30;
 let pass=loops::passes(left,left,1,&facts).unwrap()[0];
'''+sort+'''
 let row=emit_mhc_stream_mix_ptx_with_options(MhcStreamMixSpec{target_sm:sm, io_dtype:ReductionIoDType::Bf16,branch_dtype:ReductionIoDType::Bf16,kind:StreamMixKind::MemoryBlend,streams:4,backward:true,uses_pdl:true,threads_per_block:256,row_width_hint:2560}, MhcStreamMixOptions::default(), facts).unwrap();
}
''')
PY
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-ptx --test profile > "$out/build.log" 2>&1 || { tail -60 "$out/build.log"; exit 1; }
python3 - <<'PY'
import os,concurrent.futures,subprocess,hashlib,sys
sys.stdout=open(os.path.join(os.environ["OUT"],"profile.txt"),"w")
from pathlib import Path
out=Path(os.environ['OUT']); unique={}
for p in sorted(out.glob('*.ptx')):
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    print(p.name,len(p.read_bytes()),h[:12]); unique.setdefault(h,p)
def run(kv):
    h,p=kv
    sm=next(l.split()[1] for l in p.read_text().splitlines() if l.startswith('.target'))
    res=subprocess.run([os.environ['DEW_PTXAS'],'--gpu-name='+sm,'-v',p,'-o','/dev/null'],capture_output=True,text=True)
    print(h[:12],res.stderr,flush=True);res.check_returncode()
with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ['NVGPU_LEAN_WORKERS'])) as pool:list(pool.map(run,unique.items()))
PY
if (( status )); then tail -55 "$out/targeted.txt"; fi
exit "$status"
