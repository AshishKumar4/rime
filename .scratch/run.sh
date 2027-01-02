#!/bin/bash
set -euo pipefail
out=$PWD/.scratch/out
mkdir -p "$out"
export OUT=$out NVGPU_LEAN_WORKERS=$(nproc)
status=0
export RUN_DIR=$PWD/.scratch
sha=2727ef8fd19cb7ccf74c1217835cfb197dc0468d
git fetch -q --depth=1 origin "$sha"
git worktree add --detach "$RUNNER_TEMP/candidate" "$sha"
cd "$RUNNER_TEMP/candidate"
uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps nvidia-cuda-nvcc==13.4.92 nvidia-cuda-runtime==13.4.92
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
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
    body+=(Path(__import__("os").environ["RUN_DIR"])/"isolate.rs").read_text() if "gvn::simplify" in line else line+"\n"
    body+='    report("'+line.split('::')[-1].split('(')[0]+'", &code);\n'
p.write_text(s[:start]+body+s[end:])
cfg=p.with_name('cfg.rs')
cfg.write_text(cfg.read_text().replace('pub fn lower(self,', 'pub fn lower(&self,').replace('for block in self.blocks {','for block in self.blocks.iter().cloned() {').replace('#[derive(Default)]','#[derive(Clone, Default)]'))
case=Path('rust/crates/rime-ptx/tests/ptxas_codegen_cert.rs').read_text()
lines=case.splitlines(keepends=True)
def code(i,j): return ''.join(lines[i-1:j])
part=code(6989,7005)+code(7008,7041)+"if ty==Ty::F32 { loops::emit(&kernels.last().unwrap().1,TargetSm::Sm120a).unwrap(); } }"
Path('rust/crates/rime-ptx/tests/profile.rs').write_text(case[:case.index('fn resolve_ptxas()')]+'#[test] fn record() {\n'+part+'}\n')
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
    res.check_returncode();print("DETAIL",p.name,h[:12],next(x.strip() for x in res.stderr.splitlines() if "stack frame" in x),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ['NVGPU_LEAN_WORKERS'])) as pool:list(pool.map(run,unique.items()))
PY
if (( status )); then tail -55 "$out/targeted.txt"; fi
exit "$status"
