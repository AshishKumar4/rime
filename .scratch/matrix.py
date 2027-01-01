import concurrent.futures as cf
import csv
import json
import hashlib
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import time

out = Path(os.environ['REPORT'])
root = Path(os.environ['RUNNER_TEMP'])
arch = {'h100': 'sm_90a', 'b200': 'sm_100a', 'b300': 'sm_103a'}
cases = ['dense', 'gmm', 'tgmm', 'rows', 'loops']
cases += [f'{kind}_{d}' for kind in ['fwd','bwd','decode'] for d in [64,128,256]]
cases += [f'{kind}_{stage}' for kind in ['gdn','kda'] for stage in ['h','wu','o','dqdh','wy','wub']]
sides = ['base','head']
bins = dict(zip(sides,sys.argv[1:],strict=True))
workers = int(os.environ['NVGPU_LEAN_WORKERS'])
cache=Path(os.environ['RIME_SCRATCH_CACHE'])/'ptx-opt-cycles'
cache.mkdir(exist_ok=True)
bench_id=hashlib.sha256((Path(__file__).parent/'bench.rs').read_bytes()).hexdigest()

def run(side,gpu,case,dump):
    stem=f'{side}-{gpu}-{case}'
    env=dict(os.environ, CASE=case, OUT=str(root/stem), NVGPU_LEAN_GPU=gpu, NVGPU_LEAN_WORKERS='1', NVGPU_LEAN_VERBOSE='1', NVGPU_LEAN_TIMED='1')
    if dump: env['DUMP']='1'
    log=out/(stem+('.dump' if dump else '.log'))
    ptx=root/f'{stem}.ptx'
    if not dump:
        key=hashlib.sha256(ptx.read_bytes()).hexdigest()
        saved=cache/f'{gpu}-{case}-{bench_id}-{key}-d023d0bb7290-serial.json'
        if saved.exists():
            return tuple(json.loads(saved.read_text()))
    with log.open('w') as f:
        subprocess.run([bins[side],'--exact','launch','--nocapture'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    if not dump:
        data=(root/f'{stem}.raw').read_bytes()
        cycles=re.findall(r'(\d+)\s+device cycles', log.read_text())
        assert data and len(cycles)==1, (stem,cycles)
        result=int(cycles[0]),hashlib.sha256(data).hexdigest()
        saved.write_text(json.dumps(result))
        return result
    start=time.perf_counter_ns()
    p=subprocess.run([os.environ['DEW_PTXAS'],'-v','--gpu-name='+arch[gpu],'-o','/dev/null',ptx],capture_output=True,text=True)
    elapsed=time.perf_counter_ns()-start
    (out/(stem+'.asm')).write_text(p.stderr)
    p.check_returncode()
    regs=int(re.search(r'Used\s+(\d+)\s+registers',p.stderr)[1])
    spills=sum(map(int,re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',p.stderr).groups()))
    return hashlib.sha256(ptx.read_bytes()).hexdigest(),regs,spills,elapsed

def pair(key):
    gpu,case=key
    metrics=[run(side,gpu,case,True) for side in sides]
    if metrics[0][:3] == metrics[1][:3]:
        return *key,*metrics[0],*metrics[1],0,0,'same PTX','same PTX'
    (base,bits),(head,new)=[run(side,gpu,case,False) for side in sides]
    if bits!=new:
        raw=[root/f'{side}-{gpu}-{case}.raw' for side in sides]
        if all(f.exists() for f in raw):
            a,b=[f.read_bytes() for f in raw]
            assert len(a)==len(b)
            first=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
            pos=first//4*4
            print('DIFF',key,len(a),first,sum(x!=y for x,y in zip(a,b)),a[pos:pos+16].hex(),b[pos:pos+16].hex(),flush=True)
    return *key,*metrics[0],*metrics[1],base,head,bits,new

bad=[]
with (out/'cycles.csv').open('w') as f, cf.ThreadPoolExecutor(max_workers=workers) as pool:
    w=csv.writer(f)
    w.writerow(['gpu','case']+[s+'_'+v for s in sides for v in ['ptx','regs','spill','ns']]+['base_cycles','head_cycles','base_bits','head_bits'])
    jobs={pool.submit(pair,(gpu,case)):(gpu,case) for case,gpu in itertools.product(sorted(cases,key=lambda case: not case.startswith('bwd')),arch)}
    for j in cf.as_completed(jobs):
        try: row=j.result()
        except Exception as err:
            bad.append((jobs[j],str(err)))
            continue
        w.writerow(row); f.flush()
        if row[8] or row[10]<row[11] or row[12]!=row[13]: bad.append(row)
        print(row[:2],row[3:5],row[7:9],row[10:12],row[12]==row[13],flush=True)
print('pairs',len(jobs),'failures',len(bad))
for entry in bad: print('FAIL',entry)
sys.exit(bool(bad))
