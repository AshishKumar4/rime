import concurrent.futures as cf,hashlib,itertools,os,sys,subprocess,re,json
from pathlib import Path
out=Path(os.environ['REPORT']);root=Path(os.environ['RUNNER_TEMP']); workers=int(os.environ['NVGPU_LEAN_WORKERS'])
sequence='entry idle_barriers common_prefixes test_ahead loops dominated simplify remove_dead sink allocate'.split()
gpus={'h100':'sm_90a','b200':'sm_100a','b300':'sm_103a'}
cases=['dense','gmm','tgmm','rows','loops']+[f'{kind}_{d}' for kind in ('fwd','bwd','decode') for d in (64,128,256)]+[f'{kind}_{stage}' for kind in ('gdn','kda') for stage in ('h','wu','o','dqdh','wy','wub')]
def profile(one):
    gpu,case=one
    stem=f'{gpu}-{case}'
    env=dict(os.environ, CASE=case, OUT=str(root/stem), HISTORY=str(root/stem), DUMP='1', NVGPU_LEAN_GPU=gpu,NVGPU_LEAN_WORKERS='1')
    with (out/(stem+'.log')).open('w') as log:subprocess.run([sys.argv[1],'--exact','launch','--nocapture'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    images={}; report=[]
    for s in sequence:
        p=root/f'{stem}-{s}.ptx'; h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h not in images:
            image=root/f'{stem}.cubin'
            run=subprocess.run([os.environ['DEW_PTXAS'],'-v','--gpu-name='+gpus[gpu],'-o',image,p],capture_output=True,text=True,check=True)
            key=hashlib.sha256(image.read_bytes()).hexdigest()[:12]; regs=re.search(r'Used\s+(\d+)\s+registers',run.stderr)[1]
            images[h]=s
            report.append((s,key,regs))
            if s in ('entry','simplify','sink','allocate','common_prefixes','remove_dead','loops','dominated'):
                (out/p.name).write_bytes(p.read_bytes())
    print(gpu,case,' '.join(f'{s}={k}/{r}' for s,k,r in report),flush=True)
fail=[]
with cf.ThreadPoolExecutor(max_workers=workers) as pool:
    jobs={pool.submit(profile,item):item for item in itertools.product(gpus,cases)}
    for j in cf.as_completed(jobs):
        if j.exception():fail.append((jobs[j],j.exception()))
print('failures',fail)

def numeric(arg):
    stage,check=arg; gpu='b300'; case='gdn_wub'
    p=root/f'{gpu}-{case}-{stage}.ptx'; tgt=f'{stage}-{check}'
    env=dict(os.environ,CASE=case,OUT=str(root/tgt),SNAPSHOT=str(p),NVGPU_LEAN_GPU=gpu,NVGPU_LEAN_WORKERS='1',NVGPU_LEAN_VERBOSE='1',NVGPU_LEAN_TIMED='1')
    if check=='hazard':env['NVGPU_LEAN_RACES']='1'
    with (out/(tgt+'.log')).open('w') as log:subprocess.run([sys.argv[1],'--exact','launch','--nocapture'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    data=(root/f'{tgt}.raw').read_bytes()
    print('NUMERIC',tgt,hashlib.sha256(data).hexdigest(),data[:12].hex(),flush=True)
    return hashlib.sha256(data).hexdigest()
with cf.ThreadPoolExecutor(max_workers=workers) as pool:
    runs=[(s,'a') for s in ('entry','loops','simplify','remove_dead','sink','allocate')]+[('entry','b'),('allocate','b'),('allocate','hazard')]
    jobs={pool.submit(numeric,key):key for key in runs}
    for job in cf.as_completed(jobs):job.result()
