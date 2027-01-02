from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, os, re, subprocess, sys

out, cache = map(Path, sys.argv[1:3])
cores = int(sys.argv[3])
binaries = {s: (out / (s + ".bin")).read_text().strip() for s in ("parent","head")}
with (out / "isa-floor.log").open("w") as verdict:
    for side,binary in binaries.items():
        probe = subprocess.run([binary, "report_version","--nocapture"], check=True, capture_output=True, text=True)
        cases = re.findall(r"TARGET (sm_120a?) (\d+\.\d+)",probe.stderr)
        assert len(cases)==2,cases
        for arch,version in cases:
            ptx=cache / (arch+".ptx")
            ptx.write_text(f".version {version}\n.target {arch}\n.address_size 64\n.visible .entry ground() {{ret;}}\n")
            run = subprocess.run([os.environ["DEW_PTXAS"],"-arch="+arch, str(ptx),"-o","/dev/null"],capture_output=True,text=True)
            print(side,arch,version,"exit",run.returncode,run.stderr,file=verdict,flush=True)
            run.check_returncode()
targets = {"b300":"sm_103a", "b200":"sm_100a", "h100":"sm_90a"}
def run(side, gpu, case=None):
    prefix = f"{side}_{gpu}"
    dest = cache / prefix
    dest.mkdir(exist_ok=True)
    log = out / f"{prefix}_{case or 'digest'}.log"
    env = dict(os.environ, NVGPU_LEAN_GPU=gpu, NVGPU_LEAN_WORKERS="4" if case else "1")
    if case:
        env["TSIM_ONLY_CASE"] = case
    else:
        env.pop("NVGPU_LEAN_TIMED",None)
        env.update(PTX_SAVE_DIR=str(dest), TSIM_DUMP_HASHES_ONLY="1")
    with log.open("w") as f:
        subprocess.run([binaries[side],"--test-threads=1","--nocapture"],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    output = log.read_text()
    if case:
        counts = [int(x) for x in re.findall(r"(\d+)\s+device cycles",output)]
        assert counts and min(counts)>0, log
        return sum(counts)
    rows = re.findall(r"HASH (\S+) ([^\n]+)",output)
    assert len(rows)==len(dict(rows)) and rows, log
    return dict(rows)
def assemble(args):
    side,gpu,case = args
    paths = sorted((cache/f"{side}_{gpu}").glob(f"{case}.*ptx"))
    assert paths, args
    report = []
    for path in paths:
        binary = path.with_suffix(".cubin")
        command = [os.environ["DEW_PTXAS"], "-v", "-arch="+targets[gpu], str(path), "-o", str(binary)]
        result = subprocess.run(command, capture_output=True, text=True)
        log = result.stderr + result.stdout
        (out/f"asm_{side}_{gpu}_{path.stem}.log").write_text(log)
        result.check_returncode()
        regs = re.findall(r"Used\s+(\d+)\s+registers",log)
        spills = re.findall(r"(\d+) bytes spill (?:stores|loads)",log)
        assert regs and spills, args
        sass = subprocess.run([os.environ["DEW_NVDISASM"], str(binary)], capture_output=True, text=True, check=True)
        ur = [l.strip() for l in sass.stdout.splitlines() if "MOV.SPILL" in l or "R2UR.FILL" in l]
        if ur:
            (out/f"uniform_{side}_{gpu}_{path.stem}.log").write_text("\n".join(ur))
        report.append((int(regs[0]),sum(map(int,spills))+len(ur)))
    return report

with ThreadPoolExecutor(cores) as pool:
    jobs = {(side,gpu):pool.submit(run,side,gpu) for gpu in targets for side in binaries}
    hashes = {k:v.result() for k,v in jobs.items()}
    for records in hashes.values():
        assert all(f"s4_attn_{kind}_d{d}" in records for kind in ("fwd","bwd","decode") for d in (64,128,256))
        assert all(any(key in case for case in records) for key in ("dense","grouped","tgmm","syrk","bgemm","gdn","kda","rows"))
    for gpu in targets:
        assert hashes["parent",gpu].keys()==hashes["head",gpu].keys(),gpu
    keys = [(gpu,case) for gpu in targets for case in sorted(hashes["head",gpu])]
    args = [(side,gpu,case) for gpu,case in keys for side in binaries]
    regs = dict(zip(args,pool.map(assemble,args),strict=True))
same = {(gpu,c) for gpu,c in keys if hashes["head",gpu][c]==hashes["parent",gpu][c] and regs["head",gpu,c]==regs["parent",gpu,c]}
with ThreadPoolExecutor(max(1,cores//4)) as pool:
    timers = {key:pool.submit(run,*key) for key in args}
    errors = []
    with (out/"matrix.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["gpu","case","base","head","change","base_regs_spill","head_regs_spill","base_ptx","head_ptx"])
        for gpu,c in keys:
            p,h = ("parent",gpu,c),("head",gpu,c)
            if any(spill for _,spill in regs[h]): errors.append((h,"spills"))
            try:
                pc,hc = timers[p].result(),timers[h].result()
                row = [pc,hc,(hc/pc-1)*100]
                if 100*hc>102*pc: errors.append((h,row))
            except (AssertionError,subprocess.CalledProcessError) as e:
                errors.append((h,str(e)))
                row = ["failed","failed",""]
            writer.writerow([gpu,c,*row,regs[p],regs[h],hashes["parent",gpu][c],hashes["head",gpu][c]])
            f.flush()
print(f"pairs={len(keys)} identical={len(same)} simulated={len(timers)//2}")
print("violations",errors)
assert not errors, errors
