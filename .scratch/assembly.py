import os,csv,collections,sys
from pathlib import Path
out=Path(os.environ['REPORT'])
def receipt(side):
    rows=collections.defaultdict(list)
    for line in (out/f'assembly-{side}.txt').read_text().splitlines():
        if 'MATRIX\t' not in line: continue
        arch,label,symbol,regs,spill,time=line.split('MATRIX\t',1)[1].split('\t')
        rows[arch,label,symbol].append((int(regs),int(spill),int(time)))
    return rows
A,B=map(receipt,['base','head'])
assert A and A.keys()==B.keys(), (len(A),len(B),list(A.keys() ^ B.keys())[:10])
byarch=collections.defaultdict(lambda:[0]*7)
with (out/'assembly.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['target','case','symbol','base_regs','base_frame','base_ns','head_regs','head_frame','head_ns'])
    for key in sorted(A):
        for a,b in zip(sorted(A[key]),sorted(B[key]),strict=True):
            w.writerow([*key,*a,*b]); row=byarch[key[0]]
            for i,v in enumerate([1,b[0]<a[0],b[0]>a[0],a[0]-b[0],b[1],a[2],b[2]]):row[i]+=v
print('arch count wins regressions reg_savings spill_bytes base_ns head_ns')
for k,v in sorted(byarch.items()):print(k,*v)
assert len(byarch)>=7 and not any(v[4] for v in byarch.values())
