import os,csv,collections
from pathlib import Path
out=Path(os.environ['REPORT'])
def receipt(side,prefix):
    rows=collections.defaultdict(list)
    for line in (out/f'assembly-{side}.txt').read_text().splitlines():
        if prefix not in line: continue
        arch,label,symbol,*values=line.split(prefix,1)[1].split('\t')
        rows[arch,label,symbol].append(tuple(map(int,values)))
    return rows
for prefix,name,columns in [('VIRTUAL\t','ir',['declared','referenced','instructions']),('MATRIX\t','assembly',['regs','frame','ns'])]:
    a,b=(receipt(side,prefix) for side in ('base','head'))
    assert a and a.keys()==b.keys(), (len(a),len(b),list(a.keys() ^ b.keys())[:10])
    byarch=collections.defaultdict(lambda:[0]*9)
    with (out/(name+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow(['target','case','symbol']+[f'{s}_{x}' for s in ('base','head') for x in columns])
        for key in sorted(a):
            for old,new in zip(sorted(a[key]),sorted(b[key]),strict=True):
                w.writerow([*key,*old,*new]); row=byarch[key[0]]
                for i,v in enumerate([1,new[0]<old[0],new[0]>old[0],*old,*new]):row[i]+=v
    print('arch count wins regressions',columns)
    for k,v in sorted(byarch.items()):print(k,*v)
    print('total',*map(sum,zip(*byarch.values())))
    assert len(byarch)>=7
    if name=='assembly':assert not any(v[7] for v in byarch.values())
