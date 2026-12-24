"""Run with Python 3.10+ from a clone. No network or model required."""
from pathlib import Path
import csv,json,hashlib,gzip,sys
root=Path(__file__).resolve().parent
def check(condition,name):
    if not condition:raise ValueError(str(name))
def read(p):return json.loads(p.read_bytes())
def rows():
    for platform,arch in [('hygon','x86_64'),('kunpeng','aarch64')]:
        d=root/'results'/platform
        study=read(d/'study.json')
        check(study['arch']==arch and study['baseline']['verified'],d)
        seen=set()
        for i,p in enumerate(sorted((d/'lab').glob('round-*.json')),1):
            r=read(p)
            t=r['receipt']
            check(i==r['round'] and t['id']==r['id'] and r['id'] not in seen,p)
            check(t['arch']==r['arch']==arch and t['study']==r['study']==study['after'],p)
            seen.add(r['id'])
            spec=r['spec']
            full=t.get('full',{}).get('rows',[])
            pair=[v['elapsed_s'] for v in full[:2]]
            delta=round(100*(1-pair[1]/pair[0]),4) if len(pair)==2 else ''
            yield [platform,i,r['id'],spec['target'],spec['mode'],spec['formula'],r['status'],r['source'],
                len(full),delta,p.relative_to(root).as_posix()]
def files():
    for p in sorted(root.rglob('*')):
        if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts or p.name=='SHA256SUMS':continue
        yield p
def main():
    table=list(rows())
    index=root/'rounds.csv'
    if '--index' in sys.argv:
        with index.open('w',encoding='utf8',newline='') as fp:
            w=csv.writer(fp,lineterminator='\n')
            w.writerow('platform round id target mode formula status source full_rows first_pair_gain_pct receipt'.split())
            w.writerows(table)
    with index.open(encoding='utf8',newline='') as f:
        check(list(csv.reader(f))[1:]==[list(map(str,r)) for r in table],index)
    for p in files():
        if p.suffix=='.json':read(p)
        if p.name.endswith('.json.gz'):
            with gzip.open(p) as f:check(json.load(f)['traceEvents'],p)
    print('Verified',len(table),'lab receipts')
    sums=root/'SHA256SUMS'
    if '--index' in sys.argv:
        sums.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(root).as_posix()+'\n' for p in files()),encoding='utf8',newline='\n')
    else:
        for line in sums.read_text(encoding='utf8').splitlines():
            digest,name=line.split('  ',1)
            check(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name)
        print('Checksums OK')
if __name__=='__main__':main()
