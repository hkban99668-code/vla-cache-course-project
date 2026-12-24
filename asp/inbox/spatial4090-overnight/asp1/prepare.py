import csv,sys
from pathlib import Path
root=Path(sys.argv[1])
with open('data.csv','w',newline='') as f:
 w=None
 for split,n,states in [('train',2249,range(30)),('validation',776,range(30,40))]:
  seen=set()
  for p in sorted(root.glob(split+'_s*.csv')):
   for r in csv.DictReader(p.open()):
    k=tuple(int(r[x]) for x in ('task','state','step','region'))
    assert r['suite']=='libero_spatial' and k[0] in range(8) and k[1] in states and k not in seen
    seen.add(k)
    assert float(r['feature_drift'])>=-1e-6
    if float(r['feature_drift'])<0:r['feature_drift']='0'
    r.update(source='real',run_id='spatial4090-overnight',dtype='bf16',feature_version='spatial4090-pilot257')
    if w is None:
     w=csv.DictWriter(f,fieldnames=list(r),lineterminator='\n');w.writeheader()
    w.writerow(r)
  assert len(seen)==16*n and len({k[:2] for k in seen})==8*len(states)
