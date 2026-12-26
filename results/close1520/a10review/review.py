import hashlib,csv,json,gzip,statistics as st,sys
from pathlib import Path
d=Path(__file__).resolve().parent
p=d/'steps.csv'
meta=json.loads((d/'manifest.json').read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['steps_sha256']
def index(x):return x['task'],x['state'],x['mode']
first={index(x):x for x in json.load(open(d.parent/'first_step.json'))}
traces={index(x):x for f in Path('paper/latex/evidence/cross/traces').glob('*.gz') for x in map(json.loads,gzip.open(f))}
steps=list(csv.DictReader(p.open()))
probe=[x for x in steps if x['phase']=='probe']
assert len(probe)==len({(index(x),x['repeat']) for x in probe})==72
for r in probe:
 k=int(r['task']),int(r['state']),r['mode']
 assert r['initial_sha']==r['image_sha']==first[k]['initial_sha']==traces[k]['initial_sha']
 assert json.loads(r['cmd'])==first[k]['a10_cmd']!=first[k]['rtx4090_cmd']==traces[k]['rows'][0]['cmd']
ref={(r['task'],r['state'],r['step']):r for r in steps if r['phase']=='reference'}
assert len(ref)==160
for phase,n in [('detail',480),('control',160)]:
 pairs={}
 for r in steps:
  if r['phase']!=phase:continue
  k=r['task'],r['state'],r['step']
  assert r['image_sha']==ref[k]['image_sha'] and json.loads(r['ref_cmd'])==json.loads(ref[k]['cmd'])
  pairs.setdefault(k+(r['repeat'],),{})[r['mode']]=r
 assert len(pairs)==n
 for m in ['predict_ms','prefill_ms']:
  if phase=='control' and m=='prefill_ms':continue
  print(phase,m,[round(st.mean(float(v[mode][m]) for v in pairs.values()),3) for mode in ['off','asp']])
for mode in ['off','asp']:
 records=[v for v in traces.values() if v['mode']==mode]
 assert len(records)==100
 print(mode,sum(r['success'] for r in records),sum(r['wall_s'] for r in records)/sum(r['success'] for r in records))
print(3.3*2120/3600)
