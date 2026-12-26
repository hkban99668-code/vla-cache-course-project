import json,hashlib,base64,gzip
from pathlib import Path
d=Path('round2/final100')
def read(f):return json.loads(f.read_bytes())
def digest(b):return hashlib.sha256(b).hexdigest()
def encode(b):return base64.b64encode(b).decode()
def actions(r):return digest(json.dumps([x['cmd'] for x in r['rows']]).encode())
hist=d/'history.json'
if not hist.exists():
    h={}
    for t in range(10):
        for s in range(40,50):
            k=f't{t:02}_s{s:02}'
            x={}
            for label,folder,mode in [('original','results/four_spatial/base','on'),('full','results/four_spatial/base','off'),('v2','round2/results/context7/spatial/asp','asp')]:
                r=read(Path(folder)/f'{k}_{mode}.json')
                assert (r['task'],r['state'],r['mode'])==(t,s,mode)
                assert x.setdefault('initial_sha',r['initial_sha'])==r['initial_sha']
                x[label]=r['success']
                if label=='full':x['cmd_sha']=actions(r)
            h[k]=x
    hist.with_suffix('.tmp').write_text(json.dumps(h,sort_keys=True))
    hist.with_suffix('.tmp').replace(hist)
files=['paired.py','round2/v5/plan.py','round2/v5/rank5.py','round2/v5/analyze.py','round2/v5/freeze64.npz']+['round2/candidate/'+f for f in ['context_impl.py','context_rank7.pt','context_rank7.json','policy.py','scorer.py']]
meta=[read(d/f'run_{i}.json')['meta'] for i in range(4)]
assert all(x==meta[0] for x in meta)
output={'meta':meta[0],'history':read(hist),'code':{x:encode(Path(x).read_bytes()) for x in files},'done':[i for i in range(4) if (d/f'COMPLETE{i}').exists()]}
known=set(input().split())
output['episodes']={x.name:encode(gzip.compress(x.read_bytes(),compresslevel=3,mtime=0)) for x in sorted(d.glob('t??_s??_*.json')) if x.name not in known}
print(json.dumps(output))
