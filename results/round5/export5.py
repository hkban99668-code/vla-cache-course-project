from pathlib import Path
import hashlib, json, csv, io, sys, math, collections, statistics, base64
from analyze import cost
import plan

root=Path(__file__).resolve().parent
files={}
def table(name,header,rows):
    stream=io.StringIO()
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    files[name]=stream.getvalue()

counts=collections.Counter()
options=[]
folder=root/'w12'
for f in sorted((folder/'done').glob('*.json')):
    e=json.loads(f.read_text())
    suite,t,s=e['suite'],e['task'],e['state']
    assert f.stem==f'{suite}_{t}_{s}' and t in range(8) and 0<=s<40
    assert e['steps']==sorted(set(e['steps'])) and e['steps']
    counts[suite+('_train' if s<30 else '_dev')]+=1
    for i in e['steps']:
        r=json.loads((folder/'samples'/f'{f.stem}_{i}.json').read_text())
        assert (r['task'],r['state'],r['step'],r['suite'])==(t,s,i,suite)
        assert r['feature_error']<1e-5 and r['width']==12
        assert len(r['ks'])==32 and sorted(r['ks'])==r['ks']
        b=cost(r['acts']['v2'],r['full'])
        for key,item in r['swaps'].items():
            x=item['x']
            a=cost(item['action'],r['full'])
            assert len(x)==29 and all(map(math.isfinite,x+a+b))
            assert x[-4]==sum(l<k<=h for l,h in item['pairs'] for k in r['ks'])>0
            options.append([suite,t,s,i,key,item['kind'],*b,*a,*x])
table('collection.csv',['suite','task','state','step','option','kind','v2_error','v2_grip','error','grip']+[f'x{i}' for i in range(29)],options)
progress={'collected':dict(counts),'candidates':len(options)}
results={}
rows=[]
for tag in ['early','paired','control']:
    model=root/('freeze16.npz' if tag=='early' else 'freeze64.npz')
    if model.exists():
        files[model.name]=base64.b64encode(model.read_bytes()).decode()
    scores={}
    results[tag]=scores
    for path in sorted((root/tag).glob('t*_s*.json')):
        r=json.loads(path.read_text())
        t,s=r['task'],r['state']
        assert r['mode']==tag and t in range(8) and s in (range(30,32) if tag=='early' else range(32,36))
        assert r['model_sha']==(plan.WEIGHT_SHA if tag=='control' else hashlib.sha256(model.read_bytes()).hexdigest())
        assert r['base_sha']==plan.WEIGHT_SHA and r['steps']==len(r['rows']) and (r['success'] or r['steps']==220)
        changed=0
        for i,step in enumerate(r['rows']):
            assert i==step['step']
            if i:
                budget=step['budget']
                assert [r['rows'][0]['lengths'][0]-l for l in step['lengths']]==plan.expand(budget['counts'])
                changed+=budget['changed']
        assert tag!='control' or not changed
        if tag=='early':
            ref=json.loads((root.parent/'v3dev'/f't{t:02}_s{s:02}_v2.json').read_text())
            assert ref['initial_sha']==r['initial_sha'] and ref['success']==r['v2']
        scores[t,s]=r
        rows.append([tag,t,s,r['success'],r['steps'],r['ms'],r['prefill'],changed,r.get('v2',''),r['model_sha']])
    progress[tag]=dict(n=len(scores),success=sum(x['success'] for x in scores.values()))
table('episodes.csv','tag task state success steps ms prefill changed historical_v2 model_sha'.split(),rows)
for tag in ('early','paired'):
    pairs=[]
    for key,r in results[tag].items():
        if tag=='early':
            other=r['v2']
        elif key in results['control']:
            ref=results['control'][key]
            assert r['initial_sha']==ref['initial_sha']
            other=ref['success']
        else:
            continue
        pairs.append((r['success'],other))
    progress[tag]['comparison']=dict(n=len(pairs),v5=sum(a for a,b in pairs),v2=sum(b for a,b in pairs),
        wins=sum(a>b for a,b in pairs),losses=sum(a<b for a,b in pairs))
progress['finished']=(root/'COMPLETE').exists()
progress['failed']=[p.name for p in root.glob('failed[0-3]')]
progress['rolling']=json.loads((root/'stats.json').read_text())
files['progress.json']=json.dumps(progress,indent=2,allow_nan=False)+'\n'
print(json.dumps(files,allow_nan=False))
