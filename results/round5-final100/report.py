"""Rebuild the paired report from locally cached or published traces. Python 3.9+."""
import csv, gzip, hashlib, json, math, random, statistics as st
from pathlib import Path
from itertools import chain
D=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def read(k):return json.loads((D/k).read_bytes())
def writecsv(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def compare(a,b):
    v=[x-y for x,y in zip(a,b)]
    n=len(v)
    w,l=v.count(1),v.count(-1)
    m=w+l
    p=min(1.,2*sum(math.comb(m,i) for i in range(min(w,l)+1))/2**m)
    out=dict(n=n,wins=w,losses=l,both_success=sum(x*y for x,y in zip(a,b)),both_fail=n-m-sum(x*y for x,y in zip(a,b)),difference_pp=100*sum(v)/n)
    if n==100:
        rng=random.Random(7)
        draws=sorted(sum(sum(rng.choices(v[i:i+10],k=10)) for i in range(0,100,10)) for _ in range(10000))
        out.update(mcnemar_exact_two_sided=p,bootstrap95_pp=[draws[249],draws[9749]])
    return out
def run(done):
    meta=read('meta.json')
    for f,k in [('evaluate.py','runner'),('source/paired.py','loader'),('source/round2/v5/plan.py','budget_sha'),('source/round2/v5/freeze64.npz','adapter_sha'),('source/round2/candidate/context_rank7.pt','model_sha')]:
        assert sha((D/f).read_bytes())==meta[k]
    h=read('history.json')
    assert set(h)=={f't{t:02}_s{s:02}' for t in range(10) for s in range(40,50)}
    data={}
    if (D/'raw').exists():
        it=(json.load(gzip.open(f)) for f in sorted((D/'raw').glob('*.json.gz')))
    else:
        it=(json.loads(line) for f in sorted((D/'traces').glob('*.jsonl.gz')) for line in gzip.open(f))
    for r in it:
        t,s,mode=r['task'],r['state'],r['mode']
        k=f't{t:02}_s{s:02}'
        assert r['initial_sha']==h[k]['initial_sha'] and r['v2']==h[k]['v2']
        assert r['rank']==(10*(s-40)+t)%4 and mode in ('off','asp') and (k,mode) not in data
        asp=mode=='asp'
        assert r['model_sha']==(meta['adapter_sha'] if asp else None)
        assert r['base_sha']==(meta['model_sha'] if asp else None)
        rows=r['rows']
        assert len(rows)==r['steps']<=220 and (r['success'] or len(rows)==220)
        full=rows[0]['lengths'][0]
        total=changed=active=0
        for i,x in enumerate(rows):
            assert x['step']==i and x['success']==bool(i==len(rows)-1 and r['success'])
            assert len(x['cmd'])==7 and all(map(math.isfinite,x['cmd'])) and x['ms']>0
            b=x['budget']
            skip=[full-n for n in x['lengths']]
            assert len(skip)==32 and min(skip)==0 and max(skip)<=130
            if asp and i:
                assert skip==[0,0]+[a for a,n in zip(b['counts'],(4,3,2,21)) for _ in range(n)]
                changed+=b['changed']
            else:assert not any(skip) and b is None
            total+=sum(skip)
            active+=int(any(skip))
        assert active==r['active'] and bool(active)==asp
        assert math.isclose(st.mean(x['ms'] for x in rows),r['ms'])
        r['cmd_sha']=sha(json.dumps([x['cmd'] for x in rows]).encode())
        r.update(changed=changed,skipped=total,visual_skip_pct=100*total/(len(rows)*32*256))
        data[k,mode]=r
    ep=[{x:r[x] for x in 'task state mode rank success steps ms prefill peak_mib wall_s active changed skipped visual_skip_pct initial_sha cmd_sha desc'.split()} for _,r in sorted(data.items())]
    writecsv('episodes.csv',ep)
    pairs=[]
    for k in sorted(h):
        if (k,'asp') not in data or (k,'off') not in data:continue
        a,b=data[k,'asp'],data[k,'off']
        assert a['desc']==b['desc'] and a['rows'][0]['lengths']==b['rows'][0]['lengths']
        diff=next((i for i,(x,y) in enumerate(zip(a['rows'],b['rows'])) if x['cmd']!=y['cmd']),None)
        pairs.append(dict(task=a['task'],state=a['state'],v5=a['success'],full=b['success'],delta=a['success']-b['success'],v5_ms=a['ms'],full_ms=b['ms'],first_cmd_diff=diff,history_v2=h[k]['v2'],history_original=h[k]['original'],history_full=h[k]['full'],full_cmd_reproduced=int(b['cmd_sha']==h[k]['cmd_sha']),initial_sha=a['initial_sha']))
    assert pairs and (not done or len(pairs)==100)
    writecsv('pairs.csv',pairs)
    def metrics(mode):
        rr=[data[f"t{x['task']:02}_s{x['state']:02}",mode] for x in pairs]
        ts=sorted(x['ms'] for r in rr for x in r['rows'])
        return dict(success=sum(r['success'] for r in rr),mean_episode_ms_per_step=st.mean(r['ms'] for r in rr),all_steps_mean_ms=st.mean(ts),p95_ms=ts[math.ceil(.95*len(ts))-1],prefill_ms=st.mean(r['prefill'] for r in rr),mean_peak_mib=st.mean(r['peak_mib'] for r in rr),mean_steps=st.mean(r['steps'] for r in rr),visual_skip_pct=st.mean(r['visual_skip_pct'] for r in rr),changed_steps=sum(r['changed'] for r in rr),steps=len(ts))
    col=lambda k:[r[k] for r in pairs]
    out=dict(finished=done,episodes=len(ep),paired=len(pairs),v5=metrics('asp'),full=metrics('off'),full_cmd_matches=sum(col('full_cmd_reproduced')),full_outcome_matches=sum(r['full']==r['history_full'] for r in pairs),**{'vs_'+k:compare(col('v5'),col(k)) for k in ('full','history_v2','history_original')})
    tasks=[]
    for t in range(10):
        rr=[x for x in pairs if x['task']==t]
        tasks.append(dict(task=t,n=len(rr),**{k:sum(x[k] for x in rr) for k in ('v5','full','history_v2','history_original')},wins=sum(x['delta']==1 for x in rr),losses=sum(x['delta']==-1 for x in rr)))
    writecsv('tasks.csv',tasks)
    (D/'progress.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    if done and (D/'raw').exists():
        (D/'traces').mkdir(exist_ok=True)
        for t in range(10):
            buf=b''.join((json.dumps(r,separators=(',',':'))+'\n').encode() for (k,m),r in sorted(data.items()) if r['task']==t)
            (D/'traces'/f't{t:02}.jsonl.gz').write_bytes(gzip.compress(buf,mtime=0))
    return out
if __name__=='__main__':print(run(len(list((D/'traces').glob('*.jsonl.gz')))==10))
