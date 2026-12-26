"""Offline paired audit. Python 3.10+, standard library. Never execute archived code."""
import csv
import hashlib
import io
import json
import math
import random
import re
import statistics as st
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = '80d195f3a30b354cadb4bb1f8d803a7b4cc9b533'
KEYS = [(t,s) for t in range(10) for s in range(40,50)]
MODES = {'off':'full', 'asp':'v5'}
sha = lambda b: hashlib.sha256(b).hexdigest()

def verify(test, tag):
    if not test:
        raise ValueError(tag)

def write(name, records):
    with (HERE/name).open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)

def parse_csv(data, keys):
    ret = {}
    for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        k = (int(row['task']),int(row['state']))
        if keys == 3:
            k += (row['mode'],)
        verify(k not in ret,k)
        ret[k] = row
    return ret

def audit_steps(r, tag):
    xs = r['rows']
    verify(0 < len(xs) == r['steps'] <= 220 and r['success'] in (0,1)
           and (r['success'] or len(xs)==220),tag)
    n = xs[0]['lengths'][0]
    skips = changes = 0
    for i,x in enumerate(xs):
        verify(i == x['step'] and x['success'] == (i+1==len(xs) and bool(r['success'])),tag)
        verify(0 < x['prefill'] <= x['ms'] < math.inf,tag)
        for key,size in [('pos',3),('cmd',7),('action',7)]:
            verify(len(x[key])==size and all(map(math.isfinite,x[key])),tag)
        verify(x['cmd']==x['action'][:6]+[1 if x['action'][6]<0.5 else -1],tag)
        b = x['budget']
        expected = [n]*32
        if i and tag[2]=='asp':
            q = b['counts']
            verify(len(q)==4 and q==sorted(q) and all(type(k)==int for k in q+[b['n']])
                   and 0<q[0]<=q[3]<=b['n']<=130 and b['changed'] in (0,1),tag)
            expected[2:] = [n-q[j] for j,size in enumerate([4,3,2,21]) for _ in range(size)]
            changes += b['changed']
        else:
            verify(b is None,tag)
        verify(expected==x['lengths'] and min(expected)>0,tag)
        skips += n*32-sum(expected)
    verify(r['active']==(len(xs)-1 if tag[2]=='asp' else 0),tag)
    for key in ('ms','prefill'):
        verify(math.isclose(st.mean(x[key] for x in xs),r[key],rel_tol=1e-10),tag)
    return dict(cmd_sha=sha(json.dumps([x['cmd'] for x in xs]).encode()),
                changed=changes,visual_skip_pct=100*skips/(len(xs)*32*256))

def summarize(rows):
    w = sum(r['delta']==1 for r in rows)
    l = sum(r['delta']==-1 for r in rows)
    both = sum(r['full_success']*r['v5_success'] for r in rows)
    p = min(1.,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    out = dict(n=len(rows),wins=w,losses=l,both_success=both,both_fail=len(rows)-w-l-both,
               difference_pp=100*(w-l)/len(rows),exact_p=p)
    for prefix in MODES.values():
        for k in ('success','ms','prefill','steps','peak_mib','wall_s','visual_skip_pct'):
            label=prefix+'_'+k
            out[label] = (sum if k=='success' else st.mean)(r[label] for r in rows)
    out['speedup'] = out['full_ms']/out['v5_ms']
    out['prefill_speedup'] = out['full_prefill']/out['v5_prefill']
    out['residual_delta_ms'] = out['v5_ms']-out['full_ms']-out['v5_prefill']+out['full_prefill']
    return out

def intervals(rows):
    rng = random.Random(7)
    groups = [[r for r in rows if r['task']==t] for t in range(10)]
    draws = {k:[] for k in ('success_pp','speedup','delta_ms','delta_prefill','delta_wall_s')}
    for _ in range(10000):
        sample = [x for g in groups for x in rng.choices(g,k=10)]
        draws['success_pp'].append(sum(r['delta'] for r in sample))
        draws['speedup'].append(sum(r['full_ms'] for r in sample)/sum(r['v5_ms'] for r in sample))
        for key in ('ms','prefill','wall_s'):
            draws['delta_'+key].append(sum(r['v5_'+key]-r['full_'+key] for r in sample)/100)
    return {k:[sorted(v)[249],sorted(v)[9749]] for k,v in draws.items()}

def main():
    src = HERE/'A10-Spatial-100.zip'
    verify(sha(src.read_bytes())=='2991f6df5fae34dd391b8fe35a7438cfda692bb89864af0838426e7cce07bd9c','Cloud Studio ZIP digest')
    ref = (HERE/'rtx4090.csv').read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    verify(sha(ref)=='973f2bad6282576bd9dc639de353282ea0e2007d7b9dd4d556c914c7e15fd8fe','4090 CSV')
    frozen = parse_csv(ref,3)
    verify(set(frozen)=={(t,s,m) for t,s in KEYS for m in MODES},'4090 coverage')
    data,other,sessions = [],[],set()
    with zipfile.ZipFile(src) as z:
        verify(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),'archive')
        names={'history.json','comparison_meta.json','evaluate_a10.py','progress.json','paired.csv'}
        # Hash the original files from 80d195f, before any local newline conversion.
        for name,digest in [('history.json','b98851b55f5e8bc737d4f5dfc4c40e1ae955401ffc7a860107cacaed5254c7b5'),
                            ('comparison_meta.json','b792c44581291d7d1a003562a2db7b797253a5be2baa6d73531717e2f759f55e'),
                            ('evaluate_a10.py','2f8249b7b42ef0ffaa6fb3edb9d3bf7a2eb3a3cce77d34be0d4192962a3c1bde')]:
            verify(sha(z.read(name))==digest,name)
        hist = json.loads(z.read('history.json'))
        meta = json.loads(z.read('comparison_meta.json'))
        progress = json.loads(z.read('progress.json'))
        pairs = parse_csv(z.read('paired.csv'),2)
        verify(set(pairs)==set(KEYS) and progress['complete'] and progress['source']==REF
               and progress['episodes']==200 and progress['pairs']==100,'coverage')
        for t,s in KEYS:
            key = f't{t:02}_s{s:02}'
            h = hist[key]
            a = dict(task=t,state=s,initial_sha=h['initial_sha'])
            g = dict(a)
            streams = {}
            for mode,label in MODES.items():
                tag = t,s,mode
                name = f'{key}_{mode}.json'
                names.add(name)
                r = json.loads(z.read(name))
                f = frozen[tag]
                verify((r['task'],r['state'],r['mode'])==tag and r['rank']==0 and
                       r['protocol']=='a10-v5-final100' and r['initial_sha']==h['initial_sha']==f['initial_sha']
                       and r['v2']==h['v2'] and r['desc']==f['desc'],tag)
                verify(r['model_sha']==(meta['adapter_sha'] if mode=='asp' else None) and
                       r['base_sha']==(meta['model_sha'] if mode=='asp' else None),tag)
                session = r['session']
                verify(re.fullmatch('run_[0-9]{8}_[0-9]{6}_0',session),session)
                sessions.add(session)
                path = session+'/run.json'
                names.add(path)
                run = json.loads(z.read(path))
                verify(run['comparison_ref']==REF and run['args']==dict(suite='spatial',job='asp',
                    rank=0,world=1,limit=100,check=False),path)
                m = run['meta']
                verify(m['gpu']=='NVIDIA A10' and m['runner']==sha(z.read('evaluate_a10.py'))
                       and all(m[k]==v for k,v in meta.items() if k not in ('runner','tag','gpu'))
                       and all(m[k]==v for k,v in r['environment'].items()),tag)
                r.update(audit_steps(r,tag))
                streams[mode] = r['rows']
                for k in ('success','steps','ms','prefill','peak_mib','wall_s','visual_skip_pct','changed'):
                    col = label+'_'+k
                    a[col] = r[k]
                    g[col] = (int if k in ('success','steps','changed') else float)(f[k])
                    if col in pairs[t,s]:
                        verify(math.isclose(float(pairs[t,s][col]),a[col]),(tag,k))
                a[label+'_same_cmd_as_4090'] = int(f['cmd_sha']==r['cmd_sha'])
                a[label+'_same_success_as_4090'] = int(g[label+'_success']==a[label+'_success'])
            for dest in (a,g):
                dest['delta'] = dest['v5_success']-dest['full_success']
            verify(a['delta']==int(pairs[t,s]['delta']) and a['initial_sha']==pairs[t,s]['initial_sha'],key)
            x,y=streams['asp'],streams['off']
            verify(x[0]['lengths']==y[0]['lengths'],key)
            a['first_cmd_diff'] = next((i for i,(u,v) in enumerate(zip(x,y)) if u['cmd']!=v['cmd']),None)
            a['first_gripper_diff'] = next((i for i,(u,v) in enumerate(zip(x,y)) if u['cmd'][-1]!=v['cmd'][-1]),None)
            a['first_change'] = next((i for i,u in enumerate(x) if u['budget'] and u['budget']['changed']),None)
            a['rtx4090_full_success'],a['rtx4090_v5_success']=g['full_success'],g['v5_success']
            data.append(a)
            other.append(g)
        verify(names==set(z.namelist()),'unexpected files')
    stats=summarize(data)
    for k in ('wins','losses','exact_p','speedup','prefill_speedup'):
        verify(math.isclose(stats[k],progress[k]),k)
    for label in MODES.values():
        for k,v in progress[label].items():
            verify(math.isclose(stats[label+'_'+k],v),(label,k))
    out=dict(ref=REF,archive_sha256=sha(src.read_bytes()),sessions=sorted(sessions),a10=stats,
             rtx4090=summarize(other),a10_ci95=intervals(data),rtx4090_ci95=intervals(other),
             agreement={k:sum(r[k] for r in data) for k in data[0] if '_same_' in k})
    write('paired_episodes.csv',data)
    write('discordant.csv',[r for r in data if r['delta']])
    write('by_task.csv',[dict(device=d,task=t,**summarize([r for r in rows if r['task']==t]))
                         for d,rows in [('A10',data),('RTX4090',other)] for t in range(10)])
    report = json.dumps(out,indent=2,allow_nan=False)+'\n'
    (HERE/'checked.json').write_bytes(report.encode())
    print(report)

if __name__=='__main__':
    main()
