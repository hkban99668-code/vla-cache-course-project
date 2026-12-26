"""Read only fixed Git blobs or a local mirror. Never import experiment code."""
import base64
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REF = '80d195f3a30b354cadb4bb1f8d803a7b4cc9b533'
BIG = '086b2815da88e263cf593e2396028f10baf0a82c'
SUITES = ('spatial','goal','object')
DEV = {(t,s) for t in range(8) for s in range(36,40)}
EPS = 1e-10


def check(cond, detail):
    if not cond:
        raise ValueError(detail)


def raw(name):
    path = HERE/'inputs'/name
    if name == 'round5/collection.csv' and path.exists():
        data = path.read_bytes()
    elif Path(str(path)+'.json').exists():
        rec = json.loads(Path(str(path)+'.json').read_text(encoding='utf8'))
        check(rec['ref']==REF,name)
        data = base64.b64decode(rec['b64'], validate=True)
        check(digest(data)==rec['sha'], name)
    else:
        data = subprocess.check_output(['git','-C',str(HERE),'show',REF+':results/'+name])
    if name=='round5/collection.csv':
        check(digest(data)==BIG,name)
    return data


def digest(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()


def read(name):
    return csv.DictReader(io.StringIO(raw(name).decode('utf-8-sig')))


def save(path, rows):
    with path.open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def close(x,y):
    return abs(x-y)<EPS


def parse(records, v5):
    frames=defaultdict(dict)
    for r in records:
        suite=r['suite'] if v5 else 'spatial'
        t,s,i=map(int,(r['task'],r['state'],r['step']))
        key=(suite,t,s,i)
        check(suite in SUITES and t in range(8) and
              (s in range(12 if v5 else 8) or (t,s) in DEV),key)
        check(i in ({1,5,12,22,34,48,65,80,100,125,155,185,212} if v5 else {5,22,48,80,125}),key)
        if v5:
            option=int(r['option'])
            n={'near':1,'drift1':1,'attention1':1,'drift4':4,'attention4':4}[r['kind']]
            check(0<=option<10 and int(r['x24'])==n and 0<int(r['x25'])<=32*n and
                  0<=int(r['x28'])<=int(r['x27'])<int(r['x26'])<=130,key)
            feats=[r['x'+str(j)] for j in range(29)]
            base='v2_error','v2_grip'
        else:
            option=int(r['left']),int(r['right'])
            check(0<=option[0]<option[1]<130,key)
            feats=[r[k] for k in r if k.startswith('x_')]
            check(len(feats)==18 and 0<int(r['x_layers'])<=32,key)
            base='base','base_grip'
        check(all(math.isfinite(float(x)) for x in feats),key)
        b,g,a,h=float(r[base[0]]),int(r[base[1]]),float(r['error']),int(r['grip'])
        check(g in (0,1) and h in (0,1) and g<=b<math.inf and h<=a<math.inf,key)
        frame=frames[key]
        check(option not in frame and (not frame or next(iter(frame.values()))[:2]==(b,g)),key)
        frame[option]=(b,g,a,h)
    return frames


def summarize(frames, label):
    by=defaultdict(list)
    useful=flat=harm=0
    for (_,t,s,_),frame in sorted(frames.items()):
        vals=list(frame.values())
        b,g=vals[0][:2]
        best=min([(b,g)]+[v[2:] for v in vals],key=lambda u:u[0])
        useful+=int(best[0]<b-EPS)
        flat+=int(all(close(x[2],b) for x in vals))
        harm+=int(any(x[2]>b+EPS for x in vals))
        by[t,s].append((b,best[0],mean(x[2] for x in vals),g,best[1]))
    check(set(by)==DEV,label)
    ep={k:[mean(u) for u in zip(*v)] for k,v in by.items()}
    b,o,r=[mean(row[j] for row in ep.values()) for j in range(3)]
    return dict(batch=label,episodes=len(by),frames=len(frames),options=sum(map(len,frames.values())),
                improve_possible=useful,all_equal=flat,worse_possible=harm,v2=b,oracle=o,
                random_one=r,v2_grip=sum(x[3] for rows in by.values() for x in rows),
                oracle_grip=sum(x[4] for rows in by.values() for x in rows)),ep


def best_four(base, errors):
    ordered=sorted(errors)
    n=len(ordered)
    check(n>=4,'too few options')
    # If the first chosen rank is j, the remaining three come from ranks after j.
    return sum(min(base,a)*math.comb(n-j-1,3) for j,a in enumerate(ordered))/math.comb(n,4)


def equal_counts(common,b):
    out=defaultdict(list)
    for k,frame in common.items():
        x=list(frame.values())
        y=list(b[k].values())
        check(len(x)==4 and len(y)>=4,k)
        base=x[0][0]
        out[k[1:3]].append((base,best_four(base,[r[2] for r in x]),
                            best_four(base,[r[2] for r in y]),min([base]+[r[2] for r in y])))
    rows=[]
    for (task,state),values in sorted(out.items()):
        v,a,b4,b_all=map(mean,zip(*values))
        rows.append(dict(task=task,state=state,frames=len(values),base=v,v42_four=a,
                         v5_four=b4,v5_all=b_all,delta_four=b4-a,delta_more=b_all-b4))
    return rows


def audit_candidates(progress):
    a=parse(read('round42/candidates.csv'),False)
    b=parse(read('round5/collection.csv'),True)
    check((len(a),len(b),sum(map(len,a.values())),sum(map(len,b.values())))==
          (405,3857,1619,progress['candidates']),'frame counts')
    for source,suites,n in ((a,['spatial'],8),(b,SUITES,12)):
        for suite in suites:
            check({k[1:3] for k in source if k[0]==suite}==
                  DEV|{(t,s) for t in range(8) for s in range(n)},suite)
    for k,v in a.items():
        x,y=next(iter(v.values())),next(iter(b[k].values()))
        check(close(x[0],y[0]) and x[1]==y[1],k)
    common={k:v for k,v in a.items() if k[1:3] in DEV}
    one,by=summarize(common,'V4.2_spatial_shared')
    two,_=summarize({k:b[k] for k in common},'V5_spatial_shared')
    ref=json.loads(raw('round42/summary.json'))
    ep={}
    for r in read('round42/episodes.csv'):
        k=int(r['task']),int(r['state'])
        check(k not in ep and int(r['frames'])==sum(x[1:3]==k for x in common),k)
        for j,m in enumerate(('v2','oracle','random')):
            check(close(by[k][j],float(r[m])),(k,m))
        ep[k]=r
    check(set(ep)==DEV,'V4.2 episodes')
    for name,v in ref['mean_error'].items():
        check(close(mean(float(r[name]) for r in ep.values()),v),name)
    out=[one,two]
    for suite in SUITES:
        part={k:v for k,v in b.items() if k[0]==suite and k[1:3] in DEV}
        row,_=summarize(part,'V5_'+suite+'_dev')
        summary=progress['rolling'][suite]
        check(row['frames']==summary['frames'] and summary['dev']==32 and summary['train']==96,suite)
        for name in ('v2','oracle'):
            check(close(row[name],summary['error'][name]) and
                  row[name+'_grip']==summary['grip'][name],(suite,name))
        out.append(row)
    return out,equal_counts(common,b)


def audit_closed(progress):
    sha={tag:hashlib.sha256(raw('round5/freeze'+n+'.npz')).hexdigest()
         for tag,n in [('early','16'),('paired','64')]}
    sha['control']='3ce7af34ff3b185a6f24cbdcb37fa676c403a3731451253d986cee20d055fcc9'
    check(sha['paired']=='64ce2c398a9914888f222353c02486028256878f258710d6314a3c93f34f50fd','final hash')
    sets={tag:{} for tag in sha}
    for r in read('round5/episodes.csv'):
        k=int(r['task']),int(r['state'])
        tag=r['tag']
        y,n,c=int(r['success']),int(r['steps']),int(r['changed'])
        check(k not in sets[tag] and sha[tag]==r['model_sha'] and y in (0,1)
              and 0<=c<n<=220 and (y or n==220) and (tag!='control' or c==0)
              and 0<float(r['prefill'])<=float(r['ms'])<math.inf,k)
        sets[tag][k]=r
    for tag,bank in sets.items():
        states=range(30,32) if tag=='early' else range(32,36)
        check(set(bank)=={(t,s) for t in range(8) for s in states},tag)
    rows=[]
    for tag in ('early','paired'):
        values=sets[tag]
        def ref(k):
            return int(values[k]['historical_v2'] if tag=='early' else sets['control'][k]['success'])
        diffs=[int(v['success'])-ref(k) for k,v in values.items()]
        w,l=diffs.count(1),diffs.count(-1)
        r=dict(n=len(values),v5=sum(int(v['success']) for v in values.values()),
               v2=sum(map(ref,values)),wins=w,losses=l)
        check(r==progress[tag]['comparison'],tag)
        p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
        d=[float(v['ms'])-float(sets['control'][k]['ms']) for k,v in values.items()] if tag=='paired' else []
        rows.append(dict(tag=tag,**r,exact_p=p,delta_ms=mean(d) if d else '',
                         median_delta_ms=median(d) if d else '',slower=sum(x>0 for x in d) if d else ''))
    return rows


def run(dest):
    p=json.loads(raw('round5/progress.json'))
    check(p['finished'] and not p['failed'],'incomplete')
    results,four=audit_candidates(p)
    closed=audit_closed(p)
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/'opportunity.csv',results)
    save(dest/'development.csv',closed)
    save(dest/'equal_count.csv',four)


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'out')
