"""Read-only episode validation. Write only aggregate files and an allowlisted archive."""
from pathlib import Path
from statistics import mean
import argparse, csv, hashlib, io, json, math, os, time, zipfile

REF='80d195f3a30b354cadb4bb1f8d803a7b4cc9b533'
KEYS=[(t,s) for s in range(40,50) for t in range(10)]
MODES=('off','asp')
def require(ok,msg):
    if not ok:raise ValueError(msg)

def check(r,h,m):
    tag=(r['task'],r['state'],r['mode'])
    asp=r['mode']=='asp'
    require(r['protocol']=='a10-v5-final100' and r['rank']==0,tag)
    require(r['initial_sha']==h['initial_sha'] and r['v2']==h['v2'],tag)
    require(r['model_sha']==(m['adapter_sha'] if asp else None) and
            r['base_sha']==(m['model_sha'] if asp else None),tag)
    require('A10' in r['environment']['gpu'],tag)
    for k in ['loader','llama','api','config','adapter_sha','model_sha','budget_sha','repos']:
        require(r['environment'][k]==m[k],(tag,k))
    rows=r['rows']
    require(0<len(rows)==r['steps']<=220 and r['success'] in (0,1)
            and (r['success'] or len(rows)==220),tag)
    n=rows[0]['lengths'][0]
    for i,x in enumerate(rows):
        require(x['step']==i and x['success']==bool(i==len(rows)-1 and r['success']),(tag,i))
        require(0<x['prefill']<=x['ms']<math.inf,(tag,i))
        for k,size in [('cmd',7),('action',7),('pos',3)]:
            require(len(x[k])==size and all(map(math.isfinite,x[k])),(tag,i,k))
        a=x['action']
        require(x['cmd']==a[:6]+[1 if a[-1]<.5 else -1],(tag,i,'cmd'))
        expected=[n]*32
        b=x['budget']
        if i and asp:
            q=b['counts']
            require(len(q)==4 and sorted(q)==q and 0<q[0]<=q[-1]<=b['n']<=130 and
                    b['changed'] in (0,1),(tag,i,'quota'))
            expected[2:]=[n-k for k,w in zip(q,(4,3,2,21)) for _ in range(w)]
        else:
            require(b is None,(tag,i))
        require(x['lengths']==expected,(tag,i,'layers'))
    require(r['active']==(len(rows)-1 if asp else 0),tag)
    for k in ('ms','prefill'):
        require(math.isclose(mean(x[k] for x in rows),r[k]),(tag,k))
    return {k:r[k] for k in ('success','steps','ms','prefill','wall_s','peak_mib','desc','initial_sha')}

def summarize(d,bank,files):
    rows=[]
    for t,s in KEYS:
        if not all((t,s,m) in bank for m in MODES):continue
        b,a=[bank[t,s,m] for m in MODES]
        require(a['desc']==b['desc'] and a['initial_sha']==b['initial_sha'],(t,s))
        row=dict(task=t,state=s,initial_sha=b['initial_sha'],delta=a['success']-b['success'])
        for key in ('success','steps','ms','prefill','wall_s','peak_mib'):
            row['full_'+key]=b[key]
            row['v5_'+key]=a[key]
        rows.append(row)
    n=len(rows)
    result=dict(source=REF,episodes=len(bank),pairs=n,complete=n==100 and (d/'COMPLETE100').is_file())
    if n:
        for mode in ('full','v5'):
            result[mode]=dict(success=sum(r[mode+'_success'] for r in rows),
                **{key:mean(r[mode+'_'+key] for r in rows) for key in ('ms','prefill','steps','wall_s','peak_mib')})
        w,l=[sum(r['delta']==v for r in rows) for v in (1,-1)]
        result.update(wins=w,losses=l,success_pp=100*(w-l)/n,
            speedup=result['full']['ms']/result['v5']['ms'],
            prefill_speedup=result['full']['prefill']/result['v5']['prefill'],
            exact_p=min(1.,2*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l)))
        stream=io.StringIO()
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        atomic(d/'paired.csv',stream.getvalue())
    atomic(d/'progress.json',json.dumps(result,indent=2,allow_nan=False))
    print(time.strftime('%H:%M:%S UTC',time.gmtime()),len(bank),n,'pairs',flush=True)
    if n:
        for mode in ('full','v5'):
            x=result[mode]
            print(mode,x['success'],round(x['ms'],2),round(x['prefill'],2))
        print('W/L',w,l,'speed',round(result['speedup'],4),flush=True)
    if result['complete']:
        target=d/'A10-Spatial-100.zip'
        if not target.exists():
            tmp=d/'A10-Spatial-100.partial'
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                for p in sorted(files|{d/'paired.csv',d/'progress.json',d/'history.json',d/'comparison_meta.json',d/'evaluate_a10.py'}):
                    z.write(p,p.relative_to(d).as_posix())
            with zipfile.ZipFile(tmp) as z:
                require(z.testzip() is None and len(z.namelist())==len(files)+5,'archive')
            tmp.replace(target)
        print('ARCHIVE_OK',target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
    return result['complete']

def atomic(path,s):
    tmp=path.with_suffix('.part')
    tmp.write_text(s+'\n' if not s.endswith('\n') else s,encoding='utf8')
    tmp.replace(path)

def run(d,until):
    m=json.loads((d/'comparison_meta.json').read_bytes())
    h=json.loads((d/'history.json').read_bytes())
    require(set(h)=={f't{t:02}_s{s:02}' for t,s in KEYS},'keys')
    bank,files={},set()
    env=None
    while True:
        for t,s in KEYS:
            key=f't{t:02}_s{s:02}'
            for mode in MODES:
                path=d/(key+'_'+mode+'.json')
                if path in files or not path.exists():continue
                r=json.loads(path.read_bytes())
                require((r['task'],r['state'],r['mode'])==(t,s,mode),path.name)
                require(Path(r['session']).name==r['session'] and r['session'].startswith('run_'),'session')
                session=d/r['session']/'run.json'
                runmeta=json.loads(session.read_bytes())
                meta=runmeta['meta']
                require(runmeta['comparison_ref']==REF and meta['runner']==hashlib.sha256((d/'evaluate_a10.py').read_bytes()).hexdigest(),'version')
                for k in ('seed','sort_seed','env_seed','wait','suite','dtype','cap','weights'):
                    require(meta[k]==m[k],k)
                require(all(meta[k]==v for k,v in r['environment'].items()),'environment')
                if env is None:env=r['environment']
                require(env==r['environment'],'mixed environment')
                bank[t,s,mode]=check(r,h[key],m)
                files.update([path,session])
        if summarize(d,bank,files) or time.time()>=until:break
        time.sleep(30)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--until',type=int,default=0)
    a.add_argument('--root',type=Path,default=Path('round2/a10-v5-final100'))
    args=a.parse_args()
    run(args.root,args.until)
