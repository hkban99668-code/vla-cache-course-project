from __future__ import annotations
import argparse,csv,io,math,statistics as st,subprocess,random,json,hashlib
from pathlib import Path
from collections import defaultdict
from html import escape
P0='986bcbcd323c0ec1b4b51073ce23ad6f7e569fa7'
P0PATH='results/spatial4090/overnight/episodes.csv'
R2='results/round2/episodes.csv'
def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])
def rows(repo,ref,path):
    raw=git(repo,'show',f'{ref}:{path}')
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))),hashlib.sha256(raw).hexdigest()
def key(r): return (int(r['task']),int(r['state']))
def unique(rs,fields):
    seen=set()
    for r in rs:
        k=tuple(r[f] for f in fields)
        if k in seen: raise ValueError(f'duplicate key {k}')
        seen.add(k)
def avg(xs): return st.mean(xs) if xs else ''
def quant(xs,p):
    a=sorted(xs); i=p*(len(a)-1); lo=int(i); return a[lo]+(a[min(lo+1,len(a)-1)]-a[lo])*(i-lo)
def paired(a,b,keys,interval=True):
    ks=sorted(set(keys)&a.keys()&b.keys())
    ds=[int(a[k]['success'])-int(b[k]['success']) for k in ks]
    if any(v not in (-1,0,1) for v in ds): raise ValueError('invalid success')
    n=len(ks); w=ds.count(1); l=ds.count(-1)
    out=dict(n=n, wins=w,losses=l,ties=n-w-l,success_a=sum(int(a[k]['success']) for k in ks),success_b=sum(int(b[k]['success']) for k in ks),diff_pp=100*avg(ds) if n else '',ci_low='',ci_high='',p_exact='',ms_a=avg([float(a[k]['ms']) for k in ks]),ms_b=avg([float(b[k]['ms']) for k in ks]),delta_ms=avg([float(a[k]['ms'])-float(b[k]['ms']) for k in ks]))
    if n and interval:
        rng=random.Random(42); bs=[100*sum(rng.choices(ds,k=n))/n for _ in range(5000)]
        out.update(ci_low=quant(bs,.025),ci_high=quant(bs,.975),p_exact=min(1,2*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l)))
    return out
def index(rs,mode,run=None,suite='libero_spatial'):
    return {key(r):r for r in rs if r['mode']==mode and (run is None or r.get('run')==run) and r.get('suite',suite)==suite}
def write(p,rs,fields=None):
    if fields is None: fields=list(rs[0])
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rs)
def latency(a,b,keys,batch,suite,comp):
    ks=sorted(set(keys)&a.keys()&b.keys())
    out=dict(batch=batch,suite=suite,comparison=comp,n=len(ks),only_a=';'.join(f'{t}:{s}' for t,s in sorted(set(a)-set(b))),only_b=';'.join(f'{t}:{s}' for t,s in sorted(set(b)-set(a))))
    for name,func in [('ms',lambda r: float(r['ms'])),('prefill',lambda r:float(r['prefill'])),('other',lambda r:float(r['ms'])-float(r['prefill']))]:
        out[name+'_a']=avg([func(a[k]) for k in ks]);out[name+'_b']=avg([func(b[k]) for k in ks]);out[name+'_delta']=avg([func(a[k])-func(b[k]) for k in ks])
    return out
def corr(a,b):
    if len(a)<2 or st.pstdev(a)==0 or st.pstdev(b)==0: return ''
    return st.correlation(a,b)
def coverage(repo,ref,files):
    output=[]; issues=[]
    for su in ('goal','object'):
        fs=[x for x in files if x.startswith('results/round2/'+su+'/') and x.endswith('.csv')]
        groups=defaultdict(list); seen=set(); excluded=0
        for f in fs:
            rs,_=rows(repo,ref,f)
            for r in rs:
                t,s,step,reg=map(int,(r['task'],r['state'],r['step'],r['region']))
                if t not in range(8) or s not in range(40): excluded+=1;continue
                if r['suite']!='libero_'+su: raise ValueError('suite mismatch '+f)
                k=(t,s,step,reg)
                if k in seen: raise ValueError('duplicate region key '+str(k))
                seen.add(k);groups[k[:3]].append(r)
        for split,states in [('train',range(30)),('validation',range(30,40))]:
            wanted={(t,s) for t in range(8) for s in states}
            sub={k:v for k,v in groups.items() if k[:2] in wanted}; present={k[:2] for k in sub}
            flat=[r for v in sub.values() for r in v]
            bad=[]
            for k,v in sub.items():
                if {int(r['region']) for r in v}!=set(range(16)) or len(v)!=16 or len({tuple(float(r[f'full_{i}']) for i in range(7)) for r in v})!=1: bad.append(str(k))
            output.append(dict(suite=su,split=split,shards=len(fs),episodes=len(present),expected_episodes=len(wanted),frames=len(sub),rows=len(flat),invalid_frames=len(bad),all_zero_label_frames=sum(all(float(r['sensitivity'])==0 for r in v) for v in sub.values()),all_zero_ratio=avg([all(float(r['sensitivity'])==0 for r in v) for v in sub.values()]),similarity_drift_pearson=corr([float(r['similarity']) for r in flat],[float(r['feature_drift']) for r in flat]),excluded_test_rows=excluded,missing_episodes=';'.join(f'{t}:{s}' for t,s in sorted(wanted-present)),bad_frames=';'.join(bad)))
    return output
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--main',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--p1-only',action='store_true',help='Skip cross-suite P2 coverage; only compute frozen P0 and P1');a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True);results=out/'results';results.mkdir(exist_ok=True)
    old,h0=rows(a.repo,P0,P0PATH);new,h1=rows(a.repo,a.main,R2)
    total_input_rows=len(new)
    if a.p1_only: new=[r for r in new if r['suite']=='libero_spatial' and r['run'] in ('timing','context7','random17','random27')]
    unique(old,['task','state','mode']); unique(new,['run','suite','task','state','mode'])
    for r in old+new:
        if r['success'] not in ('0','1') or not all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('ms','prefill')): raise ValueError('invalid metrics')
    expect={(t,s) for t in range(10) for s in range(40,50)}
    for m in ('off','on','drift','random','rule','asp'):
        if set(index(old,m))!=expect: raise ValueError('P0 wrong coverage '+m)
    if len(old)!=600: raise ValueError('P0 unexpected row count')
    asp=index(old,'asp'); on=index(old,'on'); rand=index(old,'random')
    assert (paired(asp,on,expect,False)['wins'],paired(asp,on,expect,False)['losses'])==(9,9)
    assert sum(int(asp[k]['success']) for k in expect if k[0]<8)==70 and sum(int(asp[k]['success']) for k in expect if k[0]>=8)==14
    by=[]; suspects=[]
    for label,ks in [('all',expect),('seen_0_7',{k for k in expect if k[0]<8}),('unseen_8_9',{k for k in expect if k[0]>=8})]+[(str(t),{k for k in expect if k[0]==t}) for t in range(10)]:
        for name,b in [('on',on),('random',rand)]:
            by.append(dict(group=label,comparison='asp_vs_'+name,**paired(asp,b,ks)))
            if label=='all':
                for k in sorted(ks):
                    if int(asp[k]['success'])!=int(b[k]['success']):
                        suspects.append(dict(task=k[0],state=k[1],comparison=name,asp=asp[k]['success'],other=b[k]['success'],delta_ms=float(asp[k]['ms'])-float(b[k]['ms'])))
    write(results/'by_task.csv',by);write(results/'discordant.csv',suspects)
    seed_rows=[]
    seeds=[('original',rand),('random17',index(new,'random','random17')),('random27',index(new,'random','random27'))]
    common=set.intersection(*(set(s) for _,s in seeds),expect)
    for name,s in seeds:
        for cohort,ks in [('available',expect),('common_all_seeds',common)]:
            q=paired(s,on,ks); q={k:v for k,v in q.items() if k not in ('ms_a','ms_b','delta_ms')}; seed_rows.append(dict(seed=name,cohort=cohort,coverage=len(set(s)&expect),missing=';'.join(f'{t}:{st}' for t,st in sorted(expect-set(s))),**q))
    write(results/'seed_summary.csv',seed_rows)
    sw=[r for r in seed_rows if r['cohort']=='common_all_seeds' and r['n']]
    spread=(max(r['success_a']/r['n'] for r in sw)-min(r['success_a']/r['n'] for r in sw))*100 if len(sw)==3 else None
    lat=[latency(index(old,'on'),index(old,'off'),expect,'round1','libero_spatial','on-off')]
    for run,suite in sorted({(r['run'],r['suite']) for r in new if r['run'] in ('timing','context7','cross')}):
        b=index(new,'off',run,suite)
        for m in ('on','asp','rule','r1','r2'):
            x=index(new,m,run,suite)
            if x and b: lat.append(latency(x,b,set(x)&set(b),run,suite,m+'-off'))
        for m in ('asp','rule','r1','r2'):
            x=index(new,m,run,suite);y=index(new,'on',run,suite)
            if x and y: lat.append(latency(x,y,set(x)&set(y),run,suite,m+'-on'))
    write(results/'latency.csv',lat)
    files=git(a.repo,'ls-tree','-r','--name-only',a.main,'--','results/round2').decode().splitlines()
    if a.p1_only: write(results/'coverage.csv',[{'status':'not_checked_in_this_P1_snapshot'}])
    else: cov=coverage(a.repo,a.main,files);write(results/'coverage.csv',cov)
    meta=dict(p0_commit=P0,p0_sha256=h0,main_commit=a.main,round2_sha256=h1,new_rows=len(new),total_input_rows=total_input_rows,p1_only=a.p1_only,common_seed_n=len(common),common_seed_success_spread_pp=spread,files=files)
    (results/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    # SVG same frozen 10 task paired success differences; no cross-batch latency comparison.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="560" viewBox="0 0 960 560"><rect width="960" height="560" fill="#fff"/><g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif"><text x="35" y="36" font-size="24" font-weight="bold">第一轮：每任务 ASP 成功率差（百分点）</text><text x="35" y="64" font-size="15">每任务10个配对回合，探索性；右为 ASP 更好</text><line x1="500" y1="85" x2="500" y2="486" stroke="#333"/>']
    for t in range(10):
        y=95+38*t;svg.append(f'<text x="28" y="{y+18}" font-size="15">任务 {t}</text>')
        for i,name,color in [(0,'on','#2563eb'),(1,'random','#d97706')]:
            v=next(r['diff_pp'] for r in by if r['group']==str(t) and r['comparison']=='asp_vs_'+name)
            x=500+min(v,0)*3.2;width=abs(v)*3.2;svg.append(f'<rect x="{x}" y="{y+i*16}" width="{width}" height="13" fill="{color}"/><text x="{500+v*3.2+(5 if v>=0 else -5)}" y="{y+i*16+11}" text-anchor="{"start" if v>=0 else "end"}" font-size="12">{v:+.0f}</text>')
    svg.append('<rect x="35" y="508" width="20" height="14" fill="#2563eb"/><text x="65" y="520">ASP 对原缓存</text><rect x="245" y="508" width="20" height="14" fill="#d97706"/><text x="275" y="520">ASP 对随机排序</text></g></svg>')
    (results/'by_task.svg').write_text(''.join(svg),encoding='utf-8')
    # Same-batch comparison only. Bars show deltas (on minus off), separate panels.
    chart=['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="420"><rect width="950" height="420" fill="white"/><g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif"><text x="35" y="38" font-size="24" font-weight="bold">缓存开启相对关闭：同批次时延差</text><text x="35" y="65" font-size="15">毫秒 / 动作；只在各批次内部配对，非跨批速度对照</text>']
    for i,r in enumerate([x for x in lat if x['comparison']=='on-off' and x['suite']=='libero_spatial'][:2]):
        x=25+i*460;chart.append(f'<text x="{x+20}" y="100" font-weight="bold" font-size="18">{escape(r["batch"])}（{r["n"]} 对）</text><line x1="{x+210}" y1="118" x2="{x+210}" y2="310" stroke="#333"/>')
        for j,(k,label) in enumerate([('ms_delta','总时延'),('prefill_delta','Prefill'),('other_delta','其他时延')]):
            v=r[k];y=142+j*58;scale=7
            chart.append(f'<text x="{x+10}" y="{y+13}" font-size="14">{label}</text><rect x="{x+210+min(v,0)*scale}" y="{y}" width="{abs(v)*scale}" height="22" fill="{"#b45309" if v>0 else "#0f766e"}"/><text x="{x+210+v*scale+(5 if v>=0 else -5)}" y="{y+16}" text-anchor="{"start" if v>=0 else "end"}" font-size="14">{v:+.2f}</text>')
    chart.append('<text x="35" y="375" font-size="14">正值 = 开缓存更慢；负值 = 开缓存更快。其他时延包含多种开销，不能归因于单一模块。</text></g></svg>')
    (results/'latency.svg').write_text(''.join(chart),encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False))
    for r in by: print(r['group'],r['comparison'],r['wins'],r['losses'],r['diff_pp'],r['delta_ms'])
    print('seed',[(r['seed'],r['cohort'],r['n'],r['wins'],r['losses'],r['success_a']) for r in seed_rows]);print('latency',lat)
if __name__=='__main__': main()
