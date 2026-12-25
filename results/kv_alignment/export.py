"""Recompute costs and exposure from verified legal-token replays."""
from pathlib import Path
import math,csv,json
def error(u,v):
    return math.dist(u[:3],v[:3])/0.4433838091385869+math.dist(u[3:6],v[3:6])/0.1279689164229613+int(u[6]!=v[6])
def region(z):
    z-=1
    return (z//64)*4+(z%16)//4
def write(fname,rows):
    with open(fname,'w') as stream:
        w=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
frames=[];regions=[]
archive={(r['suite'],int(r['task']),int(r['state']),int(r['step'])):r for r in csv.DictReader(open('archive.csv'))}
for f in sorted(Path('observed').glob('*.json')):
    d=json.loads(f.read_text())
    suite,t,s,i=[d[k] for k in ['suite','task','state','step']]
    ref=archive[suite,t,s,i]
    ids=d['ids']; n=len(ids); ks=d['ks']; v=d['v2order'];h=d['hardorder']
    assert ids==sorted(set(ids))==sorted(v)==sorted(h) and 1<=min(ids)<=max(ids)<=256 and n<=d['stable']<=130
    assert ks==[0]*2+[ks[2]]*4+[ks[6]]*26 and sum(ks)==int(ref['layer_tokens'])
    assert list(map(int,[ref['layer2'],ref['layer6']]))==[ks[2],ks[6]]
    assert d['feature_error']<1e-5
    def err(act):return error(act,d['full'])
    assert abs(err(d['base'])-float(ref['actual_error']))<1e-9
    y=[err(a) for a in d['forced']]
    assert abs(sum(y)/16-float(ref['forced_mean']))<1e-9
    def swaps(a,b):return sum(len(set(a[:k])-set(b[:k])) for k in ks)
    common=dict(suite=suite,task=t,state=s,step=i)
    frames.append(dict(**common,stable=d['stable'],legal=n,k2=ks[2],k6=ks[6],token_layers=sum(ks),
          v2_vs_original_swaps=swaps(v,ids),hard_vs_v2_swaps=swaps(h,v),
          base_error=err(d['base']),v2_error=err(d['acts']['v2']),hard_error=err(d['acts']['hard']),
          random_error=err(d['acts']['random']),v2_vs_base_action=error(d['acts']['v2'],d['base']),
          hard_vs_v2_action=error(d['acts']['hard'],d['acts']['v2'])))
    for j in range(16):
        m=sum(region(q)==j for q in ids)
        def count(o,k):return sum(region(q)==j for q in o[:k])
        diff=sum(min(k,m)-max(k-(n-m),0) for k in ks)
        ext=dict(front_error='',back_error='',action_change='',delta='',delta_per_swap='')
        if diff:
            swap=d['swaps'][str(j)]
            assert diff==swap['moved']
            fr,ba=swap['front'],swap['back']
            delta=err(fr)-err(ba)
            ext=dict(front_error=err(fr),back_error=err(ba),action_change=error(fr,ba),delta=delta,delta_per_swap=delta/diff)
        regions.append(dict(**common,region=j,legal=m,v2_k2=count(v,ks[2]),v2_k6=count(v,ks[6]),
                      hard_k2=count(h,ks[2]),hard_k6=count(h,ks[6]),forced_label=y[j],v2_score=d['scores']['v2'][j],
                      hard_score=d['scores']['hard'][j],swapped_token_layers=diff,**ext))
assert len(regions)==16*len(frames)
write('frames.csv',frames);write('regions.csv',regions)
