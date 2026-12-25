"""Run with Python 3.9+ next to archive.csv, regions.csv and frames.csv."""
import csv, statistics as st
from itertools import combinations
from collections import defaultdict
def load(name):
    with open(name+'.csv') as stream:
        return [{k:(v if k=='suite' or v=='' else float(v)) for k,v in row.items()} for row in csv.DictReader(stream)]
def key(r):return tuple(r[x] for x in ('suite','task','state','step'))
def ranks(a):
    return [sum(v<x for v in a)+0.5*sum(v==x for v in a) for x in a]
def rho(x,y):
    a,b=ranks(x),ranks(y)
    if len(a)<2 or not st.pstdev(a) or not st.pstdev(b):return None
    return st.mean((u-st.mean(a))*(v-st.mean(b)) for u,v in zip(a,b))/st.pstdev(a)/st.pstdev(b)
def avg(data):return round(st.mean(data),5) if data else None
def counts(data):return (sum(x>1e-10 for x in data),sum(x< -1e-10 for x in data),sum(abs(x)<=1e-10 for x in data))
def compare(records,score,target):
    # Per frame, discard ties in either coordinate; ties reported separately in raw regions.
    concord=[]
    for u,v in combinations(records,2):
        a=u[score]-v[score];b=u[target]-v[target]
        if abs(a)>1e-10 and abs(b)>1e-10:concord.append(int(a*b>0))
    return concord
archive=load('archive')
frames=load('frames')
regions=load('regions')
assert len({key(r) for r in frames})==len(frames)
assert len({(*key(r),r['region']) for r in regions})==len(regions)==len(frames)*16
print('Archive: N, K2, K6, all-zero labels, all-zero but changed action, positive but unchanged')
print(len(archive),avg([r['layer2'] for r in archive]),avg([r['layer6'] for r in archive]),
      sum(r['forced_max']==0 for r in archive),sum(r['forced_max']==0 and r['actual_error']>0 for r in archive),
      sum(r['forced_max']>0 and r['actual_error']==0 for r in archive))
for suite in ['all','spatial','goal','object']:
    f=[r for r in frames if suite in ('all',r['suite'])]
    if not f:continue
    reg=[r for r in regions if suite in ('all',r['suite'])]
    sel=[r for r in reg if r['delta']!='']
    byframe=defaultdict(list)
    for r in sel:byframe[key(r)].append(r)
    print(suite,'frames,regions,eligible,full16',len(f),len(reg),len(sel),sum(r['legal']==16 for r in reg))
    print('mean legal/region; positive forced but no legal; V2 vs original, V4 vs V2 action changes',avg([r['legal'] for r in reg]),
          sum(r['legal']==0 and r['forced_label']>0 for r in reg),sum(r['v2_vs_base_action']>0 for r in f),sum(r['hard_vs_v2_action']>0 for r in f))
    print('front hurts/helps/ties',counts([r['delta'] for r in sel]),'front/back different',sum(r['action_change']>0 for r in sel))
    for positive in (True,False):
        subset=[r for r in sel if (r['forced_label']>0)==positive]
        print('positive label',positive,len(subset),counts([r['delta'] for r in subset]))
    print('action error: orig v2 v4 random',*[avg([r[k+'_error'] for r in f]) for k in ('base','v2','hard','random')])
    print('V4 hurts/helps/ties vs V2',counts([r['hard_error']-r['v2_error'] for r in f]))
    for score,target in [('forced_label','delta'),('forced_label','action_change'),('forced_label','delta_per_swap'),
                         ('v2_score','delta'),('hard_score','delta'),('hard_score','forced_label')]:
        groups=list(byframe.values())
        pairs=[compare(g,score,target) for g in groups]
        pairs=[p for p in pairs if p]
        corrs=[rho([u[score] for u in g],[u[target] for u in g]) for g in groups]
        print(score,target,'N, frame acc, pairs, pair acc, Spearman',len(pairs),avg([st.mean(p) for p in pairs]),
              sum(map(len,pairs)),avg([v for p in pairs for v in p]),avg([x for x in corrs if x is not None]))
print('Matched diagnostic by suite. Accuracy excludes tied labels and tied error differences.')
w=open('summary.csv','w')
writer=csv.writer(w,lineterminator='\n')
writer.writerow('suite frames regions no_candidates full_16 legal_per_region legal_max late_reuse_per_frame actual_swaps old_positive_no_candidates action_changes hurts helps ties zero_hurts zero_eligible positive_hurts positive_eligible informative_frames pairwise_accuracy label_rho v2_rho hard_rho frames_hard_action_diff'.split())
for suite in ('all','spatial','goal','object'):
    fs=[r for r in frames if suite in ('all',r['suite'])]
    if not fs:continue
    rs=[r for r in regions if suite in ('all',r['suite'])]
    xs=[r for r in rs if r['delta']!='']
    b=defaultdict(list)
    for r in xs:b[key(r)].append(r)
    def corr(s):
        vals=[rho([u[s] for u in g],[u['delta'] for u in g]) for g in b.values()]
        return avg([v for v in vals if v is not None])
    info=[compare(g,'forced_label','delta') for g in b.values()]
    info=[v for v in info if v]
    out=[suite,len(fs),len(rs),sum(r['legal']==0 for r in rs),sum(r['legal']==16 for r in rs),
         avg([r['legal'] for r in rs]),int(max(r['legal'] for r in rs)),avg([r['k6'] for r in fs]),
         len(xs),sum(r['legal']==0 and r['forced_label']>0 for r in rs),
         sum(r['action_change']>0 for r in xs),*counts([r['delta'] for r in xs]),
         sum(r['forced_label']==0 and r['delta']>1e-10 for r in xs),sum(r['forced_label']==0 for r in xs),
         sum(r['forced_label']>0 and r['delta']>1e-10 for r in xs),sum(r['forced_label']>0 for r in xs),
         len(info),avg([st.mean(v) for v in info]),corr('forced_label'),corr('v2_score'),corr('hard_score'),
         sum(r['hard_vs_v2_action']>0 for r in fs)]
    print(*out);writer.writerow(out)
w.close()
# Compare the model's ordering against both targets on exactly the same non-tied pairs.
for model in ('hard_score','v2_score'):
    shared=defaultdict(list)
    for r in regions:
        if r['delta']!='':shared[key(r)].append(r)
    both=[]
    for group in shared.values():
        pairs=[]
        for u,v in combinations(group,2):
            z,y,d=(u[k]-v[k] for k in (model,'forced_label','delta'))
            if min(abs(z),abs(y),abs(d))>1e-10:pairs.append([int(z*y>0),int(z*d>0),int(y*d>0)])
        if pairs:both.append([len(pairs),*[st.mean(x) for x in zip(*pairs)]])
    print(model,'shared frames, pairs, agreement (model-label, model-delta, label-delta)',len(both),sum(x[0] for x in both),*[avg([x[k] for x in both]) for k in (1,2,3)])
