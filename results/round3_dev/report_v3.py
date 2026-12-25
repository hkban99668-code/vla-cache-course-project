"""Validate complete episodes and export paired results without raw trajectories."""
import csv,io,math,statistics as st
import budget_v3 as b

def pack(cols,data):
    f=io.StringIO()
    w=csv.writer(f,lineterminator='\n')
    w.writerow(cols.split())
    w.writerows(data)
    return f.getvalue().encode()

def tables(records):
    episodes=[];pairs=[]
    for t,s in b.PAIRS:
        start=None
        group={}
        for arm in b.ARMS:
            r=records.get((t,s,arm))
            if r is None:continue
            if start is None:start=r['initial_sha']
            assert start and start==r['initial_sha'] and r['model_sha']==b.WEIGHT_SHA
            assert (r['task'],r['state'],r['mode'])==(t,s,arm)
            rows=r['rows'];n=r['steps']
            assert len(rows)==n and 1<n<=220 and (r['success'] or n==220)
            assert bool(r['success'])==rows[-1]['success']
            full=rows[0]['lengths'][0]
            assert rows[0]['lengths']==[full]*32
            if arm=='matched':
                assert r['means']==b.target(records[t,s,'joint']['rows'])
            for i,row in enumerate(rows):
                assert row['step']==i and math.isfinite(row['ms']) and row['ms']>0
                if not i:continue
                d=row['budget'];c=d['counts']
                assert len(c)==4 and 0<=c[0]<=c[1]<=c[2]<=c[3]<=d['candidates']<=130
                assert [full-k for k in row['lengths']]==b.expand(c)
                assert d['flip']==(i>=2 and rows[i-1]['cmd'][-1]!=rows[i-2]['cmd'][-1])
                assert d['phase']==any(x['budget']['flip'] for x in rows[max(1,i-2):i+1])
                if arm=='v2':assert c==d['raw']
                if arm=='joint' and d['phase']:assert all(k<=max(1,round(raw*.25)) for k,raw in zip(c,d['raw']))
            measured=st.mean(sum(x['lengths']) for x in rows)
            assert abs(r['ms']-st.mean(x['ms'] for x in rows))<1e-5
            group[arm]=(int(r['success']),measured,r['ms'])
            episodes.append([t,s,arm,int(r['success']),n,r['ms'],r['prefill'],r['wall_s'],measured,full*32-measured,
              sum(x['budget']['phase'] for x in rows[1:]),sum(x['budget']['flip'] for x in rows[1:]),
              st.mean(x['budget']['risk'] for x in rows[1:]),*[st.mean(x['budget']['counts'][i] for x in rows[1:]) for i in range(4)]])
        if len(group)==4:
            a=group['joint'];m=group['matched']
            delta=abs(m[1]-a[1])/a[1]
            pairs.append([t,s,*[group[x][0] for x in b.ARMS],delta,int(delta<=b.TOL),a[2]-m[2],a[2]-group['v2'][2]])
    return {'episodes.csv':pack('task state arm success steps ms prefill_ms wall_s prefill_layer_tokens_per_step skipped_per_step phase_steps flips mean_risk mean_k2 mean_k6 mean_k9 mean_k11',episodes),
            'pairs.csv':pack('task state v2 risk joint matched relative_cost_gap matched_within_2pct joint_minus_matched_ms joint_minus_v2_ms',pairs)}
