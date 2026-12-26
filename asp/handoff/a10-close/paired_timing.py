"""Descriptive comparison only. Pair on task, state, step and repeat."""
from audit_close import D,readcsv,save,st,quant,N,modes
rows=readcsv((D/'steps.csv').read_bytes())
data={(r['phase'],r['mode'],int(r['repeat']),int(r['task']),int(r['step'])):r
      for r in rows if r['phase'] in ('detail','control')}
assert len(data)==1280
out=[]
for phase,js in [('detail',(1,2,3)),('control',(4,))]:
    for task in ['all',*range(8)]:
        for repeat in ['all',*js]:
            for step,idx in [('all',range(20)),('first',[0]),('cached_window',range(1,20))]:
                ts=range(8) if task=='all' else [task]
                reps=js if repeat=='all' else [repeat]
                pairs=[[data[phase,m,j,t,i] for m in modes] for t in ts for i in idx for j in reps]
                assert all(a['image_sha']==b['image_sha'] and a['ref_cmd']==b['ref_cmd'] for a,b in pairs)
                for k in (('predict_ms','sim_ms','peak_mib') if phase=='control' else
                          ('predict_ms','prefill_ms','decode_ms','vision_ms','sim_ms','peak_mib')):
                    a,b=zip(*[(float(x[k]),float(y[k])) for x,y in pairs])
                    delta=[x-y for x,y in zip(a,b)]
                    out.append(dict(phase=phase,task=task,repeat=repeat,window=step,metric=k,n=len(a),
                        off=st.mean(a),asp=st.mean(b),off_over_asp=st.mean(a)/st.mean(b),
                        mean_off_minus_asp=st.mean(delta),p50_diff=quant(delta,.5),p95_diff=quant(delta,.95),
                        asp_lower_count=sum(d>0 for d in delta)))
save('paired_timing.csv',out)
for d in out:
    if d['task']=='all' and d['metric']=='predict_ms' and (d['repeat']=='all' or d['window']=='all'):
        print(*[d[k] for k in ('phase','repeat','window','off','asp','off_over_asp','mean_off_minus_asp','asp_lower_count')])
for m in modes:
    values=[r for r in rows if r['mode']==m]
    detail,ctrl=[st.mean(float(r['predict_ms']) for r in values if r['phase']==p) for p in ('detail','control')]
    print(m,'detail - control (ms, %)',detail-ctrl,100*(detail/ctrl-1))
for phase in ('detail','control'):
    a=[r['off_over_asp'] for r in out if r['phase']==phase and r['window']=='all' and r['metric']=='predict_ms' and r['task']!='all' and r['repeat']=='all']
    print(phase,'speed ratio by task',a)
