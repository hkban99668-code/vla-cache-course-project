"""Build auditable per-region labels; no actions, server metadata or KV exported."""
from pathlib import Path
import csv,math,json,io,collections,os
features='similarity attention cache_age feature_drift motion_magnitude gripper_state'.split()
def error(a,b):
    assert len(a)==len(b)==7 and all(map(math.isfinite,a+b)) and abs(a[-1])==abs(b[-1])==1
    return math.dist(a[:3],b[:3])/0.4433838091385869+math.dist(a[3:6],b[3:6])/0.1279689164229613+int(a[6]!=b[6])
def zone(i):return (i-1)//64*4+(i-1)%16//4
def rows(d):
    s,t,k,i=[d[x] for x in ('suite','task','state','step')]
    assert t in range(8) and s in ('goal','spatial','object') and k in (*range(30),33,34)
    assert d['feature_error']<1e-5
    ids,ks,order=d['ids'],d['ks'],d['v2order']
    assert ids==sorted(set(ids))==sorted(order) and 1<=min(ids)<=max(ids)<=256
    assert 0<len(ids)<=d['stable']<=130 and len(ks)==32 and ks==sorted(ks) and ks[-1]<=len(ids)
    layer=[ks[j] for j in (2,6,9,11)]
    assert ks==[0,0]+[layer[0]]*4+[layer[1]]*3+[layer[2]]*2+[layer[3]]*21
    score=d['scores']['v2']
    assert len(score)==len(d['features'])==16 and order==sorted(ids,key=lambda q:score[zone(q)])
    assert set(map(int,d['swaps']))<={zone(z) for z in ids}
    for j,x in enumerate(d['features']):
        assert len(x)==6 and all(map(math.isfinite,x+[score[j]]))
        m=sum(zone(q)==j for q in ids)
        moved=sum(min(a,m)-max(a-len(ids)+m,0) for a in ks)
        values=['','','','']
        if moved:
            v=d['swaps'][str(j)]
            assert moved==v['moved']
            f,b=[error(v[arm],d['full']) for arm in ['front','back']]
            delta=f-b
            values=[f,b,delta,1 if delta>1e-10 else -1 if delta< -1e-10 else 0]
        else:assert str(j) not in d['swaps']
        yield [s,t,k,i,j,*x,score[j],len(ids),m,*layer,moved,error(d['forced'][j],d['full']),*values]
header='suite task state step region'.split()+features+' v2_score legal_total legal_region k2 k6 k9 k11 moved forced_label front_error back_error delta sign'.split()
def export():
    folder=Path('labels');folder.mkdir(exist_ok=True)
    groups=collections.defaultdict(list)
    for path in sorted(Path('raw/done').glob('*.json')):
        item=json.loads(path.read_text())
        s,t,k=[item[key] for key in ('suite','task','state')]
        groups[s,k].append((t,item['steps']))
    for (s,k),tasks in sorted(groups.items()):
        target=folder/f"{s}_{'train' if k<30 else 'validation'}_{k:02}.csv"
        content=io.StringIO();w=csv.writer(content,lineterminator='\n');w.writerow(header)
        for t,steps in sorted(tasks):
            for i in steps:
                d=json.loads(Path(f'raw/samples/{s}_{t}_{k}_{i}.json').read_text())
                assert (d['suite'],d['task'],d['state'],d['step'])==(s,t,k,i)
                w.writerows(rows(d))
        data=content.getvalue().encode()
        if target.exists():
            old=target.read_bytes()
            assert set(old.splitlines())<=set(data.splitlines())
            if old==data:continue
        target.with_suffix('.tmp').write_bytes(data);target.with_suffix('.tmp').replace(target)
    print('Validated',sum(map(len,groups.values())),'episodes',len(groups),'shards')
if __name__=='__main__':export()
