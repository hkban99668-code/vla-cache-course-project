"""Independent offline validation and statistics. Python 3.10+ standard library."""
import csv,hashlib,io,json,math,statistics as st,zipfile,zlib,struct,sys
from collections import Counter
from pathlib import Path
from itertools import product
if not __debug__: raise RuntimeError("Run without -O")
D=Path(__file__).resolve().parent
N='NA'
modes=('off','asp')
def sha(b): return hashlib.sha256(b).hexdigest()
def readcsv(data): return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'),newline=''),strict=True))
def save(name,rows):
    with (D/name).open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def rawrgb(p):
    """Decode the 224 x 224 RGB8 noninterlaced probes before hashing."""
    assert p[:8]==b'\x89PNG\r\n\x1a\n'
    data=b''
    i=8
    while i<len(p):
        n=int.from_bytes(p[i:i+4],'big')
        k=p[i+4:i+8]
        v=p[i+8:i+8+n]
        assert zlib.crc32(k+v)==int.from_bytes(p[i+8+n:i+12+n],'big')
        if k==b'IHDR': assert struct.unpack('>IIBBBBB',v)==(224,224,8,2,0,0,0)
        if k==b'IDAT': data+=v
        i+=n+12
    assert i==len(p) and k==b'IEND'
    data=zlib.decompress(data)
    assert len(data)==673*224
    last=bytearray(672)
    out=bytearray()
    for i in range(0,len(data),673):
        fn=data[i]
        cur=bytearray()
        for j,b in enumerate(data[i+1:i+673]):
            left=cur[j-3] if j>=3 else 0
            up=last[j]
            diag=last[j-3] if j>=3 else 0
            if fn==4:
                pred=left+up-diag
                offset=min((left,up,diag),key=lambda x:abs(x-pred))
            else: offset=(0,left,up,(left+up)//2)[fn]
            cur.append((b+offset)&255)
        last=cur
        out.extend(cur)
    return out
def diff(x,y):
    assert len(x)==len(y)==7
    return next((i for i in range(7) if x[i]!=y[i]),N)
def quant(v,q):
    v=sorted(v)
    i=(len(v)-1)*q
    a=int(i)
    return v[a]+(i-a)*(v[math.ceil(i)]-v[a])
def uniq(group,k): return len({r[k] for r in group})
def dims(r): return tuple(int(r[k]) for k in ('task','state','repeat','step'))
def audit(path,expected):
    assert sha(path.read_bytes())==expected
    with zipfile.ZipFile(path) as z:
        assert len(z.infolist())==18 and sum(i.file_size for i in z.infolist())<12000000
        assert z.testzip() is None
        inputs=['run_close.py','first_step.json','divergence.csv']
        for f in inputs: assert z.read(f)==(D/f).read_bytes(),f
        cases={(int(r['task']),int(r['state'])) for r in readcsv(z.read('divergence.csv'))
               if r['mode']=='off' and r['first_cmd_diff_zero_based']=='0'}
        assert len(cases)==12
        tables=['steps.csv','warmup.csv','runtime.json']
        images={(t,s):f'frames/t{t:02}_s{s:02}.png' for t,s in cases}
        assert set(z.namelist())==set(tables+inputs+list(images.values()))
        pixels={k:sha(rawrgb(z.read(f))) for k,f in images.items()}
        meta=json.loads(z.read('runtime.json'))
        assert set(map(tuple,meta['cases']))==cases
        assert meta['steps_sha256']==sha(z.read('steps.csv'))
        assert meta['script_sha256']==sha(z.read('run_close.py'))
        assert len(meta['weights_sha256'])==4 and meta['hardware'].startswith('NVIDIA A10,')
        rows=readcsv(z.read('steps.csv'))
        warm=readcsv(z.read('warmup.csv'))
        assert len(warm)==6 and {(r['mode'],int(r['step'])) for r in warm}==set(product(modes,range(3)))
        assert len(rows)==1512 and Counter(r['phase'] for r in rows)==meta['counts']==dict(probe=72,reference=160,detail=960,control=320)
        assert all(None not in r and None not in r.values() and r['suite']=='libero_spatial' for r in rows+warm)
        by={(r['phase'],r['mode'],*dims(r)):r for r in rows}
        assert len(by)==len(rows)
        for r in rows+warm:
            for k in ('action','cmd'):
                v=json.loads(r[k])
                assert len(v)==7 and all(map(math.isfinite,v))
            for k in r:
                if k.endswith('_ms') or k=='peak_mib':
                    if r[k]!=N: assert 0<=float(r[k])<1e6,(r[k],k)
            assert float(r['predict_ms'])>0 and float(r['peak_mib'])>0
            if r['phase'] in ('probe','detail'):
                for k in ('prefill_ms','decode_ms','vision_ms','processor_ms'):
                    assert float(r[k])>0
                assert len(json.loads(r['output_tokens']))==7
                if r['mode']=='asp' and int(r['step']):
                    assert all(r[k]!=N for k in ('features_ms','score_ms','index_ms','schedule_ms','counts'))
            else: assert r['prefill_ms']==r['decode_ms']==N
        hist={(r['task'],r['state'],r['mode']):r for r in json.loads((D/'history_actions.json').read_bytes())}
        assert len(hist)==24
        first=[]
        for t,s in sorted(cases):
            group=[by['probe',m,t,s,j,0] for m,j in product(modes,range(1,4))]
            for r in group:
                m=r['mode']
                h=hist[t,s,m]
                assert r['image_sha']==r['initial_sha']==pixels[t,s]==h['initial_sha']
                assert r['counts']==r['features_ms']==r['sim_ms']==N
                assert len(r['tensor_sha'])==len(r['input_ids_sha'])==64
                ids=json.loads(r['input_ids'])
                assert sha(struct.pack('<'+'q'*len(ids),*ids))==r['input_ids_sha']
                assert json.loads(r['history_a10_cmd'])==h['a10_cmd']
                assert json.loads(r['history_4090_cmd'])==h['rtx4090_cmd']
                cmd=json.loads(r['cmd'])
                raw=json.loads(r['action'])
                j=diff(h['a10_cmd'],h['rtx4090_cmd'])
                assert j!=N
                a=diff(cmd,h['a10_cmd'])
                b=diff(cmd,h['rtx4090_cmd'])
                assert str(a)==r['first_vs_a10'] and str(b)==r['first_vs_4090']
                gaps=json.loads(r['logit_gap'])
                o=json.loads(r['output_tokens'])
                assert len(gaps)==7 and all(0<=g<1e9 for g in gaps)
                first.append(dict(task=t,state=s,mode=m,repeat=r['repeat'],step=0,
                    historical_cmd_dim=j,historical_action_dim=diff(h['a10_action'],h['rtx4090_action']),
                    new_vs_a10_cmd_dim=a,new_vs_4090_cmd_dim=b,new_vs_a10_action_dim=diff(raw,h['a10_action']),
                    new_vs_4090_action_dim=diff(raw,h['rtx4090_action']),a10_old=h['a10_cmd'][j],
                    rtx4090_old=h['rtx4090_cmd'][j],a10_now=cmd[j],token_at_historical_dim=o[j],
                    top2_ids=json.dumps(json.loads(r['top2_ids'])[j]),gap_at_historical_dim=gaps[j],
                    first_token_vs_raw_argmax=diff(o,json.loads(r['raw_argmax'])),
                    **{'unique_'+k:uniq(group,k) for k in ('tensor_sha','input_ids_sha','action','cmd','output_tokens','logit_gap')}))
        for f in tables:
            dest=D/f
            if dest.exists(): assert dest.read_bytes()==z.read(f)
            else: dest.write_bytes(z.read(f))
    print('ARCHIVE',expected,meta['counts'],'PNG/CRC, warmups, SHA, inputs and rows OK')
    save('first_divergence.csv',first)
    for k in ('historical_cmd_dim','new_vs_a10_cmd_dim','new_vs_4090_cmd_dim','new_vs_a10_action_dim','new_vs_4090_action_dim','first_token_vs_raw_argmax','gap_at_historical_dim','unique_tensor_sha','unique_input_ids_sha','unique_cmd','unique_action','unique_output_tokens','unique_logit_gap'):
        print(k,dict(Counter(x[k] for x in first)))
    replay=[]
    for t in range(8):
        for i in range(20):
            ref=by['reference','off',t,32,0,i]
            initial=by['reference','off',t,32,0,0]['image_sha']
            assert ref['initial_sha']==initial and ref['ref_cmd']==ref['cmd']
            for j in range(1,5):
                phase='control' if j==4 else 'detail'
                pair=[by[phase,m,t,32,j,i] for m in modes]
                for m,r in zip(modes,pair):
                    assert r['initial_sha']==initial and r['image_sha']==ref['image_sha']
                    assert r['ref_cmd']==ref['cmd'] and float(r['sim_ms'])>0
                    assert (r['counts']!=N)==(m=='asp' and i>0)
                    assert by['control',m,t,32,4,i]['image_sha']==r['image_sha']
                    if phase=='detail':
                        ctrl=by['control',m,t,32,4,i]
                        base=by['detail',m,t,32,1,i]
                        replay.append(dict(task=t,state=32,step=i,mode=m,repeat=j,
                            vs_ref_cmd=diff(json.loads(r['cmd']),json.loads(ref['cmd'])),
                            vs_repeat1_cmd=diff(json.loads(r['cmd']),json.loads(base['cmd'])),
                            vs_repeat1_tokens=diff(json.loads(r['output_tokens']),json.loads(base['output_tokens'])),
                            vs_control_cmd=diff(json.loads(r['cmd']),json.loads(ctrl['cmd'])),
                            vs_control_action=diff(json.loads(r['action']),json.loads(ctrl['action'])),
                            vs_control_counts=int(r['counts']!=ctrl['counts'] or r['changed']!=ctrl['changed'])))
    save('replay_checks.csv',replay)
    print('replay alignment: 1280/1280')
    comparisons=[]
    for t,j in product(range(8),range(1,5)):
        phase='control' if j==4 else 'detail'
        pairs=[[by[phase,m,t,32,j,i] for m in modes] for i in range(20)]
        obj=dict(task=t,state=32,phase=phase,repeat=j)
        for k in ('cmd','action','output_tokens'):
            if phase=='control' and k=='output_tokens':
                obj.update({k+'_steps':N,k+'_first_step':N,k+'_first_dim':N})
            else:
                ds=[(i,diff(json.loads(a[k]),json.loads(b[k]))) for i,(a,b) in enumerate(pairs) if a[k]!=b[k]]
                s,d=ds[0] if ds else (N,N)
                obj.update({k+'_steps':len(ds),k+'_first_step':s,k+'_first_dim':d})
        comparisons.append(obj)
    save('replay_first.csv',comparisons)
    print('Pairwise first cmd by task',[(x['task'],x['cmd_first_step'],x['cmd_first_dim'],x['cmd_steps']) for x in comparisons if x['repeat']==1])
    for m in modes:
        vals=[r for r in replay if r['mode']==m]
        print(m,{k:sum(x[k]!=N for x in vals) for k in ('vs_ref_cmd','vs_repeat1_cmd','vs_repeat1_tokens','vs_control_cmd','vs_control_action')},'policy changes',sum(x['vs_control_counts'] for x in vals))
    metrics=[k for k in rows[0] if k.endswith('_ms') or k=='peak_mib']
    out=[]
    def summarize(data,phase,m,step,rep):
        for k in metrics:
            v=[float(x[k]) for x in data if x[k]!=N]
            obj=dict(phase=phase,mode=m,step=step,repeat=rep,metric=k,n=len(v),missing=len(data)-len(v),
                     mean=st.mean(v) if v else N,p50=quant(v,.5) if v else N,p95=quant(v,.95) if v else N,
                     repeat_mean_min=N,repeat_mean_max=N,repeat_mean_range=N,repeat_mean_sd=N)
            if v and rep=='all' and phase in ('probe','detail'):
                means=[st.mean(float(x[k]) for x in data if x[k]!=N and int(x['repeat'])==j) for j in (1,2,3)]
                obj.update(repeat_mean_min=min(means),repeat_mean_max=max(means),
                           repeat_mean_range=max(means)-min(means),repeat_mean_sd=st.stdev(means))
            out.append(obj)
    for phase,m in product(('detail','control','reference','probe','warmup'),modes):
        data=[r for r in rows+warm if r['mode']==m and r['phase']==phase]
        if not data: continue
        summarize(data,phase,m,'all','all')
        for j in sorted(set(x['repeat'] for x in data)):
            summarize([x for x in data if x['repeat']==j],phase,m,'all',j)
        if phase in ('detail','control'):
            for i in range(20): summarize([r for r in data if int(r['step'])==i],phase,m,i,'all')
            summarize([r for r in data if int(r['step'])>0],phase,m,'1-19','all')
    save('timing.csv',out)
    for o in out:
        if o['phase'] in ('detail','control') and o['step']=='all' and o['repeat']=='all' and o['n']:
            print(o['phase'],o['mode'],o['metric'],o['n'],*[round(o[k],5) if o[k]!=N else N for k in ('mean','p50','p95','repeat_mean_range')])
    print('Validation complete')
if __name__=='__main__':
    src=D/'A10-close-1226.zip'
    expected=sys.argv[1] if len(sys.argv)>1 else json.loads((D/'manifest.json').read_bytes())['files'][src.name]['sha256']
    audit(src,expected)
