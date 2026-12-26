"""Optional local verification from the two frozen archives. Reads only trace data."""
from pathlib import Path
import gzip,json,zipfile,hashlib,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('asp/analysis').resolve()))
import audit_v5 as a
def extract():
    assert a.REF=='80d195f3a30b354cadb4bb1f8d803a7b4cc9b533'
    z=zipfile.ZipFile('a10-crossgpu-prep-20261226/results-a10-v5-100/A10-Spatial-100.zip')
    hist=json.loads((D/'first_step.json').read_bytes())
    ref={}
    for t in sorted(set(h['task'] for h in hist)):
        for row in gzip.decompress(a.read(f'traces/t{t:02}.jsonl.gz')).splitlines():
            r=json.loads(row)
            ref[t,r['state'],r['mode']]=r
    for h in hist:
        t,s,m=h['task'],h['state'],h['mode']
        for key,old in [('a10',json.loads(z.read(f't{t:02}_s{s:02}_{m}.json'))),('rtx4090',ref[t,s,m])]:
            assert (old['task'],old['state'],old['mode'])==(t,s,m)
            assert old['initial_sha']==h['initial_sha'] and old['rows'][0]['step']==0
            assert old['rows'][0]['cmd']==h[key+'_cmd']
            h[key+'_action']=old['rows'][0]['action']
    data=(json.dumps(hist,indent=2)+'\n').encode()
    (D/'history_actions.json').write_bytes(data)
    print(len(hist),hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    extract()
