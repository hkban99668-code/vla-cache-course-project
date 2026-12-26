"""Verify the three paired timing comparisons against the pinned Spatial CSV."""
import base64
import csv
import hashlib
import io
import json
import random
from statistics import quantiles
import subprocess
from audit_v5 import ROOT, REF, check, same


def main():
    d=ROOT/('spatial-'+REF[:7])
    cache=d/'connector.json'
    if cache.exists():
        raw=base64.b64decode(json.loads(cache.read_text())['b64'],validate=True)
    else:
        raw=subprocess.check_output(['git','-C',str(ROOT),'show',REF+':results/round2/episodes.csv'])
    check(hashlib.sha256(raw).hexdigest()=='28a9b804424e549b04b3400b80185961d35dedc87975ed724390e21b068bd091','input')
    bank={}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if r['run']!='timing' or r['suite']!='libero_spatial' or r['mode'] not in ('on','off','rule'):
            continue
        key=(r['mode'],int(r['task']),int(r['state']))
        check(key not in bank,key)
        y,m,p=int(r['success']),float(r['ms']),float(r['prefill'])
        bank[key]=(100*y,m,p,m-p)
    check(len(bank)==300,'coverage')
    def read(name):
        return list(csv.DictReader(io.StringIO((d/name).read_text(encoding='utf8'))))
    for a,b in [('rule','off'),('rule','on'),('on','off')]:
        label=a+'-'+b
        diffs=[[tuple(x-y for x,y in zip(bank[a,t,s],bank[b,t,s])) for s in range(40,50)] for t in range(10)]
        all_rows=[r for g in diffs for r in g]
        w=sum(r[0]>0 for r in all_rows)
        l=sum(r[0]<0 for r in all_rows)
        for row in read('comparisons.csv'):
            if row['comparison']==label:
                check((w,l)==(int(row['wins']),int(row['losses'])),label)
        rng=random.Random(20261225)
        draws=[[] for _ in range(4)]
        for _ in range(10000):
            sample=[v for g in diffs for v in rng.choices(g,k=10)]
            for values,series in zip(zip(*sample),draws):
                series.append(sum(values)/100)
        for j,name in enumerate(['success','ms','prefill','other']):
            row,=[r for r in read('intervals.csv') if r['comparison']==label and r['metric']==name]
            q=quantiles(draws[j],n=40,method='inclusive')
            for k,v in [('delta',sum(x[j] for x in all_rows)/100),('low',q[0]),('high',q[-1])]:
                same(v,row[k],(label,name,k))
        print(label,w,l,'OK')


if __name__=='__main__':
    main()
