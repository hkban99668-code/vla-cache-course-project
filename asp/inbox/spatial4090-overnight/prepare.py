"""Convert real Spatial overnight training shards only. Output to stdout."""
import csv
import sys
from pathlib import Path

def convert(paths):
    rows = {}
    for path in paths:
        if not Path(path).match('train_s*.csv'):
            raise ValueError(path)
        with open(path, newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[k]) for k in ('task','state','step','region'))
                if key in rows or row['suite']!='libero_spatial' or not (0<=key[0]<8 and 0<=key[1]<30 and 0<=key[3]<16):
                    raise ValueError(key)
                drift = float(row['feature_drift'])
                if not -1e-6 <= drift <= 2.000001:
                    raise ValueError(key)
                if drift < 0:
                    row['feature_drift']='0'
                row.update(source='real',run_id='spatial4090-overnight',dtype='bf16',
                           feature_version='spatial4090-pilot257')
                rows[key]=row
    if not rows or len(rows)!=16*len({k[:3] for k in rows}):
        raise ValueError('empty or incomplete frames')
    writer=csv.DictWriter(sys.stdout,fieldnames=next(iter(rows.values())).keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows))

if __name__=='__main__':
    convert(sys.argv[1:])
