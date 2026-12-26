from pathlib import Path
import time, json, os, fcntl
import numpy as np
from analyze import read, fit, report

root = Path(__file__).resolve().parent
lock = (root / 'rolling.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
folder = root / 'w12'
last = -1
def update():
    global last
    count = len(list((folder / 'done').glob('*.json')))
    if count == last:
        return
    result = {}
    for suite in ('spatial','goal','object'):
        data = read(folder, suite)
        train = {key: rows for key, rows in data.items() if key[1] < 30}
        result[suite] = dict(train=len(train), dev=len(data)-len(train))
        if len(train) >= 4:
            predict, params = fit(train)
            assert all(np.isfinite(x).all() for x in params.values())
            np.savez(root / 'current.npz', **params)
            os.replace(root / 'current.npz', root / (suite + '.npz'))
            if suite == 'spatial':
                for n in (16,32,64):
                    dest = root / f'freeze{n}.npz'
                    subset = {key: rows for key,rows in train.items() if key[1] < n//8}
                    if len(subset)==n and not dest.exists():
                        _, weights = fit(subset)
                        assert all(np.isfinite(x).all() for x in weights.values())
                        np.savez(root / 'temp.npz', **weights)
                        os.replace(root / 'temp.npz', dest)
                        print('FROZEN', n, time.ctime())
            if len(train)>=16 and len(data)>len(train):
                result[suite] = report(data, folder/suite)
    (root/'stats.tmp').write_text(json.dumps(result, allow_nan=False))
    os.replace(root/'stats.tmp',root/'stats.json')
    print(time.ctime(),count,{s:v['train'] for s,v in result.items()})
    last = count

while time.time()<1798257600 and not any(p.exists() for p in (root/'STOP',root/'PAUSE',root.parent/'STOP',root.parent.parent/'STOP_NIGHT')):
    update()
    if (root/'COMPLETE').exists():
        break
    time.sleep(20)
update()
