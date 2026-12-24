import torch, numpy as np,json
from dataset import read_csv,labels
from policy import load_policy
import online
torch.set_num_threads(1)
p=load_policy('model')
q=online.load()
rows=read_csv('data.csv')
cfg=json.load(open('model/config.json'))
val=[]
for f in rows:
 a=p.scores(f.x).numpy()
 b=online.score(q,f.x)
 np.testing.assert_array_equal(a,b)
 if f.part=='val':val.append((labels(f,cfg),b))
y,z=map(np.stack,zip(*val))
assert len(val)==776 and abs(np.mean((y-z)**2)-cfg['validation_mse'])<1e-6
print('VERIFIED',len(rows),len(val),np.mean((y-z)**2))
