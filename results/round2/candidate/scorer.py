import torch, numpy as np, json
from pathlib import Path
from context_impl import Context
from policy import ASP
d=Path(__file__).resolve().parent
def load():
 cfg=json.loads((d/'context_rank7.json').read_text())
 assert cfg['dim']==10 and cfg['method']=='context_rank' and cfg['seed']==7
 model=ASP(10)
 model.load_state_dict(torch.load(d/'context_rank7.pt',map_location='cpu',weights_only=True))
 return Context(cfg,model).eval()
def scores(p,x):
 x=np.asarray(x).copy()
 x[:,3]=np.maximum(x[:,3],0)
 y=p.scores(x).numpy().reshape(16)
 assert np.isfinite(y).all()
 return y
