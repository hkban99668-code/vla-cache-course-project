import torch
from torch import nn
import plan
class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
    def forward(self,x):
        return x[...,15]+self.adjust(x).squeeze(-1)
def load(path):
    model=Ranker()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    assert all(torch.isfinite(x).all() for x in model.parameters())
    return model.eval()

@torch.inference_mode()
def order(base,model,features,ids,ks):
    if not ids:return [],0
    x=torch.as_tensor(features,dtype=torch.float32).clone()
    x[:,3].clamp_(min=0)
    context=base.preprocess(x)
    old=base.model(context)
    new=model(torch.cat((context,torch.tensor(plan.extra(ids,ks),dtype=torch.float32),old),dim=-1))
    assert tuple(new.shape)==(16,) and torch.isfinite(new).all()
    score=new.tolist();prev=old.squeeze(-1).tolist()
    o=sorted(ids,key=lambda q:score[plan.zone(q)])
    ref=sorted(ids,key=lambda q:prev[plan.zone(q)])
    changed=any(set(o[:k])!=set(ref[:k]) for k in set(ks))
    return o,int(changed)
