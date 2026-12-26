import torch
from policy import Policy
class Context(Policy):
    def preprocess(self,x):
        z=super().preprocess(x)[...,1:]
        a=z[...,:3]
        diff=a-a.mean(-2,keepdim=True)
        norm=diff/(1e-3+a.std(-2,keepdim=True,unbiased=False))
        i=torch.arange(16,device=a.device)
        coords=torch.stack((i//4,i%4),1).float()/1.5-1
        return torch.cat([z,norm,coords.expand(*z.shape[:-1],2)],-1)
