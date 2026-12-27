"""Separable AutoSTPP kernel. One batch matrix per branch and dimension."""
import hashlib

import numpy as np
import torch
from torch import nn

from forecast_external.deep import features, LOOKBACK

TRAIN_INPUT = '9cac4c9284707283f96f59f24b7d04d72340190946a28cf37a194972aba8790f'


class Kernel(nn.Module):
    """Vectorize the three scalar networks in each of the L and M products.

    Batched matrix multiplication treats products and axes as independent
    networks. All coordinate weights are nonnegative after projection.
    The original L negates all three outputs. Its additional negative sign
    in the cuboid formula cancels their product.
    """
    def __init__(self,prod=2,width=32):
        super().__init__()
        # Upstream initializes 3 scalar networks per product, L then M.
        nets = [nn.Sequential(nn.Linear(1,width), nn.Tanh(), nn.Linear(width,width),
                              nn.Tanh(), nn.Linear(width,1)) for _ in range(6*prod)]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i in (0,2,4):
            self.weights.append(nn.Parameter(torch.stack([net[i].weight.T for net in nets])))
            self.biases.append(nn.Parameter(torch.stack([net[i].bias for net in nets])[:,None]))
        self.bg = nn.Parameter(torch.ones(1))
        self.products = 2*prod
        self.project()

    @torch.no_grad()
    def project(self):
        for w in self.weights:
            w.clamp_(min=0)

    def both(self, x):
        # x is [flat query,dimension]. Return [product,dimension,flat query]
        v = x.T.unsqueeze(0).expand(self.products,-1,-1).reshape(-1,len(x),1)
        for i in range(2):
            v = torch.tanh(torch.baddbmm(self.biases[i],v,self.weights[i]))
            g = (1-v.square())*(self.weights[i] if i == 0 else torch.bmm(g,self.weights[i]))
        return (torch.baddbmm(self.biases[2],v,self.weights[2]).reshape(self.products,3,-1),
                torch.bmm(g,self.weights[2]).reshape(self.products,3,-1))

    def values(self,x):
        v = x.T.unsqueeze(0).expand(self.products,-1,-1).reshape(-1,len(x),1)
        for i in range(2):
            v = torch.tanh(torch.baddbmm(self.biases[i],v,self.weights[i]))
        return torch.baddbmm(self.biases[2],v,self.weights[2]).reshape(self.products,3,-1)

    def forward(self,x,y):
        batch = len(x)
        t = x[...,2].cumsum(-1)
        lo = torch.cat((-x[...,:2],(t[:,-1:]-t)[...,None]),-1).reshape(-1,3)
        ob = lo+y.expand(-1,x.shape[1],-1).reshape(-1,3)
        # Each separable component has intensity 3 f'(x) g'(y) h'(t).
        # Its box integral is 3 times the product of the three increments.
        val, grad = self.both(ob)
        rate = 3*(grad[:,0]*grad[:,1]*grad[:,2]).view(self.products,batch,-1).sum((0,2))
        rate = rate + self.bg.detach().exp()  # upstream calc_background(...).item()
        bound = self.values(torch.cat((lo,lo+1),dim=0))
        a,b = bound.chunk(2,-1)
        mass = 3*((b[:,0]-a[:,0])*(b[:,1]-a[:,1])*(val[:,2]-a[:,2]))
        mass = mass.view(self.products,batch,-1).sum((0,2))+y[:,-1,2]*self.bg.exp()
        return mass.mean()-rate.log().mean()


def windows(t,xy,split):
    h = hashlib.sha256()
    for key, arr in (('split',split),('t',t),('xy',xy)):
        h.update(key.encode('ascii'))
        h.update(np.ascontiguousarray(arr,dtype='<f8').tobytes())
    if h.hexdigest() != TRAIN_INPUT:
        raise ValueError('SCEDC training digest mismatch')
    start, val, end = split
    if t[-1] >= end or end != 12053.0:
        raise ValueError('Expected pre-2014 training data only.')
    z, origin, scale = features(t,xy,start,val)
    i,j = np.searchsorted(t, [start,val])
    x = torch.tensor(z[np.arange(i,len(t))[:,None]+np.arange(-LOOKBACK,0)])
    y = torch.tensor(z[i:,None])
    x[[0,j-i],0,2] = 0.
    return x,y,j-i,origin,scale
