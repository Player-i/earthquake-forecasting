"""Optional independent CPU checks using point densities and time quadrature.

The production score uses Gaussian CDFs for the event cells and analytic
exponential integrals in time. Here evaluate the density at Legendre nodes
in physical coordinates, sum the mixture directly and integrate the time
rate numerically. Use the same selected checkpoint but a separate decoder
loop and separate array indexing.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import erf
import torch

from .deep import build, features


def independent(model, f):
    t, xy, edges = f['t'], f['xy'], f['edges']
    step, bounds, cells = float(f['step']), f['bounds'], f['cells']
    z, shift, scale = features(t,xy,*f['split'][:2])
    first = np.searchsorted(t, edges[0])
    knots, weight = np.polynomial.legendre.leggauss(4)
    clock, q = np.polynomial.legendre.leggauss(32)
    scores = np.zeros(len(edges)-1)
    masses = np.zeros(len(edges)-1)

    # Native decoder runs on an explicit stack of past observations only.
    indices = range(first,len(t)+1)
    history = torch.tensor(np.stack([z[i-20:i] for i in indices]))
    with torch.inference_mode():
        batches = []
        for batch in history.split(128):
            _, signal, b, p = model.encode(batch)
            batches.append((signal,b,p))
        amplitude, decay, precision = (torch.cat(v).double().numpy() for v in zip(*batches))
        centers = np.concatenate([history[:,:,:2].double().numpy(),
            np.repeat(model.background.double().numpy()[None],len(indices),axis=0)], axis=1)
        cumulative = torch.cumsum(history[:,:,2],dim=1)
        ages = np.zeros_like(amplitude)
        ages[:,:20] = (cumulative[:,-1:]-cumulative).double().numpy()
    # Integrate in longitude, latitude and UTC days, including the Jacobians.
    centers = centers*scale[:2]+shift[:2]
    sigma = scale[:2]/np.sqrt(precision)
    amplitude *= np.exp(-decay*ages)/scale[2]
    decay /= scale[2]
    for i, cursor in enumerate(indices):
        previous = t[cursor-1]
        right = edges[-1] if cursor == len(t) else t[cursor]
        if cursor != len(t):
            a = np.maximum(cells[i]-.5*step, bounds[0])
            b = np.minimum(cells[i]+.5*step, bounds[1])
            nodes = (a+b)/2 + knots[:,None]*(b-a)/2
            d = (nodes[:,None,:]-centers[i]) / sigma[i]
            pdf = np.exp(-d*d/2)/(np.sqrt(2*np.pi)*sigma[i])
            prob = ((weight[:,None,None]*pdf).sum(0)*(b-a)/2).prod(1)
            intensity = (amplitude[i]*np.exp(-decay[i]*(right-previous))*prob).sum()
            scores[np.searchsorted(edges,right,side='right')-1] += np.log(intensity)
        dist = (bounds[:,None,:]-centers[i]) / (np.sqrt(2)*sigma[i])
        inside = ((erf(dist[1])-erf(dist[0]))/2).prod(axis=1)
        left = max(previous, edges[0])
        while left < right:
            j = np.searchsorted(edges,left,side='right')-1
            end = min(right,edges[j+1])
            # Account for fast decays without losing narrow immigrant terms.
            k = max(1,int(np.ceil(max(abs(decay[i]))*(end-left)/20)))
            h = (end-left)/k
            dt = left-previous+(np.arange(k)[:,None]+(1+clock)/2)*h
            rate = np.exp(-dt[:,:,None]*decay[i]) @ (amplitude[i]*inside)
            masses[j] += (rate @ q).sum()*h/2
            left = end
    return scores, masses


def check(panel, upstream, training, blocks):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, _ = build(upstream)
    model.load_state_dict(torch.load(training/'best.pt',map_location='cpu',weights_only=True))
    model.eval()
    with np.load(panel,allow_pickle=False) as data:
        log_rates, exposures = independent(model,data)
    with blocks.open(newline='') as file:
        rows = list(csv.DictReader(file))
    original = np.array([float(r['deep']) for r in rows])
    updated = np.array([float(r['deep_online']) for r in rows])
    expected = np.array([float(r['deep_exposure']) for r in rows])
    n = np.array([int(r['events']) for r in rows])
    factors = np.array([min(1.5,max(.6,(200+sum(n[:i]))/(200+sum(exposures[:i]))))
                        for i in range(len(rows))])
    error = dict(exposure=float(max(abs(exposures-expected))),
                 raw_nats=float(max(abs(log_rates-exposures-original))),
                 updated_nats=float(max(abs(log_rates+n*np.log(factors)-exposures*factors-updated))))
    if not all(v < 1.e-7 for v in error.values()):
        raise ValueError(f'Independent quadrature failed {error}')
    print(json.dumps(error,sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('source_root', type=Path)
    parser.add_argument('training', type=Path)
    parser.add_argument('blocks', type=Path)
    args = parser.parse_args()
    check(args.panel,args.source_root,args.training,args.blocks)
