"""Independently score each block with the pinned upstream cuboid routines."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from .check_source import pairs, upstream
from .kernel import Kernel, LOOKBACK
from .score import load_weights, digest, PANEL


@torch.inference_mode()
def check(root,panel,directory):
    torch.set_num_threads(1)
    fast = Kernel()
    load_weights(fast,directory/'weights.json')
    model = upstream(root)
    for p,q,_ in pairs(model,fast):
        p.copy_(q)
    model.eval().double()
    metadata = json.loads((directory/'training.json').read_text())
    with np.load(panel) as f:
        if digest(f) != PANEL:
            raise ValueError('Unexpected input panel')
        t,xy,bounds,edges,cells = (f[k] for k in ('t','xy','bounds','edges','cells'))
        half = float(f['step'])/2
    with (directory/'blocks.csv').open() as h:
        ledger = list(csv.DictReader(h))
    scale = np.array(metadata['scale'])
    bg = float(model.background.exp())
    start = t.searchsorted(edges[0])
    errors = []
    # Visit blocks serially, integrating from each interval boundary to the next
    # event and including any empty final interval. No grouped tensor machinery.
    for row,lo,hi in zip(ledger,edges[:-1],edges[1:],strict=True):
        rewards, integral = [], 0.
        i = t.searchsorted(lo)
        last = t.searchsorted(hi)
        left = lo
        for j in range(i,last+1):
            right = t[j] if j<last else hi
            history = slice(j-LOOKBACK,j)
            def rect(a,b):
                l = (a-xy[history])/scale[:2]
                h = (b-xy[history])/scale[:2]
                return [torch.from_numpy(v) for v in (l[:,0],h[:,0],l[:,1],h[:,1])]
            ta = torch.from_numpy((left-t[history])/scale[2])
            tb = torch.from_numpy((right-t[history])/scale[2])
            integral += float(model.F.int_lamb(*rect(*bounds),ta,tb).sum())
            if j<last:
                a = np.maximum(bounds[0],cells[j-start]-half)
                b = np.minimum(bounds[1],cells[j-start]+half)
                val = float(model.F.lamb_t(*rect(a,b),tb).sum())
                val += bg*np.prod((b-a)/scale[:2])
                rewards.append(np.log(val/scale[2]))
            left = right
        integral += bg*(hi-lo)/scale[2]*np.prod((bounds[1]-bounds[0])/scale[:2])
        if int(row['events']) != len(rewards) or [float(row[k]) for k in ('start','end')] != [lo,hi]:
            raise ValueError('Misaligned reference interval')
        errors.append([abs(integral-float(row['auto_exposure'])),
                       abs(sum(rewards)-integral-float(row['auto']))])
    e = np.max(errors,axis=0)
    if not np.isfinite(e).all() or e[0]>1.e-8 or e[1]>1.e-4:
        raise AssertionError(e)
    print(dict(blocks=len(errors),max_exposure_error=float(e[0]),max_score_error=float(e[1])))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('panel',type=Path)
    ap.add_argument('directory',type=Path)
    args = ap.parse_args()
    check(args.source,args.panel,args.directory)
