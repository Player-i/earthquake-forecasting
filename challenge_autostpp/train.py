"""Train compact AutoSTPP, reading only the pre-2014 file."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .kernel import Kernel, windows


def train(training, dest):
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1553)
    with np.load(training, allow_pickle=False) as d:
        x, y, n, origin, scale = windows(d['t'],d['xy'],d['split'])
    if n != 7698 or len(x)-n != 3456:
        raise ValueError('Unexpected SCEDC split')
    model = Kernel()
    opt = torch.optim.Adam(model.parameters(), lr=.004)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=.5)
    best, val = float('inf'), []
    for epoch in range(1,101):
        model.train()
        for ii in torch.randperm(n).split(128):
            opt.zero_grad(set_to_none=True)
            loss = model(x[ii],y[ii])
            loss.backward()
            opt.step()
            model.project()
        model.eval()
        with torch.no_grad():
            v = sum(len(u)*float(model(u,target)) for u,target in
                    zip(x[n:].split(128),y[n:].split(128)))/(len(x)-n)
        if not np.isfinite(v):
            raise ValueError('Nonfinite validation loss')
        val.append(v)
        if v < best:
            torch.save(model.state_dict(),dest/'best.pt')
            best = v
        sched.step()
        print(epoch,v,best,flush=True)
    meta = dict(seed=1553, torch=str(torch.__version__), numpy=np.__version__,
                validation=val, best_epoch=int(np.argmin(val)+1), n_training=int(n),
                n_validation=int(len(x)-n), origin=origin.tolist(), scale=scale.tolist())
    (dest/'training.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('training',type=Path)
    ap.add_argument('destination',type=Path)
    args = ap.parse_args()
    train(args.training,args.destination)
