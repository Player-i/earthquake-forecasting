"""CPU driver for the pinned EarthquakeNPP Deep-STPP transfer experiment.

Training only touches the pre-2014 inputs written by deep_prepare. Two pinned
upstream files supply the model code and all architecture hyperparameters.
No Lightning logger, GPU or visualization imports are needed.
"""
import argparse
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import yaml

REV = '25aec04f9f9ce38c852a310970a7181e09701462'
SOURCE = 'src/models/lightning/deep_stpp.py'
CONFIG = 'configs/SCEDC_30_deep_stpp_seed_1553.yaml'
HASHES = {SOURCE: 'a95c5d5918e116a48da62cc8bf4aaab07962d3e0c3ab1c3af3188fd8e6476f46',
          CONFIG: 'a8ac94851376232b360651034718ba0771ff3e8be5933c6875862778aa6c7c1e'}
LOOKBACK = 20


class _Module(nn.Module):
    """Only the two Lightning properties used by the official model."""
    @property
    def device(self):
        return next(self.parameters()).device

    def save_hyperparameters(self):
        local = inspect.currentframe().f_back.f_locals
        self.hparams = SimpleNamespace(**{k: v for k, v in local.items() if k.isidentifier()
                                           and k not in ('self', '__class__')})


class _Base(_Module):
    def __init__(self, **kwargs):
        super().__init__()


def checked(path, key):
    content = (Path(path)/key).read_bytes()
    if hashlib.sha256(content).hexdigest() != HASHES[key]:
        raise ValueError('Wrong Deep-STPP source or configuration digest')
    return content


def build(path):
    """Use the verified class/function definitions with lightweight import adapters."""
    conf = yaml.safe_load(checked(path, CONFIG))
    torch.manual_seed(conf['seed_everything'])
    src = ast.parse(checked(path, SOURCE), filename=SOURCE)
    src.body = [n for n in src.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    def load_class(d):
        return scope[d['class_path'].split('.')[-1]](**d['init_args'])
    from typing import Dict, Union
    scope = dict(math=math, np=np, torch=torch, nn=nn, F=nn.functional,
                 pl=SimpleNamespace(LightningModule=_Module), Dict=Dict, Union=Union,
                 BaseSTPointProcess=_Base, load_class=load_class, tqdm=iter)
    exec(compile(src, SOURCE, 'exec'), scope)
    model = load_class(conf['model'])
    return model, conf


def features(t, xy, start, val):
    """Normalize on the training data plus its history. Keep a zero gap at zero."""
    i, j = np.searchsorted(t, [start, val])
    assert LOOKBACK < i < j
    if (np.diff(t) <= 0).any():
        raise ValueError('This transfer requires strictly ordered M3 reports')
    data = np.column_stack([xy, np.diff(t, prepend=t[0])])
    train = data[i-LOOKBACK:j].copy()
    train[0, 2] = 0.
    origin = train.min(axis=0)
    scale = train.max(axis=0) - origin
    if np.any(scale <= 0) or origin[2] != 0.:
        raise ValueError('Invalid training range')
    z = (data-origin)/scale
    return np.ascontiguousarray(z, dtype=np.float32), origin, scale


def train(inputs, upstream, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with np.load(inputs, allow_pickle=False) as f:
        t, xy = f['t'], f['xy']
        start, val, end = f['split']
    if t[-1] >= end or end != 12053.0:
        raise ValueError('Training file must end before 2014')
    z, origin, scale = features(t, xy, start, val)
    i, j = np.searchsorted(t, [start, val])
    x = torch.tensor(z[np.arange(i, len(t))[:,None] + np.arange(-LOOKBACK, 0)])
    y = torch.tensor(z[i:,None])
    n = j-i
    # First gap of each split's 20-event burn-in is zero in the upstream code.
    # Change only that split's first history window, never the target values.
    x[[0,n],0,2] = 0.
    model, conf = build(upstream)
    args = conf['model']['init_args']
    epochs = conf['trainer']['max_epochs']
    batch = conf['data']['init_args']['batch_size']
    opt = torch.optim.Adam(model.parameters(), lr=args['learning_rate'])
    decay = torch.optim.lr_scheduler.StepLR(opt, args['step_size'], args['gamma'])
    best, record = float('inf'), []
    print('Training', n, 'validating', len(t)-j, 'scales', scale, flush=True)
    for epoch in range(1, epochs+1):
        model.train()
        for ix in torch.randperm(n).split(batch):
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model(x[ix], y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args['clip'], error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.inference_mode():
            value = sum(len(a)*float(model(a,b)[0]) for a,b in
                        zip(x[n:].split(batch), y[n:].split(batch)))/(len(x)-n)
        if not math.isfinite(value):
            raise ValueError('Nonfinite validation loss')
        decay.step()
        record.append(dict(epoch=epoch, validation_nll=value))
        if value < best:
            best = value
            torch.save(model.state_dict(), output/'best.pt')
        print(epoch, value, best, flush=True)
    meta = dict(upstream=REV, seed=conf['seed_everything'], n_train=int(n),
                n_validation=len(x)-int(n), epochs=epochs,
                best_epoch=min(record, key=lambda x: x['validation_nll'])['epoch'],
                validation=record, origin=origin.tolist(), scale=scale.tolist(),
                torch=torch.__version__, numpy=np.__version__)
    (output/'training.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training_file', type=Path)
    parser.add_argument('source_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    train(args.training_file, args.source_root, args.output)
