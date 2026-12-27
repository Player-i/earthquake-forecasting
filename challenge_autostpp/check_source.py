"""Compare the vectorized CPU loss and gradients with pinned AutoSTPP source."""
import argparse
import ast
from copy import deepcopy
import hashlib
import itertools
from itertools import combinations
import logging
from pathlib import Path
from typing import Generator, List

import numpy as np
import torch
from torch import nn, autograd
from torch.nn import functional as F
import yaml

from forecast_external.deep import _Base
from .kernel import Kernel, windows

REV = '25aec04f9f9ce38c852a310970a7181e09701462'
DIGESTS = {
    'src/utils.py':'202bd5ac86197cd41e4218c37d3840fb9329f83f3b9505bf2b41c8923519c049',
    'src/integration/autoint.py':'950689f838216e1c179a523ad1784b30f184f8559c338e30675441b8a5ed384e',
    'src/models/lightning/autoint_stpp.py':'a2a2c7476dd90e573441d412e659307db07302d23a76ff8d3c1c0eaa750a3249',
    'src/models/lightning/stpp.py':'9230d341e605e4e8706ec808c28ebc7aaaadc00337a3459db9716ca1c1517fc3',
    'configs/SCEDC_30_autoint_stpp_seed_1553.yaml':'5e791d7a197b17a42b1a59e8d5533dbc0aa579b8805bd665e9c841e243dc21aa',
}


def upstream(root):
    """Use only checked definitions, substituting Lightning, logging and type wrappers."""
    env = dict(torch=torch, nn=nn, np=np, F=F, autograd=autograd,
               List=List, Generator=Generator, itertools=itertools,
               combinations=combinations, deepcopy=deepcopy, BaseSTPointProcess=_Base,
               deprecated=lambda f: f, typechecked=lambda f: f, TensorType=list,
               logger=logging.getLogger('auto'))
    for path, expected in DIGESTS.items():
        source = (root/path).read_bytes()
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError('AutoSTPP upstream digest mismatch at '+path)
        if path.endswith('.yaml'):
            cfg = yaml.safe_load(source)
        elif not path.endswith('/stpp.py'):
            tree = ast.parse(source, filename=path)
            if path.endswith('utils.py'):
                tree.body = [n for n in tree.body if getattr(n,'name',None)=='nested_stack']
            else:
                tree.body = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.Assign))]
            exec(compile(tree,path,'exec'),env)
    args = cfg['model']['init_args']
    args.update(n_prodnet=2, hidden_size=32)
    torch.manual_seed(cfg['seed_everything'])
    model = env['AutoIntSTPointProcess'](**args)
    model.project()
    return model


def pairs(reference,fast):
    yield reference.background, fast.bg, 'background'
    nets = [seq for branch in (reference.F.L,reference.F.M)
            for net in branch.nets for seq in (net.x_seq,net.y_seq,net.t_seq)]
    for i, layer in enumerate((0,2,4)):
        for j, seq in enumerate(nets):
            yield seq[layer].weight, fast.weights[i][j].T, ('w',i,j)
            yield seq[layer].bias, fast.biases[i][j,0], ('b',i,j)


def check(root, train_file, checkpoint):
    torch.set_num_threads(1)
    with np.load(train_file) as d:
        x,y,*_ = windows(d['t'], d['xy'], d['split'])
    ref = upstream(root)
    torch.manual_seed(1553)
    fast = Kernel()
    for p,q,_ in pairs(ref, fast):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
    if checkpoint:
        fast.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        with torch.no_grad():
            for p,q,_ in pairs(ref,fast):
                p.copy_(q)
    ref.double()
    fast.double()
    subset = np.linspace(0,7697,12,dtype=int)
    a, b = x[subset].double(), y[subset].double()
    expected,_,_ = ref(a,b)
    actual = fast(a,b)
    torch.testing.assert_close(expected,actual,rtol=1.e-9,atol=1.e-9)
    expected.backward()
    actual.backward()
    errors = []
    for p,_,key in pairs(ref,fast):
        if key == 'background':
            g = fast.bg.grad
        else:
            name, i, j = key
            g = fast.weights[i].grad[j].T if name == 'w' else fast.biases[i].grad[j,0]
        torch.testing.assert_close(p.grad,g,rtol=1.e-8,atol=1.e-9)
        errors.append(float((p.grad-g).abs().max()))
    print(dict(loss_error=float((expected-actual).detach().abs()),
               max_gradient_error=max(errors), arrays=len(errors)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('training',type=Path)
    ap.add_argument('--checkpoint',type=Path)
    args = ap.parse_args()
    check(args.source,args.training,args.checkpoint)
