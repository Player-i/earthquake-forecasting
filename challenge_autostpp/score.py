"""Evaluate closed-form cell rates and exposure using a fixed 20-report history."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from forecast_external.deep import LOOKBACK, features
from forecast_external.deep_likelihood import calibrated
from .kernel import Kernel

PANEL = '470271abd5172b40b824fe59cacdabde1cfae10a9bf4b7259c96145940070416'


def digest(data):
    """Ignore ZIP metadata, hash sorted keys and little-endian float64 contents."""
    h = hashlib.sha256()
    for key in sorted(data.files):
        h.update(key.encode('ascii'))
        h.update(np.ascontiguousarray(data[key], dtype='<f8').tobytes())
    return h.hexdigest()


def save_weights(model,path):
    data = {key:base64.b64encode(x.numpy().astype('<f4').tobytes()).decode('ascii')
            for key,x in model.state_dict().items()}
    path.write_text(json.dumps(data,indent=2)+'\n')


def load_weights(model,path):
    data = json.loads(path.read_text())
    state = {}
    for key, encoded in data.items():
        a = np.frombuffer(base64.b64decode(encoded,validate=True),dtype='<f4')
        state[key] = torch.from_numpy(a.astype(np.float32)).view_as(model.state_dict()[key])
    model.load_state_dict(state)


def integral(model,lo,hi,at_event):
    """For an event use the temporal derivative, otherwise integrate all axes."""
    a = model.values(lo)
    if at_event:
        b,g = model.both(hi)
        t = g[:,2]
    else:
        b = model.values(hi)
        t = b[:,2]-a[:,2]
    dx,dy = b[:,0]-a[:,0],b[:,1]-a[:,1]
    # Both L's three negatives and the outer minus cancel in the product.
    val = 3*(dx*dy*t).sum(0)
    if not torch.isfinite(val).all() or (val < -1.e-12).any():
        raise ValueError('Invalid signed cuboid mass')
    return val.clamp_min(0)


def grouped(model,lo,hi,at_event):
    """Bound intermediate storage when evaluating all report pairs."""
    a = torch.from_numpy(lo.reshape(-1,3))
    b = torch.from_numpy(hi.reshape(-1,3))
    z = torch.cat([integral(model,u,v,at_event)
                   for u,v in zip(a.split(1024),b.split(1024),strict=True)])
    return z.reshape(lo.shape[:2]).sum(1).numpy()


@torch.inference_mode()
def forecast(model,t,xy,edges,cells,step,bounds,origin,scale):
    start = np.searchsorted(t,edges[0])
    if (start < LOOKBACK or (np.diff(t) <= 0).any() or t[-1] >= edges[-1]
            or (np.diff(edges) <= 0).any() or np.any(scale <= 0)
            or cells.shape != (len(t)-start,2) or step <= 0):
        raise ValueError('Invalid ordered assessment panel')
    # Spatial differences cancel the training offset. Check it and the
    # three scale factors against the fixed pre-2005 normalization period.
    _, expected, factors = features(t,xy,1461.,8766.)
    np.testing.assert_array_equal(origin,expected)
    np.testing.assert_array_equal(scale,factors)
    bg = float(model.bg.exp())
    # Events see only earlier reports. Their rates are per day, per clipped cell.
    hist = np.arange(start,len(t))[:,None] + np.arange(-LOOKBACK,0)
    lower = np.maximum(bounds[0],cells-step/2)
    upper = np.minimum(bounds[1],cells+step/2)
    if np.any(upper<=lower):
        raise ValueError('Empty cell')
    age = t[start:,None]-t[hist]
    a = np.dstack((lower[:,None]-xy[hist],age))/scale
    b = np.dstack((upper[:,None]-xy[hist],age))/scale
    cell_rate = grouped(model,a,b,True) + bg*np.prod((upper-lower)/scale[:2],axis=1)
    log_rate = np.log(cell_rate/scale[2])

    # Split every signal-free interval at calendar boundaries. The new history
    # starts at each observation, including the final quiet interval.
    cuts = np.union1d(t[start:],edges)
    left,right = cuts[:-1],cuts[1:]
    past = np.searchsorted(t,left,side='right')[:,None] + np.arange(-LOOKBACK,0)
    a = np.dstack((bounds[0]-xy[past],left[:,None]-t[past]))/scale
    b = np.dstack((bounds[1]-xy[past],right[:,None]-t[past]))/scale
    region = np.prod((bounds[1]-bounds[0])/scale[:2])
    integral_mass = grouped(model,a,b,False)+bg*region*(right-left)/scale[2]
    def aggregate(times,weights):
        index = np.searchsorted(edges,times,side='right')-1
        return np.bincount(index,weights=weights,minlength=len(edges)-1)
    exposure = aggregate(left,integral_mass)
    if not np.isfinite(log_rate).all() or not np.all(np.isfinite(exposure) & (exposure>0)):
        raise ValueError('Invalid score')
    return aggregate(t[start:],None),aggregate(t[start:],log_rate),exposure


def run(panel,source,out):
    torch.set_num_threads(1)
    model = Kernel()
    train = json.loads((source/'training.json').read_text())
    if (train['seed']!=1553 or len(train['validation'])!=100
            or train['best_epoch'] != np.argmin(train['validation'])+1):
        raise ValueError('Unexpected training metadata')
    if (source/'weights.json').is_file():
        load_weights(model,source/'weights.json')
    else:
        model.load_state_dict(torch.load(source/'best.pt',map_location='cpu',weights_only=True))
    out.mkdir(parents=True,exist_ok=True)
    save_weights(model,out/'weights.json')
    (out/'training.json').write_text(json.dumps(train,indent=2)+'\n')
    model.eval().double()
    with np.load(panel,allow_pickle=False) as f:
        if digest(f) != PANEL:
            raise ValueError('SCEDC panel mismatch')
        edges = f['edges']
        n,r,e = forecast(model,f['t'],f['xy'],edges,f['cells'],f['step'],f['bounds'],
                         np.array(train['origin']),np.array(train['scale']))
    s, updated = calibrated(n,r,e)
    with (out/'blocks.csv').open('w', newline='') as h:
        writer = csv.writer(h,lineterminator='\n')
        writer.writerow(['dataset','start','end','events','auto','auto_online',
                         'auto_exposure','auto_scale'])
        for row in zip(edges[:-1],edges[1:],n,r-e,updated,e,s,strict=True):
            writer.writerow(['SCEDC_30',*row])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('panel',type=Path)
    ap.add_argument('training',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    run(args.panel,args.training,args.output)
