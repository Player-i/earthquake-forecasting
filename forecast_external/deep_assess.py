"""Score the validation-selected Deep-STPP on both consecutive M3 panels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
import torch

from .deep import REV, HASHES, LOOKBACK, build, features
from .deep_likelihood import block_scores, calibrated


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameters(model, z, start):
    """Decode once per interval, including the final interval after the last event."""
    ends = np.arange(start, len(z)+1)
    if start < LOOKBACK or start > len(z):
        raise ValueError('Invalid lookback')
    windows = torch.from_numpy(z[ends[:, None]+np.arange(-LOOKBACK, 0)])
    terms = []
    model.eval()
    with torch.inference_mode():
        for x in windows.split(128):
            _, w, b, precision = model.encode(x)
            # Mirror the official model's normalized inter-event clock.
            clock = torch.cumsum(x[:, :, 2], dim=-1)
            ages = torch.cat([clock[:, -1:] - clock,
                              x.new_zeros((len(x), model.num_points))], dim=1)
            centers = torch.cat([x[:, :, :2], model.background.expand(len(x), -1, -1)], dim=1)
            terms.append((ages, w, b, centers, precision))
    return tuple(torch.cat(a).double().numpy() for a in zip(*terms))


def predict(f, model, training):
    t, xy, edges, cells = (f[k] for k in ('t','xy','edges','cells'))
    start = np.searchsorted(t, edges[0])
    if start != 14489 or edges[0] != 14244 or edges[-1] != 16770:
        raise ValueError('Unexpected catalog or time range')
    if not np.array_equal(f['split'], [1461., 8766., 12053.]):
        raise ValueError('Unexpected calibration boundaries')
    z, origin, scale = features(t, xy, *f['split'][:2])
    np.testing.assert_array_equal(origin, training['origin'])
    np.testing.assert_array_equal(scale, training['scale'])
    kernels = parameters(model, z, start)
    n, reward, exposure = block_scores(t[start-1:], edges, cells, f['step'], f['bounds'],
                                        origin, scale, *kernels)
    np.testing.assert_array_equal(n, np.diff(np.searchsorted(t, edges)))
    s, updated = calibrated(n, reward, exposure)
    return [dict(dataset='SCEDC_30', start=a, end=b, events=int(count), deep=r-e,
                 deep_online=online, deep_exposure=e, deep_scale=adjustment)
            for a,b,count,r,e,adjustment,online in
            zip(edges[:-1], edges[1:], n, reward, exposure, s, updated, strict=True)]


def assess(panel, upstream, training_dir, output):
    logfile = training_dir/'training.json'
    train = json.loads(logfile.read_text())
    if (train['upstream'] != REV or train['seed'] != 1553 or train['epochs'] != 100
            or len(train['validation']) != 100 or train['best_epoch'] != min(
                train['validation'], key=lambda z: z['validation_nll'])['epoch']):
        raise ValueError('Unexpected training protocol')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, _ = build(upstream)
    model.load_state_dict(torch.load(training_dir/'best.pt', weights_only=True, map_location='cpu'))
    with np.load(panel, allow_pickle=False) as f:
        rows = predict(f, model, train)
    output.mkdir(parents=True, exist_ok=False)
    with (output/'blocks.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (output/'training.json').write_bytes(logfile.read_bytes())
    folder = Path(__file__).parent
    manifest = dict(
        model='Deep-STPP', upstream=REV, input_sha256=HASHES,
        sources={k: digest(folder/k) for k in ('deep.py', 'deep_assess.py',
                                               'deep_likelihood.py', 'deep_prepare.py')},
        panel_sha256=digest(panel), torch=torch.__version__, numpy=np.__version__,
        scipy=scipy.__version__,
        outputs={k: digest(output/k) for k in ('training.json', 'blocks.csv')})
    (output/'manifest.json').write_text(json.dumps(manifest, allow_nan=False, indent=2,
                                                  sort_keys=True)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('source_root', type=Path)
    parser.add_argument('training_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assess(args.panel, args.source_root, args.training_dir, args.output)
