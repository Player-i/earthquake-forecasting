"""Reconstruct paired scores and check the catalog and prior-only rate update."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from forecast_external.deep_report import _reader, intervals

BASE = Path(__file__).resolve().parents[1]/'results'
DEFAULT = BASE/'challenge_autostpp'
LABELS = ('auto','auto_online')


def paired(directory):
    left = (_reader(BASE/'v5.10/comparison/blocks.csv')+
            _reader(BASE/'forecast_external/transfer/blocks.csv'))
    right = _reader(directory/'blocks.csv')
    if len(left) != 86 or len(right) != 86:
        raise ValueError('Expected 86 periods')
    values = []
    events,exposure = 0,0.
    for x,y in zip(left,right,strict=True):
        if any(x[k]!=y[k] for k in ('start','end','events')) or not y['auto_exposure']>0:
            raise ValueError('Panel mismatch or invalid exposure')
        s = np.clip((200+events)/(200+exposure),.6,1.5)
        updated = y['auto']+y['events']*np.log(s)+(1-s)*y['auto_exposure']
        np.testing.assert_allclose([s,updated],[y['auto_scale'],y['auto_online']],
                                   rtol=0,atol=1.e-10)
        events += int(y['events'])
        exposure += y['auto_exposure']
        values.append([x['events'],x['v510'],x['repeat'],y['auto'],y['auto_online']])
    if events != 1219 or not np.isfinite(values).all():
        raise ValueError('Unexpected event count or score')
    return np.array(values)


def summarize(values):
    for label, panel in [('2020-25',values[:74]),('2026-Jan-Nov',values[74:]),
                         ('2026-Nov',values[-1:])]:
        x = panel.sum(axis=0)
        best = LABELS[int(np.argmax(x[3:]))]
        # As in track B, 180-day descriptive resampling for the six-year panel.
        bounds = intervals(panel,6) if len(panel)==74 else [('','')]*3
        for ref,score,ci in zip((*LABELS,'best_of_two'),(*x[3:],max(x[3:])),bounds,strict=True):
            yield dict(window=label,events=int(x[0]),reference=ref,best_rival=best,
                       v510_nats=x[1],rival_nats=score,gain=np.exp((x[1]-score)/x[0]),
                       repeat_gain=np.exp((x[2]-score)/x[0]),low_180d=ci[0],high_180d=ci[1])


def report(directory,check):
    results = list(summarize(paired(directory)))
    summary = directory/'summary.csv'
    manifest = directory/'manifest.json'
    def hashes():
        return {name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                for name in ['blocks.csv','summary.csv','training.json','weights.json']}
    if not check:
        with summary.open('w',newline='') as h:
            writer = csv.DictWriter(h,fieldnames=results[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
        manifest.write_text(json.dumps(hashes(),indent=2)+'\n')
        return
    if hashes()!=json.loads(manifest.read_text()):
        raise ValueError('Result digest mismatch')
    with summary.open() as h:
        for row,want in zip(csv.DictReader(h),results,strict=True):
            for k,v in want.items():
                if isinstance(v,str):
                    if row[k]!=v:
                        raise ValueError('Changed summary label')
                else:
                    np.testing.assert_allclose(float(row[k]),v,rtol=1.e-11,atol=1.e-11)
    print('Checked 86 intervals, count updates and all 9 summary rows.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',nargs='?',type=Path,default=DEFAULT)
    ap.add_argument('--check',action='store_true')
    args = ap.parse_args()
    report(args.directory,args.check)
