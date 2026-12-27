"""Pre-start records for a new, separate M4+ cohort. See crossfield/README.md.

Reuse the prior calendar and verification checks without changing its recipe or files.
Receipts and the completeness of the inventory require independent evidence.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from chron import prospective as calendar
from m4binary import external as ext
from . import portable
from .cohort import OUT, check, digest
from .search import verify


def expected_checkpoints():
    return verify('plan.json')['checkpoints']


def model():
    verify('weights.json')
    check(digest(OUT/'weights.json')==portable.PARAMS['selection']
          and json.loads((OUT/'coefficients.json').read_bytes())==portable.PARAMS,
          'Model export differs from selection')
    return dict(selection=portable.PARAMS['selection'],forecast=digest(Path(portable.__file__)),
                workflow=digest(Path(__file__)),checks=digest(Path(ext.__file__)))


def begin(start_ms,end_ms,plan):
    with TemporaryDirectory() as temp:
        template=Path(temp)/'calendar'
        calendar.begin(start_ms,end_ms,template)
        spec=json.loads(template.read_bytes())
    check(spec['locks']['checkpoints_sha256']==expected_checkpoints(),'Different base models')
    spec.update(target_ratio=1.30,crossfield=model(),
                primary='Frozen crossfield correction vs issued USGS, every active first release')
    return ext.write_json(plan,spec)


def validate(plan,pin):
    spec=calendar.load(plan,pin)
    check(spec.get('crossfield')==model() and spec['target_ratio']==1.30 and
          spec['locks']['checkpoints_sha256']==expected_checkpoints(),'Incorrect study plan')
    return spec


def prediction(row):
    return portable.predict(learned=row['SCEDC30'],
                            **{k:row[k] for k in ('n3','n4','mag','age','start')})


def issue(plan,digest,data,issues,releases,directory):
    validate(plan,digest)
    with TemporaryDirectory() as temp:
        calendar.issue(plan,digest,data,issues,releases,Path(temp))
        path,=Path(temp).glob('*.json')
        doc=json.loads(path.read_bytes())
    row,=doc['issues']
    doc['crossfield']=prediction(row)
    now=ext.now_ms()
    check(doc['frozen_ms']<=now<row['t0'],'Missed start of forecast')
    doc['frozen_ms']=now
    return ext.write_json(directory/path.name,doc)


def close(plan,digest,data,issues,releases,directory,receipts,controls,labels,dest):
    spec=validate(plan,digest)
    check(ext.now_ms()>=spec['end_ms']+35*calendar.engine.DAY,'Open calendar')
    frozen={}
    hashes={}
    # Validate correction before the inherited release and verification checks.
    for path in directory.glob('*.json'):
        raw=path.read_bytes()
        doc=json.loads(raw)
        row,=doc['issues']
        key=row['id']
        check(path.name==key+'.json' and key not in hashes and doc['calendar_sha256']==digest
              and doc.get('crossfield')==prediction(row),'Incorrect recorded forecast')
        hashes[key]=sha256(raw).hexdigest()
        frozen[key]={k:row[k] for k in ext.KEY}
        frozen[key]['candidate']=doc['crossfield']
    check(frozen,'No active forecasts')
    with TemporaryDirectory() as temp:
        report=calendar.close(plan,digest,data,issues,releases,directory,receipts,
                              controls,labels,Path(temp)/'report.json')
    table=pd.read_csv(receipts,dtype=str,keep_default_na=False)
    check(hashes==dict(zip(table.id,table.sha256)) and
          sha256(receipts.read_bytes()).hexdigest()==report['receipts_sha256'],'Unmatched records')
    x=pd.DataFrame(frozen.values())
    for path,key,fields in [(controls,'controls_sha256',ext.CONTROL),(labels,'labels_sha256',ext.LABEL)]:
        z,h=ext.read_csv(path,fields)
        check(h==report[key],'Verification changed')
        x=ext.match(x,z[z.id.isin(frozen)],ext.KEY)
    check(len(x)==report['n_active']==report['active_frozen_before_start'],'Missing active forecast')
    result=ext.compare(x.candidate.to_numpy(float),x.p4.to_numpy(float),x.y4.to_numpy(int),
                       ext.uncertainty.components(x))
    report.update(primary=spec['primary'],crossfield=result,crossfield_model=spec['crossfield'])
    ext.write_json(dest,report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True)
    common='plan digest data issues releases directory'
    for fn,names in [(begin,'start_ms end_ms plan'),(issue,common),
                     (close,common+' receipts controls labels dest')]:
        child=sub.add_parser(fn.__name__)
        child.set_defaults(fn=fn)
        for field in names.split():
            child.add_argument(field,type=str if field=='digest' else int if field.endswith('_ms') else Path)
    args=vars(parser.parse_args())
    print(json.dumps(args.pop('fn')(**args),indent=2))
