"""Portable replay with derived development inputs. No raw regional catalogs.

The upstream fits and derived rows are snapshots. The separate full rebuild
uses the original source catalog checks and recomputes these rows as well.
"""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import sys
import pandas as pd
import numpy as np
from .. import frozen, search, predict
from ..data import DEV,ROOT,check,load,save,verify,epoch,DAY

P=DEV/'compact'

def inputs():
    meta=verify(P/'manifest.json')
    f=load(P/'rows.csv')
    y=f[['y4','y5','y6']].to_numpy(dtype=meta['responses'])
    common=load(P/'common.csv').astype(meta['types'])
    second=common.copy()
    parity=load(P/'parity.csv')
    second[list(parity)]=parity
    check(list(common)==search.COLS and list(parity)==search.COLS[:6],'Compact design')
    check(len(f)==len(common)==len(parity)==8383 and f.id.is_unique,'Training rows')
    check(f.t1.max()<=epoch(2017)-28*DAY and f.year.between(2012,2016).all(),'Development only')
    check(np.isin(y,[0,1]).all() and (np.diff(y,axis=1)<=0).all(),'Binary thresholds')
    return f.drop(columns=['y4','y5','y6']),[common,second],y

def parent_snapshot():
    verify(P/'manifest.json')
    item=verify(frozen.FIX)
    check(verify(search.pulse.DEV/'selection.json')['lead']=='f07','Wrong parent')
    return item

def redo():
    # Write the new selection to a temporary, isolated directory. Compare the
    # actual CSV bytes, since a lock includes its own directory in hash keys.
    with TemporaryDirectory(dir=ROOT) as folder:
        directory=Path(folder)
        with patch.object(search,'DEV',directory),patch.object(search,'LOCK',directory/'selection.json'):
            search.forward()
            search.select()
            result=verify(search.LOCK)
        check(result['weights']==verify(search.LOCK)['weights'],'Weights changed')
        for name in ['time','transfer','metrics','path']:
            key=name+'.csv'
            check((directory/key).read_bytes()==(DEV/key).read_bytes(),'Changed '+name)
    print('Identical development streams, path, metrics and weights')

def main(args):
    if args==['compare']:
        f,x,y=inputs()
        old,bank,out=search.data()
        pd.testing.assert_frame_equal(f,old[list(f)],check_exact=True)
        for a,b in zip(x,bank):pd.testing.assert_frame_equal(a,b,check_exact=True)
        np.testing.assert_array_equal(y,out)
        print('Verified compact rows against full upstream inputs')
        return
    # Change only the input providers. All feature, fitting, prediction,
    # objective and scoring functions come from the locked code.
    with ExitStack() as scope:
        scope.enter_context(patch.object(search,'data',inputs))
        scope.enter_context(patch.object(search,'rule',parent_snapshot))
        scope.enter_context(patch.object(frozen,'rule',parent_snapshot))
        search.verify_model()
        if args==['audit']: search.audit()
        elif args==['rebuild']:redo()
        elif len(args)==4 and args[0]=='predict':
            seed,catalog,dest=map(Path,args[1:])
            save(dest,predict.forecast(load(seed),load(catalog)))
        else:raise SystemExit('Use audit, rebuild, compare or predict SEEDS CATALOG OUT')
if __name__=='__main__':main(sys.argv[1:])
