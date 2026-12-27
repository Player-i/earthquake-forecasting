"""Additional diagnostic fixed after selection, before scoring. No new fit or weights."""
from .common import read,save,merge,verify,ROOT,OUT,pins,sha,weights,check
from .model import matrix,development,proposals
import pandas as pd
import numpy as np

PIN='fbf461cf4f9eda949c760916980ea81aaa5fe462b8eae9f612a51fa5df86c0be'
def run():
    check(sha(OUT/'freeze.json')==PIN,'Forecast source')
    verify('freeze.json')
    files=[]
    for panel,arm in [('new','A'),('issued','K')]:
        u=read(panel+'_forecasts.csv')
        frame=read('new.csv') if arm=='A' else pd.read_csv(ROOT/'results/oaf/issues.csv',float_precision='round_trip').query('n3>=1')
        x=merge(merge(frame,read(panel+'_fields.csv')),u[['id','parent']])
        check(x.id.equals(u.id) and weights()[arm]=={'parent':.5,'r07':.5},'Unexpected model')
        z=development(arm)
        v=matrix(x.assign(p=x.parent))
        def mix(terms):
            r=proposals(matrix(z),z.y.to_numpy(float),terms,['r07'])
            return .5*r.parent+.5*r.r07
        check(np.allclose(mix(v),u.selected,rtol=0,atol=1e-14),'Full model')
        # Turn off only the mechanical terms at prediction. Same fitted model.
        result=pd.DataFrame(dict(id=x.id,muted=mix(v.assign(fm_ok=0))))
        name=panel+'_sensitivity.csv'
        save(name,result)
        files.append(OUT/name)
    save('sensitivity.json',dict(reason='Pre-score diagnostic to distinguish fault regime contribution from ordinary recalibration. Same coefficients. No selection.',
             hashes=pins(files+[OUT/'freeze.json',ROOT/'mechanics/sensitivity.py'])))
    print(sha(OUT/'sensitivity.json'))

if __name__=='__main__': run()
