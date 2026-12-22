"""Make one row per native-history setting, period and magnitude target."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
root=Path(__file__).resolve().parent
plan=json.loads((root/'dev/inputs.json').read_bytes())
definition=['ComCat_25','SCEDC_20','SCEDC_25','SCEDC_30','WHITE_06','SanJac_10','SaltonSea_10']
def main():
    rows=[]
    for folder in ['dev','evaluation']:
        p=pd.read_csv(root/folder/'comparisons.csv').set_index(['catalog','cut','target','model','ref','ref_cut'])
        s=pd.read_csv(root/folder/'scores.csv').set_index(['catalog','cut','target','model'])
        for k in [3,4]:
            for name in definition:
                cut=plan[name]['mc']
                j=2 if folder=='dev' else 3
                left,right=plan[name]['calendar'][j:j+2]
                a=(name,cut,k)
                q=p.loc[(*a,'v3','calibrated',cut)]
                et=p.loc[(*a,'v3','etas',cut)]
                obj=dict(catalog=name,period=q.period,start=left,exclusive_end=right,history=cut,target=k,n=int(q.n),blocks=int(q.n_blocks),active=int(q.n_active),
                     vs_calibrated=q.gain,lower=q.lo_2,upper=q.hi_2,ci_status=q.status_2,
                     longer_lower=q.lo_6,longer_upper=q.hi_6,remove_six=q.worst_drop6_gain,
                     stream1=q.gain_1,stream2=q.gain_2,nats_gain=q.delta_per_target,
                     vs_standard=et.gain,standard_lower=et.lo_2,standard_upper=et.hi_2)
                for m in ['v3','calibrated','etas']:
                    z=s.loc[(*a,m)]
                    obj[m+'_expected']=z.expected
                    obj[m+'_nats_per_target']=z.nats_per_target
                    if cut<3:
                        same=p.loc[(*a,m,m,3)]
                        obj[m+'_richer_vs_M3']=same.gain
                        obj[m+'_rich_lower']=same.lo_2
                        obj[m+'_rich_upper']=same.hi_2
                rows.append(obj)
    result=pd.DataFrame(rows)
    # Descriptive comparison to the original information imbalance.
    # All ingredients are already fixed in the paired ledgers.
    ratio=result.calibrated_richer_vs_M3
    unequal=ratio*result.vs_calibrated
    result['unequal_history_ratio']=unequal
    result['share_log_gap_closed']=np.log(ratio)/np.log(unequal).where(unequal>1)
    result.to_csv(root/'summary.csv',index=False)
    print(result[result.period=='test'].iloc[:,[0,4,5,6,8,9,10,11,12,14,15,16,17,19]].round(4).to_string(index=False))
if __name__=='__main__':main()
