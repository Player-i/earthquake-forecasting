"""Historical search and selection stability."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).parent
f=pd.read_csv(root/'trajectory.csv')
fig,ax=plt.subplots(figsize=(10.6,5.8))
fig.subplots_adjust(left=.095,right=.73,top=.765,bottom=.24)
ink="#162d45"
grey="#496079"
fig.text(.035,.91,"M4+ forecasts on 47 active sequences",color=ink,fontsize=20,weight="bold")
fig.text(.035,.84,"Historical probability gain over USGS as each proposal enters the search",color=grey,fontsize=13)
ax.set_axisbelow(True)
ax.set_xlim(-.4,25.5)
ax.set_ylim(-.17,.36)
ax.set_yticks(np.arange(-.1,.31,.1))
ax.set_xticks(range(0,26,5))
ax.grid(axis='y',color="#dce6ef",lw=.8)
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.axhline(0,lw=1.3,color="#8796a6")
ax.axhline(.3,lw=1.5,ls="--",color="#886618")
ax.text(.3,.314,"30% target",color="#886618",fontsize=11,weight="bold")
for key,name,color,marker in [('development','Full sample','#006D63','o'),('exclude_one','One week left out','#ac3f2a','s')]:
    val=f[key].iat[-1]
    ax.plot(f['round'],f[key],color=color,lw=2.6,marker=marker,ms=3.8)
    ax.scatter([25],[val],s=56,color=color,marker=marker)
    ax.text(25.85,val,name+'\n'+format(val,'+.1%').replace('-','−'),color=color,weight="bold",size=12,va='center',linespacing=1.3)
ax.tick_params(colors=grey,length=0,pad=8,labelsize=10)
ax.spines[:].set_visible(False)
ax.set_xlabel('M4+ search round',color=grey,size=11,labelpad=7)
fig.text(.035,.083,"The lower line scores each week using weights chosen on the other 46 weeks. Both lines reuse the original",color=grey,fontsize=10)
fig.text(.035,.044,"model and the same proposals. Neither measures performance on independent data.",color=grey,fontsize=10)
fig.savefig(root/"stability.png",dpi=144)
