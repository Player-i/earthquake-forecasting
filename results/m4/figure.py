"""Show development progression without incorporating external outcomes."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

dest=Path(__file__).parent
log=pd.read_csv(dest/"rounds.csv")
base=pd.read_csv(dest/"baseline.csv")
table=pd.concat([base,log],ignore_index=True)
fig,ax=plt.subplots(figsize=(10.2,5.7))
fig.subplots_adjust(left=.10,right=.75,top=.78,bottom=.21)
ink="#12283E"
muted="#496580"
fig.text(.045,.915,"Active sequences  |  Historical development only",weight="bold",color=ink,size=18)
fig.text(.045,.85,"Geometric probability gain over USGS for 47 weekly forecasts with prior M3+ activity",color=muted,size=12)
x=np.arange(-1,len(log)+1)
ax.axhline(.30,ls="--",color="#a95318",lw=1.5)
ax.axhline(0,color="#919fab",lw=.85)
for field,color,name,symbol in [("joint","#006b62","Joint","o"),("m4","#3b57aa","M4+","s")]:
    change=table[field].to_numpy()-1
    ax.step(x,change,where="post",lw=2.5,color=color)
    use=np.r_[True,True,log.weight.to_numpy()>0]
    ax.scatter(x[use],change[use],s=23,c=color,marker=symbol,zorder=3)
    ax.text(len(log)+.65,change[-1],f"{name}  {change[-1]:+.1%}",weight="bold",color=color,fontsize=12,va="center")
ax.text(.25,.314,"30% goal",color="#a95318",size=11,weight="bold")
ax.set_ylim(-.015,max(.36,table.joint.max()-.94))
ax.set_xlim(-1.7,len(log)+.3)
ax.set_xticks([-1,*range(5,len(log)+1,5)],["Start",*range(5,len(log)+1,5)])
ax.set_yticks(np.arange(0,.36,.05))
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.grid(axis="y",color="#dfe5e9",alpha=.7)
ax.set_axisbelow(True)
ax.tick_params(length=0,pad=6,colors=muted,labelsize=10)
ax.spines[:].set_visible(False)
ax.set_xlabel("Search round",color=ink,fontsize=11,labelpad=6)
fig.text(.045,.043,"The first step adds the M4+ correction. Markers show accepted changes. Separate evaluation forecasts stayed outside selection.",color=muted,size=9.6)
fig.savefig(dest/"search.png",dpi=140,facecolor="white")
