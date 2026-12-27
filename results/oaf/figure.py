"""Static interval plot for the comparison report."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

folder = Path(__file__).parent
table = pd.read_csv(folder/"scores.csv").query("model=='selected'").set_index(["stratum","target","panel"])
fig,ax = plt.subplots(figsize=(11,5.5))
fig.subplots_adjust(left=.245,right=.788,top=.765,bottom=.19)
ink,muted,ref = "#142E40","#627283","#9B5619"
fig.text(.044,.92,"Weekly probability gain over issued USGS forecasts",size=19,weight="bold",color=ink)
fig.text(.044,.854,"Development    Dec 2024 – Nov 2025       /       Assessment    Jan – Sep 2026",size=12,color=muted)
rows = [("all","joint","Joint · all"),("active","joint","Joint · active"),
        ("all","M4","M4+ · all"),("active","M4","M4+ · active")]
for idx,(scope,metric,label) in enumerate(rows):
    mid = 3-idx
    ax.text(-.37,mid,label,transform=ax.get_yaxis_transform(),va="center",fontsize=12,color=ink,weight="bold")
    if idx:
        ax.axhline(mid+.5,color="#DDE4EA",lw=.8)
    for split,offset,marker in (("dev",.15,"o"),("test",-.15,"D")):
        s = table.loc[scope,metric,split]
        y = mid+offset
        x = s.gain-1
        color = muted if split=="dev" else ("#007560" if x>=0 else "#B53B2B")
        ax.errorbar(x,y,xerr=[[s.gain-s.lo],[s.hi-s.gain]],fmt=marker,color=color,
                    mfc="white" if split=="dev" else color,capsize=3,lw=1.8,ms=7)
        ax.text(-.035,y,"Dev" if split=="dev" else "Test",ha="right",va="center",
                transform=ax.get_yaxis_transform(),color=color,fontsize=10.5)
        ax.text(1.035,y,f"{x:+.1%}   (n={int(s.n)})",transform=ax.get_yaxis_transform(),
                va="center",color=color,weight="normal" if split=="dev" else "bold",fontsize=11)
for x,style,c,label in [(0,"-",ink,"USGS"),(.30,"--",ref,"+30% goal")]:
    ax.axvline(x,ls=style,c=c,lw=1.25,zorder=0)
    ax.text(x,1.035,label,ha="center",transform=ax.get_xaxis_transform(),color=c,fontsize=10,weight="bold")
ax.set_ylim(-.46,3.46)
ax.set_yticks([])
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.tick_params(axis="x",length=0,labelsize=10,colors=muted,pad=8)
ax.spines[:].set_visible(False)
fig.text(.044,.075,"Active sequences had an M3+ aftershock recorded before issue. Bars show 95% paired bootstrap intervals.",fontsize=10,color=muted)
fig.text(.044,.033,"Gain compares geometric mean probabilities assigned to the outcome. Development intervals exclude selection uncertainty.",fontsize=10,color=muted)
fig.savefig(folder/"comparison.png",dpi=155,facecolor="white")
