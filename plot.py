"""Draw response curves and the grid of shortlist diagnostics from saved estimates."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, NullLocator
from scan import NET,C,ALPHA,HERE
names=['CKM','CS-Aarhus','EU air','London transport']
colors=['#547799','#07847A','#B14B20','#643B84']
navy='#162f43'
p=argparse.ArgumentParser()
p.add_argument('--input',type=Path,default=HERE/'tables')
p.add_argument('--out',type=Path,default=HERE/'redraw')
a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
s=pd.read_csv(a.input/'scan.csv')
d=s[(s.c>0)&(s.m==2)]
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bacad1','axes.titlecolor':navy,'axes.titleweight':'bold','axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,'font.size':9,'xtick.labelsize':8.4,'ytick.labelsize':8.4})
labels=['0.05','0.1','0.25','0.5','1','2']
f,axs=plt.subplots(2,2,figsize=(7.2,4.35))
f.subplots_adjust(left=.11,right=.97,bottom=.14,top=.84,hspace=.47,wspace=.295)
for j,(ax,n) in enumerate(zip(axs.flat,NET)):
    ax.set_xscale('log')
    ax.set_title('ABCD'[j]+'   '+names[j],loc='left',fontsize=10.5,pad=5)
    ax.axhline(0,color='#69777f',lw=.85,ls='--')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dce5eb',lw=.55)
    for ai,(al,col) in enumerate(zip(ALPHA,colors)):
        g=d[(d.network==n)&(d.alpha==al)].sort_values('c')
        ax.errorbar(g.c,g.net,yerr=g.net_hi-g.net,marker='os^D'[ai],lw=1.45,ms=3.8,capsize=1.8,color=col,label=r'$\alpha=$'+str(al))
    ax.set_xticks(C[1:],labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlim(.042,2.36)
    ax.tick_params(length=2,pad=3)
f.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=4,fontsize=9.4,bbox_to_anchor=(.54,1.005))
f.text(.012,.49,'Mean change in reception (pp)',ha='left',va='center',rotation=90,fontsize=9.5)
f.text(.54,.013,r'Interlayer weight $c$ (log scale)',ha='center',fontsize=9.5)
f.savefig(a.out/'lt-response.pdf',bbox_inches='tight',pad_inches=.035)
plt.close(f)
f,axs=plt.subplots(4,3,figsize=(7.35,6.5))
f.subplots_adjust(left=.079,right=.995,top=.918,bottom=.088,hspace=.53,wspace=.105)
cmap=LinearSegmentedColormap.from_list('change',['#a64023','#f6f8f8','#077974'])
for i,n in enumerate(NET):
    g=d[d.network==n].sort_values(['alpha','c'])
    for j,field in enumerate(['turn','noise','dT']):
        ax=axs[i,j]
        X=g[field].to_numpy().reshape(4,6)
        lim=max(np.nanmax(abs(X)),.1) if j==2 else 70
        K=X/lim
        ax.imshow(K,aspect='auto',vmin=-1,vmax=1,cmap=cmap)
        for k,x in enumerate(X.flat):
            y,col=divmod(k,6)
            label=(f'{x:.2f}' if i==3 else f'{x:.1f}') if j==2 else f'{x:.0f}'
            if j==2 and x<0:label=label.replace('-','−')
            ax.text(col,y,label,color='white' if abs(K[y,col])>.58 else navy,ha='center',va='center',fontsize=7.2 if j==2 else 8,weight='bold' if j==2 and g.lead.values[k]==1 else 'normal')
            if j==2 and g.lead.values[k]==1:
                ax.plot([col-.24,col+.24],[y+.31,y+.31],lw=.78,color=('white' if abs(K[y,col])>.58 else navy))
        for edge in ax.spines.values():edge.set_visible(False)
        ax.set_xticks(range(6),labels if i==3 else [])
        ax.set_yticks(range(4),[str(v) for v in ALPHA] if j==0 else [])
        ax.tick_params(length=0,pad=3,labelsize=7.5)
        if j==0:ax.set_title('ABCD'[i]+'   '+names[i],loc='left',pad=4,fontsize=9.4)
        if i==0:f.text((ax.get_position().x0+ax.get_position().x1)/2,.987,['List exchange (%)','Repeat exchange (%)','Entrance gap (pp)'][j],va='top',ha='center',weight='bold',fontsize=9.3)
f.text(.53,.002,r'Interlayer weight $c$      /      Rows within each network give $\alpha$',ha='center',va='bottom',fontsize=8.5)
f.savefig(a.out/'lt-lists.pdf',bbox_inches='tight',pad_inches=.04)
plt.close(f)
