from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from metrics import wins
from matplotlib.colors import ListedColormap
here = Path(__file__).resolve().parent
root = Path(sys.argv[1])
ramp = ListedColormap(np.loadtxt(here/'figure2_palette.csv', delimiter=',', skiprows=1)/255)
ramp.set_bad('#d3d6da')
d = pd.read_csv(here.parent/'tables/coupled_detail.csv')
order=list(d[['dataset','scene']].drop_duplicates().sort_values(['dataset','scene']).itertuples(index=False,name=None))
names={'CKM-Physicians-Innovation':'CKM Physicians','Kapferer-Tailor-Shop':'Kapferer','EUAirTransportation':'EU air transport','HumanMicrobiome':'Human microbiome','Lazega-Law-Firm':'Lazega','humanHIV1_genetic':'Human HIV-1','london_transport':'London transport','pierreauger':'Pierre Auger'}
labels=[names.get(n,n.replace('_genetic',''))+((' '+s[-1]) if s.startswith('time') else '') for n,s in order]
ink,blue,red,gray='#192d43','#285981','#a33144','#aab3bd'
cuts=[10,20,30,40]; jcols=['J'+str(q)+'_pct' for q in cuts]
markers={'JACS':'o','ISM-In':'s','DeepIS':'^','MONSTOR+':'D','MVC':'v','DC':'P','KS':'X','SIS-Hit':'h','CI':'s','DomiRank':'^','IRS':'D'}
colors={'JACS':'#00756C','DeepIS':'#A84F23','ISM-In':'#426A9C','DC':'#77732C','KS':'#746C7D','MVC':'#B87536','MONSTOR+':'#974773','SIS-Hit':'#688181','CI':'#486A98','DomiRank':'#A84F23','IRS':'#785887'}
models=['IC','LT','SIR'];tasks=['protect','block','monitor']
cm=LinearSegmentedColormap.from_list('paired',['#873714','#e6ab83','#faf9f4','#a3d4c7','#006655'])
blues=LinearSegmentedColormap.from_list('counts',['#d3ebe6','#74b3a5','#267d75','#133c50'])

for lang in ('en',):
    (root/lang).mkdir(parents=True,exist_ok=True)
    def tr(en,zh):return zh if lang=='zh' else en
    plt.rcParams.update({'font.family':tr('DejaVu Sans','Microsoft YaHei'),'font.size':8,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#849398','xtick.color':'#364d55','ytick.color':'#364d55','axes.labelcolor':'#273d45','axes.titlesize':9.5,'axes.titleweight':'bold','axes.titlecolor':'#243b47','axes.axisbelow':True,'legend.fontsize':8,'legend.frameon':False,'figure.facecolor':'white'})
    def save(fig,name):
        fig.savefig(root/lang/(name+'.pdf'))
        plt.close(fig)
    finish=save
    fig,axes=plt.subplots(2,3,figsize=(7.5,6.65))
    fig.subplots_adjust(left=.19,right=.986,bottom=.16,top=.948,hspace=.50,wspace=.12)
    for row,metric in enumerate(['rho','tau_b']):
        for col,m in enumerate(['IC','LT','SIR']):
            ax=axes[row,col];v=d.query('model==@m').pivot(index=['dataset','scene','m'],columns='method',values=metric)
            methods=[x for x in ['DC','KS','MVC','ISM-In','SIS-Hit','DeepIS','MONSTOR+'] if x in v]
            diff=v[methods].rsub(v.JACS,axis=0);pairs=diff.groupby(level=[0,1]);mat=pairs.mean().reindex(order);counts=pairs.count().reindex(order)
            im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap=ramp,vmin=-1.6,vmax=1.6)
            ax.set_xticks(range(len(methods)),methods,rotation=42,ha='right',rotation_mode='anchor')
            ax.set_yticks(range(16),labels if col==0 else ['']*16)
            ax.set_xticks(np.arange(len(methods)-1)+.5,minor=True);ax.set_yticks(np.arange(15)+.5,minor=True)
            ax.grid(which='minor',color='white',lw=.4);ax.tick_params(which='both',length=0,labelsize=6.8,pad=2)
            assert counts.min().min()>=1
            for y,x in zip(*np.where(counts.to_numpy()<3)):
                ax.scatter(x,y,s=11,facecolor=ink,edgecolor='white',linewidth=.45)
            ax.set_title('ABCDEF'[row*3+col]+'   '+m+'   '+(r'Spearman $\rho$' if row==0 else r'Kendall $\tau_b$'),loc='left',fontsize=8.7,weight='bold')
    cb=fig.colorbar(im,cax=fig.add_axes([.31,.057,.49,.016]),orientation='horizontal',ticks=[-1.6,-.8,0,.8,1.6])
    cb.set_label(tr('Difference in rank correlation (JACS minus comparator)','秩相关系数差（JACS 减对照方法）'),fontsize=8)
    save(fig,'scenario-ranking')
    def title(ax,letter,t):ax.set_title(letter+'   '+t,loc='left',pad=10)
    def legend(fig,methods,y=.012):
        handles=[Line2D([],[],marker=markers[m],color=colors[m],lw=1.5,ms=4,label=m) for m in methods]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=len(methods),columnspacing=1.15,handlelength=1.4)
    def draw(ax,method,x,y):
        ax.plot(x,y,marker=markers[method],lw=2.3 if method=='JACS' else 1.2,ms=4.8 if method=='JACS' else 3.9,color=colors[method],zorder=6 if method=='JACS' else 3)
    fig,axes=plt.subplots(1,3,figsize=(7.3,3.20),sharey=True)
    fig.subplots_adjust(left=.09,right=.985,top=.855,bottom=.29,wspace=.15)
    methods=['JACS','DeepIS','ISM-In','MONSTOR+','MVC','DC','KS','SIS-Hit']
    for i,(ax,m) in enumerate(zip(axes,models)):
        v=d.query('model==@m').groupby('method')[jcols].mean()
        for method in methods:
            if method in v.index:draw(ax,method,cuts,v.loc[method].values)
        ax.set(xticks=cuts,ylim=(0,100),yticks=[0,25,50,75,100],xlabel=tr('Top fraction (%)','高风险名单比例（%）'));ax.grid(axis='y',color='#e0e7e7',lw=.6)
        title(ax,'ABC'[i],m)
    axes[0].set_ylabel(tr('Mean Jaccard (%)','平均 Jaccard（%）'))
    legend(fig,methods,.00);finish(fig,'shortlist-jaccard')

    zero = pd.read_csv(here/'zero_detail.csv')
    alg = ['JACS','JACS-1hop','DeepIS','ISM-In','SIS-Hit','MONSTOR+','MVC','DC','KS']
    macro = zero.groupby(['method','model']).mean(numeric_only=True)
    def values(metric):
        return macro[metric].unstack().reindex(index=alg,columns=models)
    strict = wins(zero).T[models]
    strict['All'] = strict.sum(axis=1)
    strict.index = [r'$\rho$',r'$\tau_b$','10%','20%','30%','40%']
    pair = pd.DataFrame(index=['DeepIS','ISM-In','SIS-Hit','MONSTOR+'],columns=models,dtype=float)
    for m in models:
        x = zero[zero.model==m].pivot(index=['dataset','scene','m'],columns='method',values='tau_b')
        for name in pair.index:
            if name in x:
                pair.loc[name,m] = (x.JACS-x[name]>1e-12).sum()
    fig,axs = plt.subplots(2,3,figsize=(9.2,6.4))
    fig.subplots_adjust(left=.095,right=.985,top=.95,bottom=.115,wspace=.49,hspace=.32)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#d7dbdf')
    def panel(ax, tab, title, lo, hi, digits):
        arr = tab.to_numpy(dtype=float)
        ax.imshow(arr,aspect='auto',vmin=lo,vmax=hi,cmap=cmap)
        ax.set_title(title,loc='left',fontsize=9,pad=7)
        ax.set_xticks(range(tab.shape[1]),tab.columns)
        ax.set_yticks(range(len(tab)),tab.index)
        ax.tick_params(length=0,labelsize=7.4,pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i,j),value in np.ndenumerate(arr):
            color = 'white' if abs((value-lo)/(hi-lo)-.5)>.29 else '#152638'
            label = f'{value:.{digits}f}' if np.isfinite(value) else '–'
            ax.text(j,i,label,ha='center',va='center',color=color,fontsize=7.6)
    panel(axs[0,0],values('rho'),r'A   Spearman $\rho$',.30,.95,3)
    panel(axs[0,1],values('tau_b'),r'B   Kendall $\tau_b$',.25,.85,3)
    panel(axs[0,2],100*values('top10'),'C   Top-decile overlap (%)',20,90,1)
    panel(axs[1,0],strict,'D   Outright JACS wins',0,100,0)
    panel(axs[1,1],pair,'E   Paired JACS wins',0,48,0)
    panel(axs[1,2],100*values('top20'),'F   Top-quintile overlap (%)',30,90,1)
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap,norm=mpl.colors.Normalize(0,1)),
                      cax=fig.add_axes([.30,.048,.42,.016]),orientation='horizontal',ticks=[0,.5,1])
    cb.ax.set_xticklabels(['Low','Panel midpoint','High'])
    cb.ax.tick_params(length=0,labelsize=7.4)
    cb.outline.set_visible(False)
    save(fig,'support-static')
