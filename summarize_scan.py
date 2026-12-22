"""Aggregate paired LT draws and independent threshold references, one network at a time."""
from scan import HERE,NET,ALPHA,C,M,BATCH,R,graph,spec,fname
import numpy as np
import pandas as pd
import argparse
from scipy.stats import t
tcrit=t.ppf(.975,BATCH-1)
def weights(x,k):
    x=x.round(12)
    cut=np.partition(x,-k)[-k]
    return (x>cut).astype(float)+(x==cut)*((k-(x>cut).sum())/(x==cut).sum())
def stats(row,key,x):
    row[key]=x.mean()
    e=x.std(ddof=1)/np.sqrt(len(x))
    row[key+'_se']=e
    row[key+'_lo']=x.mean()-tcrit*e
    row[key+'_hi']=x.mean()+tcrit*e
def membership(x,y,k,terms):
    z=np.maximum(y-x,0.)
    l=np.maximum(x-y,0.)
    assert abs(z.sum()-l.sum())<1e-9
    results={'turn':z.sum()*100/k}
    if z.sum()<1e-10:return results
    z=z/z.sum()
    l=l/l.sum()
    for name,vals in terms.items():
        results[name+'_in']=(vals@z).mean()
        results[name+'_out']=(vals@l).mean()
        # Signed contributions to mean of entrants minus mean of departures
        delta=vals@((l-z) if name in ['T','L','Tr','Lr'] else (z-l))
        stats(results,'d'+name,delta)
    for v,j in [(z,'in'),(l,'out')]:
        results['down10_'+j]=100*(v@(terms['net'].mean(axis=0)<-.1000000001))
    assert abs(results['dnet']-sum(results['d'+kw] for kw in ['G','T','L']))<1e-9
    assert abs(results['dnet']-sum(results['d'+kw] for kw in ['G','Tr','Lr']))<1e-9
    results['lead']=int(results['dT']>max(abs(results['dG']),abs(results['dL'])) and results['dTr']>max(abs(results['dG']),abs(results['dLr'])))
    return results
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cells',type=__import__('pathlib').Path,default=HERE/'results'/'cells')
    parser.add_argument('--out',type=__import__('pathlib').Path,default=HERE/'results')
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[];seeds=[];topology=[];checks=[]
    for name in NET:
        o,u,v,w,n=graph(name)
        k=(n+4)//5
        d=np.bincount(v,weights=w,minlength=len(o))
        b=np.bincount(o)[o]-1
        ok=(b>0)&(d>0)
        for ic,c in enumerate(C):
            q=c*b[ok]/(d[ok]+c*b[ok])
            lo,med,hi=np.quantile(q,[.25,.5,.75])
            topology.append(dict(network=name,n=n,states=len(o),multi_with_input=int(ok.sum()),zero_multi=int(((b>0)&(d==0)).sum()),c=c,q25=lo,q50=med,q75=hi))
        for ia,alpha in enumerate(ALPHA):
            for ic,c in enumerate(C):
                with np.load(a.cells/fname(name,ia,ic)) as f:
                    assert f['alpha']==alpha and f['c']==c
                    vals=f['paired'];counts=f['counts'];length=int(f['length'])
                    rev,fw=spec(name,ia,ic)
                    assert np.array_equal(f['reverse_seeds'],rev) and np.array_equal(f['forward_seeds'],fw)
                    assert vals.shape==(BATCH,n,len(M),5) and counts.shape==(2,len(M),n,2)
                    assert length==max(32768,64*n)
                for batch,seed in enumerate(rev):
                    seeds.append([name,alpha,c,'paired',batch+1,'all',seed,R])
                assert (counts[...,0]<=counts[...,1]).all() and (counts[...,1]>0).all()
                assert np.array_equal(counts[...,1].sum(axis=2),np.broadcast_to(length*(n-M),(2,len(M))))
                pr=counts[...,0]/counts[...,1]
                if ic==0:
                    base=pr.copy()
                    paired0=vals[:,:,:,0].copy()
                assert np.array_equal(paired0,vals[:,:,:,0])
                for j,m in enumerate(M):
                    for r in range(2):
                        seeds.append([name,alpha,c,'threshold',r+1,m,fw[r,j],length])
                    zero,minus,plus,tfirst,ufirst=100*vals[:,:,j,:].transpose(2,0,1)
                    terms=dict(G=plus-minus,T=zero-tfirst,L=tfirst-minus,Tr=ufirst-minus,Lr=zero-ufirst,net=plus-zero)
                    assert min(x.min() for key,x in terms.items() if key!='net')>=-1e-9
                    assert np.max(abs(terms['G']-terms['T']-terms['L']-terms['net']))<1e-9
                    if c==0:assert np.max(abs(terms['net']))<1e-10
                    row=dict(network=name,n=n,alpha=alpha,c=c,m=m,k=k,forward_risk=100*pr[:,j,:].mean(),forward_delta=100*(pr[:,j,:]-base[:,j,:]).mean())
                    for key,x in terms.items():stats(row,key,x.mean(axis=1))
                    x=weights(base[0,j],k)
                    y=weights(pr[0,j],k)
                    z=weights(pr[1,j],k)
                    row['noise']=100*(1-np.minimum(y,z).sum()/k)
                    row['zero_noise']=100*(1-np.minimum(x,weights(base[1,j],k)).sum()/k)
                    row['J20']=100*np.minimum(x,y).sum()/(2*k-np.minimum(x,y).sum())
                    row.update(membership(x,y,k,terms))
                    row.update({'again_'+key:val for key,val in membership(x,z,k,terms).items()})
                    row.update({'both_'+key:val for key,val in membership(weights(base[1,j],k),z,k,terms).items()})
                    rows.append(row)
                    checks.append(dict(network=name,alpha=alpha,c=c,m=m,paired=plus.mean(),threshold=row['forward_risk'],difference=plus.mean()-row['forward_risk'],mae=np.abs(plus.mean(axis=0)-100*pr[:,j].mean(axis=0)).mean()))
    frame=pd.DataFrame(rows)
    assert len(frame)==336 and not frame.duplicated(['network','alpha','c','m']).any()
    assert (frame[frame.c==0].turn==0).all()
    for file,d in [('scan',frame),('sensitivity',pd.DataFrame(topology)),('reference_check',pd.DataFrame(checks)),('seeds',pd.DataFrame(seeds,columns=['network','alpha','c','type','batch_or_ref','m','seed','draws']))]:
        d.to_csv(a.out/(file+'.csv'),index=False)
    pos=frame[frame.c>0]
    report=[]
    for (network,m),r in pos.groupby(['network','m']):
        report.append(dict(network=network,m=m,negative=(r.net_hi<0).sum(),positive=(r.net_lo>0).sum(),low=r.net.min(),high=r.net.max(),above_noise=(r.turn>r.noise+1e-8).sum(),exchange=r.dT.count(),lead=r.lead.sum(),lead2=r.both_lead.sum(),joint=((r.lead==1)&(r.both_lead==1)).sum(),both_exchange=r.both_dT.count(),gap=r.dT.median(),gaplast=r.dTr.median(),noise=r.noise.median(),turn=r.turn.median()))
    summary=pd.DataFrame(report)
    summary.to_csv(a.out/'counts.csv',index=False)
    print(summary.round(4).to_string(index=False))
    print('Maximum absolute deviation between world and forward mean risks in pp',pd.DataFrame(checks).difference.abs().max())
if __name__=='__main__':main()
