"""Run the prespecified multiplex LT grid. Each cell has an independent
pair of forward references. Within network/alpha the paired graph RNG is
restarted for every c, so the gate, switch and predecessor marks are common.
"""
from pathlib import Path
import argparse, time, sys
import pandas as pd
import numpy as np
from lt import paired, forward, prepare, outgoing
HERE=Path(__file__).resolve().parent
NET=['ckm','aarhus','eu','london']
ALPHA=[.5,.7,.8,.95]
C=[0.,.05,.10,.25,.5,1.,2.]
M=np.array([1,2,5],dtype=np.int64)
BATCH,R=8,320
def graph(name,root=HERE/'data'):
    with np.load(root/(name+'.npz')) as g:
        return g['o'],g['u'],g['v'],g['w'],int(g['n'])
def spec(name,ia,ic):
    idx=NET.index(name)
    a=91000000+idx*100000+ia*10000
    rev=np.arange(a,a+BATCH,dtype=np.int64)
    fwd=np.arange(a+100+ic*10,a+106+ic*10,dtype=np.int64).reshape(2,3)
    return rev,fwd
def fname(name,ia,ic):
    return f'{name}_a{ia}_c{ic}.npz'
def run(name,root,out):
    n0=time.perf_counter()
    g=graph(name,root); n=g[-1]
    args=prepare(*g)
    size=max(32768,64*n)
    print('warmup',name,flush=True)
    paired(*args,M,1,999,.8,.5)
    forward(*outgoing(*g,.8,.5),2,1,10,1000)
    print('warmup seconds',time.perf_counter()-n0,flush=True)
    rows=[]
    t=time.perf_counter()
    for ia,alpha in enumerate(ALPHA):
        for ic,c in enumerate(C):
            dest=out/fname(name,ia,ic)
            if dest.exists():
                with np.load(dest) as ck:
                    assert ck['alpha']==alpha and ck['c']==c and ck['length']==size
                continue
            rev,fwd=spec(name,ia,ic)
            start=time.perf_counter()
            vals=np.stack([paired(*args,M,R,int(s),alpha,c)[:,:,[0,1,2,4,5]] for s in rev])
            if c==0:assert np.max(np.ptp(vals,axis=-1))<1e-12
            rt=time.perf_counter()-start
            fw=outgoing(*g,alpha,c)
            counts=np.empty((2,3,n,2),np.int64)
            for ref in range(2):
                for i,m in enumerate(M):
                    hits,den,_=forward(*fw,int(m),1,size,int(fwd[ref,i]))
                    assert (hits<=den).all() and (den>0).all() and den.sum()==size*(n-m)
                    counts[ref,i,:,0]=hits
                    counts[ref,i,:,1]=den
            ft=time.perf_counter()-start-rt
            tmp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,alpha=alpha,c=c,paired=vals,counts=counts,length=size,reverse_seeds=rev,forward_seeds=fwd)
            tmp.replace(dest)
            rows.append([name,alpha,c,rt,ft])
            print(name,alpha,c,'paired %.3f forward %.3f cumulative %.2f'%(rt,ft,time.perf_counter()-t),flush=True)
    if rows:
        pd.DataFrame(rows,columns=['network','alpha','c','reverse_s','forward_s']).to_csv(out/('timing_'+name+'.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('networks',nargs='*',default=NET)
    p.add_argument('--out',type=Path,default=HERE/'results'/'cells')
    p.add_argument('--data',type=Path,default=HERE/'data')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for name in a.networks:run(name,a.data,a.out)
