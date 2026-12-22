"""JACS LT implementation. Original paired sampler extended to alpha,c. The
forward threshold simulator uses an independent RNG stream. All arrays zero-based.
"""
import numpy as np
from numba import njit

@njit
def F(k,m,M):
    v=1.
    for i in range(m):v*=max(0,M-k-i)/(M-i)
    return 1.-v
@njit
def paired(ptr,src,w,o,cp,cs,n,bud,R,seed,alpha,c):
    np.random.seed(seed)
    N=len(o)
    raw=np.zeros(N)
    for i in range(N):raw[i]=w[ptr[i]:ptr[i+1]].sum()
    pred=np.empty((4,N),np.int64)
    vmark=np.zeros(N,np.int64);pmark=np.zeros(n,np.int64)
    res=np.zeros((n,3,12));tag=0
    for r in range(R):
        for x in range(N):
            d=raw[x];u=o[x];b=cp[u+1]-cp[u]-1
            q=c*b/(d+c*b) if d+c*b>0 else 0.
            active=np.random.random()<alpha
            switch=np.random.random()<q
            y=-1;z=-1
            if d>0:
                a=np.random.random()*d
                for e in range(ptr[x],ptr[x+1]):
                    a-=w[e]
                    if a<0:
                        y=src[e];break
            if b:
                k=np.random.randint(b)+cp[u]
                if cs[k]==x:k=cp[u+1]-1
                z=cs[k]
            pred[0,x]=y if active else -1
            pred[1,x]=y if active and not switch else -1
            pred[2,x]=z if active and switch else pred[1,x]
            pred[3,x]=z if (not active and switch) else pred[0,x]
        for i in range(n):
            M=n-1
            counts=np.zeros(6,np.int64)
            for h in range(6):
                tag+=1;pmark[i]=tag
                for j in range(cp[i],cp[i+1]):vmark[cs[j]]=tag
                for j in range(cp[i],cp[i+1]):
                    x=cs[j]
                    while True:
                        # order 0, minus, plus, additive, target-thin, upstream-thin
                        law=h if h<4 else (int(o[x]==i) if h==4 else int(o[x]!=i))
                        x=pred[law,x]
                        if x<0 or vmark[x]==tag:break
                        vmark[x]=tag;u=o[x]
                        if pmark[u]!=tag:pmark[u]=tag;counts[h]+=1
            assert counts[1]<=counts[4]<=counts[0]<=counts[3]
            assert counts[1]<=counts[5]<=counts[0] and counts[1]<=counts[2]
            total=np.zeros(3);members=0
            for j in range(cp[i],cp[i+1]):
                tag+=1;pmark[i]=tag;x=cs[j];k=0
                while x>=0 and vmark[x]!=tag:
                    vmark[x]=tag;u=o[x]
                    if pmark[u]!=tag:pmark[u]=tag;k+=1
                    x=pred[2,x]
                members+=k
                for t in range(3):total[t]+=F(k,bud[t],M)
            K=counts[2]
            assert members>=K
            for t in range(3):
                m=bud[t];p=F(K,m,M);dup=total[t]-p
                unique=(members-K)*m/M
                for l in range(m-1):unique*=max(0,M-K-l)/(M-1-l)
                assert dup+1e-10>=unique and min(1.,total[t])+1e-10>=p
                if m==1:assert abs(dup-unique)<1e-10
                for h in range(6):res[i,t,h]+=F(counts[h],m,M)
                res[i,t,6]+=dup;res[i,t,7]+=unique;res[i,t,8]+=min(1.,total[t])-p
                res[i,t,9]+=p*(1-p);res[i,t,10]+=p*p
                res[i,t,11]+=int(counts[2]>0)
    return res/R


@njit
def forward(ptr,dst,w,owner,cptr,copies,n,m,model,R,seed):
 np.random.seed(seed);ns=len(owner);cnt=np.zeros(n,np.int64);den=np.full(n,R,np.int64);seen=np.zeros(ns,np.int64);pseen=np.zeros(n,np.int64);sampled=np.zeros(ns,np.int64);pressure=np.zeros(ns);threshold=np.zeros(ns);q=np.empty(ns,np.int64);scans=0
 for r in range(1,R+1):
  head=0;end=0
  for _ in range(m):
   x=np.random.randint(n)
   while pseen[x]==r:x=np.random.randint(n)
   pseen[x]=r;den[x]-=1
   for v in copies[cptr[x]:cptr[x+1]]:q[end]=v;end+=1;seen[v]=r
  while head<end:
   a=q[head];head+=1;rec=np.random.exponential() if model==2 else 0.;scans+=ptr[a+1]-ptr[a]
   for e in range(ptr[a],ptr[a+1]):
    v=dst[e]
    if seen[v]==r:continue
    if model==0:ok=np.random.random()<w[e]
    elif model==2:ok=np.random.exponential()<w[e]*rec
    else:
     if sampled[v]!=r:sampled[v]=r;threshold[v]=np.random.random();pressure[v]=0.
     pressure[v]+=w[e];ok=pressure[v]>=threshold[v]
    if ok:
     seen[v]=r;q[end]=v;end+=1;u=owner[v]
     if pseen[u]!=r:pseen[u]=r;cnt[u]+=1
 return cnt,den,scans

def prepare(o,u,v,w,n):
    k=np.argsort(v,kind='stable')
    return (np.r_[0,np.cumsum(np.bincount(v,minlength=len(o)))],u[k],w[k],o,
            np.r_[0,np.cumsum(np.bincount(o,minlength=n))],np.argsort(o,kind='stable'),n)

def outgoing(o,u,v,w,n,alpha,c):
    if c>0:
        edges=[]
        for i in range(n):
            a=np.flatnonzero(o==i)
            edges.extend((x,y) for x in a for y in a if x!=y)
        a,b=np.array(edges,dtype=np.int64).T
        u,v,w=np.r_[u,a],np.r_[v,b],np.r_[w,np.full(len(a),c)]
    d=np.bincount(v,weights=w,minlength=len(o))
    assert np.all(d[v]>0)
    w=alpha*w/d[v]
    assert np.allclose(np.bincount(v,weights=w,minlength=len(o)),alpha*(d>0))
    return prepare(o,v,u,w,n)
