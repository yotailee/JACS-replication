"""Optional LT replays. No simulation without an explicit --simulate flag."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lt import prepare, paired, forward
from scan import M, graph
from summarize_scan import weights

DATA = pd.read_csv(ROOT/'tables/screen.csv')
DATA['key'] = pd.read_csv(ROOT/'datasets/identification.csv').key
SITES = (2, 3, 8, 9, 10)


def stream(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:7], 16)


def normalized(raw, c):
    """Preserve the historical source-major arc order for seeded draws."""
    o, u, v, w, n = raw
    if c:
        groups = [[] for _ in range(n)]
        for j, i in enumerate(o):
            groups[i].append(j)
        x, y = np.array([(i, j) for g in groups for i in g for j in g if i != j]).T
        u, v, w = np.r_[u, x], np.r_[v, y], np.r_[w, np.full(len(x), c)]
    ix = np.lexsort((v,u))
    u, v, w = u[ix], v[ix], w[ix]
    d = np.bincount(v, weights=w, minlength=len(o))
    return o, u, v, .8*w/d[v], n


def roles(raw):
    o, u, v, _, n = raw
    degree = Counter(o[u])
    degree.update(o[v])
    order = sorted(degree, key=lambda i: (-degree[i], i))[:96]
    p = np.random.default_rng(1337).permutation(order)
    ns, nt = min(len(p)//4,12), min(len(p)//3,18)
    return p[:ns], p[ns:ns+nt]


def two_site(row, raw):
    pool, targets = roles(raw)
    prev = []
    for c in [0., .5]:
        o, u, v, p, n = normalized(raw, c)
        prev.append(prepare(o,u,v,p,n))
    empty = np.array([[-1,-1]])
    for rep in range(12):
        seed = 420000+1000*row.Index+rep
        choices = [[-1,-1]]
        for graph_args in prev:
            risk = hit(*graph_args,pool,targets,empty,640,seed)[0]
            choices.append(sorted(targets[np.lexsort((targets,-risk))[:2]]))
        base, zero, coupled = hit(*prev[1],pool,targets,np.array(choices),4096,seed+400)
        d0, dc = [100*base[np.isin(targets,x)].sum()/len(targets) for x in choices[1:]]
        a, b = 100*(base-zero).mean(), 100*(base-coupled).mean()
        yield dict(dataset=row.dataset,wave=row.wave,rep=rep,common_slots=len(set(choices[1])&set(choices[2])),
                   direct0=d0,directc=dc,gain0=a,gainc=b,net=b-a,direct=dc-d0,risk_gap=(dc-d0)*len(targets)/2)


def contributions(dataset, wave, m, refs, terms):
    """Input vectors use a common local physical-node order. Terms are in probability units."""
    k = (len(refs[0])+4)//5
    x, y, z = [weights(a,k) for a in refs]
    groups = [('primary',y-x,x-y), ('second',z-x,x-z),
              ('shared',np.minimum(y,z)-x,x-np.maximum(y,z))]
    for ref, enter, leave in groups:
        for name, delta in [('in',enter),('out',leave)]:
            w = np.maximum(0.,delta)/k
            out = dict(dataset=dataset,wave=wave,m=m,ref=ref,group=name,mass=w.sum())
            for r in (0,5,10,20):
                out['down'+str(r)] = w @ (terms['net'] < -r/10000-1e-12)
            out.update({a:w@b for a,b in terms.items()})
            yield out


def magnitude(row, raw, reference_dir):
    seed = stream(row.dataset+row.wave)
    refs = {}
    for c in [0., .5]:
        o,u,v,p,n = normalized(raw,c)
        args = prepare(o,v,u,p,n)
        for m in M:
            for run in range(2 if c else 1):
                h, den, _ = forward(*args,m,1,max(32768,64*n),seed+1019+int(m)+88888*run)
                refs[m,c,run] = h/den
    np.savez_compressed(reference_dir/(row.key+'.npz'),
                        **{f'm{m}_c{c}':refs[m,c,0] for m in M for c in (0.,.5)})
    a = np.mean([paired(*prepare(*raw),M,320,628000+100*row.Index+b,.8,.5)
                 for b in range(8)],axis=0)
    for j,m in enumerate(M):
        z,t,p,_,tf,uf = a[:,j,:6].T
        terms = dict(net=p-z,switch_gain=p-t,target_loss=z-tf,up_loss=tf-t,reverse_target=uf-t,reverse_up=z-uf)
        yield from contributions(row.dataset,row.wave,m,[refs[m,0.,0],refs[m,.5,0],refs[m,.5,1]],terms)


def compare(records, name, keys, dest):
    actual = pd.DataFrame(records).set_index(keys,verify_integrity=True).sort_index()
    expected = pd.read_csv(ROOT/'tables'/(name+'.csv')).set_index(keys).sort_index()
    assert actual.index.equals(expected.index)
    actual.to_csv(dest/(name+'.csv'))
    np.testing.assert_allclose(actual[expected.columns],expected,atol=1e-9,rtol=0)
    print(name, len(actual), 'rows matched')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--simulate',choices=['two-site','magnitude'])
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    if not a.simulate:
        for i in SITES:
            g = graph(DATA.key.iloc[i],a.data)
            print(DATA.key.iloc[i], 'source and target counts', *map(len,roles(g)))
        return
    if not a.out:
        p.error('Choose a new --out directory')
    a.out.mkdir(exist_ok=False,parents=True)
    if a.simulate=='two-site':
        rows = [r for s in DATA.itertuples() if s.Index in SITES for r in two_site(s,graph(s.key,a.data))]
        compare(rows,'two_site',['dataset','wave','rep'],a.out)
    else:
        dest = a.out/'references'
        dest.mkdir()
        rows = [r for s in DATA.itertuples() for r in magnitude(s,graph(s.key,a.data),dest)]
        compare(rows,'magnitude_sums',['dataset','wave','m','ref','group'],a.out)


@njit
def hit(ptr,src,w,owner,cp,cs,n,U,W,choices,R,seed):
    np.random.seed(seed);ns=len(owner)
    count=np.zeros((len(choices),len(W)))
    pred=np.full(ns,-1,np.int64)
    seen=np.zeros(ns,np.int64);tag=0
    isU=np.zeros(n,np.bool_);isU[U]=True
    found=np.zeros(n,np.int64)
    for r in range(R):
        for x in range(ns):
            t=np.random.random()
            pred[x]=-1
            for k in range(ptr[x],ptr[x+1]):
                t-=w[k]
                if t<0:
                    pred[x]=src[k];break
        for j in range(len(choices)):
            v,y=choices[j]
            for i in range(len(W)):
                tag+=1;node=W[i]
                if node==v or node==y:continue
                for k in range(cp[node],cp[node+1]):
                    x=cs[k]
                    while x>=0 and seen[x]!=tag:
                        if owner[x]==v or owner[x]==y:break
                        seen[x]=tag
                        if isU[owner[x]] and found[owner[x]]!=tag:
                            count[j,i]+=1;found[owner[x]]=tag
                        x=pred[x]
    return count/(R*len(U))

if __name__=='__main__':
    main()
