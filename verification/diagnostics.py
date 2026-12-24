"""Aggregate archived grid results; no new dynamical or training samples."""
from pathlib import Path
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from summarize_scan import weights, NET, ALPHA, C, fname


def certificate(o, u, v):
    multi = np.bincount(o)[o]>1
    zero = multi & (np.bincount(v,minlength=len(o))==0)
    sources = [set() for _ in range(int(o.max())+1)]
    for a,b in zip(u,v):
        sources[o[b]].add(o[a])
    targets = {o[b] for a,b in zip(u,v) if zero[a] and multi[b] and sources[o[a]]-{o[a],o[b]}}
    return int(zero.sum()), targets


def ckm(data, cells):
    with np.load(data/'ckm.npz') as a:
        nz, y = certificate(a['o'],a['u'],a['v'])
        nr, rev = certificate(a['o'],a['v'],a['u'])
        n = int(a['n'])
    assert (nz,len(y),nr,len(rev),len(y&rev))==(167,120,76,72,42)
    paired, forward = {}, {}
    for j in [0,1,2,3,6]:
        with np.load(cells/fname('ckm',2,j)) as z:
            q, f = z['paired'][:,:,1,:], z['counts'][:,1]
            paired[j] = (q[:,:,2]-q[:,:,0]).mean(axis=0)
            forward[j] = f[:,:,0]/f[:,:,1]
    rows = []
    for left,right in [(2,3),(1,6)]:
        p = (paired[left]>0)&(paired[right]<0)
        f = ((forward[left]>forward[0])&(forward[right]<forward[0])).all(axis=0)
        for label, ix in [('sufficient',sorted(y)),('other',sorted(set(range(n))-y))]:
            rows.append(dict(alpha=.8,m=2,low=C[left],high=C[right],group=label,n=len(ix),
                             paired=p[ix].sum(),paired_and_both_forward=(p&f)[ix].sum()))
    return pd.DataFrame(rows)


def batches(cells):
    records = []
    for name in NET:
        for i,a in enumerate(ALPHA):
            for j,c in enumerate(C):
                with np.load(cells/fname(name,i,j)) as z:
                    f = z['counts'][0,1]
                    w = weights(f[:,0]/f[:,1],(len(f)+4)//5)
                    if j==0:
                        base = w
                        continue
                    diff = w-base
                    assert diff.max()>0
                    diff /= diff[diff>0].sum()
                    z0, thin, coupled, tf, uf = 100*z['paired'][:,:,1,:].transpose(2,0,1)
                    terms = dict(G=(coupled-thin)@diff,T=(tf-z0)@diff,L=(thin-tf)@diff,
                                 Tr=(thin-uf)@diff,Lr=(uf-z0)@diff)
                    for b in range(8):
                        records.append(dict(network=name,alpha=a,c=c,batch=b,
                                            **{k:v[b] for k,v in terms.items()}))
    return pd.DataFrame(records)


def precision(b):
    out = []
    for (n,a,c),d in b.groupby(['network','alpha','c']):
        assert sorted(d.batch)==list(range(8))
        arr = np.array([d[x]+s*d[y] for x,y in [('T','L'),('T','G'),('Tr','Lr'),('Tr','G')] for s in [1,-1]])
        mu = arr.mean(axis=1)
        h = t.ppf(.975,7)*arr.std(axis=1,ddof=1)/np.sqrt(8)
        out.append(dict(network=n,alpha=a,c=c,point=int(min(mu)>0),precision=int(min(mu-h)>0),
                        Tr=d.Tr.mean(),Lr=d.Lr.mean(),diff=mu[5],lo=mu[5]-h[5],hi=mu[5]+h[5]))
    return pd.DataFrame(out)


def aggregate():
    b = pd.read_csv(HERE/'gap_batches.csv')
    z = precision(b)
    scan = pd.read_csv(ROOT/'tables/scan.csv').query('m==2 and c>0')
    joined = z.merge(scan[['network','alpha','c','lead']],validate='one_to_one')
    assert len(joined)==96 and (joined.lead==joined.point).all()
    counts = z.groupby('network')[['point','precision']].sum().loc[['aarhus','eu','ckm','london']]
    np.testing.assert_array_equal(counts,[[23,23],[23,22],[9,8],[13,12]])
    print('Entrance contribution at m=2\n',counts)
    print(z.query("network=='ckm' and alpha==.8 and c==.25").to_string(index=False))
    c = pd.read_csv(HERE/'ckm_signs.csv')
    np.testing.assert_array_equal(c[['n','paired','paired_and_both_forward']],[[120,68,44],[126,20,8],[120,110,97],[126,49,29]])
    x = pd.read_csv(ROOT/'tables/magnitude_sums.csv')
    size = pd.read_csv(ROOT/'tables/screen.csv')[['dataset','wave','N']]
    for ref,target in [('primary',[72.74,62.52,45.30]),('second',[72.71,65.27,46.20])]:
        d = x[(x.ref==ref)&(x.group=='in')].merge(size,validate='many_to_one')
        assert len(d)==48
        k = (d.N+4)//5
        a = d.groupby('dataset')[['down0','mass']].mean()
        p = 100*np.array([a.down0.mean()/a.mass.mean(),(a.down0/a.mass).mean(),(d.down0@k)/(d.mass@k)])
        print(ref, 'normalized / dataset ratios / slots (%)',p)
        np.testing.assert_allclose(p,target,atol=.005,rtol=0)
    common = pd.read_csv(ROOT/'tables/defense_by_source.csv')
    all_sources = pd.concat([common,pd.read_csv(HERE/'additional_sources.csv')])
    contrasts = pd.read_csv(ROOT/'tables/contrasts.csv')
    assert len(contrasts)==24 and all_sources.dataset.nunique()==14
    for s in contrasts.itertuples():
        data = common if s.scope=='common12' else all_sources
        a = data[data.task==s.task].pivot(index='dataset',columns='method',values='benefit').sort_index()
        delta = (a.JACS-a[s.against]).dropna().values
        assert len(delta)==s.N
        bs = np.random.default_rng(1201).choice(delta,(10000,len(delta))).mean(1)
        np.testing.assert_allclose([delta.mean(),*np.quantile(bs,[.025,.975])],[s.diff,s.lo,s.hi],atol=1e-9)
        assert ((delta>1e-9).sum(),(abs(delta)<=1e-9).sum(),(delta< -1e-9).sum())==(s.wins,s.ties,s.losses)
    y = pd.read_csv(ROOT/'tables/two_site.csv')
    counts = y.assign(same=y.common_slots.eq(2)).groupby(['dataset','wave']).same.sum()
    assert counts.tolist()==[10,9,11,10,6]
    print('24 paired bootstrap comparisons and all five two-site counts matched.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--cells',type=Path)
    args = parser.parse_args()
    if args.cells:
        for actual,name in [(ckm(args.data,args.cells),'ckm_signs'),(batches(args.cells),'gap_batches')]:
            pd.testing.assert_frame_equal(actual,pd.read_csv(HERE/(name+'.csv')),check_dtype=False,atol=1e-9,rtol=1e-9)
        print('Both grid diagnostics reproduced from cells.')
    aggregate()
