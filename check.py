"""Rebuild the aggregate checks using released tables only, without simulation."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT / 'tables' / (name + '.csv'))


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-9)


def check_grid():
    keys = ['network', 'alpha', 'c', 'm']
    batches = read('grid_batches')
    scan = read('scan').set_index(keys).sort_index()
    assert len(scan) == 336 and scan.index.is_unique
    assert batches.groupby(keys).size().eq(8).all()
    batches = batches.assign(net=batches.coupled-batches.zero, G=batches.coupled-batches.thin,
                             T=batches.zero-batches.target_first, L=batches.target_first-batches.thin,
                             Tr=batches.upstream_first-batches.thin, Lr=batches.zero-batches.upstream_first)
    grouped = batches.groupby(keys)
    for key in ['net','G','T','L','Tr','Lr']:
        same(grouped[key].mean().reindex(scan.index), scan[key])
    halfwidth = t.ppf(.975, 7) * grouped.net.std(ddof=1).reindex(scan.index) / np.sqrt(8)
    same(scan.net - halfwidth, scan.net_lo)
    same(scan.net + halfwidth, scan.net_hi)
    fw = read('grid_forward')
    base = fw[fw.c == 0].drop(columns='c')
    fw = fw.merge(base, on=['network','alpha','m'], suffixes=('', '_base'), validate='many_to_one')
    fw = fw.set_index(keys).reindex(scan.index)
    delta1, delta2 = fw.risk_1-fw.risk_1_base, fw.risk_2-fw.risk_2_base
    same((delta1+delta2)/2, scan.forward_delta)
    seeds = read('seeds')
    assert seeds[seeds.type=='threshold'].draws.sum() == 22020096
    print('CKM (alpha = 0.8, two seeds), changes in percentage points')
    print(scan.loc['ckm', .8, :, 2][['net','net_lo','net_hi','net_in','net_out']].round(6).to_string())


def check_rankings():
    table = read('coupled_detail')
    valid = table.groupby(['model','method'])[['rho','tau_b']].count()
    for (model, method), x in valid.iterrows():
        assert x.eq(43 if method == 'SIS-Hit' else 48).all()
    assert table.groupby(['model','method']).J20_pct.count().eq(48).all()
    runs = read('coupled_runs')
    print('Separate runs for methods repeated in Table S11')
    print(runs[runs.method.isin(['DeepIS','JACS'])].groupby(['model','method','run'])[
        ['rho','tau_b','J20_pct','MAE_pp']].mean().round(5).to_string())
    x = read('dataset_means')
    same(x[x.model == 'LT'].joint1.mean(), 15.2394048851)
    timing = read('elapsed')
    print('Dataset-weighted LT MAEs in pp', timing.groupby('dataset')[['J_err','MC_err']].mean().mean().to_dict())
    print('Median elapsed-time ratio', timing.groupby(['dataset','wave']).ratio.median().median())
    assert read('screen_margins').groupby('margin_pp').all_pairs.sum().tolist() == [6672,7369,7566]


def check_magnitude():
    a = read('magnitude_sums')
    cols = list(a.columns[5:])
    names = ['ref','group']
    tab = read('magnitude')
    for level, fields in [('overall',[]), ('dataset',['dataset']), ('budget',['m'])]:
        idx = names+fields
        # Each dataset contributes one mean. Average waves before removing the budget index.
        x = a.groupby(names+['dataset','m'])[cols].mean().reset_index()
        x = x.groupby(idx)[cols].mean()
        y = tab[tab.level==level].set_index(idx).reindex(x.index)
        same(x.mass,y.mass)
        same(x[cols[1:]].div(x.mass,axis=0)*100,y[cols[1:]])
    z = tab[(tab.level=='overall')&(tab.ref=='primary')&(tab.group=='in')].iloc[0]
    print('Entering slots with declines, in percent',z[['down0','down5','down10','down20']].to_dict())
    same(z.down0,72.74338981351842)


def check_protection():
    y = read('two_site')
    f = read('two_site_stability')
    assert (y.common_slots==2).sum() == f.matching_runs.sum() == 46
    assert len(y)==60 and f.same_mode.sum()==5
    assert f.within_pairs.sum()==330 and f.same0_pairs.sum()==245 and f.samec_pairs.sum()==288
    g = y.groupby('dataset')[['net','direct']].mean().mean()
    print('Two-site gains in pp', g.net, g.direct, g.net-g.direct)
    same(g.net, .025904257865826102)
    x = read('defense_by_source')
    print('Common-source deployment means', x.groupby(['task','method'])[['benefit','rank']].mean().round(4).to_string())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    for row in (ROOT/'SHA256SUMS.txt').read_text('utf8').splitlines():
        digest, name = row.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    check_grid()
    check_rankings()
    check_magnitude()
    check_protection()
    from verification.diagnostics import aggregate
    from verification.metrics import KEY, METRICS, protocols, wins
    aggregate()
    ref = pd.read_csv(ROOT/'verification/monstor_metrics.csv')
    assert len(ref)==96 and not ref.duplicated(KEY+['c']).any()
    z = pd.read_csv(ROOT/'verification/zero_detail.csv')
    for c,df in [(0,z),(.5,read('coupled_detail')),(.5,read('coupled_runs'))]:
        a = df[df.method=='MONSTOR+'].set_index(KEY,verify_integrity=True).sort_index()
        b = ref[ref.c==c].set_index(KEY,verify_integrity=True).sort_index()
        assert a.index.equals(b.index) and len(a)==48
        same(a[METRICS],b[METRICS])
    print('MONSTOR+ by coupling',ref.groupby('c')[['rho','tau_b','J20_pct','MAE_pp']].mean())
    print('Zero-coupling wins',wins(z).sum().to_dict())
    for label, table in protocols(read('coupled_runs')):
        print('Coupled wins',label,table.sum().to_dict())
    print('All aggregate checks passed.')

