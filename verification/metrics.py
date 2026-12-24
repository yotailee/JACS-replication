"""Score saved predictions and count strict wins without generating cascades."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
KEY = ['dataset', 'scene', 'model', 'm']
CUTS = (10, 20, 30, 40)
WIN = ['rho', 'tau_b']+[f'top{q}' for q in CUTS]
METRICS = WIN+[f'J{q}_pct' for q in CUTS]+['MAE_pp']


def score(a, b):
    a, b = np.round(a, 12), np.round(b, 12)
    ranks = pd.DataFrame(dict(pred=a, ref=b)).rank()
    p = dict(rho=ranks.corr().iloc[0, 1], tau_b=kendalltau(a, b).statistic,
             MAE_pp=100*np.mean(abs(a-b)))
    for q in CUTS:
        k = int(np.ceil(len(a)*q/100))
        def top(x):
            z = np.partition(x, -k)[-k]
            return (x>z)+(x==z)*((k-(x>z).sum())/(x==z).sum())
        shared = np.minimum(top(a), top(b)).sum()
        p[f'top{q}'] = shared/k
        p[f'J{q}_pct'] = 100*shared/(2*k-shared)
    return p


def wins(df):
    out = []
    for key, g in df[~df.method.isin(['JACS-1hop', 'Capped sum'])].groupby(KEY):
        a = g.set_index('method', verify_integrity=True)[WIN]
        out.append(dict(zip(KEY, key), **(a.loc['JACS']-a.drop(index='JACS').max()>1e-12)))
    return pd.DataFrame(out).groupby('model')[WIN].sum()


def protocols(df):
    for run in (1, 2):
        yield str(run), wins(df[~df.method.isin(['JACS','DeepIS']) | (df.run==run)])
    yield 'Mean', wins(df.groupby(KEY+['method'], as_index=False)[METRICS].mean())


def evaluate(predictions, references):
    specs = pd.read_csv(ROOT/'tables/screen.csv')
    keys = pd.read_csv(ROOT/'datasets/identification.csv').key
    rows = []
    for key, row in zip(keys, specs.itertuples(), strict=True):
        with np.load(predictions/(key+'.npz')) as pred, np.load(references/(key+'.npz')) as ref:
            for m in (1, 2, 5):
                for c in (0., .5):
                    label = f'm{m}_c{c}'
                    assert pred[label].shape==ref[label].shape==(row.N,)
                    rows.append(dict(dataset=row.dataset, scene=row.wave, model='LT', m=m, c=c,
                                     method='MONSTOR+', **score(pred[label], ref[label])))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path)
    p.add_argument('--references', type=Path)
    a = p.parse_args()
    if a.predictions or a.references:
        if not (a.predictions and a.references):
            p.error('Provide both folders')
        d = evaluate(a.predictions, a.references)
        ref = pd.read_csv(ROOT/'verification/monstor_metrics.csv')
        np.testing.assert_allclose(d[METRICS], ref[METRICS], atol=1e-7)
        print('All 96 configuration scores matched.')
    print('Zero coupling', wins(pd.read_csv(ROOT/'verification/zero_detail.csv')))
    for label, result in protocols(pd.read_csv(ROOT/'tables/coupled_runs.csv')):
        print(label, result, result.sum().to_dict())
