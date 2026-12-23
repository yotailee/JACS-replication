"""Validate the ten additional Table S18 input sources without saving individual records."""
import argparse
import hashlib
from array import array
from collections import deque
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from data import ROOT, records

DAY = 86400
WINDOW = 14 * DAY


def read_csv(z, name):
    with z.open(name) as f:
        df = pd.read_csv(f, skipinitialspace=True)
    df.columns = df.columns.str.strip('# ')
    return df


def temporal(sid, files, specs):
    """Count each eligible event separately. Windows are half-open and in UTC."""
    if sid == 'Copenhagen':
        parts = []
        for file in files:
            with ZipFile(file) as z:
                nodes = read_csv(z, 'nodes.csv')
                index = dict(zip(nodes['index'], nodes['id']))
                df = read_csv(z, 'edges.csv')
                if 'duration' in df:
                    df = df[df.duration > 0]
                x = pd.DataFrame(dict(u=df.source.map(index), v=df.target.map(index), t=df.timestamp))
                parts.append(x[(x.u >= 0) & (x.v >= 0)])
        events = pd.concat(parts)
    elif sid == 'BaboonOBS':
        df = pd.read_csv(files[0], sep='\t').dropna(subset=['Actor', 'Recipient'])
        df = df[df.Category.isin(['Affiliative', 'Agonistic'])]
        excluded = ['SELF', 'EXTERNE']
        stamp = pd.to_datetime(df.DateTime, format='%d/%m/%Y %H:%M', utc=True)
        events = pd.DataFrame(dict(u=df.Actor.str.strip(), v=df.Recipient.str.strip(),
                                   t=(stamp - pd.Timestamp(0, tz='UTC')) // pd.Timedelta(seconds=1)))
        events = events[~events.u.isin(excluded) & ~events.v.isin(excluded)]
    else:
        events = pd.concat(pd.read_csv(p, sep=r'\s+', names=['u', 'v', 't']) for p in files)
        events = events[(events.u > 0) & (events.v > 0)]
    events = events[events.u != events.v]
    for spec in specs:
        start = 0 if sid == 'Copenhagen' else int(pd.Timestamp(spec['window'][:10], tz='UTC').timestamp())
        x = events[(events.t >= start) & (events.t < start + 2 * WINDOW)]
        train = int((x.t < start + WINDOW).sum())
        yield len(set(x.u) | set(x.v)), [train, len(x) - train]


def static(sid, file, specs):
    with ZipFile(file) as z:
        n = len(read_csv(z, 'nodes.csv'))
        df = read_csv(z, 'edges.csv')
    layers = [g for _, g in df.groupby('layer', sort=True)] if 'layer' in df else [df]
    pairs = [{(a, b) for a, b in zip(g.source, g.target) if a != b} for g in layers]
    for spec in specs:
        chosen = [1] if sid == 'power' else list(map(int, spec['layers'].split(',')))
        sizes = []
        for ix in chosen:
            edges = pairs[ix-1]
            if spec['direction'] == 'undirected':
                edges = {(min(a, b), max(a, b)) for a, b in edges}
            sizes.append(len(edges))
        yield n, sizes


def twitter(file):
    """Repeat the fixed subgraph selection only. Do not output individual IDs."""
    vertices, row, col = array('i'), array('i'), array('i')
    with file.open('rb') as stream:
        for line in stream:
            if not line.strip():
                continue
            v, *adj = (int(float(token)) for token in line.split())
            vertices.append(v)
            row.extend([v] * len(adj))
            col.extend(adj)
    a, b = np.asarray(row), np.asarray(col)
    ids = np.unique(np.concatenate([a, b, vertices]))
    g = csr_matrix((np.ones(len(a), np.bool_), (np.searchsorted(ids, a), np.searchsorted(ids, b))),
                   shape=(len(ids), len(ids)))
    g = g.maximum(g.T)
    g.setdiag(0)
    g.eliminate_zeros()
    _, cc = connected_components(g, directed=False)
    giant = np.flatnonzero(cc == np.bincount(cc).argmax())
    if (len(ids), g.nnz // 2, len(giant)) != (901949, 913468, 532325):
        raise ValueError('Unexpected Twitter source graph')
    used = set()
    for seed in (101, 202, 303):
        rng = np.random.default_rng(seed)
        start = int(rng.choice(giant))
        while start in used:
            start = int(rng.choice(giant))
        chosen, queue = {start}, deque([start])
        while queue and len(chosen) < 512:
            v = queue.popleft()
            for u in rng.permutation(g.indices[g.indptr[v]:g.indptr[v+1]]):
                if u in used or u in chosen:
                    continue
                chosen.add(int(u))
                queue.append(int(u))
                if len(chosen) == 512:
                    break
        used.update(chosen)
        ix = np.asarray(sorted(chosen))
        yield len(ix), [g[ix][:, ix].nnz // 2]


def main():
    ids = {r['source_id'] for r in records('identification.csv')}
    catalog = [r for r in records('dataset_catalog.csv') if r['source_id'] not in ids]
    available = sorted({r['source_id'] for r in catalog})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='*', help='Default is all. Options: ' + ', '.join(available))
    parser.add_argument('--raw', type=Path, default=ROOT / 'data' / 'defense')
    args = parser.parse_args()
    for sid in args.sources or available:
        if sid not in available:
            parser.error('Choose one of ' + ', '.join(available))
        specs = [r for r in catalog if r['source_id'] == sid]
        files = []
        for row in records('checksums.csv'):
            if row['source_id'] != sid:
                continue
            path = args.raw / row['file']
            if not path.is_file():
                raise FileNotFoundError(f"Expected {path} from {row['provider_url']}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f'File differs from the recorded input: {path}')
            files.append(path)
        if sid == 'twitter':
            results = twitter(files[0])
        elif specs[0]['weight'] == 'one per event':
            results = temporal(sid, files, specs)
        else:
            results = static(sid, files[0], specs)
        for spec, (n, counts) in zip(specs, results, strict=True):
            if (n, counts) != (int(spec['nodes']), list(map(int, spec['edges_or_events'].split('+')))):
                raise ValueError(f"{spec['scenario']}: unexpected counts {n}, {counts}")
            print(spec['scenario'], n, counts, 'verified')


if __name__ == '__main__':
    main()
