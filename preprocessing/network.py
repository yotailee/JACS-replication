"""Construct the uncoupled state graph used as input to the JACS LT sampler."""
import hashlib
import math
import numpy as np

from data import id_key, ids, rows


def build(spec, tables):
    stem = spec['file'].removesuffix('_multiplex.edges')
    layer_ids = set(ids(tables[stem + '_layers.txt']))
    chosen = set(spec['layers'].split(','))
    if not chosen <= layer_ids:
        raise ValueError('Layer selection does not match network')
    raw = list(rows(tables[spec['file']]))
    if spec['source_id'] == 'auger':
        # The provider omits the author key. Every ID from 1 to 514 is observed.
        endpoints = {i for parts in raw for i in parts[1:3]}
        if endpoints != set(map(str, range(1, 515))):
            raise ValueError('Unexpected anonymous endpoint range')
        nodes = sorted(endpoints, key=id_key)
    else:
        nodes = ids(tables[stem + '_nodes.txt'])
    index = {node: i for i, node in enumerate(nodes)}
    directed = bool(int(spec['directed']))
    arcs = {}
    states = set()
    for layer, a, b, w in raw:
        value = float(w)
        if a not in index or b not in index or layer not in layer_ids:
            raise ValueError('Unknown endpoint or layer')
        if layer not in chosen or a == b:
            continue
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid intralayer weight')
        i, j = (index[a], layer), (index[b], layer)
        states.update((i, j))
        for pair in ([(i, j)] if directed else [(i, j), (j, i)]):
            if arcs.setdefault(pair, value) != value:
                raise ValueError('Conflicting weight for a repeated edge')
    active = {i for i, _ in states}
    # Match the historical ordering, including lexicographic layer IDs.
    states.update((i, '') for i in range(len(nodes)) if i not in active)
    ordered = sorted(states)
    address = {s: i for i, s in enumerate(ordered)}
    edges = sorted((address[x], address[y], w) for (x, y), w in arcs.items())
    expected = (int(spec['n']), int(spec['active']), int(spec['edges']) * (1 if directed else 2))
    actual = (len(nodes), len(active), len(edges))
    if expected != actual:
        raise ValueError(f"{spec['key']}: expected nodes, active nodes and arcs {expected}, got {actual}")
    return dict(o=np.array([i for i, _ in ordered], dtype='<i8'),
                u=np.array([i for i, j, w in edges], dtype='<i8'),
                v=np.array([j for i, j, w in edges], dtype='<i8'),
                w=np.array([w for i, j, w in edges], dtype='<f8'),
                n=np.array(len(nodes), dtype='<i4'))


def graph_digest(graph):
    """Digest typed, ordered arrays instead of a platform-dependent ZIP stream."""
    digest = hashlib.sha256()
    for key in ('o', 'u', 'v', 'w', 'n'):
        a = graph[key]
        digest.update(f'{key}:{a.dtype.str}:{a.shape}\n'.encode('ascii'))
        digest.update(a.tobytes(order='C'))
    return digest.hexdigest()
