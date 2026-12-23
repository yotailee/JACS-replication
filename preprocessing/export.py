"""Export reproducible layer-state arrays. No propagation or training is run."""
import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from data import ROOT, get_tables, records
from network import build, graph_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT / 'data' / 'sources',
                        help='Directory containing external provider ZIPs (one file per source)')
    parser.add_argument('--out', type=Path, default=ROOT / 'data',
                        help='Destination for numeric .npz files')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--all', action='store_true', help='Prepare all 16 Table 1 scenarios')
    mode.add_argument('--bundled', action='store_true', help='Only use the ten included networks')
    parser.add_argument('--fetch', action='store_true',
                        help='Retrieve missing external files from pinned CoMuNeLab revisions')
    parser.add_argument('--force', action='store_true', help='Replace existing generated NPZ files')
    args = parser.parse_args()
    specs = records('identification.csv')
    if args.bundled:
        specs = [r for r in specs if r['bundle']]
    elif not args.all:
        specs = [r for r in specs if r['core'] == '1']
    expected = {r['scenario']: r for r in records('state_graphs.csv')}
    if not specs:
        raise ValueError('No matching networks')
    args.out.mkdir(exist_ok=True, parents=True)
    cached = {}
    for row in specs:
        name, sid = row['key'], row['source_id']
        if sid not in cached:
            cached[sid] = get_tables(row, args.raw, args.fetch)
        graph = build(row, cached[sid])
        ref = expected[name]
        if graph_digest(graph) != ref['array_sha256']:
            raise ValueError(f'{name}: ordered array mismatch')
        target = args.out / (name + '.npz')
        if target.exists() and not args.force:
            with np.load(target, allow_pickle=False) as old:
                if set(old.files) != set(graph) or graph_digest(old) != ref['array_sha256']:
                    raise FileExistsError(f'{target} differs. Choose another output folder or use --force.')
        else:
            with tempfile.NamedTemporaryFile(dir=args.out, suffix='.npz', delete=False) as f:
                np.savez_compressed(f, **graph)
            os.replace(f.name, target)
        print(f"{name}: {int(graph['n'])} nodes, {len(graph['o'])} states, {len(graph['u'])} arcs. Verified.")
    print(f'{len(specs)} input graphs verified.')


if __name__ == '__main__':
    main()
