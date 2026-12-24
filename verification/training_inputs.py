"""Rebuild ordered training graphs. No training or propagation is performed."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'preprocessing'))
from data import get_tables, records, rows

SOURCES = dict(zip('RAT PLA PA XEN EUAIR LON CAN BOS GAL MBIO CKM LAW AAR KTS'.split(),
                   'rattus plasmodium auger xenopus eu london candida bos gallus microbiome ckm lazega aarhus kapferer'.split()))


def load_archive(path):
    with ZipFile(path) as z:
        members = [m for m in z.infolist() if '__MACOSX' not in m.filename and
                   not Path(m.filename).name.startswith('.') and
                   (m.filename.endswith('.edges') or m.filename.endswith('_nodes.txt') or
                    Path(m.filename).name=='nodes.txt')]
        if any(m.file_size>16000000 for m in members) or len(members)>4:
            raise ValueError('Expected a single small network archive')
        return {m.filename:z.read(m) for m in members}


def build(spec,tables):
    edge, = [content for name,content in tables.items() if name.endswith('.edges')]
    nodes = [content for name,content in tables.items() if name.endswith('_nodes.txt') or Path(name).name=='nodes.txt']
    ids = sorted(int(a[0]) for a in rows(nodes[0])) if nodes else list(range(1,spec['N']+1))
    ni = {u:i for i,u in enumerate(ids)}
    assert len(ni)==spec['N']
    states = set()
    arcs = {}
    for fields in rows(edge):
        layer, x, y = map(int,fields[:3])
        w = float(fields[3]) if len(fields)>3 else 1.
        if w==0:
            continue
        if not np.isfinite(w) or w<0:
            raise ValueError('Unexpected edge weight')
        a,b = (ni[x],layer),(ni[y],layer)
        states.update([a,b])
        if x==y:
            continue
        if arcs.setdefault((a,b),w)!=w:
            raise ValueError('Conflicting repeated edge')
        if not spec['directed']:
            arcs[b,a] = w
    order = sorted(states)
    index = {s:i for i,s in enumerate(order)}
    edges = sorted((index[b],index[a],w) for (a,b),w in arcs.items())
    return dict(o=np.array([i for i,_ in order],dtype='<i4'),
                u=np.array([j for i,j,w in edges],dtype='<i4'),
                v=np.array([i for i,j,w in edges],dtype='<i4'),
                w=np.array([w for i,j,w in edges],dtype='<f8'),n=np.array(len(ni),dtype='<i4'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'data/sources')
    p.add_argument('--extra',type=Path,required=True,help='Directory of ARA.zip, CEL.zip and any original archive overrides')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    inputs = {s['source_id']:s for s in records('identification.csv')}
    args.out.mkdir(parents=True,exist_ok=False)
    for spec in json.loads((HERE/'training.json').read_text('utf8')):
        code = spec['code']
        path = args.extra/(code+'.zip')
        if path.exists() or code not in SOURCES:
            tables = load_archive(path)
        else:
            tables = get_tables(inputs[SOURCES[code]],args.raw,False)
        arr = build(spec,tables)
        sha = hashlib.sha256(b''.join(arr[k].tobytes() for k in ('o','u','v','w','n'))).hexdigest()
        if sha!=spec['array_sha256']:
            raise ValueError(f'{code}: graph differs from training archive. Check source version.')
        np.savez_compressed(args.out/(code+'.npz'),**arr)
        print(code,'verified')


if __name__=='__main__':
    main()

