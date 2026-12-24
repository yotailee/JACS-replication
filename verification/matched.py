"""Matched LT transfer baseline. Training is explicit, never invoked by check.py."""
import argparse
from pathlib import Path
import json
import hashlib
from types import SimpleNamespace
import numpy as np
import torch
from monstor_plus import Graph, MonstorPlus, train_step, threshold_histories, rollout

ROOT = Path(__file__).resolve().parent
DEPTHS = (4, 8, 12, 16)
COUPLINGS = (0., .5)
SPECS = json.loads((ROOT / 'training.json').read_text('utf8'))
FOLDS = [sorted(x['code'] for x in SPECS)[i::2] for i in range(2)]
CODES = dict(zip('bos candida ckm aarhus eu gallus hiv microbiome kapferer1 kapferer2 lazega london auger plasmodium rattus xenopus'.split(),
                 'BOS CAN CKM AAR EUAIR GAL HIV MBIO KTS KTS LAW LON PA PLA RAT XEN'.split()))


def arrays(path, digest=None):
    with np.load(path, allow_pickle=False) as z:
        vals = [z[k] for k in ('o', 'u', 'v', 'w', 'n')]
    if digest and hashlib.sha256(b''.join(a.tobytes() for a in vals)).hexdigest() != digest:
        raise ValueError(f'Input order mismatch for {path.name}')
    o, u, v, w, n = vals
    return o, u, v, w, int(n)


def normalized(arr, c):
    o, u, v, w, n = arr
    assert np.all(w > 0) and np.all(o[u] != o[v])
    if c:
        groups = [[] for _ in range(n)]
        for i, a in enumerate(o):
            groups[a].append(i)
        edges = [(x, y) for g in groups for x in g for y in g if x != y]
        if edges:
            a, b = np.asarray(edges, dtype=np.int64).T
            u, v, w = np.r_[u, a], np.r_[v, b], np.r_[w, np.full(len(a), c)]
    ix = np.lexsort((v, u))
    u, v, w = u[ix], v[ix], w[ix]
    d = np.bincount(v, weights=w, minlength=len(o))
    p = .8 * w / d[v]
    np.testing.assert_allclose(np.bincount(v, weights=p, minlength=len(o)), .8*(d > 0))
    return o, u, v, p, n


def graph(arr, c):
    o, u, v, p, n = normalized(arr, c)
    net = SimpleNamespace(src=u, dst=v, n=n, ncopy=len(o), physical_of_copy=o)
    w = p.astype('float32')
    return Graph(net, w), w


def stream(name, phase):
    tag = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
    return np.random.default_rng(np.random.SeedSequence([phase, tag]))


def cases(spec, root):
    arr = arrays(root / (spec['code']+'.npz'), spec['array_sha256'])
    gpair = [graph(arr, c) for c in COUPLINGS]
    rng, val = (stream(spec['name'], p) for p in (610207, 610211))
    tr, va = [], []
    n = arr[-1]
    for m in spec['budgets']:
        seeds = [rng.choice(n, m, replace=False) for _ in range(4)]
        for j, s in enumerate(seeds):
            g, w = gpair[j % 2]
            th = rng.random((48, g.net.ncopy))
            cp, pp = threshold_histories(g.ptr, g.children, w[g.order], g.net.physical_of_copy, s, th, n, 12)
            tr.append((g, cp, pp, w))
        s = val.choice(n, m, replace=False)
        th = val.random((48, len(arr[0])))
        for g, w in gpair:
            _, pp = threshold_histories(g.ptr, g.children, w[g.order], g.net.physical_of_copy, s, th, n, 32)
            va.append((g, s, w, pp[-1]))
    return tr, va


def fit(fold, root, dest):
    holdout = FOLDS[fold]
    torch.manual_seed(20251109 + fold)
    model = MonstorPlus()
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    training, validation, networks = [], [], []
    for spec in SPECS:
        if spec['code'] in holdout:
            continue
        tr, va = cases(spec, root)
        training.extend(tr)
        validation.extend(va)
        networks.append(spec['code'])
    assert len(training)==160 and len(validation)==80 and not set(networks).intersection(holdout)
    rng = np.random.default_rng(671211 + fold)
    times = np.arange(1, 13)
    priority = 1 / np.sqrt(times)
    trace = []
    for epoch in range(6):
        model.train()
        losses = [train_step(model, opt, *training[i], rng.choice(times, p=priority / priority.sum()))
                  for i in rng.permutation(len(training))]
        trace.append(float(np.mean(losses)))
        print(f'Fold {fold} epoch {epoch+1} loss {trace[-1]:.7f}', flush=True)
    errors = {depth: [] for depth in DEPTHS}
    for g, s, w, y in validation:
        _, predicted = next(rollout(model, g, s[None], w[None], DEPTHS))
        eligible = np.ones(g.net.n, dtype=bool)
        eligible[s] = False
        for depth in DEPTHS:
            errors[depth].append(np.mean((predicted[depth][0, eligible] - y[eligible])**2))
    mse = {depth: float(np.mean(e)) for depth, e in errors.items()}
    depth = min(DEPTHS, key=mse.get)
    assert np.isfinite(trace+list(mse.values())).all()
    path = dest / f'fold{fold}.npz'
    np.savez_compressed(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    meta = dict(holdout=holdout, training_networks=networks, depth=depth, validation_mse=mse,
                epoch_mean_loss=trace, epochs=6, training_cases=160, validation_cases=80,
                threshold_draws_per_case=48, training_seed=20251109+fold, order_seed=671211+fold,
                alpha=.8, c=COUPLINGS, torch=str(torch.__version__),
                parameters_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf8')
    print('Selected', depth, mse, flush=True)


def predict(key, data, checkpoints, seed):
    code = CODES[key]
    fold = 0 if code == 'HIV' else next(i for i in (0, 1) if code in FOLDS[i])
    path = checkpoints / f'fold{fold}.npz'
    meta = json.loads(path.with_suffix('.json').read_text('utf8'))
    assert code not in meta['training_networks'] and (code in meta['holdout'] or code=='HIV')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['parameters_sha256']
    net = MonstorPlus()
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    depth = meta['depth']
    arr = arrays(data / (key+'.npz'))
    n = arr[-1]
    graphs = [graph(arr, c) for c in COUPLINGS]
    rng = np.random.default_rng(seed)
    for m in [1, 2, 5]:
        queries = np.stack([rng.choice(n, m, replace=False) for _ in range(128)])
        for c, (g, w) in zip(COUPLINGS, graphs):
            total, den = np.zeros(n), np.zeros(n)
            weights = np.broadcast_to(w, (128, len(w))).copy()
            for ss, y in rollout(net, g, queries, weights, [depth], batch_size=4):
                a = y[depth]
                mask = np.ones(a.shape, bool)
                np.put_along_axis(mask, ss, False, axis=1)
                total += (a*mask).sum(0)
                den += mask.sum(0)
            assert den.min()>0 and np.isfinite(total).all() and np.all((total>=0)&(total<=den+1e-5))
            yield m, c, total/den


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, help='Directory of 16 archived training arrays')
    parser.add_argument('--data', type=Path, help='Directory of 16 exported test arrays')
    parser.add_argument('--models', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=list(CODES), help='Optional test scenarios')
    args = parser.parse_args()
    if bool(args.train)==bool(args.data):
        parser.error('Supply exactly one of --train or --data.')
    args.out.mkdir(parents=True, exist_ok=False)
    if args.train:
        torch.set_num_threads(1)
        for i in range(2):
            fit(i, args.train, args.out)
    else:
        import csv
        torch.set_num_threads(2)
        with (ROOT.parent/'tables/screen.csv').open(encoding='utf8') as f:
            specs = list(csv.DictReader(f))
        for key, row in zip(CODES, specs, strict=True):
            if args.only and key not in args.only:
                continue
            name = row['dataset']+row['wave']
            seed = int(hashlib.sha256(name.encode()).hexdigest()[:7], 16)+202
            scores = {f'm{m}_c{c}': p for m,c,p in predict(key,args.data,args.models,seed)}
            np.savez_compressed(args.out/(key+'.npz'), **scores)
            print(key, seed, flush=True)

