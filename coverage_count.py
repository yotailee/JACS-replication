"""Count Theorem 2 witnesses in an indexed graph. No dynamics are sampled."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse
import json
import numpy as np


def count(o, u, v, w):
    """One row per observed state in o. Arc endpoints in u, v are state indices."""
    indegree = np.zeros(len(o), dtype=int)
    inputs = defaultdict(set)
    outgoing = defaultdict(set)
    for source, dest, weight in zip(u,v,w):
        if weight <= 0 or o[source] == o[dest]:
            continue
        indegree[dest] += 1
        inputs[o[dest]].add((source,dest))
        outgoing[source].add(dest)
    copies = Counter(o)
    candidates = {i for i,p in enumerate(o) if copies[p]>1 and indegree[i]==0}
    relays, states, triples, targets = set(), set(), set(), set()
    paths = 0
    for x in candidates:
        for y in outgoing[x]:
            for a,z in inputs[o[x]]:
                triple = (o[a],o[x],o[y])
                if x==z or len(set(triple))<3:
                    continue
                paths += 1
                triples.add(triple)
                targets.add(o[y])
                states.add(x)
                relays.add(o[x])
    return dict(physical_nodes=len(copies),candidates=len(candidates),relay_states=len(states),
                relays=len(relays),state_paths=paths,physical_triples=len(triples),targets=len(targets),
                guaranteed=sum(copies[y]>1 for y in targets))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('graph',type=Path)
    args=parser.parse_args()
    with np.load(args.graph,allow_pickle=False) as g:
        result=count(g['o'],g['u'],g['v'],g['w'])
    print(json.dumps(result,indent=2))

