"""Weighted multiplex adaptation of the MONSTOR+ LT branch (Ko et al., 2025)."""

import numpy as np
import torch
from numba import njit
from scipy.sparse import csr_matrix
from torch import nn
from torch.nn import functional as F


@njit
def threshold_histories(ptr, children, weights, phys, seeds, thresholds, n, steps):
    """Empirical cumulative replica and physical-OR probabilities at each step."""
    replicas = len(phys)
    copy_hits = np.zeros((steps + 1, replicas), np.float32)
    node_hits = np.zeros((steps + 1, n), np.float32)
    for threshold in thresholds:
        activation = np.full(replicas, steps + 1, np.int32)
        first = np.full(n, steps + 1, np.int32)
        pressure = np.zeros(replicas)
        queue = np.empty(replicas, np.int32)
        for v in seeds:
            first[v] = 0
        tail = 0
        for j in range(replicas):
            if first[phys[j]] == 0:
                activation[j] = 0
                queue[tail] = j
                tail += 1
        head = 0
        while head < tail:
            u = queue[head]
            head += 1
            t = activation[u] + 1
            if t > steps:
                break
            for k in range(ptr[u], ptr[u + 1]):
                v = children[k]
                if activation[v] <= steps:
                    continue
                pressure[v] += weights[k]
                if pressure[v] >= threshold[v]:
                    activation[v] = t
                    first[phys[v]] = min(first[phys[v]], t)
                    queue[tail] = v
                    tail += 1
        for j in range(replicas):
            if activation[j] <= steps:
                copy_hits[activation[j], j] += 1
        for v in range(n):
            if first[v] <= steps:
                node_hits[first[v], v] += 1
    return (np.cumsum(copy_hits, axis=0) / len(thresholds),
            np.cumsum(node_hits, axis=0) / len(thresholds))


def cycle_features(net, weights):
    adj = csr_matrix((weights.astype('float32'), (net.dst, net.src)),
                     shape=(net.ncopy, net.ncopy))
    cycles = np.zeros((net.ncopy, 10), dtype=np.float32)
    for start in range(0, net.ncopy, 192):
        ids = np.arange(start, min(start + 192, net.ncopy))
        block = adj[:, ids].toarray()
        for j in range(10):
            block = adj @ block
            cycles[ids, j] = block[ids, np.arange(len(ids))]
    return cycles


class Graph:
    def __init__(self, net, weights):
        self.net = net
        self.src = torch.as_tensor(net.src, dtype=torch.long)
        self.dst = torch.as_tensor(net.dst, dtype=torch.long)
        self.phys = torch.as_tensor(net.physical_of_copy, dtype=torch.long)
        self.deg = torch.bincount(self.dst, minlength=net.ncopy).clamp(min=1)
        self.cycles = torch.from_numpy(cycle_features(net, weights))
        self.order = np.argsort(net.src, kind='stable')
        self.ptr = np.r_[0, np.cumsum(np.bincount(net.src, minlength=net.ncopy))]
        self.children = net.dst[self.order]

    def incoming_sum(self, x):
        return x.new_zeros(x.size(0), self.net.ncopy, *x.shape[2:]).index_add(1, self.dst, x)

    def to_physical(self, x, reduce):
        shape = (x.size(0), self.net.n, *x.shape[2:])
        if reduce == 'sum':
            return x.new_zeros(shape).index_add(1, self.phys, x)
        index = self.phys.view(1, -1, *([1] * (x.ndim - 2))).expand_as(x)
        return x.new_zeros(shape).scatter_reduce(1, index, x, 'amax')


class Pool(nn.Module):
    def __init__(self, features, out):
        super().__init__()
        self.project = nn.Linear(features, 4 * features)
        self.mix = nn.Linear(5 * features, out)

    def forward(self, g, x, w):
        z = self.project(x).index_select(1, g.src) * w.unsqueeze(-1)
        total, avg, peak, second = z.chunk(4, dim=-1)
        d = g.deg[None, :, None]
        total = g.incoming_sum(total)
        avg = g.incoming_sum(avg) / d
        index = g.dst[None, :, None].expand_as(peak)
        peak = x.new_zeros(x.shape).scatter_reduce(1, index, peak, 'amax', include_self=False)
        var = (g.incoming_sum(second.square()) / d -
               (g.incoming_sum(second) / d).square()).clamp_min(0)
        std = (var + 1e-12).sqrt() - 1e-6
        return F.relu(self.mix(torch.cat((x, total, avg, peak, std), dim=-1)))


class MonstorPlus(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.layers = nn.ModuleList((Pool(14, hidden), Pool(hidden, hidden), Pool(hidden, 1)))
        self.readout = nn.Linear(hidden + 2, 1)
        nn.init.constant_(self.layers[-1].mix.bias, .08)

    def forward(self, g, history, current_physical, weights):
        # Three recent probability increments, one cumulative probability, ten cycle features.
        current = history[:, :, -1]
        x = torch.cat((history.diff(dim=-1), current.unsqueeze(-1),
                       g.cycles.expand(len(history), -1, -1)), dim=-1)
        latent = self.layers[1](g, self.layers[0](g, x, weights), weights)
        delta = self.layers[2](g, latent, weights).squeeze(-1)
        support = g.incoming_sum((current[:, g.src] > 0).float() * (weights > 0)) > 0
        predicted = (current + delta * support).clamp(0, 1)
        lower = torch.maximum(g.to_physical(predicted, 'amax'), current_physical)
        upper = torch.maximum(g.to_physical(predicted, 'sum').clamp(max=1), lower)
        readout = torch.cat((g.to_physical(latent, 'amax'), lower.unsqueeze(-1),
                             current_physical.unsqueeze(-1)), dim=-1)
        increment = (upper - lower) * self.readout(readout).squeeze(-1).sigmoid()
        return predicted, lower + increment


def train_step(model, opt, g, copies, physical, w, t):
    window = np.maximum(np.arange(t - 4, t), 0)
    hist = torch.from_numpy(copies[window].T[None]).float()
    prev = torch.from_numpy(physical[t - 1:t]).float()
    w = torch.from_numpy(w[None])
    opt.zero_grad(set_to_none=True)
    replica, node = model(g, hist, prev, w)
    # Weight by newly activated and at-risk nodes so isolates and seeds do not dominate.
    losses = []
    for estimate, target, previous in [(replica, copies[t:t+1], hist[:, :, -1]),
                                       (node, physical[t:t+1], prev)]:
        y = torch.from_numpy(target).float()
        importance = ((previous < 1).float() + 4 * (y > previous).float())
        losses.append(((estimate - y).square() * importance).sum() / importance.sum().clamp_min(1))
    loss = sum(losses)
    loss.backward()
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def rollout(model, g, seeds, weights, depths, batch_size=4):
    model.eval()
    for start in range(0, len(seeds), batch_size):
        current_seeds = seeds[start:start + batch_size]
        count = len(current_seeds)
        current = torch.zeros((count, g.net.n))
        current.scatter_(1, torch.from_numpy(current_seeds), 1.0)
        hist = current[:, g.phys, None].repeat(1, 1, 4)
        w = torch.from_numpy(weights[start:start + count])
        values = {}
        for step in range(1, max(depths) + 1):
            next_copy, current = model(g, hist, current, w)
            hist = torch.cat((hist[:, :, 1:], next_copy.unsqueeze(-1)), dim=-1)
            if step in depths:
                values[step] = current.numpy()
        yield current_seeds, values

