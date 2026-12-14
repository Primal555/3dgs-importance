"""Additional learned JSCC symbols for absolute subcenters, conditioned on a coarse reception."""
from dataclasses import dataclass

import torch
from torch import nn

from .center_jscc import IqCurve
from .center_link import noise


PREFIXES = (3, 6, 9)


@dataclass
class Reception:
    coarse: torch.Tensor
    tree: torch.Tensor
    direct: torch.Tensor
    span: torch.Tensor
    power: float


@dataclass
class Estimate:
    center: torch.Tensor
    sigma: torch.Tensor
    peak: torch.Tensor


class Refinement(nn.Module):
    """The sender never sees the noisy center. The receiver searches near its own coarse estimate."""
    def __init__(self, joint=False, intervals=8192):
        super().__init__()
        self.curve = IqCurve((3, 3, 3), intervals)
        self.precision = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        self.joint = joint
        self.dense_grid = False
        if joint:
            # Equivariant allocation. One power constraint for the entire triple, per prefix.
            self.allocator = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 3))
            nn.init.zeros_(self.allocator[-1].weight)
            nn.init.zeros_(self.allocator[-1].bias)

    def amplitude(self, span, power):
        if not self.joint:
            return span.new_ones(3, 3)
        scale = span.log()
        features = torch.stack((scale-scale.mean(), scale-scale.max(),
                                span.new_full((3,), power)), -1)
        return (3*self.allocator(features).softmax(0)).sqrt()

    def encode(self, centers, table, span, power):
        iq = self.curve.encode(centers, table)
        return iq * self.amplitude(span, power).repeat_interleave(6, -1)

    def decode(self, observed, table, rx):
        if observed.ndim != 3 or observed.shape[:2] != rx.coarse.shape or observed.shape[-1] not in (6,12,18):
            raise ValueError('expected a complete three-axis prefix')
        if rx.power == 0.:
            return Estimate(rx.coarse, torch.zeros_like(rx.coarse), torch.ones_like(rx.coarse))
        # The likelihood uses the received span and pilot. No source knots, offsets or indices on the wire.
        # 先固定旧网格的两个端点，只在相邻候选之间增加积分采样。
        factor = 4 if self.dense_grid else 1
        base = 4*(len(table)-1)
        n = base*factor
        center = (rx.coarse.clamp(0., 1.)*base).round().long()*factor
        radius = 64*factor
        indices = center[..., None]+torch.arange(-radius, radius+1, device=table.device)
        grid = indices.clamp(0, n).float()/n
        width = observed.shape[-1]
        power = rx.power
        matched = observed*self.amplitude(rx.span, power).repeat_interleave(6, -1)[:, :width]
        # Evaluate the same neural encoder on a finer local grid, including segment interiors.
        code = self.curve.encode(torch.linspace(0., 1., n+1, device=table.device), table)
        local = code[:, :width][indices.clamp(0, n)]
        scores = (local*matched[..., None, :]).sum(-1)*(2./power)
        features = torch.stack((torch.log1p(4096*(rx.direct-rx.tree).abs()),
                                torch.full_like(rx.coarse, power), torch.full_like(rx.coarse, width/18)), -1)
        precision = self.precision(features).squeeze(-1).clamp(-8., 8.).exp()
        penalty = .5*((grid-rx.coarse[..., None])*4096).square()*precision[..., None]
        mass = (scores-penalty).masked_fill((indices < 0) | (indices > n), -torch.inf).softmax(-1)
        mean = (mass*grid).sum(-1)
        variance = (mass*(grid-mean[..., None]).square()).sum(-1)
        return Estimate(mean, variance.clamp_min(1.e-20).sqrt(), mass.amax(-1))


def channel(model, centers, span, db, seed, k, table):
    if k not in PREFIXES:
        raise ValueError('unsupported enhancement length')
    clean = model.encode(centers, table, span, 0. if db is None else 10.**(-db/10.))
    # Simulate the longest independent draw so all comparisons use exactly the same prefix.
    observed = clean[..., :2*k] + noise(clean, seed+12, db)[..., :2*k]
    return observed.contiguous().view(-1, 2)


def edges(centers, span, mode='full'):
    """All other children of the same page and up to four spatial neighbors outside it."""
    if mode not in ('full', 'tree', 'cross'):
        raise ValueError('unknown edge mask')
    rows = torch.arange(len(centers), device=centers.device)
    children = rows[:, None] ^ rows.new_tensor([1, 2, 3])
    internal = (children < len(rows)) & (mode != 'cross')
    if mode == 'tree' or len(rows) <= 4:
        return children.clamp_max(len(rows)-1), internal
    pos = centers*span
    parts = []
    for start in range(0, len(rows), 256):
        subset = rows[start:start+256]
        distances = torch.cdist(pos[subset], pos, compute_mode='donot_use_mm_for_euclid_dist')
        distances.masked_fill_(subset[:, None]//4 == rows//4, torch.inf)
        parts.append(distances.topk(4, largest=False))
    external = torch.cat([item.indices for item in parts])
    mask = torch.cat([item.values.isfinite() for item in parts])
    return torch.cat((children.clamp_max(len(rows)-1), external), 1), torch.cat((internal, mask), 1)


class Neighborhood(nn.Module):
    """Gated messages from received centers. A zero output leaves the local estimate intact."""
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
                                     nn.Linear(32, 2))
        nn.init.zeros_(self.message[-1].weight)
        nn.init.zeros_(self.message[-1].bias)

    def forward(self, estimate, rx, k, mode='full'):
        x = estimate.center
        if rx.power == 0. or mode == 'off':
            return x
        ids, valid = edges(x, rx.span, mode)
        rows = torch.arange(len(x), device=x.device)[:, None]
        features = torch.stack((
            ((rx.coarse-x)*4096).asinh(), ((rx.tree-x)*4096).asinh(),
            ((rx.direct-x)*4096).asinh(), torch.log1p(estimate.sigma*32768), estimate.peak,
            (rx.span/rx.span.norm()).expand_as(x), torch.full_like(x, rx.power),
            torch.full_like(x, k/9)), -1)
        delta = (x[ids]-x[:, None])*rx.span
        dist = delta.norm(dim=-1, keepdim=True).clamp_min(1.e-8)
        relation = torch.stack((delta/dist, torch.log1p(dist*4096/rx.span.norm()).expand_as(delta),
                                ((rows//2 == ids//2)[..., None]).expand_as(delta),
                                ((rows//4 == ids//4)[..., None]).expand_as(delta)), -1)
        local = features[:, None].expand(-1, ids.shape[1], -1, -1)
        move, gate = self.message(torch.cat((local, features[ids], relation), -1)).unbind(-1)
        weights = gate.sigmoid()*valid[..., None]
        residual = (move*weights).sum(1)/(1.+weights.sum(1))
        return x + residual*(estimate.sigma + 1./32768.)
