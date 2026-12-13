"""仅对自身没有升档的点，按属性选择是否采纳邻居带来的新修正。"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .pointnet_context import gather
from .semantic_attribute_codec import PRIVATE_ONLY, SPLIT128_LAYOUTS


GROUPS = tuple(SPLIT128_LAYOUTS[PRIVATE_ONLY].values())


class Arrival(NamedTuple):
    previous: torch.Tensor
    candidate: torch.Tensor
    eligible: torch.Tensor
    evidence: torch.Tensor


def arrival(previous, base, event, level):
    candidate, tiers, donors, graph, sigma = event
    edges = graph.valid & (donors == level)
    eligible = (tiers > 0) & (tiers < level) & edges.any(-1)
    n = edges.sum(-1)
    distance = graph.position[..., -1]
    near = distance.masked_fill(~edges, torch.inf).amin(-1).masked_fill(n == 0, 0.)
    # 只利用已收的共同基础层衡量相似性，不引用源属性或下一档信息。
    evidence = [tiers / 3., near, n / graph.valid.sum(-1).clamp_min(1), near.new_full(n.shape, sigma)]
    for start, end in GROUPS:
        x = F.normalize(base[..., start:end], dim=-1, eps=1e-8)
        agreement = (x[:, :, None] * gather(x, graph.ids)).sum(-1)
        evidence.append((agreement * edges).sum(-1) / n.clamp_min(1))
    return Arrival(previous, candidate, eligible, torch.stack(evidence, -1))


class PrefixGate(nn.Module):
    """三组独立的插值系数。门关闭时逐项保留到达前的结果。"""
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList()
        for start, end in GROUPS:
            head = nn.Sequential(nn.Linear(2*(end-start)+8, 32), nn.SiLU(),
                                 nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
            nn.init.zeros_(head[-1].weight)
            nn.init.constant_(head[-1].bias, -1.)
            self.heads.append(head)

    def forward(self, item):
        parts, weights = [], []
        for index, ((start, end), head) in enumerate(zip(GROUPS, self.heads)):
            old = item.previous[..., start:end]
            delta = item.candidate[..., start:end] - old
            x = torch.cat((F.normalize(old, dim=-1, eps=1e-8),
                           F.normalize(delta, dim=-1, eps=1e-8),
                           old.norm(dim=-1, keepdim=True).log1p(),
                           delta.norm(dim=-1, keepdim=True).log1p(),
                           F.cosine_similarity(old, delta, dim=-1).unsqueeze(-1),
                           item.evidence[..., :4], item.evidence[..., 4+index:5+index]), -1)
            weight = (head(x).sigmoid() * 1.04 - .02).clamp(0, 1)
            parts.append(old + weight * delta)
            weights.append(weight)
        result = torch.where(item.eligible[..., None], torch.cat(parts, -1), item.previous)
        return result, torch.cat(weights, -1)


def apply_prefixes(trace, gates, *, train_level=None, stats=None):
    """同一接收码包得到始终沿用旧修正、逐档门控两条路径。"""
    base = retained = gated = trace[0][0]
    for level, event in enumerate(trace[1:], 2):
        candidate, tiers = event[:2]
        own = (tiers == level)[..., None]
        retained = torch.where(own, candidate, retained)
        item = arrival(torch.where(own, candidate, gated), base, event, level)
        if train_level == level:
            return item
        gated, weights = gates[str(level)](item)
        if stats is not None:
            for tier in range(1, level):
                subset = item.eligible & (tiers == tier)
                stats[f'q{level}_to_q{tier}'] = gate_stats(weights, subset)
    if train_level is not None:
        raise ValueError('训练批次没有目标增强层')
    return retained, gated


def gate_stats(weights, mask):
    w = weights.detach()[mask]
    return torch.cat((mask.sum().reshape(1), w.double().sum(0), (w <= .05).sum(0), (w >= .95).sum(0)))
