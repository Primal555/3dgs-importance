"""收发前在原始块内换档。两组模型共享候选、输入和训练试次，只改变监督统计范围。"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .pair_frame import source_order
from .pointnet_context import gather
from .sibling_geometry import BLOCK

FAMILIES = ((1, 2), (2, 3), (1, 3))
HEADS = ('edited', 'block')


@dataclass
class Swap:
    new: torch.Tensor
    active: torch.Tensor
    features: torch.Tensor


def verify(before, after):
    if (before.shape != after.shape or before.ndim != 2 or before.shape[1] != BLOCK
            or not torch.equal(before > 0, after > 0)
            or any(not torch.equal((before == q).sum(1), (after == q).sum(1)) for q in range(4))):
        raise ValueError('换档必须锁定 q0 点序和各原始块的四档点数')


def group_ids(first, second):
    """两个收包的点序可能不同。分别追溯原始 Morton 行，区分换档点与其余同块点。"""
    verify(first, second)
    edited = first != second
    touched = edited.any(1)
    labels = torch.arange(len(first))[:, None]*2 + (~edited).long()
    labels[~touched] = -1
    ids = [source_order(q.flatten().numpy())[0] for q in (first, second)]
    return torch.cat([labels.flatten()[order] for order in ids])


def labels(delta):
    if delta.ndim != 2 or delta.shape[1] % 2 or not delta.isfinite().all():
        raise ValueError('每个原始块的两类配对导数必须齐全')
    # 梯度指向 新布局减原布局，转为正值代表改善。
    changed, rest = -delta[:, ::2], -delta[:, 1::2]
    return torch.stack((changed, changed+rest), -1)


def edge_choices(priority, q, pair, seed, limit=12):
    """只在旧分数边界附近提出同数交换。两个候选方向均可保留原布局。"""
    low, high = pair
    rng = torch.Generator().manual_seed(seed)
    n = ((q == low).sum(1).minimum((q == high).sum(1))).clamp_max(limit)
    gate = torch.arange(limit)[None] < n[:, None]

    def choose(values, keep):
        order = values.masked_fill(~keep, -torch.inf).argsort(1, descending=True)
        pool = order[:, :2*limit]
        valid = keep.gather(1, pool)
        rand = torch.rand(pool.shape, generator=rng).masked_fill(~valid, -1.)
        return pool.gather(1, rand.argsort(1, descending=True)[:, :limit])

    a, b = choose(priority, q == low), choose(-priority, q == high)
    result = q.clone()
    rows = torch.arange(len(q))[:, None].expand_as(gate)
    result[rows[gate], a[gate]] = high
    result[rows[gate], b[gate]] = low
    verify(q, result)
    return result, a, b, gate


def descriptors(data, q, score, sl):
    """仅使用发送前的信息，按邻居档位汇总可用内容、相似性及反向读取机会。"""
    x = data.points[sl].float()
    idx, weights = data.ids[sl].long(), data.edges[sl].float()
    live = q[sl] > 0
    neighbor = gather(q[sl], idx)
    y = F.normalize(x[:, :, 59:], dim=2)
    cos = (y[:, :, None, :]*gather(y, idx)).sum(-1)
    columns = [score[sl], x[..., 3], x[..., 4:7].mean(-1), x[..., 4:7].std(-1),
               x[..., 11:14].norm(dim=-1), x[..., 14:59].norm(dim=-1)]
    mass = (weights*(neighbor > 0)).sum(2).clamp_min(1.e-6)
    for k in (1, 2, 3):
        offered = weights*(neighbor == k)
        read = weights*((q[sl] == k) & live)[..., None]/mass[..., None]
        read = read*(neighbor > 0)
        reach = torch.zeros_like(mass).scatter_add_(1, idx.flatten(1), read.flatten(1))
        columns.extend((offered.sum(2)/mass, (offered*cos).sum(2)/mass, reach.log1p()))
    return torch.stack(columns, 2)


def proposals(data, q, score, seed):
    """每块至多三个交换方案。特征被整理为两方候选的对称输入。"""
    alternatives = [edge_choices(score, q, pair, seed+i) for i, pair in enumerate(FAMILIES)]
    batches = [[] for _ in alternatives]
    for start in range(0, len(q), 48):
        sl = slice(start, start+48)
        features = descriptors(data, q, score, sl)
        counts = torch.stack([(q[sl] == k).sum(1) for k in range(4)], 1)/data.valid[sl].sum(1, keepdim=True)
        for i, (_, a, b, gate) in enumerate(alternatives):
            mask = gate[sl, :, None]
            n = mask.sum(1).clamp_min(1)
            def pooled(ids):
                pts = gather(features, ids[sl])
                return (pts*mask).sum(1)/n
            family = features.new_zeros((len(n), 3))
            family[:, i] = 1
            shared = torch.cat((counts, family, n/12.), 1)
            batches[i].append(torch.stack([torch.cat((pooled(ids), shared), 1) for ids in (a, b)], 1))
    return [Swap(new, gate.any(1), torch.cat(buf)) for (new, _, _, gate), buf in zip(alternatives, batches)]


class PairRank(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 16),
                                   nn.SiLU(), nn.Linear(16, 1, bias=False))
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))

    def forward(self, pair):
        value = self.model(((pair-self.center)/self.scale).clamp(-5, 5))
        return value[:, 0, 0]-value[:, 1, 0]


def train_heads(x, y, seed, epochs=20):
    if (y.shape != (len(x), 2) or x.ndim != 3 or x.shape[1] != 2 or
            not x.isfinite().all() or not y.isfinite().all() or not len(x)):
        raise ValueError('换档输入或监督异常')
    # 两种监督共用样本、归一化尺度、初始化与批次顺序。只剔除两边都不可见的样本。
    live = torch.where((y != 0).any(1))[0]
    if not len(live):
        raise ValueError('训练视角下未能观察到换档造成的差异')
    scale = y[live].abs().quantile(.8).clamp_min(1.e-20)
    fitted = {}
    for j, name in enumerate(HEADS):
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        net = PairRank(x.shape[-1])
        net.center.copy_(x.mean((0, 1)))
        net.scale.copy_(x.std((0, 1)).clamp_min(.001))
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        target = torch.tanh(y[:, j]/scale).float()
        for _ in range(epochs):
            for batch in live[torch.randperm(len(live), generator=rng)].split(512):
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(net(x[batch]), target[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        fitted[name] = net.state_dict()
    return fitted


@torch.no_grad()
def choose(q, options, state):
    net = PairRank(options[0].features.shape[-1])
    net.load_state_dict(state)
    scores = torch.stack([net(opt.features).masked_fill(~opt.active, -torch.inf) for opt in options], 1)
    values, action = scores.max(1)
    result = q.clone()
    for i, opt in enumerate(options):
        take = (action == i) & (values > 0)
        result[take] = opt.new[take]
    verify(q, result)
    return result
