"""按块给定保留点数，学习 q0 与 q1 的选择。网络输入全部来自发送端。"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attribute_neighborhood import neighborhood
from .data import to_features
from .pointnet_context import gather
from .sibling_geometry import BLOCK


def blocks(x):
    return F.pad(x, (0, -len(x) % BLOCK)).reshape(-1, BLOCK)


def original_order(scene, mask):
    q = torch.empty(len(scene.raw), dtype=torch.long)
    q[scene.order] = mask.flatten()[:len(q)].long().cpu()
    return q


def select(scores, valid, quota):
    """稳定排序保证并列、尾块和零配额时的点数都准确。"""
    order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(order.size(1), device=order.device)
                                             .expand_as(order))
    return valid & (ranks < quota[:, None])


@dataclass
class Inputs:
    points: torch.Tensor
    valid: torch.Tensor
    quota: torch.Tensor
    ids: torch.Tensor
    edges: torch.Tensor

    def batch(self, rows, device):
        return Inputs(self.points[rows].to(device).float(), self.valid[rows].to(device),
                      self.quota[rows].to(device), self.ids[rows].to(device).long(),
                      self.edges[rows].to(device).float())


@torch.no_grad()
def prepare(scene, attr, quota, batch):
    """全点 latent 仅用于打分。真正交付时用保留集合再次编码。"""
    device = attr.attr_mean.device
    attr.set_scene_geometry(scene.geom)
    valid = blocks(torch.ones(len(scene.raw), dtype=torch.bool))
    if quota.shape != valid.shape[:1] or (quota < 0).any() or (quota > valid.sum(1)).any():
        raise ValueError('块配额超出实际点数')
    points, ids, edges = [], [], []
    for start in range(0, len(valid), batch):
        sl = slice(start*BLOCK, (start+batch)*BLOCK)
        live = valid[start:start+batch].to(device)
        f, _ = to_features(scene.raw[sl].to(device), scene.geom, attr)
        f = F.pad(f, (0, 0, 0, -len(f) % BLOCK)).reshape(len(live), BLOCK, 59)
        y = attr.semantic.encode(f, live)
        xyz = f[..., :3].mul(65535).round()/65535
        graph = neighborhood(attr.neighbor, xyz, live)
        edge = graph.valid.float() / (1 + graph.position[..., -1])
        feat = torch.cat((f.clamp(-10, 10), F.layer_norm(y, (128,))), -1)
        points.append(feat.masked_fill(~live[..., None], 0).half().cpu())
        ids.append(graph.ids.to(torch.int16).cpu())
        edges.append(edge.half().cpu())
    return Inputs(torch.cat(points), valid, quota, torch.cat(ids), torch.cat(edges))


class ContextKeep(nn.Module):
    """先估计自身价值，再考虑附近有多少候选被保留、能提供什么信息。"""
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(59+128, 64), nn.SiLU(), nn.Linear(64, 24), nn.SiLU())
        self.own = nn.Linear(24, 1)
        self.context = nn.Sequential(nn.Linear(3*24+3, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, data):
        h = self.embed(data.points)
        first = self.own(h).squeeze(-1)
        offered = select(first.detach(), data.valid, data.quota)
        weights = data.edges * gather(offered, data.ids)
        mass = weights.sum(2, keepdim=True)
        pooled = (gather(h, data.ids) * weights[..., None]).sum(2) / mass.clamp_min(1e-6)
        available = data.edges.sum(2, keepdim=True)
        budget = data.quota / data.valid.sum(1).clamp_min(1)
        features = torch.cat((h, pooled, (h-pooled).abs(), available.log1p(),
                              mass/available.clamp_min(1e-6), budget[:, None, None].expand_as(mass)), -1)
        return first, first + self.context(features).squeeze(-1)


@torch.no_grad()
def scores(net, data, batch):
    device = next(net.parameters()).device
    values = torch.cat([net(data.batch(slice(i, i+batch), device))[1].cpu()
                        for i in range(0, len(data.valid), batch)])
    if not torch.isfinite(values).all():
        raise FloatingPointError('选点分数异常')
    return values


def partition(valid, folds, rng):
    """一轮内每个真实点恰好关闭一次。相机不可见和被采到分别统计。"""
    order = torch.rand(valid.shape, generator=rng).masked_fill(~valid, 2.).argsort(1)
    return (order.argsort(1) % folds).masked_fill(~valid, -1)


def challenge(values, active, valid, rows, rng):
    """在每个选中块内调换一对点。半数探索全块，半数检查决策边缘。"""
    keep = active[rows]
    out = valid[rows] & ~keep
    if not (keep.any(1) & out.any(1)).all() or len(rows.unique()) != len(rows):
        raise ValueError('每个候选块需有 q0 和 q1，且只交换一次')
    left = values[rows].masked_fill(~keep, torch.inf).argsort(1)
    right = values[rows].masked_fill(~out, -torch.inf).argsort(1, descending=True)

    def pick(order, count):
        limit = count.clone()
        limit[::2] = limit[::2].clamp_max(8)
        rank = (torch.rand(len(rows), generator=rng)*limit).long()
        return order[torch.arange(len(rows)), rank]
    a, b = pick(left, keep.sum(1)), pick(right, out.sum(1))
    alternative = active.clone()
    alternative[rows, a] = False
    alternative[rows, b] = True
    if not torch.equal(alternative.sum(1), active.sum(1)) or (alternative & ~valid).any():
        raise ValueError('换点破坏了块配额或选中了填充位置')
    return alternative, a, b


def rank_loss(diff, advantage):
    """正值表示保留左侧点更好。按可靠程度加权，限制少数极大误差的影响。"""
    size = advantage.abs()
    scale = size.sum() / (size > 0).sum().clamp_min(1)
    weight = (size/scale.clamp_min(1e-20)).clamp_max(4.).sqrt()
    return (weight * F.softplus(-advantage.sign()*diff)).sum() / weight.sum().clamp_min(1.)


def survey_loss(outputs, utility, valid):
    # 随机配对只在真实点之间进行。辅助排序让第一轮候选也能收到梯度。
    pairing = torch.rand_like(utility).masked_fill(~valid, 2.).argsort(1)
    other = pairing.gather(1, (torch.arange(valid.size(1), device=valid.device)[None]+1)
                           % valid.sum(1, keepdim=True).clamp_min(1))
    def gap(x):
        return x.gather(1, pairing)-x.gather(1, other)
    label = gap(utility).masked_fill(~valid.gather(1, pairing), 0.)
    first, final = outputs
    return rank_loss(gap(final), label) + .25*rank_loss(gap(first), label)
