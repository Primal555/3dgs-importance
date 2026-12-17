"""共享的两轮发送端分配器。所有点都保留查询资格，只有已发送点能提供信息。"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .context_keep import blocks
from .data import to_features
from .pointnet_context import gather
from .sibling_geometry import BLOCK
from .value_budget import Auction


def mlp(inp, width, out):
    return nn.Sequential(nn.Linear(inp, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, out))


@dataclass
class Layout:
    q: torch.Tensor
    region: torch.Tensor
    global_mean: torch.Tensor
    control: torch.Tensor


@dataclass
class Sender:
    points: torch.Tensor
    xyz: torch.Tensor
    valid: torch.Tensor
    moments: torch.Tensor
    adjacent: torch.Tensor

    def condition(self, q, budget, db):
        # 第一轮提供完整空间信息，第二轮只把实际候选前缀当作可用信息。
        if q is None:
            q = self.valid.long()
            first = 1.
        else:
            first = 0.
        if q.shape != self.valid.shape or q[~self.valid].any() or q.min() < 0 or q.max() > 3:
            raise ValueError('无效的候选档位表')
        freq = torch.stack([(q >= k).sum(1) for k in (1, 2, 3)], 1)/self.valid.sum(1, keepdim=True)
        reg = torch.cat((self.moments, freq), 1)
        context = torch.cat((reg, reg[self.adjacent].mean(1)), 1)
        return Layout(q, context, reg.mean(0), torch.tensor([budget, (db-10.)/10., first]))

    def batch(self, layout, rows, device):
        return (self.points[rows].to(device).float(), self.xyz[rows].to(device), self.valid[rows].to(device),
                layout.q[rows].to(device), layout.region[rows].to(device), layout.global_mean.to(device),
                layout.control.to(device))


@torch.no_grad()
def prepare_sender(scene, attr, batch):
    device = attr.attr_mean.device
    attr.set_scene_geometry(scene.geom)
    valid = blocks(torch.ones(len(scene.raw), dtype=torch.bool))
    span = scene.geom.span.float().cpu()
    xyz = torch.as_tensor(scene.grid, dtype=torch.float32)/65535.*(span/span.max())
    xyz = F.pad(xyz, (0, 0, 0, valid.numel()-len(xyz))).view(-1, BLOCK, 3)
    points, moments = [], []
    for i in range(0, len(valid), batch):
        active = valid[i:i+batch].to(device)
        f, _ = to_features(scene.raw[i*BLOCK:(i+batch)*BLOCK].to(device), scene.geom, attr)
        f = F.pad(f, (0, 0, 0, active.numel()-len(f))).reshape(-1, BLOCK, 59)
        latent = attr.semantic.encode(f, active)
        x = torch.cat((f.clamp(-10, 10), latent), -1).masked_fill(~active[..., None], 0.)
        points.append(x.half().cpu())
        moments.append((x.sum(1)/active.sum(1, keepdim=True)).cpu())
    centroid = (xyz.sum(1)/valid.sum(1, keepdim=True)).to(device)
    neighbors = []
    for i in range(0, len(valid), 512):
        d = torch.cdist(centroid[i:i+512], centroid, compute_mode='donot_use_mm_for_euclid_dist')
        d[torch.arange(len(d)), i+torch.arange(len(d))] = torch.inf
        neighbors.append(d.topk(min(6, max(1, len(valid)-1)), largest=False).indices.cpu())
    result = Sender(torch.cat(points), xyz, valid, torch.cat(moments), torch.cat(neighbors))
    if not torch.isfinite(result.points).all():
        raise ValueError('发送端输入超出缓存精度')
    return result


@torch.no_grad()
def edges(x, xyz, valid, q):
    # 删除后重新查找最近的有效供方。反向候选仍覆盖 q0，供重入价值判断。
    dist = torch.cdist(xyz, xyz, compute_mode='donot_use_mm_for_euclid_dist')
    self_edge = torch.eye(dist.size(1), dtype=torch.bool, device=x.device)[None]
    dist.masked_fill_(self_edge | ~valid[:, None, :], torch.inf)
    full, all_ids = dist.topk(15, largest=False)
    gap, ids = dist.masked_fill(q[:, None, :] == 0, torch.inf).topk(15, largest=False)
    scale = full[..., :1].nan_to_num(posinf=1.).clamp_min(1.e-6)
    live = valid[..., None] & gap.isfinite()
    offsets = (gather(xyz, ids)-xyz[:, :, None])/scale[..., None]
    match = []
    for part in x[..., 59:].split((40, 16, 72), -1):
        unit = F.normalize(part, dim=-1, eps=1.e-6)
        match.append((gather(unit, ids)*unit[:, :, None]).sum(-1))
    donor = gather(q, ids)
    rel = torch.stack((torch.log1p(gap.nan_to_num(posinf=0.)/scale), *match, donor/3.), -1)
    info = torch.cat((offsets.asinh(), rel), -1).masked_fill(~live[..., None], 0.)
    potential = (q > 0)[..., None].float()/(1+full/scale)
    readers = x.new_zeros((*q.shape, 3))
    for k in (1, 2, 3):
        weight = potential*(q == k)[..., None]
        readers[..., k-1].scatter_add_(1, all_ids.flatten(1), weight.flatten(1))
    # 三组相似度、尺度和方向、可达的前缀、反向需求及自身相对冗余。
    count = live.sum(2, keepdim=True).clamp_min(1)
    avg = info.sum(2)/count
    attrs = x[..., 3:14]
    difference = (gather(attrs, ids)-attrs[:, :, None]).abs()*live[..., None]
    summary = torch.cat((avg, difference.sum(2)/count, readers.log1p(),
                         scale.log(), live.float().mean(2, keepdim=True)), -1)
    return ids, live, info, q > 0, summary


class Neighborhood(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.qk = nn.Linear(256, 128)
        self.value = nn.Linear(256, 128)
        self.geometry = nn.Linear(8, 4)
        self.mix = nn.Linear(256, 256)
        self.ffn = nn.Sequential(nn.LayerNorm(256), mlp(256, 512, 256))

    def forward(self, h, graph):
        ids, live, info, active, _ = graph
        x = self.norm(h)
        query, key = self.qk(x).chunk(2, -1)
        dot = (query[:, :, None]*gather(key, ids)).unflatten(-1, (4, 16)).sum(-1)/4
        score = (dot+self.geometry(info)).float().masked_fill(~live[..., None], -1.e9)
        weight = score.softmax(2)*live[..., None]
        values = self.value(x).unflatten(-1, (4, 32))
        received = (weight[..., None]*gather(values, ids)).sum(2).flatten(2)
        outgoing = weight[..., None]*(values*active[..., None, None])[:, :, None]
        supplied = torch.zeros_like(received).scatter_add_(
            1, ids.flatten(1)[..., None].expand(-1, -1, 128), outgoing.flatten(3).flatten(1, 2))
        h = h+self.mix(torch.cat((received, supplied.asinh()), -1))
        return h+self.ffn(h)


class ValueAllocator(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.Sequential(nn.LayerNorm(128), mlp(128, 128, 128))
        self.attr = mlp(59, 64, 64)
        self.relation = mlp(24, 64, 64)
        self.film = mlp(3, 64, 512)
        self.local = nn.ModuleList([Neighborhood(), Neighborhood()])
        self.regional = mlp(380, 256, 256)
        self.scene = mlp(190, 128, 128)
        self.fusion = mlp(256+256+128, 512, 256)
        self.mse = mlp(256, 128, 3)
        self.structure = mlp(256, 128, 3)
        self.photo = mlp(256, 128, 1)

    def forward(self, x, xyz, valid, q, region, summary, control):
        graph = edges(x, xyz, valid, q)
        y = x[..., 59:]
        h = torch.cat((y+self.semantic(y), self.attr(x[..., :59]), self.relation(graph[-1])), -1)
        scale, bias = self.film(control.reshape(-1, 1, 3)).chunk(2, -1)
        h = h*(1+.2*scale.tanh())+bias
        for layer in self.local:
            h = layer(h, graph)
        region = self.regional(region)[:, None].expand(-1, h.shape[1], -1)
        scene = self.scene(summary.reshape(-1, 1, 190)).expand(*h.shape[:2], -1)
        h = h+self.fusion(torch.cat((h, region, scene), -1))
        return torch.cat((self.mse(h), self.structure(h), self.photo(h)), -1).masked_fill(~valid[..., None], 0.)


# 单位为各失真分量乘以场景点数。用固定尺度保留跨块、跨档的相对价值。
SCALES = (.002,)*3 + (.03,)*3 + (.002,)


def components(encoded):
    return encoded.float().clamp(-10., 10.).sinh()*encoded.new_tensor(SCALES)


def gains(parts, weight=1/3):
    return parts[..., :3]+weight*parts[..., 3:6]+parts[..., 6:7]


@torch.no_grad()
def predict(net, data, layout, batch):
    device = next(net.parameters()).device
    return torch.cat([net(*data.batch(layout, slice(i, i+batch), device))
                      for i in range(0, len(data.valid), batch)])


@torch.no_grad()
def allocate(net, data, ref, budget, batch):
    cap = math.floor(ref*budget)
    device = next(net.parameters()).device
    valid = data.valid.to(device)
    first = data.condition(None, budget, 10.)
    v1 = gains(components(predict(net, data, first, batch)))
    proposed, info = Auction(v1, valid).solve(cap)
    second = data.condition(proposed, budget, 10.)
    v2 = gains(components(predict(net, data, second, batch)))
    final, stats = Auction(v2, valid).solve(cap)
    stats.update(first=info, changed=int((proposed != final).sum()),
                 reopened=int(((proposed == 0) & (final > 0)).sum()),
                 closed=int(((proposed > 0) & (final == 0)).sum()))
    return proposed, final, stats, v2.cpu()
