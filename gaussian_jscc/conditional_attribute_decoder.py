"""接收端逐点条件化语义解码。直解权重、传输适配和覆盖补偿分别管理。"""
from copy import deepcopy
import math

import torch
from torch import nn

from .pointnet_context import gather


VERSION = 'g2_conditional_delivery_v1'
CONTEXT_WIDTH = 8  # 三档邻居占比、有效比例、平均间距、间距离散度、块占用率、噪声标准差


def receiver_context(q, graph, variance, block_size):
    """只读收包可见量。无效槽的位置、原始点数和删除前的坐标都不可用。"""
    valid = graph.valid
    gap = graph.position[..., -1]
    weights = valid.to(gap.dtype) / valid.sum(-1, keepdim=True).clamp_min(1)
    adjacent = gather(q, graph.ids)
    shares = [(weights * (adjacent == level)).sum(-1) for level in (1, 2, 3)]
    mean = (gap * weights).sum(-1)
    spread = ((gap - mean[..., None]).square() * weights).sum(-1).sqrt()
    fill = (q > 0).sum(-1, keepdim=True).to(gap.dtype) / block_size
    noise = gap.new_full(q.shape, math.sqrt(variance))
    cues = torch.stack((*shares, valid.sum(-1) / max(1, graph.valid.shape[-1]),
                        mean, spread, fill.expand_as(mean), noise), -1)
    return cues.masked_fill((q == 0)[..., None], 0.), weights


def zero_output(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class RateBranch(nn.Module):
    """先调节进入邻域聚合的特征，再调节传播回逐点的特征和属性读出。"""

    def __init__(self, base, levels):
        super().__init__()
        hidden = base.input.out_features
        width = base.input.in_features
        self.levels = levels
        self.context = nn.Sequential(nn.Linear(width + CONTEXT_WIDTH, 64), nn.GELU(),
                                     nn.Linear(64, 64), nn.GELU())
        self.condition = nn.ParameterList(nn.Parameter(torch.empty(64)) for _ in range(levels))
        for p in self.condition:
            nn.init.normal_(p, std=.1)
        self.modulate = zero_output(nn.Linear(64, 3 * hidden))
        outputs = sum(head.out_features for head in base.heads.values())
        self.readout = nn.ModuleList(zero_output(nn.Linear(hidden, outputs)) for _ in range(levels))

    def select(self, tier):
        # 单档步中未选中的参数保留 None 梯度，避免 Adam 动量在其他档位继续推进。
        for level, (vector, head) in enumerate(zip(self.condition, self.readout), 1):
            enabled = tier == 'mixed' or level == min(tier, self.levels)
            vector.requires_grad_(enabled)
            head.requires_grad_(enabled)

    def forward(self, base, latent, active, xyz, q, context):
        tier = q.clamp_max(self.levels)
        embedding = torch.stack(list(self.condition))[(tier - 1).clamp_min(0)]
        clean = latent.masked_fill(~active[..., None], 0.)
        code = self.context(torch.cat((clean, context), -1)) + embedding
        before, gain, bias = self.modulate(code).chunk(3, -1)
        h = base.input(clean)
        if base.cfg.decoder_geometry == 'xyz':
            position = xyz.detach().to(clean).masked_fill(~active[..., None], 0.)
            h = h + base.xyz_embedding(position * 2 - 1)
        h = base.spatial_context(h + before, xyz, active)
        h = base.norm(h * (1 + gain) + bias)
        raw = torch.cat([head(h) for head in base.heads.values()], -1)
        for level, head in enumerate(self.readout, 1):
            raw = raw + head(h) * (tier == level)[..., None]
        return raw.masked_fill(~active[..., None], 0.)


class CoverageDecoder(nn.Module):
    """用收到的局部形状及覆盖信息预测不透明度和三个尺度的变化。"""

    def __init__(self, geometry_width):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(geometry_width + 4 + 4 + CONTEXT_WIDTH + 1, 96), nn.GELU(),
            nn.Linear(96, 64), nn.GELU(), zero_output(nn.Linear(64, 4)))

    def forward(self, prediction, geometry, q, graph, context, weights):
        own = prediction[..., 3:7]
        adjacent = (gather(own, graph.ids) * weights[..., None]).sum(-2)
        features = torch.cat((geometry, own, adjacent - own, context, q[..., None] / 3.), -1)
        # 只用收到的块占用率。收包时短尾块与稀疏块遵循同一规则。
        room = (1 - context[..., 6:7]).clamp_min(0.)
        delta = (self.network(features) * room).masked_fill((q == 0)[..., None], 0.)
        return torch.cat((prediction[..., :3], own + delta, prediction[..., 7:]), -1)


class ConditionalDecoder(nn.Module):
    def __init__(self, semantic, *, separate_geometry_tiers=False):
        super().__init__()
        decoder = semantic.semantic_decoder
        self.branches = nn.ModuleDict({
            name: RateBranch(branch, 2 if name == 'geometry' else 3)
            for name, branch in decoder.branches.items()})
        self.geometry = slice(*decoder.slices['geometry'])
        self.coverage = CoverageDecoder(decoder.branches['geometry'].input.in_features)
        if separate_geometry_tiers:
            # 全部原始参数初始化后才复制，保持两组的起点和随机序列逐项一致。
            geometry = self.branches['geometry']
            geometry.condition.append(deepcopy(geometry.condition[1]))
            geometry.readout.append(deepcopy(geometry.readout[1]))
            geometry.levels = 3

    def select(self, layout):
        self.branches.requires_grad_(True)
        for branch in self.branches.values():
            branch.select(layout)
        self.coverage.requires_grad_(layout == 'mixed')

    def forward(self, semantic, latent, q, xyz, graph, variance, *, separate=False):
        context, weights = receiver_context(q, graph, variance, semantic.cfg.block_size)
        components = semantic.semantic_decoder(
            latent, q > 0, xyz, adaptation=(self.branches, q, context))
        base = torch.cat((xyz, components), -1)
        geometry = latent[..., self.geometry]
        if separate:
            compensated = self.coverage(base.detach(), geometry.detach(), q, graph, context, weights)
            return base, compensated
        return self.coverage(base, geometry, q, graph, context, weights)
