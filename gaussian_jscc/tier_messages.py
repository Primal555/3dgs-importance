"""按实际到达的基础段和增强段分别聚合。所有状态均为原信道的逐档输出。"""
import math

import torch
from torch import nn

from .pointnet_context import gather
from .semantic_attribute_codec import PRIVATE_ONLY, SPLIT128_LAYOUTS


MODE = 'tier_heads32'
HEADS, VALUE, KEY = 4, 8, 4
WIDTH = HEADS * VALUE


class Band(nn.Module):
    """每段单独归一化、门控和读出。全零增量或无合格邻居时严格返回零。"""
    def __init__(self, width):
        super().__init__()
        self.value = nn.Linear(width, WIDTH, bias=False)
        self.position = nn.Linear(5, HEADS, bias=False)
        self.gate = nn.Linear(HEADS * KEY + WIDTH + 3, HEADS)
        self.output = nn.Linear(WIDTH, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, delta, graph, match, query, mask, conditions):
        scores = match + self.position(graph.position)
        weights = scores.masked_fill(~mask[..., None], torch.finfo(scores.dtype).min).softmax(-2)
        weights = weights * mask[..., None]
        values = gather(self.value(delta), graph.ids).unflatten(-1, (HEADS, VALUE))
        context = (weights[..., None] * values).sum(2)
        gates = self.gate(torch.cat((query, context.flatten(-2), conditions), -1)).sigmoid()
        return self.output((gates[..., None] * context).flatten(-2))


class AttributeHeads(nn.Module):
    """同一属性的四个头。第 j 段用双方共同拥有的最高前缀（上限 j）匹配。"""
    def __init__(self, width, levels):
        super().__init__()
        self.match = nn.Linear(width, 2 * HEADS * KEY, bias=False)
        self.bands = nn.ModuleList(Band(width) for _ in range(levels))

    def forward(self, states, graph, routing):
        outputs = []
        for i, (state, band, (active, valid, conditions)) in enumerate(zip(states, self.bands, routing)):
            query, key = self.match(state).chunk(2, -1)
            logits = (query[:, :, None] * gather(key, graph.ids)).unflatten(-1, (HEADS, KEY))
            logits = logits.sum(-1) / math.sqrt(KEY)
            if i:
                # 低档 A 读取高档 B 的新增内容时，两端仍用 A 已拥有的前缀匹配。
                logits = torch.where(active[..., None], logits, previous)
                query = torch.where(active, query, own)
            previous, own = logits, query
            delta = state if not i else state - states[i-1]
            outputs.append(band(delta, graph, logits, query, valid, conditions))
        return outputs


class TierMessages(nn.Module):
    def __init__(self, levels):
        super().__init__()
        self.levels = levels
        self.slices = tuple(SPLIT128_LAYOUTS[PRIVATE_ONLY].values())
        self.groups = nn.ModuleList(AttributeHeads(end-start, levels) for start, end in self.slices)

    def forward(self, states, tiers, graph, noise_std, *, valid=None, donor_tiers=None,
                planned_tiers=None, parts=None):
        if len(states) != self.levels or planned_tiers is not None:
            raise ValueError('每个消息分支只能读取已到达的前缀')
        if donor_tiers is None:
            donor_tiers = gather(tiers, graph.ids)
        valid = graph.valid if valid is None else valid & graph.valid
        # 每段只构造一次可见性与门控条件，三组属性共用，空邻域无需额外的 CPU 判断。
        routing = []
        sigma = states[0].new_full(tiers.shape, noise_std)
        for level in range(1, self.levels+1):
            edges = valid & (donor_tiers >= level) & (tiers > 0)[..., None]
            coverage = edges.sum(-1).to(sigma.dtype) / edges.shape[-1]
            conditions = torch.stack((tiers.clamp_max(level).to(sigma.dtype)/3., coverage, sigma), -1)
            routing.append(((tiers >= level)[..., None], edges, conditions))
        grouped = [head([s[..., lo:hi] for s in states], graph, routing)
                   for head, (lo, hi) in zip(self.groups, self.slices)]
        bands = [torch.cat(group, -1) for group in zip(*grouped)]
        if parts is not None:
            parts.extend(bands)
        return sum(bands[1:], bands[0])


class TierMessageLayer(nn.Module):
    def __init__(self, level):
        super().__init__()
        # q1 发送端读取原 y。更高档编码时只读已经发出的、无噪声模拟的各段。
        self.sender = TierMessages(max(1, level-1))
        self.receiver = TierMessages(level)
