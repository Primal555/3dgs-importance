"""q2 逐项消融。增量、点对消息与可靠性只读接收端可用的观测。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attribute_residual_sharing import GROUPS, ShareReceiver, ShareSender, attention, zero_linear
from .pointnet_context import gather


READERS = ('continued', 'increment', 'pair', 'agreement')


class PairValue(nn.Module):
    """在汇总之前，按 A、B 和相对位置解释 B 传来的增强内容。"""
    def __init__(self, width, inputs, hidden):
        super().__init__()
        self.recipient = nn.Linear(width, hidden)
        self.donor = nn.Linear(inputs + width, hidden, bias=False)
        self.position = nn.Linear(5, hidden, bias=False)
        self.out = zero_linear(hidden, hidden)

    def forward(self, signals, increment, graph):
        a = self.recipient(signals[..., :increment.shape[-1]])
        b = self.donor(torch.cat((signals, increment), -1))
        pair = a[:, :, None] + gather(b, graph.ids) + self.position(graph.position)
        return self.out(F.silu(pair))


class Agreement(nn.Module):
    """用其余邻居的建议判断当前边，单邻居显式标记为无同伴。"""
    def __init__(self):
        super().__init__()
        self.adjust = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), zero_linear(12, 1))

    def forward(self, proposals, graph, valid, repair, noise):
        values = proposals.masked_fill(~valid[..., None], 0.)
        peers = (valid.sum(-1, keepdim=True) - 1).clamp_min(0).to(values)
        other = (values.sum(2, keepdim=True) - values) / peers[..., None].clamp_min(1.)
        norm = values.norm(dim=-1)
        dist = (values-other).norm(dim=-1)
        have = (peers > 0).expand_as(valid)
        agreement = F.cosine_similarity(values, other, dim=-1, eps=1e-6)
        relative = dist / (norm + other.norm(dim=-1) + 1e-6)
        rms = repair.norm(dim=-1, keepdim=True) / math.sqrt(repair.shape[-1])
        evidence = torch.stack((agreement.masked_fill(~have, 0.), relative.masked_fill(~have, 0.),
                                have.to(values), peers.log1p().expand_as(valid), norm.log1p(),
                                graph.position[..., -1], gather(rms, graph.ids).squeeze(-1),
                                noise.expand_as(valid)), -1)
        return self.adjust(evidence).squeeze(-1)


class RefinedMessage(nn.Module):
    def __init__(self, variant, width, inputs, hidden):
        super().__init__()
        if variant not in READERS[1:]:
            raise ValueError('未知的接收端结构')
        self.increment = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.increment.weight)
        if variant in ('pair', 'agreement'):
            self.pair = PairValue(width, inputs, hidden)
        if variant == 'agreement':
            self.agreement = Agreement()

    def forward(self, block, signals, graph, valid, increment, repair, noise):
        logits = block.logits(signals, graph, valid)
        values = gather(block.value(signals) + self.increment(increment), graph.ids)
        if hasattr(self, 'pair'):
            values = values + self.pair(signals, increment, graph)
        if hasattr(self, 'agreement'):
            logits = logits + self.agreement(values, graph, valid, repair, noise)
        # attention 保留独立的零消息选项，所有边都可以被拒绝。
        return (attention(logits)[..., None] * values).sum(2)


class CooperativeIncrement(nn.Module):
    """同一增强段内传递低档邻居的残差。仅使用当前前缀内的角色与接收观测。"""

    def __init__(self, level, start, end):
        super().__init__()
        self.level = level
        self.start, self.end = start, end
        self.tx = ShareSender(end-start)
        self.rx = ShareReceiver(end-start)
        self.rx.refinements = agreement_readers(self.rx, 'agreement')

    def roles(self, q):
        # 0 为缺失点，1 为保持上一前缀的点，2 为本次收到增量的点。
        return (q > 0).long() + (q >= self.level).long()

    def encode(self, raw, y, estimate, q, graph, snr):
        roles = self.roles(q)
        if not (roles == 1).any():
            return raw
        return self.tx(raw, y, estimate, roles, graph, snr, residual=True)

    def decode(self, prefix, candidate, q, graph, sigma, observations):
        roles = self.roles(q)
        if not (roles == 1).any():
            return candidate
        restored, received, scales = observations
        active = (roles == 2)[..., None]
        suffix = restored[..., self.start:self.end].masked_fill(~active, 0.)
        repair = (suffix - received[..., self.start:self.end]).masked_fill(~active, 0.)
        delta = (candidate-prefix).masked_fill(~active, 0.)
        update = self.rx(prefix, suffix, scales[:, self.level-1], roles, graph, sigma,
                         increment=delta, repair=repair)
        return torch.where(active, candidate, prefix) + update


def agreement_readers(rx, variant):
    return nn.ModuleList(
        RefinedMessage(variant, end-start, layer.value.in_features, layer.value.out_features)
        for (start, end), layer in zip(GROUPS, rx.messages))


class DemandRoute(nn.Module):
    """先在同一 A 可用的多个 B 间分工，再由原有的 B 汇总模块编码。"""
    def __init__(self, inputs, hidden):
        super().__init__()
        self.request = nn.Linear(inputs, hidden)
        self.supply = nn.Linear(inputs, hidden, bias=False)
        self.position = nn.Linear(5, hidden, bias=False)
        self.score = zero_linear(hidden, 1)

    def forward(self, features, graph, valid):
        a = self.request(features)[:, :, None]
        b = gather(self.supply(features), graph.ids)
        score = self.score(F.silu(a + b + self.position(graph.position))).squeeze(-1)
        score = score.masked_fill(~valid, -torch.inf)
        # 以均分（含不委派选项）为零偏移。初始时逐位保留收发底座的行为。
        blank = score.new_zeros((*score.shape[:-1], 1))
        total = torch.logsumexp(torch.cat((score, blank), -1), -1, keepdim=True)
        uniform = (valid.sum(-1, keepdim=True) + 1).to(score).log()
        return (score - (total - uniform)).masked_fill(~valid, 0.)


def configure(model, reader, *, joint=False, route=False):
    """从已加载的残差协同组安装新结构。所有新增路径的初始输出为零。"""
    if (model.arm != 'residual' or reader not in READERS or (route and not joint)
            or hasattr(model.rx, 'refinements') or hasattr(model.tx, 'routes')):
        raise ValueError('需要未改动的残差协同起点以及有效的收发配置')
    model.eval().requires_grad_(False)
    if reader != 'continued':
        model.rx.refinements = agreement_readers(model.rx, reader)
    if route:
        model.tx.routes = nn.ModuleList(
            DemandRoute(layer.value.in_features, layer.value.out_features) for layer in model.tx.messages)
    model.rx.requires_grad_(True)
    model.tx.requires_grad_(joint)
    return model.eval()
