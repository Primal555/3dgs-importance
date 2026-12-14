"""在 q2 的原有 16 个增量复符号内，联合表达本点和可读取本点的 q1 邻居。"""
import hashlib
import math

import torch
from torch import nn

from .attribute_prefix_gate import GROUPS
from .pointnet_context import gather
from .progressive_attribute_channel import LayeredAttributeCodec


ARMS = ('hold', 'control', 'residual')


def recipient_edges(q, graph):
    # 行是接收点 A，列索引是它实际能看到的 B。图可以不对称。
    return graph.valid & (q == 1)[..., None] & (gather(q, graph.ids) == 2)


def attention(logits):
    # 留一个零值选项，单邻居时也能拒绝，空邻域严格返回零。
    blank = logits.new_zeros((*logits.shape[:-1], 1))
    return torch.cat((logits, blank), -1).softmax(-1)[..., :-1]


class Messages(nn.Module):
    """两端独立学习注意力。发送端按 B 汇总，接收端按 A 汇总。"""
    def __init__(self, width, hidden, reverse):
        super().__init__()
        self.reverse = reverse
        self.query = nn.Linear(width, hidden)
        self.key = nn.Linear(width, hidden)
        self.value = nn.Linear(width, hidden)
        self.position = nn.Sequential(nn.Linear(5, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def logits(self, features, graph, valid):
        query, key = self.query(features), self.key(features)
        logits = (query[:, :, None] * gather(key, graph.ids)).sum(-1) / math.sqrt(query.shape[-1])
        return (logits + self.position(graph.position).squeeze(-1)).masked_fill(~valid, -torch.inf)

    def forward(self, features, graph, valid, route=None):
        logits = self.logits(features, graph, valid)
        values = self.value(features)
        if self.reverse:
            if route is not None:
                logits = logits + route(features, graph, valid)
            # 原块内每行 topk 的索引唯一。转置后保留所有入边，不做第二次近邻截断。
            matrix = logits.new_full((*features.shape[:2], features.shape[1]), -torch.inf)
            matrix.scatter_(-1, graph.ids, logits)
            return attention(matrix.transpose(1, 2)) @ values
        return (attention(logits)[..., None] * gather(values, graph.ids)).sum(2)


def zero_linear(inputs, outputs):
    layer = nn.Linear(inputs, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ShareSender(nn.Module):
    def __init__(self, suffix, hidden=16):
        super().__init__()
        self.messages = nn.ModuleList(Messages(2*(end-start), hidden, True) for start, end in GROUPS)
        self.update = nn.Sequential(nn.Linear(suffix + 1 + len(GROUPS)*hidden, 64), nn.SiLU(),
                                    zero_linear(64, suffix))

    def forward(self, raw, y, estimate, q, graph, snr, *, residual):
        valid = recipient_edges(q, graph)
        # 两组始终都能读取 B 自己的缺失内容。唯一变量是 A 的压缩残差。
        known = (q == 2) | ((q == 1) & residual)
        missing = (y - estimate).masked_fill(~known[..., None], 0.)
        parts = []
        for i, (layer, (start, end)) in enumerate(zip(self.messages, GROUPS)):
            features = torch.cat((estimate[..., start:end], missing[..., start:end]), -1)
            route = self.routes[i] if hasattr(self, 'routes') else None
            parts.append(layer(features, graph, valid, route))
        count = torch.zeros_like(q).scatter_add(1, graph.ids.flatten(1), valid.long().flatten(1))
        delta = self.update(torch.cat((raw, torch.log1p(count.to(raw))[..., None], *parts), -1))
        return raw + delta.masked_fill((count == 0)[..., None], 0.)


class ShareReceiver(nn.Module):
    def __init__(self, suffix, hidden=16):
        super().__init__()
        self.messages = nn.ModuleList()
        self.outputs = nn.ModuleList()
        for start, end in GROUPS:
            width = end-start
            self.messages.append(Messages(width + suffix + 2, hidden, False))
            self.outputs.append(nn.Sequential(nn.Linear(width+hidden+1, 48), nn.SiLU(),
                                              zero_linear(48, width)))

    def forward(self, prefix, suffix, gain, q, graph, sigma, *, increment=None, repair=None):
        valid = recipient_edges(q, graph)
        noise = prefix.new_full((*q.shape, 1), sigma)
        scale = gain[:, None, None].expand_as(noise).log2().masked_fill((q != 2)[..., None], 0.)
        corrections = []
        for i, (block, head, (start, end)) in enumerate(zip(self.messages, self.outputs, GROUPS)):
            own = prefix[..., start:end]
            signals = torch.cat((own, suffix, scale, noise), -1)
            if hasattr(self, 'refinements'):
                message = self.refinements[i](block, signals, graph, valid,
                                              increment[..., start:end], repair, noise)
            else:
                message = block(signals, graph, valid)
            corrections.append(head(torch.cat((own, message, noise), -1)))
        return torch.cat(corrections, -1).masked_fill(~valid.any(-1)[..., None], 0.)


class SharingCodec(LayeredAttributeCodec):
    """底座和旧修正全部冻结。hold 只在自身升档时更新属性修正。"""
    def attach(self, arm):
        if (arm not in ARMS or not self.layer_config.attribute_context or self.wire_repair is None
                or bool(self.neighbor_enabled) or self.layer_config.q2_sender_final_tiers):
            raise ValueError('需要原始三档属性邻域和码字修复权重')
        self.eval().requires_grad_(False)
        self.arm = arm
        if arm != 'hold':
            self.tx = ShareSender(self.segment_widths[1])
            self.rx = ShareReceiver(self.segment_widths[1])
        return self

    def identity(self):
        token = 'q2_sharing_v1/' + self.arm + '/' + super().identity()
        return hashlib.sha256(token.encode()).hexdigest()

    def _adjust(self, *args):
        return self.tx(*args, residual=self.arm == 'residual')

    def encode(self, y, q, snr, **kwargs):
        if (q > 2).any():
            raise ValueError('仅测试 q1 和 q2')
        return super().encode(y, q, snr, q2_adjust=None if self.arm == 'hold' else self._adjust, **kwargs)

    def receive(self, received, scales, q, xyz, snr, *, wire_details=None, **kwargs):
        if (q > 2).any() or not kwargs.get('neighbor', True):
            raise ValueError('需要 q1 或 q2 的真实前缀')
        trace = []
        details = {} if wire_details is None else wire_details
        original, core = super().receive(received, scales, q, xyz, snr, wire_details=details,
                                         prefix_trace=trace, **kwargs)
        if len(trace) < 2:
            return original, core
        prefix, graph, sigma = trace[0][0], trace[1][3], trace[1][4]
        held = torch.where((q == 1)[..., None], prefix, original)
        if self.arm == 'hold':
            return held, core
        suffix = details['restored'][..., self.prefix_widths[1]:]
        evidence = {}
        if hasattr(self.rx, 'refinements'):
            # B 的两次解码均来自收到的同一份码包。q1 点不可读取未发送的后缀。
            absent = (q != 2)[..., None]
            evidence['increment'] = (trace[1][0] - prefix).masked_fill(absent, 0.)
            evidence['repair'] = (suffix - received[..., self.prefix_widths[1]:]).masked_fill(absent, 0.)
        correction = self.rx(prefix, suffix, scales[:, 1], q, graph, sigma, **evidence)
        return held + correction, core
