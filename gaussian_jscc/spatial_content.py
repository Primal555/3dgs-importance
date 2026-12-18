"""信道残差块内的逐点内容调制与空间交互。"""
import math

import torch
from torch import nn

from .pointnet_context import gather
from .successive_channel import ChannelMapping


MESSAGE_DIM = 32


class SpatialCondition(nn.Module):
    """本段的收发点读同段隐特征，低档邻居只提供已到达的前缀。"""

    def __init__(self, hidden, previous_dim):
        super().__init__()
        d = MESSAGE_DIM
        self.local = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d))
        self.previous = (nn.Sequential(nn.LayerNorm(previous_dim), nn.Linear(previous_dim, d))
                         if previous_dim else None)
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.geometry = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1, bias=False))
        self.snr = nn.Linear(hidden, d)
        self.fuse = nn.Sequential(nn.Linear(3*d, 2*d), nn.GELU(), nn.Linear(2*d, 2*hidden, bias=False))
        # 使首步与逐点映射完全一致，之后由相同训练目标学习特征增量和调制增量。
        nn.init.zeros_(self.fuse[-1].weight)

    def forward(self, hidden, condition, graph, active, previous):
        nodes = self.local(hidden)
        if self.previous is not None:
            nodes = torch.where(active[..., None], nodes, self.previous(previous))
        query = self.query(nodes)[:, :, None]
        scores = (query * gather(self.key(nodes), graph.ids)).sum(-1) / math.sqrt(MESSAGE_DIM)
        scores = scores + self.geometry(graph.position).squeeze(-1)
        valid = graph.valid & active[..., None]
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1) * valid
        values = self.value(nodes)
        context = (weights[..., None] * gather(values, graph.ids)).sum(2)
        joint = torch.cat((nodes, context - values, self.snr(condition)), -1)
        updates = self.fuse(joint).tanh().masked_fill(~valid.any(-1, keepdim=True), 0.)
        feature, modulation = updates.chunk(2, -1)
        return hidden + feature, condition + modulation


class SpatialContentMapping(ChannelMapping):
    """在第二、第三个残差块之前各交换一次信息，两个位置各自学习权重。"""

    def __init__(self, inputs, outputs, hidden, *, previous_dim, residual=False):
        super().__init__(inputs, outputs, hidden, residual=residual)
        # 额外参数不占用原网络后续层的初始化随机序列。
        with torch.random.fork_rng(devices=[]):
            self.exchange = nn.ModuleList(SpatialCondition(hidden, previous_dim)
                                          for _ in self.blocks[1:])

    def forward(self, value, snr, *, graph, active, previous):
        if graph is None or not math.isfinite(float(snr)):
            raise ValueError('信道内部空间交互需要可见点的邻接图和有限 SNR')
        condition = self.snr(value.new_full((*value.shape[:-1], 1), float(snr)/20))
        hidden = self.blocks[0](self.input(value) + condition, condition)
        for i, exchange in enumerate(self.exchange, 1):
            hidden, local = exchange(hidden, condition, graph, active, previous)
            hidden = self.blocks[i](hidden, local)
        return self.readout(hidden)
