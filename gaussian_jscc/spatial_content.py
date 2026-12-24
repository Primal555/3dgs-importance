"""信道残差块内的逐点内容调制与空间交互。"""
import math

import torch
from torch import nn

from .pointnet_context import gather
from .successive_channel import ChannelMapping
from .surface_geometry import surface_features


MESSAGE_DIM = 32


class SplitInputs(nn.Module):
    """输出前半来自自身，后半只保留邻居相对自身带来的变化。"""

    def __init__(self, d):
        super().__init__()
        self.local = nn.Linear(2*d, 2*d)
        self.peer = nn.Linear(d, d, bias=False)

    def forward(self, joint):
        own, difference, condition = joint.chunk(3, -1)
        self_term, offset = self.local(torch.cat((own, condition), -1)).chunk(2, -1)
        # 同一次激活计算参照值和变化值，避免不同张量布局导致零差值出现舍入残差。
        values = torch.cat((self_term, offset, offset + self.peer(difference)), -1)
        local, reference, changed = nn.functional.gelu(values).chunk(3, -1)
        return torch.cat((local, changed - reference), -1)


class SpatialCondition(nn.Module):
    """本段的收发点读同段隐特征，低档邻居只提供已到达的前缀。"""

    def __init__(self, hidden, previous_dim, *, split=False, noise_dim=0, surface=False):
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
        self.split = split
        self.noise = None
        self.surface_bias = None
        # 保留两个位置原有的初始化顺序。无噪声时新增投影严格为零。
        with torch.random.fork_rng(devices=[]):
            if split:
                self.fuse = nn.Sequential(SplitInputs(d), self.fuse[-1])
            if noise_dim:
                self.noise = nn.Linear(noise_dim, d, bias=False)
                nn.init.zeros_(self.noise.weight)
            if surface:
                self.surface_bias = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 16),
                                                  nn.GELU(), nn.Linear(16, 1, bias=False))
                nn.init.zeros_(self.surface_bias[-1].weight)
        # 使首步与逐点映射完全一致，之后由相同训练目标学习特征增量和调制增量。
        nn.init.zeros_(self.fuse[-1].weight)

    def geometry_bias(self, graph):
        scores = self.geometry(graph.position).squeeze(-1)
        if self.surface_bias is not None:
            edges = surface_features(graph)
            scores = scores + edges[..., 4]*edges[..., 5]*self.surface_bias(edges).squeeze(-1)
        return scores

    def forward(self, hidden, condition, graph, active, previous, noise_features=None, *, own_skip=False):
        nodes = self.local(hidden)
        if self.previous is not None:
            nodes = torch.where(active[..., None], nodes, self.previous(previous))
        query = self.query(nodes)[:, :, None]
        scores = (query * gather(self.key(nodes), graph.ids)).sum(-1) / math.sqrt(MESSAGE_DIM)
        scores = scores + self.geometry_bias(graph)
        valid = graph.valid & active[..., None]
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1) * valid
        values = self.value(nodes)
        context = (weights[..., None] * gather(values, graph.ids)).sum(2)
        channel = self.snr(condition)
        if self.noise is not None:
            channel = channel + self.noise(noise_features)[:, None, :]
        has_neighbors = valid.any(-1, keepdim=True)
        difference = context - values
        if self.split:
            # 空邻域聚合为零，不能将 -values 当作来自邻居的观测。
            difference = difference.masked_fill(~has_neighbors, 0.)
        joint = torch.cat((nodes, difference, channel), -1)
        enabled = active[..., None] if self.split else has_neighbors
        updates = self.fuse(joint).tanh().masked_fill(~enabled, 0.)
        feature, modulation = updates.chunk(2, -1)
        if own_skip:
            # 同一套融合权重和有效邻居掩码。只从直连移除邻域差值，主分支保留完整交互。
            own = self.fuse(torch.cat((nodes, torch.zeros_like(difference), channel), -1))
            own = own.chunk(2, -1)[0].tanh().masked_fill(~enabled, 0.)
            return hidden + feature, condition + modulation, hidden + own
        return hidden + feature, condition + modulation


class SpatialContentMapping(ChannelMapping):
    """在第二、第三个残差块之前各交换一次信息，两个位置各自学习权重。"""

    def __init__(self, inputs, outputs, hidden, *, previous_dim, residual=False, split=False, noise_dim=0,
                 own_skip=False, surface=False):
        super().__init__(inputs, outputs, hidden, residual=residual)
        self.own_skip = own_skip
        # 额外参数不占用原网络后续层的初始化随机序列。
        with torch.random.fork_rng(devices=[]):
            self.exchange = nn.ModuleList(SpatialCondition(hidden, previous_dim, split=split, noise_dim=noise_dim,
                                                           surface=surface)
                                          for _ in self.blocks[1:])

    def forward(self, value, snr, *, graph, active, previous, noise_features=None, return_hidden=False):
        if graph is None or not math.isfinite(float(snr)):
            raise ValueError('信道内部空间交互需要可见点的邻接图和有限 SNR')
        condition = self.snr(value.new_full((*value.shape[:-1], 1), float(snr)/20))
        hidden = self.blocks[0](self.input(value) + condition, condition)
        for i, exchange in enumerate(self.exchange, 1):
            inputs = exchange(hidden, condition, graph, active, previous, noise_features,
                              own_skip=self.own_skip and i == 1)
            hidden = self.blocks[i](*inputs)
        output = self.readout(hidden)
        return (output, hidden) if return_hidden else output
