"""冻结坐标收发器，只在接收端细分归一化位移的候选区间。"""
import math

import torch

from .center_jscc import IqCurve
from .relative_local import LocalBasis


SITES = 27
MID = SITES//2


class IntervalGrid:
    """以原前缀网格的每个节点为中心，在其左右半格内取嵌套的中点样本。"""

    @torch.no_grad()
    def __init__(self, curve, head, layer):
        self.layer = layer
        self.omega = None if isinstance(layer.basis, LocalBasis) else layer.basis.weight.abs().max()
        n = len(curve.log_prior)
        self.offset = torch.arange(-MID, MID+1, device=curve.grid.device)
        center = torch.linspace(0., 1., n, device=curve.grid.device)
        t = center[:, None]+self.offset[None, :]/(SITES*(n-1))
        # 每组中决定量程的极值本来就在 ±1，保留两个端点的点质量。
        t[0] = 0.
        t[-1] = 1.
        self.units = 2.*curve.from_uniform(t, curve.knots())-1.
        base = IqCurve.encode(curve, t, curve.dictionary())
        second = head.encode(t, 1, 1)
        self.refs = torch.cat((base, second), dim=-1)
        self.prefix_arc = self.refs.diff(dim=1).norm(dim=-1).sum(1)

    def counts(self, ids, ranges, power):
        # 用最大候选量程估计半格内的码字变化，并限制最高频特征的采样间隔。
        n = len(ids)//3
        scale = ranges.max(-1).values.exp2().repeat_interleave(32, 0)[:n].flatten()
        x = self.units[ids, MID-9:MID+10:9]*scale[:, None, None]
        arc = self.layer.encode(x).diff(dim=2).norm(dim=-1).sum(2)*1.5
        left, right = x[..., 0], x[..., -1]
        # 局部曲线按跨越的插值段数约束采样密度，正弦曲线沿用半周期数。
        spans = (self.layer.basis.sampling_span(left, right) if self.omega is None
                 else (right-left)*self.omega/math.pi)
        need = torch.maximum(torch.maximum(arc, self.prefix_arc[ids])/math.sqrt(power), spans*1.5)
        count = torch.where(need <= 3., 3, torch.where(need <= 9., 9, SITES))
        return count.masked_fill((ids == 0) | (ids == len(self.units)-1), 1)

    def refine(self, obs, ids, logprob, ranges, power):
        count = self.counts(ids, ranges, power)
        mask = self.offset.remainder((SITES//count).unsqueeze(-1)) == 0
        # 第一轮与第二轮的真实观测决定区间内部的相对权重。
        likelihood = (self.refs[ids]*obs[:, None, None, :]).sum(-1)*(2./power)
        local = likelihood.masked_fill(~mask, -torch.inf).log_softmax(-1)
        weights = logprob[..., None]+local
        return self.units[ids], weights, count

    @staticmethod
    def pack(units, weights, count):
        # 压紧每个轴的有效样本，补齐位置只保留零概率。
        valid = weights.isfinite().flatten(1)
        rows, source = valid.nonzero(as_tuple=True)
        total = count.sum(1)
        dest = torch.arange(len(rows), device=rows.device)-(total.cumsum(0)-total)[rows]
        shape = (len(units), int(total.max()))
        x = units.new_zeros(shape)
        p = weights.new_full(shape, -torch.inf)
        x[rows, dest] = units.flatten(1)[rows, source]
        p[rows, dest] = weights.flatten(1)[rows, source]
        return x, p


class IntervalReceiver:
    """按原有 32 节点共享量程的边界分批。接口仅接收已收到的信号和原接收端的估计。"""

    def __init__(self, model):
        self.grids = [IntervalGrid(model.net[j], model.heads[j], model.relative_tail.levels[j-3])
                      for j in range(3, 8)]
        self.reset()

    def reset(self):
        self.parts = [[] for _ in self.grids]
        self.counts = []

    @torch.no_grad()
    def __call__(self, j, obs, signal, ids, logprob, ranges, power):
        grid = self.grids[j-3]
        for i in range(0, len(obs), 3*128):
            sl = slice(i, i+3*128)
            bins = ranges[i//96:i//96+4]
            units, weights, count = grid.refine(obs[sl], ids[sl], logprob[sl], bins, power)
            x, logp = grid.pack(units, weights, count)
            self.parts[j-3].append(grid.layer(signal[sl], x, logp, bins, power))
            self.counts.append(count.flatten())

    def finish(self, lengths):
        rows = [torch.cat(parts) for parts in self.parts]
        if tuple(map(len, rows)) != tuple(lengths[3:]):
            raise ValueError('区间搜索的节点数与接收树不匹配')
        count = torch.cat(self.counts)
        stats = {str(k): int((count == k).sum()) for k in (1, 3, 9, SITES)}
        self.reset()
        return torch.cat(rows), stats
