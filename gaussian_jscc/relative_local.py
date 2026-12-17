"""以冻结前缀的搜索间距初始化有符号位移网格。训练和推理只用模型内的连续曲线。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .center_detail import lengths_for, normalize
from .pair_frame import source_order
from .sibling_position_channel import analyze


@torch.no_grad()
def initial_grid(curves, windows):
    """按训练窗口测量每层的位移和前缀分辨率，原始坐标只在初始化时参与统计。"""
    prefixes = [(curve.knots().cpu(), len(curve.log_prior)-1) for curve in curves]
    samples = [[] for _ in prefixes]
    for grid, q in windows:
        ids, _, counts = source_order(q.numpy())
        for j, d in enumerate(analyze(grid[ids]/65535., counts)[3:8]):
            if not len(d):
                continue
            sizes = lengths_for(counts, j+3, len(d))
            u, logs = normalize(d, sizes)
            knots, steps = prefixes[j]
            idx = (torch.searchsorted(knots, u.contiguous())-1).clamp(0, len(knots)-2)
            # 前缀网格以 [0,1] 表示有符号位移，换回 XYZ16 的实际坐标格。
            gap = 2*logs.exp2().repeat_interleave(sizes, 0)*knots.diff()[idx]*(len(knots)-1)/steps
            cells = torch.as_tensor(d).float().abs()*65535.
            samples[j].append(torch.stack((cells, gap), -1).reshape(-1, 2))
    result = []
    for rows in samples:
        d, gap = torch.cat(rows).unbind(1)
        scale = d.median().clamp_min(1.)
        # asinh 仅用于铺设初始节点。局部导数将每个候选间距换算成网格间距。
        span = 2*math.asinh(65536./float(scale))
        intervals = int((span*torch.hypot(d, scale)/gap).median())
        result.append(dict(scale=float(scale), intervals=max(64, intervals//64*64),
                           prefix_spacing=float(gap.median())))
    return result


class LocalBasis(nn.Module):
    """在每个节点生成相位，再对相邻相位插值，避免直接插值相反的 I/Q 造成能量抵消。"""

    def __init__(self, scale, intervals, prefix_spacing):
        super().__init__()
        if intervals < 64 or intervals % 64 or not (scale > 0 and prefix_spacing > 0):
            raise ValueError('位移网格的尺度或分辨率无效')
        x = torch.linspace(-1., 1., intervals+1, dtype=torch.float64)
        anchor = (scale*torch.sinh(x*math.asinh(65536./scale))).float()
        anchor[intervals//2] = 0.
        self.register_buffer('anchor', anchor)
        gap = anchor.diff()
        # 每个节点最多移动较短相邻区间的 40%，极端情况下仍保留至少 20% 的间距。
        self.register_buffer('radius', .4*torch.minimum(gap[1:], gap[:-1]))
        self.offsets = nn.Parameter(torch.zeros(2, intervals//2-1))
        self.features = nn.ParameterList(nn.Parameter(torch.randn(1, 8, intervals//stride+1)*.7)
                                         for stride in (16, 4, 1))

    def knots(self):
        # 两端和零点保持固定，正负两侧分别学习。
        shift = F.pad(self.offsets.tanh(), (1, 0)).flatten()[1:]
        return self.anchor + F.pad(shift*self.radius, (1, 1))

    @staticmethod
    def locate(cells, knots):
        x = cells.contiguous().clamp(-65536., 65536.)
        i = (torch.searchsorted(knots.detach(), x.detach(), right=True)-1).clamp(0, len(knots)-2)
        lo, hi = knots[i], knots[i+1]
        return i, (x-lo)/(hi-lo)

    def forward(self, cells, phase):
        features = torch.cat([F.interpolate(t, len(self.anchor), mode='linear', align_corners=True)
                              for t in self.features], dim=1)
        angles = phase(features.squeeze(0).T).squeeze(1)
        i, f = self.locate(cells, self.knots())
        return torch.lerp(angles[i], angles[i+1], f)

    def sampling_span(self, left, right):
        knots = self.knots()
        i, f = self.locate(left, knots)
        j, g = self.locate(right, knots)
        return (j-i).float()+g-f
