"""已知保护方向时，按原交付块内各增量段的实际收包行恢复功率。"""
from dataclasses import dataclass
import math

import torch

from .directional_power import project
from .sibling_geometry import BLOCK


RATIO = 4/3


@dataclass(frozen=True)
class Segment:
    rows: torch.Tensor       # 该增量在紧凑收包内的行
    counts: torch.Tensor     # 保留空段，防止后续块的边界移动
    ids: torch.Tensor        # 每行属于哪个非空交付块

    @classmethod
    def from_packet(cls, tiers, counts, stage):
        """只用已收的正档序列和块长。q0 在打包时已去掉。"""
        counts = torch.as_tensor(counts, device=tiers.device)
        if (tiers.ndim != 1 or counts.ndim != 1 or stage not in (1, 2, 3)
                or tiers.dtype not in (torch.int32, torch.int64, torch.uint8)
                or counts.dtype not in (torch.int32, torch.int64)
                or (tiers < 1).any() or (tiers > 3).any() or (counts <= 0).any()
                or (counts > BLOCK).any() or counts.sum() != len(tiers)):
            raise ValueError('紧凑收包的正档序列、块长或增量段无效')
        blocks = torch.arange(len(counts), device=tiers.device).repeat_interleave(counts)
        rows = (tiers >= stage).nonzero().flatten()
        ids = blocks[rows]
        return cls(rows, torch.bincount(ids, minlength=len(counts)), ids)

    def groups(self, size):
        """在每个原块的本段有效行内分组，尾组独立保留。"""
        if not 1 <= size <= BLOCK:
            raise ValueError('方向组大小超出原块')
        if size == BLOCK:
            return self.ids
        offset = self.counts.cumsum(0)-self.counts
        first = (self.counts+size-1)//size
        base = first.cumsum(0)-first
        within = torch.arange(len(self.ids), device=self.ids.device)-offset[self.ids]
        return base[self.ids] + within//size


@torch.no_grad()
def pool_frames(frames, valid, groups, chunk=8192):
    """对训练视角的投影矩阵求和，避免基向量换序或符号翻转造成相互抵消。"""
    n, width, rank = frames.shape
    if (valid.shape != (n,) or groups.shape != (n,) or valid.dtype != torch.bool
            or groups.dtype != torch.long or groups.device != frames.device
            or valid.device != frames.device or chunk < 1):
        raise ValueError('方向、有效点和分组不匹配')
    if not n:
        return frames
    _, index = torch.unique_consecutive(groups, return_inverse=True)
    sums = torch.zeros(int(index[-1])+1, width, width, dtype=torch.float64, device=frames.device)
    for u, ids, mask in zip(frames.split(chunk), index.split(chunk), valid.split(chunk), strict=True):
        u = u.double().masked_fill(~mask[:, None, None], 0.)
        sums.index_add_(0, ids, u @ u.transpose(1, 2))
    # 整组在训练视角均无响应时，共用预先约定的前 rank 个轴。
    empty = sums.diagonal(dim1=-2, dim2=-1).sum(-1) == 0
    basis = torch.cat([torch.linalg.eigh(s).eigenvectors[..., -rank:] for s in sums.split(chunk)])
    basis[empty] = torch.eye(width, rank, device=frames.device, dtype=basis.dtype)
    return basis.to(frames)[index]


def _sum_rows(values, ids, size):
    out = values.new_zeros(*values.shape[:-1], size)
    return out.index_add_(-1, ids, values)


class BlockStretch:
    """一个增量段沿已知子空间放大，再按块保持该段原有总能量。"""

    def __init__(self, segment, frame, ratio=RATIO):
        if (frame.ndim != 3 or len(frame) != len(segment.rows) or frame.device != segment.ids.device
                or not 0 < frame.size(-1) < frame.size(-2) or not math.isfinite(ratio) or ratio < 1.):
            raise ValueError('增量段的方向或放大倍率无效')
        self.segment = segment
        self.frame = frame.double()
        self.ratio = ratio

    def _parts(self, x):
        if x.ndim not in (2, 3) or x.shape[-2:] != self.frame.shape[:2]:
            raise ValueError('每次观测须覆盖本段的全部有效行')
        x = x.double()
        part = project(x, self.frame)
        return part, x-part

    def _power(self, x):
        return _sum_rows(x.square().sum(-1), self.segment.ids, len(self.segment.counts))

    def send(self, x):
        high, low = self._parts(x)
        a, b = self._power(high), self._power(low)
        scale = (1 + (self.ratio**2-1)*a/(a+b).clamp_min(1.e-30)).sqrt()
        sent = (self.ratio*high+low)/scale[..., self.segment.ids, None]
        return sent.to(x.dtype), scale

    def receive(self, observed, variance):
        """variance 是每个实分量的噪声方差。每份收包单独估计，不读取发送尺度。"""
        if not math.isfinite(variance) or variance < 0:
            raise ValueError('噪声方差无效')
        high, low = self._parts(observed)
        width, rank = self.frame.shape[-2:]
        correction = self.segment.counts.double()*variance
        a = (self._power(high) - rank*correction).clamp_min(0.)
        b = (self._power(low) - (width-rank)*correction).clamp_min(0.)
        # 发送后总能量与撤销相对倍率后总能量之比，即块归一化因子的平方。
        scale = (1 + (1-self.ratio**-2)*a/(a/self.ratio**2+b).clamp_min(1.e-30)).sqrt()
        return ((high/self.ratio+low)*scale[..., self.segment.ids, None]).to(observed.dtype), scale
