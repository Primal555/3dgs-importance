"""从本端组均值推断保护方向，公共均值与组内差异使用正交的行空间。"""
import torch
from torch import nn

from .block_direction import RATIO
from .direction_distillation import orthogonal_frame, overlap
from .direction_gram import quadratic
from .directional_power import RANK
from .independent_direction import LOCAL, apply_stretch
from .paired_receiver import WIDTH
from .sibling_geometry import BLOCK


VERSION = 'q1_mean_direction_v1'


def grouped(code, live):
    """先按物理块补齐，再分组。尾组均值只用实际收到的行。"""
    if (live.ndim != 2 or live.size(1) != BLOCK or code.ndim != 3 or code.shape[:2] != live.shape
            or code.size(-1) not in (16, 32, 48)):
        raise ValueError('均值方向网络需要按交付块排列的基础段')
    x = code.masked_fill(~live[..., None], 0.).unflatten(1, (-1, LOCAL))
    count = live.unflatten(1, (-1, LOCAL)).sum(2, keepdim=True).to(code.dtype)
    return x, x.sum(2)/count.clamp_min(1), count


class MeanDirection(nn.Module):
    """两端共享权重。variance=None 表示发送，0 表示有限符号无噪声接收。"""

    def __init__(self, basis, *, width=WIDTH, rank=RANK):
        super().__init__()
        if basis.shape != (width, width) or width not in (16, 32, 48) or rank*4 != width:
            raise ValueError('需要完整公共正交基')
        self.width, self.rank = width, rank
        self.register_buffer('basis', basis.detach().clone())
        self.register_buffer('axes', torch.eye(width)[:rank].contiguous(), persistent=False)
        inverse = torch.ones(width)
        inverse[:rank] = 1/RATIO
        self.register_buffer('inverse', inverse, persistent=False)
        self.stem = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.local = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, width*rank))
        nn.init.normal_(self.local[-1].weight, std=.002)
        nn.init.zeros_(self.local[-1].bias)

    def evidence(self, mean, count, variance):
        """组内差异求和为零，先撤销均值的固定变换，再用整块均值的 RMS 消掉未知块尺度。"""
        cue = mean @ self.basis
        if variance is not None:
            cue = cue*self.inverse
        energy = (count*cue.square().sum(-1, keepdim=True)).sum(1, keepdim=True)
        if variance is not None:
            # n 点均值的噪声方差按 1/n 缩小。乘回 n 后每个非空组只扣一次噪声迹。
            trace = self.width-self.rank+self.rank/RATIO**2
            energy = energy-variance*trace*(count > 0).sum(1, keepdim=True)
        rms = (energy/(self.width*count.sum(1, keepdim=True).clamp_min(1))).clamp_min(1.e-10).sqrt()
        return (cue/rms).asinh()

    def context(self, mean, count, variance):
        h = self.stem(self.evidence(mean, count, variance))
        block = (h*count).sum(1, keepdim=True)/count.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((h, block.expand_as(h)), -1)

    def frame(self, context):
        rotations = self.local(context)
        return self.basis @ orthogonal_frame(rotations.unflatten(-1, (self.rank, self.width)), self.axes)

    def predict(self, mean, count, variance):
        return self.frame(self.context(mean, count, variance))

    def forward(self, code, live, variance=None):
        _, mean, count = grouped(code, live)
        return self.predict(mean, count, variance)

    def transform(self, code, live, variance=None):
        """前向和反向都在每组上做批量矩阵乘法，无需逐点复制方向。"""
        x, mean, count = grouped(code, live)
        frame = self.predict(mean, count, variance)
        common = self.basis[:, :self.rank]
        high_mean = (mean @ common) @ common.T
        diff = x-mean.unsqueeze(2)
        high = high_mean.unsqueeze(2)+(diff @ frame) @ frame.transpose(-1, -2)
        high = high.flatten(1, 2).masked_fill(~live[..., None], 0.)
        return apply_stretch(x.flatten(1, 2), high, live, variance), frame


def mean_link_loss(model, code, live, target, visible, eps, variance, *, gram):
    """只通过带噪恢复的渲染二次误差训练。方向标签仅用于记录，没有进入收发网络。"""
    sent, tx = model.transform(code, live)
    restored, rx = model.transform(sent+eps, live, variance)
    return recovery_loss(model, code, live, target, visible, restored, tx, rx, variance, gram)


def recovery_loss(model, code, live, target, visible, restored, tx, rx, variance, gram):
    """固定倍率与分组可变倍率共用相同的损失和统计口径。"""
    residual = (restored-code).masked_fill(~live[..., None], 0.)
    loss = quadratic(residual, gram).sum()/(len(code)*variance)
    with torch.no_grad():
        weight = (visible & live).float()
        weight = weight/weight.sum().clamp_min(1.)
        error = (residual.unsqueeze(-1)*target).sum(-2)
        flat = (weight*error.square().sum(-1)).sum()/(RANK*variance)
        w = weight.unflatten(1, (-1, LOCAL))
        u = target.unflatten(1, (-1, LOCAL))
        total = w.sum(-1)
        common = model.basis[:, :RANK]
        # 组投影的逐点对角块为 P_common/n + (1-1/n)P_local，单点组没有差异。
        n = live.unflatten(1, (-1, LOCAL)).sum(2).clamp_min(1)
        local_p = tx @ tx.transpose(-1, -2)
        effective = local_p+((common @ common.T)-local_p)/n[..., None, None]
        group_gram = gram.unflatten(1, (-1, LOCAL)).sum(2)
        mass = group_gram.diagonal(dim1=-2, dim2=-1).sum()
        coverage = (group_gram*effective).sum()/mass.clamp_min(1.e-20)
        stats = torch.stack((loss.detach(), (w*overlap(tx.unsqueeze(2), u)).sum(),
                             (w*overlap(rx.unsqueeze(2), u)).sum(), (total*overlap(tx, rx)).sum(),
                             (total*overlap(tx, common)).sum(), flat, mass/len(code), coverage))
    return loss, stats
