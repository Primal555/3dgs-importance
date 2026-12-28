"""用组均值同时推断组内差异的方向和相对幅度，块总功率保持不变。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .block_direction import RATIO
from .directional_power import RANK
from .independent_direction import LOCAL
from .mean_direction_model import MeanDirection, grouped, recovery_loss
from .paired_receiver import WIDTH


VERSION = 'q1_mean_power_v1'
GAIN_METRICS = ('tx_ratio', 'tx_ratio_std', 'rx_ratio_mae', 'scale_relative_rmse')
JOINT_METRICS = ('joint_error_ratio', 'within_group_cross_ratio')


def gain_map(x, mean, count, live, common, frame, ratio, variance, *, detail_rank=None):
    """每个实际组用同一倍率放大差异的选中分量。补齐行没有能量，也没有噪声自由度。"""
    mask = live.unflatten(1, x.shape[1:3]).unsqueeze(-1)
    high_mean = (mean @ common) @ common.T
    diff = x-mean.unsqueeze(2)
    high_diff = ((diff @ frame) @ frame.transpose(-1, -2)).masked_fill(~mask, 0.)
    mean_mass = count*high_mean.square().sum(-1, keepdim=True)
    diff_mass = high_diff.square().sum((-1, -2)).unsqueeze(-1)
    total = x.square().sum((1, 2, 3))[:, None, None]
    if variance is None:
        added = (mean_mass*(RATIO**2-1)+diff_mass*(ratio.square()-1)).sum(1, keepdim=True)
        scale = (1+added/total.clamp_min(1.e-20)).sqrt()
        wave = x+(RATIO-1)*high_mean.unsqueeze(2)+(ratio-1).unsqueeze(2)*high_diff
        out = wave/scale.unsqueeze(-1)
    else:
        # n 行的高增益空间有 r 个均值维度和 (n-1)r 个差异维度。
        # 逐组撤销不同的倍率，再在物理块层面合并扣噪。小组内不单独截断负估计。
        active = (count > 0).to(x.dtype)
        width, rank = common.shape
        m = mean_mass-variance*rank*active
        # 分带检查可以只启用部分差异方向。公共均值的受保护维数保持不变。
        detail = rank if detail_rank is None else detail_rank
        d = diff_mass-variance*detail*(count-active)
        high = (m+d).sum(1, keepdim=True).clamp_min(0.)
        low_bias = variance*(width-rank)*count.sum(1, keepdim=True)
        if detail_rank is not None:
            low_bias = low_bias+variance*((rank-detail_rank)*(count-active)).sum(1, keepdim=True)
        low = (total-(mean_mass+diff_mass).sum(1, keepdim=True)-low_bias).clamp_min(0.)
        inverse_high = (m/RATIO**2+d/ratio.square()).sum(1, keepdim=True)
        # 低能量尾块可能扣噪过量。逆变换后能量必在本块最强和最弱倍率对应的界内。
        active_ratio = torch.where(count > 1, ratio, RATIO)
        largest = active_ratio.amax(1, keepdim=True).clamp_min(RATIO)
        smallest = active_ratio.amin(1, keepdim=True).clamp_max(RATIO)
        inverse_high = inverse_high.clamp(min=high/largest.square(), max=high/smallest.square())
        scale = (1+(high-inverse_high)/(inverse_high+low).clamp_min(1.e-20)).sqrt()
        wave = x+(1/RATIO-1)*high_mean.unsqueeze(2)+(ratio.reciprocal()-1).unsqueeze(2)*high_diff
        out = wave*scale.unsqueeze(-1)
    return out.masked_fill(~mask, 0.).flatten(1, 2), scale.flatten()


class MeanPowerDirection(MeanDirection):
    """均值变换固定，倍率头和方向头在两端各自只读本端均值。"""

    def __init__(self, basis, *, width=WIDTH, rank=RANK):
        super().__init__(basis, width=width, rank=rank)
        self.gain = nn.Linear(self.local[0].in_features, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.constant_(self.gain.bias, math.log(math.expm1(RATIO-1)))

    def decide(self, mean, count, variance):
        h = self.context(mean, count, variance)
        ratio = 1+F.softplus(self.gain(h))
        return self.frame(h), torch.where(count > 1, ratio, RATIO)

    def transfer(self, code, live, variance=None, *, fixed=None):
        x, mean, count = grouped(code, live)
        frame, ratio = self.decide(mean, count, variance)
        if fixed is not None:
            if not 1 <= fixed < math.inf:
                raise ValueError('固定倍率需要不小于 1 的有限值')
            ratio = torch.full_like(ratio, fixed)
        restored, scale = gain_map(x, mean, count, live, self.basis[:, :self.rank], frame, ratio, variance)
        return restored, frame, ratio, scale

    def transform(self, code, live, variance=None):
        return self.transfer(code, live, variance)[:2]


def group_response_loss(residual, factors, variance):
    """对每个探针先在物理块内分组累加，再平方。交叉项参与训练并单独记录。"""
    b, n, width = residual.shape
    if (width != WIDTH or n % LOCAL or factors.ndim != 4 or factors.shape[:2] != (b, n)
            or factors.size(-1) != WIDTH or not factors.size(2)):
        raise ValueError('组内响应和基础段收包不匹配')
    projection = factors.flatten(0, 1).bmm(residual.reshape(-1, WIDTH, 1))
    joint = projection.reshape(b, n//LOCAL, LOCAL, -1).sum(2)
    loss = joint.square().sum()/(b*variance)
    with torch.no_grad():
        point = projection.square().sum()/(b*variance)
        metrics = torch.stack((loss.detach(), loss-point))
    return loss, metrics


def power_link_loss(model, code, live, target, visible, eps, variance, *, gram, factors=None):
    sent, tx, tx_ratio, sent_scale = model.transfer(code, live)
    restored, rx, rx_ratio, inferred = model.transfer(sent+eps, live, variance)
    extra = ()
    if factors is None:
        loss, stats = recovery_loss(model, code, live, target, visible, restored, tx, rx, variance, gram)
    else:
        # 旧逐点损失仅记录。联合目标中已经包含每个点自身的误差。
        with torch.no_grad():
            _, stats = recovery_loss(model, code, live, target, visible, restored, tx, rx, variance, gram)
        residual = (restored-code).masked_fill(~live[..., None], 0.)
        loss, joint_stats = group_response_loss(residual, factors, variance)
        extra = (joint_stats,)
    with torch.no_grad():
        valid = live.unflatten(1, (tx_ratio.size(1), -1)).sum(2, keepdim=True) > 1
        weight = valid.float()/valid.sum().clamp_min(1)
        avg = (weight*tx_ratio).sum()
        spread = (weight*(tx_ratio-avg).square()).sum().sqrt()
        mae = (weight*(rx_ratio-tx_ratio).abs()).sum()
        rmse = ((inferred/sent_scale-1).square().mean()).sqrt()
        return loss, torch.cat((stats, torch.stack((avg, spread, mae, rmse)), *extra))


@torch.no_grad()
def training_ratio(model, scenes, chunk):
    """统一倍率诊断只用末步训练场景标定。各场景等权，每个有差异的组计一次。"""
    estimates = []
    for code, live, *_ in scenes.values():
        values = []
        for batch, mask in zip(code.split(chunk), live.split(chunk), strict=True):
            _, mean, count = grouped(batch, mask)
            _, ratio = model.decide(mean, count, None)
            values.append(ratio[count > 1])
        estimates.append(torch.cat(values).mean())
    result = float(torch.stack(estimates).mean())
    if not 1 <= result < math.inf:
        raise ValueError('训练场景没有可用倍率')
    return result
