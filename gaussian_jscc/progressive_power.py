"""对三档属性码流分别保护方向，增强段可读取已经交付的前档波形。"""
import torch

from .anchored_direction import AnchoredDirection
from .block_direction import Segment
from .coordinated_direction import CoordinatedDirection, wire_mean
from .independent_direction import LOCAL, pad_blocks
from .mean_power import MeanPowerDirection
from .sibling_geometry import BLOCK


ENDS = (0, 16, 48, 96)  # 实分量，累计 8、24、48 个复符号
STAGES = (1, 2, 3)
TRAIN = ('truck', 'playroom', 'bonsai')
HOLDOUT = 'drjohnson'
VERSION = 'g2_progressive_joint_power_v1'
MODES = ('uniform', 'mixed')


def section(stage):
    if stage not in STAGES:
        raise ValueError('无效的保护层')
    return slice(ENDS[stage-1], ENDS[stage])


def network(stage, basis=None):
    sl = section(stage)
    width = sl.stop-sl.start
    return MeanPowerDirection(torch.eye(width) if basis is None else basis, width=width, rank=width//4)


def dense_segment(values, segment, stage):
    """原块内只收集本层实际参与的行，保留每个短尾和空段的原始边界。"""
    counts = segment.counts[segment.counts > 0]
    return pad_blocks(values[segment.rows, section(stage)], counts)


def prefix_cue(wave, segment, stage, live, *, full=False):
    """使用本段的高斯行和块边界重新分组，不能沿用低档的组号。"""
    counts = segment.counts[segment.counts > 0]
    packed, mask = pad_blocks(wave[segment.rows, :section(stage).start], counts)
    if not torch.equal(mask, live):
        raise ValueError('前档与本段掩码不同')
    return packed if full else wire_mean(packed, live)


def energy_error(before, after):
    a = before.double().square().sum((1, 2))
    b = after.double().square().sum((1, 2))
    return ((a-b).abs()/a.clamp_min(1.e-24)).max()


def differentiable_transform(values, tiers, counts, models, variance, chunk, *, fixed=None, directions=None):
    """发送取 variance=None，接收只用本次观测和本地噪声估计。不传递发送端的估幅、倍率或方向。"""
    if (chunk < 1 or len(models) > len(STAGES) or values.ndim != 2 or len(values) != len(tiers)
            or values.size(1) < ENDS[len(models)] or (variance is not None and variance < 0)):
        raise ValueError('交付行、段宽、噪声方差或批量错误')
    result = values.clone()
    for stage, model in enumerate(models, 1):
        segment = Segment.from_packet(tiers, counts, stage)
        if not len(segment.rows):
            continue
        x, live = dense_segment(values, segment, stage)
        coordinated = isinstance(model, CoordinatedDirection)
        if coordinated:
            if model.stage != stage or fixed is not None:
                raise ValueError('协调增强层的阶段或倍率设置无效')
            cue = prefix_cue(result if variance is None else values, segment, stage, live,
                             full=isinstance(model, AnchoredDirection))
            base = model.shared()
        output = torch.empty_like(x)
        drift = []
        for i, (raw, valid) in enumerate(zip(x.split(chunk), live.split(chunk), strict=True)):
            if coordinated:
                z, axes = model.transfer(raw, valid, cue[i*chunk:(i+1)*chunk], variance, base=base)
                if directions is not None and stage == len(models):
                    mask = valid.unflatten(1, (-1, LOCAL)).sum(-1) > 1
                    directions.append(axes[mask].cpu())
            else:
                z, _, _, _ = model.transfer(raw, valid, variance, fixed=fixed)
            output[i*chunk:(i+1)*chunk] = z
            if variance is None:
                drift.append(energy_error(raw, z))
        if drift and not torch.stack(drift).amax() < 3.e-6:
            raise FloatingPointError(f'q{stage} 物理块增量能量未守恒')
        result[segment.rows, section(stage)] = output[live]
    if not result.isfinite().all():
        raise FloatingPointError('非有限值出现在保护后的属性码流')
    return result


# 训练缓存和常规评估保持原有的无梯度路径。跨档检查复用同一实现反传至 q1。
transform = torch.no_grad()(differentiable_transform)


def normalized_response(current, prefix, trace):
    """每个点按整个前缀的雅可比迹归一。前档影响只进入训练目标，冻结后不反传。"""
    if (current.ndim != 3 or prefix.shape != current.shape[:2] or trace.shape != current.shape[:1]
            or not torch.isfinite(trace).all() or (trace < 0).any()):
        raise ValueError('渲染探针形状或能量无效')
    # 先用双精度归一，再保存投影，避免极小量平方导致归一化方向丢失。
    inverse = torch.where(trace > 0, trace.double().rsqrt(), 0.)
    factors = (current*inverse[:, None, None]).float()
    previous = (prefix*inverse[:, None]).float()
    return factors, previous


def response_loss(error, factors, prefix, variance):
    """整档联合响应。前面各层的常数平方项只参与报告，保留与新增段之间的交叉项。"""
    b, n, width = error.shape
    if (factors.ndim != 4 or factors.shape[:2] != (b, n) or factors.size(-1) != width
            or prefix.shape != (b, n//LOCAL, factors.size(2)) or n % LOCAL or variance <= 0):
        raise ValueError('组内响应与已交付的本层或前缀不匹配')
    projected = factors.flatten(0, 1).to(error.dtype).bmm(error.reshape(-1, width, 1))
    joint = projected.reshape(b, n//LOCAL, LOCAL, -1).sum(2)
    denom = b*variance
    current = joint.square().sum()/denom
    coupling = 2*(prefix.detach()*joint).sum()/denom
    loss = current+coupling
    with torch.no_grad():
        point = projected.square().sum()/denom
        base = prefix.square().sum()/denom
        parts = torch.stack((point, current-point, current, coupling, base, base+loss))
    return loss, parts


METRICS = ('point', 'within_group', 'increment', 'prefix_cross', 'prefix_constant', 'full_response',
           'ratio', 'ratio_std', 'rx_mae', 'direction_overlap', 'gain_grad', 'direction_grad', 'grad_norm')


def train_loss(model, code, live, factors, prefix, noise, variance):
    sent, u, a, _ = model.transfer(code, live)
    recovered, v, b, _ = model.transfer(sent+noise, live, variance)
    residual = (recovered-code).masked_fill(~live[..., None], 0.)
    loss, parts = response_loss(residual, factors, prefix, variance)
    with torch.no_grad():
        valid = live.unflatten(1, (-1, LOCAL)).sum(-1, keepdim=True) > 1
        w = valid.float()/valid.sum().clamp_min(1)
        avg = (a*w).sum()
        overlap = (u.transpose(-2, -1) @ v).square().sum((-1, -2))/model.rank
        stats = torch.stack((avg, ((a-avg).square()*w).sum().sqrt(), ((a-b).abs()*w).sum(),
                             (overlap*w.squeeze(-1)).sum()))
    return loss, torch.cat((parts, stats))
