"""分开控制第 4～8 层位移频率的学习率和各组梯度裁剪。"""
import math

import torch

from .relative_local import LocalBasis


def make_optimizer(net, lr, frequency_scale=1., frequency_limits=None):
    if not math.isfinite(frequency_scale) or frequency_scale <= 0:
        raise ValueError('频率学习率倍数必须为有限正数')
    if isinstance(net.levels[0].basis, LocalBasis):
        if frequency_scale != 1. or frequency_limits is not None:
            raise ValueError('局部位移网格没有频率参数')
        groups = []
        for i, level in enumerate(net.levels, 4):
            for name, params in (
                ('knots', [level.basis.offsets]),
                ('phase', [*level.basis.features, *level.phase.parameters()]),
                ('calibrate', list(level.calibrate.parameters())),
            ):
                groups.append(dict(params=params, component=name, level=i, clip_limit=1., lr_scale=1.))
        return torch.optim.AdamW(groups, lr=lr, weight_decay=0.)
    if frequency_limits is None and frequency_scale == 1.:
        return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.)
    if frequency_limits is not None and (len(frequency_limits) != len(net.levels)
                                         or not all(math.isfinite(x) and x > 0 for x in frequency_limits)):
        raise ValueError('每层需要一个有限正数作为频率梯度上限')
    groups = []
    for i, level in enumerate(net.levels):
        for name, params in (
            ('frequency', [level.basis.weight]),
            ('phase', [level.basis.bias, *level.phase.parameters()]),
            ('calibrate', list(level.calibrate.parameters())),
        ):
            scale = frequency_scale if name == 'frequency' else 1.
            limit = None
            if frequency_limits is not None:
                limit = frequency_limits[i] if name == 'frequency' else 1.
            groups.append(dict(params=params, component=name, level=i+4, clip_limit=limit,
                               lr_scale=scale, lr=lr*scale))
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.)


def set_base_lr(opt, lr):
    for group in opt.param_groups:
        group['lr'] = lr*group.get('lr_scale', 1.)


@torch.no_grad()
def clip_gradients(net, opt, row):
    """grad_norm 始终记录裁剪前的全局范数。每个分量的数组顺序均为第 4～8 层。"""
    clip = torch.nn.utils.clip_grad_norm_
    if opt is None or 'clip_limit' not in opt.param_groups[0]:
        return clip(net.parameters(), 1., error_if_nonfinite=True)
    groups = opt.param_groups
    separate = groups[0]['clip_limit'] is not None
    if any(not any(p.grad is not None for p in g['params']) for g in groups):
        raise FloatingPointError('位移优化组缺少梯度')
    if separate:
        norms = torch.stack([clip(g['params'], g['clip_limit'], error_if_nonfinite=True) for g in groups])
        norm = norms.norm()
    else:
        norms = torch.stack([torch.stack([p.grad.norm() for p in g['params'] if p.grad is not None]).norm()
                             for g in groups])
        norm = clip(net.parameters(), 1., error_if_nonfinite=True)
    raw, values = {}, norms.tolist()
    for group, value in zip(groups, values):
        raw.setdefault(group['component'], []).append(value)
    row['grad_by_level'] = raw
    row['clipped_groups'] = (sum(v > g['clip_limit'] for v, g in zip(values, groups))
                             if separate else int(norm.item() > 1.))
    return norm


@torch.no_grad()
def step_and_measure(net, opt, tree, snr, row):
    if 'clip_limit' not in opt.param_groups[0]:
        opt.step()
        return
    # 固定本步已有的发送端位移，前后两次映射只用于测量，不发起额外的信道传输。
    bands = tree.target.split(tree.lengths)[3:]
    before = [net.transmit(j, d) for j, d in enumerate(bands, 3)]
    opt.step()
    changes = [(net.transmit(j, d)-old).square().sum(-1).flatten()
               for j, (d, old) in enumerate(zip(bands, before), 3)]
    all_changes = torch.cat(changes)
    row['symbol_rms_by_level'] = torch.stack([x.mean().sqrt() for x in changes]).tolist()
    row['symbol_rms'] = all_changes.mean().sqrt().item()
    row['symbol_over_noise_fraction'] = (all_changes > 10.**(-snr/10.)).float().mean().item()
