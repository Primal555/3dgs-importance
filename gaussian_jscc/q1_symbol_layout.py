"""双分支 q1 的两种独立信号组织实验。只在实际存在的高斯之间计算功率。"""
import torch


ARMS = ('ordered', 'unit')
SHARES = (.34, .28, .22, .16)
START, END = 4800, 14400
PREFIX_WEIGHT = .25


def chunks(available_mib, options):
    """扣除常驻张量后，为整场数据、光栅化和临时工作区预留余量。"""
    # A4000 的 Truck 反传 64 块增量 4984 MiB，推理 256 块增量 2078 MiB。
    def limit(cap, unit):
        return min(cap, max(16, 16*int((available_mib-1900)/(16*unit))))
    return limit(options.render_blocks, 79), limit(options.eval_blocks, 12)


def protocol(arm):
    if arm == 'ordered':
        return dict(groups=[2]*4, full_symbols=8, bootstrap_prefixes=[2, 4, 6],
                    prefix_weight=PREFIX_WEIGHT, power_ramp=[START, END], block_shares=list(SHARES),
                    prefix='same received symbols before repair, no extra wire target, bootstrap only')
    if arm == 'unit':
        return dict(full_symbols=8, radius='equal per active Gaussian within each block')
    raise ValueError(arm)


def ramp(step):
    return min(1., max(0., (step-START)/(END-START)))


def organize(signal, active, arm, progress=None):
    """保留归一化后的逐块总能量和原块增益。零能量组的预算按比例分给其他非空组。"""
    if signal.shape != (*active.shape, 16) or active.ndim != 2 or active.dtype != torch.bool:
        raise ValueError('需要 q1 的 8 个复符号和有效点掩码')
    x = signal.masked_fill(~active.unsqueeze(-1), 0.)
    if arm == 'unit':
        energy = x.square().sum(-1, keepdim=True)
        count = (energy > 0).sum(1, keepdim=True).clamp_min(1)
        target = energy.sum(1, keepdim=True)/count
    elif arm == 'ordered':
        x = x.unflatten(-1, (4, 4))
        energy = x.square().sum((1, 3), keepdim=True)
        weights = x.new_tensor(SHARES).view(1, 1, 4, 1)*(energy > 0)
        target = weights*energy.sum(2, keepdim=True)/weights.sum(2, keepdim=True).clamp_min(1.e-12)
        target = energy + progress*(target-energy)
    else:
        raise ValueError(arm)
    gain = (target.clamp_min(1.e-24)/energy.clamp_min(1.e-24)).sqrt()
    return (x*gain).reshape_as(signal)


def prefix_observation(observed, visit):
    """一块内所有点使用同一个前缀，避免从邻居读取被截断的尾部。"""
    offset = (torch.arange(len(observed), device=observed.device)+visit-1) % 3
    width = 4*(offset+1)
    mask = torch.arange(16, device=observed.device)[None, None, :] < width[:, None, None]
    return observed.masked_fill(~mask, 0.)


@torch.no_grad()
def energy_stats(z, block_ids):
    """分别统计同一块内的幅度离散程度和整场离散程度。"""
    power = z.double().reshape(-1, 8, 2).square().sum(-1)
    amplitude = power.sum(-1).sqrt()
    sums = torch.zeros(int(block_ids.max())+1, dtype=amplitude.dtype, device=z.device)
    count = torch.bincount(block_ids)
    means = sums.scatter_add_(0, block_ids, amplitude)/count.clamp_min(1)
    relative = amplitude/means[block_ids].clamp_min(1.e-24)-1
    return dict(symbol_percent=(100*power.sum(0)/power.sum().clamp_min(1.e-24)).tolist(),
                within_block_radius_cv=float(relative.square().mean().sqrt()),
                power_per_use=float(power.mean()), radius_cv=float(
                    amplitude.std(unbiased=False)/amplitude.mean().clamp_min(1.e-24)))
