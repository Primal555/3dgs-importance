"""冻结增强层的方向选择，按每个物理块的本段能量给差异子空间分配额度。"""
import torch

from .block_direction import RATIO
from .coordinated_direction import FIXED
from .directional_power import DONOR_FLOOR, MAX_RATIO, SCAN_PERCENT
from .mean_direction_model import grouped
from .mean_power import gain_map


MODES = {'fixed145': None, **{f'move{p}': p/100 for p in SCAN_PERCENT}}


def components(x, mean, count, live, common, axes, variance):
    """分别统计选中的差异、选中的均值、剩余方向。噪声按有效自由度在整块内扣除。"""
    rank = common.shape[-1]
    dc = (count.squeeze(-1)*(mean @ common).square().sum(-1)).sum(1)
    valid = live.unflatten(1, x.shape[1:3])
    detail = (x-mean.unsqueeze(-2)) @ axes
    high = detail.masked_fill(~valid[..., None], 0.).square().sum((1, 2, 3))
    rest = x.square().sum((1, 2, 3))-dc-high
    if variance is not None:
        groups = (count > 0).sum((1, 2))
        rows = count.sum((1, 2))
        high = high-variance*rank*(rows-groups)
        dc = dc-variance*rank*groups
        rest = rest-variance*(x.size(-1)-rank)*rows
    return high.clamp_min(0.), dc.clamp_min(0.), rest.clamp_min(0.)


def allocation(high, dc, rest, fraction, *, receiving):
    """接收端从发射后占比反求原占比。均值子空间相对普通方向的幅度比仍为 4/3。"""
    if not 0 < fraction < 1:
        raise ValueError('转移额度必须在 0 和 1 之间')
    donor = 1-DONOR_FLOOR
    p = high/(high+dc+rest).clamp_min(1.e-30)
    if receiving:
        # q = min(p + f, 4p, 0.25 + 0.75p) 严格递增，逐段求逆后取最大值。
        p = torch.maximum(torch.maximum(p-fraction, p/MAX_RATIO),
                          (p-donor)/DONOR_FLOOR).clamp(0, 1)
        dc = dc/RATIO**2
    # 余下能量按原来的均值与普通方向比值分摊。端点采用连续极限。
    other = 1-p
    available = (donor*other).clamp_max(fraction)
    requested = ((MAX_RATIO-1)*p).clamp_max(fraction)
    up = 1+(available/p.clamp_min(1.e-30)).clamp_max(MAX_RATIO-1)
    down = 1-(requested/other.clamp_min(1.e-30)).clamp_max(donor)
    mean_factor = 1+(RATIO**2-1)*dc/(dc+rest).clamp_min(1.e-30)
    return (up*mean_factor/down).sqrt(), p*(up-1)


def power_ratio(parts, fraction, *, receiving):
    if fraction is None:
        return torch.full_like(parts[0], FIXED), None
    return allocation(*parts, fraction, receiving=receiving)


def map_section(model, code, live, cue, variance, fraction):
    """只使用本端的码字或带噪观测，逐块计算倍率。返回的统计量仅用于离线核对。"""
    x, mean, count = grouped(code, live)
    common = model.basis[:, :model.rank]
    axes = model.axes(model.shared(), model.choose(cue, mean, count, variance))
    parts = components(x, mean, count, live, common, axes, variance)
    ratio, target = power_ratio(parts, fraction, receiving=variance is not None)
    wave, scale = gain_map(x, mean, count, live, common, axes,
                           ratio[:, None, None].expand_as(count), variance)
    stats = dict(ratio=ratio, scale=scale)
    if variance is None:
        total = x.square().sum((1, 2, 3))
        y, mu, _ = grouped(wave, live)
        after = components(y, mu, count, live, common, axes, None)[0]
        moved = after-parts[0]
        drift = (wave.square().sum((1, 2))-total).abs()
        if target is not None:
            drift = torch.maximum(drift, (moved-target*total).abs())
        stats.update(energy=total, moved=moved, drift=drift/total.clamp_min(1.e-24))
    return wave, stats
