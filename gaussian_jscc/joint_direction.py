"""三档共同使用块内能量守恒的方向变换，训练与交付复用同一组收发运算。"""
from dataclasses import dataclass

import torch

from .block_direction import RATIO
from .coordinated_direction import FIXED
from .efficient_direction import EfficientDirection, MAX_ANGLE
from .independent_direction import LOCAL
from .mean_direction_model import grouped
from .mean_power import gain_map
from .pair_frame import BLOCK, CHUNK


VERSION = 'split_g2_joint_direction_v1'


def protocol():
    return dict(version=VERSION, ranks=[4, 8, 12], mean_gain=RATIO, difference_gain=FIXED,
                group=LOCAL, block=BLOCK, max_angle=MAX_ANGLE, gain_head=False,
                order='fixed delivery plan, pair_frame.source_order, then actual segment participants',
                power='preserve each block and increment independently, no extra symbols',
                prefix='transmitted wave at TX, actual received wave before inversion at RX',
                active='all updates including finite, protection optimizer on every AWGN update',
                bootstrap='online VJP of normalized attributes and local black/white responses',
                render='online VJP of RGB from 4 of the current training cameras',
                sensitivity_exponents=[1., .5, .5], auxiliary_ratio=.20,
                auxiliary='ideal normalized noise cost + clean damage using noisy RX decision + direction mismatch',
                calibration='protection parameters only, after full replay, before global clipping')


def packet_order(plan):
    """原块内向量化复现 source_order。已按交付顺序排列的接收行再次排序仍保持原序。"""
    n, width = plan.shape
    if width > BLOCK or width < 1:
        raise ValueError('方向保护需要原物理块')
    labels = torch.nn.functional.pad(plan.long(), (0, BLOCK-width))
    slots = torch.arange(BLOCK, device=labels.device).expand_as(labels)
    compact = (slots + BLOCK*(labels == 0)).argsort(1)
    pairs = compact.reshape(n, BLOCK//CHUNK, CHUNK//2, 2)
    a, b = labels.gather(1, compact).reshape_as(pairs).unbind(-1)
    both = b > 0
    pairs = torch.where(((a < b) & both).unsqueeze(-1), pairs.flip(-1), pairs)
    hi, lo = torch.maximum(a, b), torch.minimum(a, b)
    # 不满一对的最后一个点留在所有完整对之后，空槽排到最后。
    kind = torch.where(both, hi*(hi-1)//2 + lo-1, 6 + (a == 0).long())
    rank = (kind*(CHUNK//2) + torch.arange(CHUNK//2, device=labels.device)).argsort(-1)
    order = pairs.gather(2, rank.unsqueeze(-1).expand_as(pairs)).reshape(n, BLOCK)
    return order, labels.gather(1, order)


@dataclass
class Layout:
    ids: torch.Tensor
    live: torch.Tensor
    width: int

    @classmethod
    def for_stage(cls, order, labels, stage, width):
        # 每个增强段沿用整份计划的行序，只收集实际拥有该段的行。
        slots = torch.arange(BLOCK, device=order.device)
        perm = (slots + BLOCK*(labels < stage)).argsort(1)
        return cls(order.gather(1, perm), labels.gather(1, perm) >= stage, width)

    def pack(self, x):
        x = torch.nn.functional.pad(x, (0, 0, 0, BLOCK-self.width)) if self.width < BLOCK else x
        y = x.gather(1, self.ids[..., None].expand(-1, -1, x.size(-1)))
        return y.masked_fill(~self.live[..., None], 0.)

    def unpack(self, x):
        return torch.zeros_like(x).scatter(1, self.ids[..., None].expand_as(x), x)[:, :self.width]


def transform(bank, segments, plan, variance=None, details=None):
    """两端各自做决定。发送端使用已经发出的前缀，接收端使用原始带噪前缀。"""
    order, labels = packet_order(plan)
    out = []
    for j, part in enumerate(segments):
        model = bank[j]
        layout = Layout.for_stage(order, labels, j+1, plan.shape[1])
        code = layout.pack(part)
        x, mean, count = grouped(code, layout.live)
        if j:
            prefix = torch.cat(out if variance is None else segments[:j], dim=-1)
            prefix = grouped(layout.pack(prefix), layout.live)[1]
        else:
            prefix = mean[..., :0]
        coeff = model.choose(prefix, mean, count, variance)
        axes = model.axes(model.shared(), coeff)
        ratio = torch.full_like(count, FIXED)
        wave, scale = gain_map(x, mean, count, layout.live, model.basis[:, :model.rank],
                               axes, ratio, variance)
        if details is not None and j+1 == len(segments) and torch.is_grad_enabled():
            if variance is None:
                details['direction_tx'] = (layout, code, wave, axes, scale, count, coeff, ratio)
            elif variance > 0:
                details['direction_rx'] = (axes, scale, coeff)
        out.append(layout.unpack(wave))
    return out


def layers():
    return torch.nn.ModuleList(EfficientDirection(i) for i in (1, 2, 3))
