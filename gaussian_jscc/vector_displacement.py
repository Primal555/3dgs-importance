"""把同一棵小树的全部三维位移映射为共享功率的三轮复码字。"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .center_detail import lengths_for, normalize
from .displacement_cooperation import expand, tree_index
from .sibling_position_channel import RATES


# 小树中从细到粗的三层节点数。单点没有需要传输的位移。
SPLITS = {2: (1, 0, 0), 4: (2, 1, 0), 8: (4, 2, 1)}


def budget(size):
    return sum(3*n*(k+2) for n, k in zip(SPLITS[size], RATES))


class VectorMap(nn.Module):
    """可学习的全连接变换和依赖整组几何的非线性调制。"""

    def __init__(self, size, transmit):
        super().__init__()
        width = 2*budget(size)
        side = (size-1)*3*(2 if transmit else 1)+1
        hidden = max(48, width)
        self.mix = nn.Linear(width, width, bias=False)
        self.context = nn.Sequential(nn.Linear(width+side, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 2*width))
        # 从原权重热启动。所有输出维度从第一步起都可以写入所有槽。
        nn.init.eye_(self.mix.weight)
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.transmit = transmit

    def forward(self, h, side):
        gain, offset = self.context(torch.cat((h, side), -1)).chunk(2, -1)
        value = self.mix(h)*(1+gain) + offset
        if self.transmit:
            # 输入的各段已按每个复符号单位功率归一化。保留该组的实际总能量，
            # 使恒等初始化时比例精确为 1，避免第二次归一化引入舍入误差。
            energy = h.square().sum(1, keepdim=True)
            actual = value.square().sum(1, keepdim=True)
            value = value * (energy / actual.clamp_min(1.e-20)).sqrt()
        return value


class VectorEndpoint(nn.Module):
    def __init__(self, transmit):
        super().__init__()
        self.maps = nn.ModuleDict({str(n): VectorMap(n, transmit) for n in SPLITS})

    def forward(self, bands, scales, counts, span, snr, source=None):
        # 行号由公开的块长唯一决定。每个输出仅对应一个有效节点，没有空槽上链。
        slots, _, _ = tree_index(counts, bands[0].device)
        lengths = slots.ge(0).sum(1)+1
        shift = span.clamp_min(1.e-12).log2()
        scale = torch.cat(scales) + shift - shift.mean()
        side = (scale-8.)/8.
        if source is not None:
            side = torch.cat((side, 2.*torch.cat(source)-1.), 1)
        h = torch.cat([F.pad(b, (0, 10-b.shape[-1])) for b in bands])
        targets, outputs = [], []
        for n, splits in SPLITS.items():
            rows = slots[lengths == n]
            if not len(rows):
                continue
            # 在四点尾组中，三个有效节点恰好位于槽 0、1、4。
            ids = torch.cat([rows[:, begin:begin+k] for begin, k in zip((0, 4, 6), splits) if k], 1)
            parts = [h[index, :, :2*(rate+2)].flatten(1)
                     for index, rate in zip(ids.split(splits, 1), RATES) if index.shape[1]]
            cond = torch.cat((side[ids].flatten(1), h.new_full((len(ids), 1), (snr-10.)/5.)), 1)
            vector = self.maps[str(n)](torch.cat(parts, 1), cond)
            pieces = vector.split([p.shape[1] for p in parts], 1)
            outputs.extend(F.pad(p.reshape(-1, 3, 2*(k+2)), (0, 10-2*(k+2)))
                           for p, k in zip(pieces, RATES))
            targets.extend(ix.flatten() for ix in ids.split(splits, 1) if ix.shape[1])
        if not outputs:
            return bands
        index = torch.cat(targets)
        if len(index) != len(h):
            raise ValueError('有效节点数量与位移条数不一致')
        out = torch.empty_like(h).index_copy(0, index, torch.cat(outputs))
        return [part[..., :b.shape[-1]] for b, part in zip(bands, out.split([len(b) for b in bands]))]


class VectorDisplacement(nn.Module):
    """完整的组级收发器。低层曲线作为可训练的特征展开和概率读出。"""

    def __init__(self, model):
        super().__init__()
        self.features = copy.deepcopy(model.net[:3]).requires_grad_(True)
        self.embeddings = copy.deepcopy(model.heads[:3]).requires_grad_(True)
        self.sender = VectorEndpoint(True)
        self.receiver = VectorEndpoint(False)
        self.diagnostics = {}

    def energy_report(self):
        report = {k: v.tolist() if torch.is_tensor(v) else v for k, v in self.diagnostics.items()}
        if not math.isclose(report['power'], 1., abs_tol=2.e-6):
            raise ValueError('组内复符号平均能量异常')
        return report

    def transmit(self, values, counts, span, db):
        source, scales, bands = [], [], []
        for j, (v, net, head) in enumerate(zip(values, self.features, self.embeddings)):
            sizes = lengths_for(counts, j, len(v)).to(v.device)
            x, logs = normalize(v, sizes)
            source.append(x)
            scales.append(expand(logs, sizes, len(x)))
            t = net.to_uniform(x, net.knots())
            a, b = head.encode(t, 2, head.width).chunk(2, -1)
            bands.append(torch.cat((net.encode(x, net.dictionary()), a[..., :2], b[..., :2]), -1))
        out = self.sender(bands, scales, counts, span, db, source)
        # 只记发送统计量。接收器从实收信号和恢复量程重新构造自己的输入。
        with torch.no_grad():
            power = torch.cat([b.reshape(-1, 2).square().sum(1) for b in out])
            change = sum((x-y).square().sum() for x, y in zip(out, bands))
            self.diagnostics = dict(leaf_uses=power.numel(), power=power.mean(), power_std=power.std(unbiased=False),
                                    projection_rms=(change/max(1, len(power))).sqrt(),
                                    round_power=torch.stack([torch.cat([x.reshape(-1, 2) for x in rr])
                                                             .square().sum(1).mean()
                                                             for rr in split_rounds(out)]))
        return split_rounds(out)

    def receive(self, fields, counts, logs, power, span):
        bands = [obs.view(-1, 3, obs.shape[-1]) for _, _, obs, *_ in fields]
        scales = [expand(log, entry[1], len(b)) for log, entry, b in zip(logs, fields, bands)]
        query = self.receiver(bands, scales, counts, span, -10.*math.log10(power))
        return [(j, sizes, y.flatten(0, 1), refs, values, prior)
                for y, (j, sizes, _, refs, values, prior) in zip(query, fields)]


def split_rounds(bands):
    return tuple(zip(*(b.split((2*k, 2, 2), -1) for b, k in zip(bands, RATES))))
