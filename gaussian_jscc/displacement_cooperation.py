"""在已有第三轮的 I/Q 槽内联合编码同一棵小树的三维位移。"""
import math

import numpy as np
import torch
from torch import nn

from .detail_reliability import provisional
from .sibling_position_channel import tree_sizes


def tree_index(counts, device):
    """还原 4、2、1 三层的行号。尾组只用真实的 1、2 或 4 点，不跨块借点。"""
    groups, _ = tree_sizes(counts)
    slots = np.full((len(groups), 7), -1, dtype=np.int64)
    offset = 0
    for level, start in enumerate((0, 4, 6)):
        lengths = groups >> (level+1)
        rows, cols = np.nonzero(np.arange(4 >> level)[None, :] < lengths[:, None])
        slots[rows, start+cols] = np.arange(offset, offset+len(rows))
        offset += len(rows)
    owner, position = np.nonzero(slots >= 0)
    order = np.argsort(slots[owner, position])
    return tuple(torch.as_tensor(a, device=device) for a in (slots, owner[order], position[order]))


def expand(logs, sizes, n):
    return torch.repeat_interleave(logs, sizes, dim=0, output_size=n)


class GroupMessage(nn.Module):
    """两组完全同宽。单条对照只读本条位移，协同组汇聚同组其余位移。"""

    def __init__(self, width, outputs, shared):
        super().__init__()
        self.shared = shared
        self.embed = nn.Sequential(nn.Linear(width+8, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, outputs))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, counts, snr):
        slots, owner, pos = tree_index(counts, x.device)
        if len(owner) != len(x):
            raise ValueError('位移条数与公开树结构不符')
        condition = x.new_full((len(x), 1), (snr-10.)/5.)
        slot = (pos[:, None] == torch.arange(7, device=x.device)).to(x)
        local = self.embed(torch.cat((x, slot, condition), 1))
        if self.shared and len(local):
            valid = slots >= 0
            members = local[slots.clamp_min(0)].masked_fill(~valid[..., None], 0.)
            # 按组汇总，不依赖 Morton 块在批次中的位置。
            pooled = members.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
            context = pooled[owner]
        else:
            context = local
        return self.head(torch.cat((local, context), 1))


class DisplacementCooperation(nn.Module):
    """发送端对第三轮做单位模旋转，接收端用实收证据恢复原解码器的输入。"""

    def __init__(self, shared):
        super().__init__()
        self.sender = GroupMessage(3+3+6, 3, shared)
        self.receiver = GroupMessage(9+3+6, 6, shared)

    def transmit(self, leaves, counts, db):
        if len(leaves) != 3:
            raise ValueError('需要三层位移')
        features = [torch.cat((2*x-1, expand(logs, sizes, len(x))/16., iq.flatten(1)), 1)
                    for x, logs, sizes, iq in leaves]
        phase = self.sender(torch.cat(features), counts, db)
        raw = torch.cat([entry[-1] for entry in leaves])
        perpendicular = torch.stack((-raw[..., 1], raw[..., 0]), -1)
        coded = phase.cos()[..., None]*raw + phase.sin()[..., None]*perpendicular
        return coded.split([len(x) for x in features])

    def receive(self, fields, counts, logs, power):
        if len(fields) != 3 or len(logs) != 3 or power <= 0:
            raise ValueError('需要三层实收位移与估计噪声功率')
        features = []
        for (j, sizes, obs, refs, values, prior), scale in zip(fields, logs):
            # 前两轮保持原样，可独立产生位置、峰值和方差。只读恢复后的量程。
            if len(obs):
                approx = provisional(obs[:, :-2], refs[:, :-2], values, prior, power).flatten(1)
            else:
                approx = obs.new_empty((0, 9))
            features.append(torch.cat((approx, expand(scale, sizes, len(approx))/16.,
                                       obs[:, -2:].reshape(-1, 6)), 1))
        delta = self.receiver(torch.cat(features), counts, -10.*math.log10(power))
        result = []
        for entry, change in zip(fields, delta.split([len(x) for x in features])):
            j, sizes, obs, refs, values, prior = entry
            restored = torch.cat((obs[:, :-2], obs[:, -2:]+change.reshape(-1, 2)), 1)
            result.append((j, sizes, restored, refs, values, prior))
        return result


def leaf_errors(prediction, target, span, counts):
    """去掉同组整体平移，单独衡量最细三层在真实空间中的位移误差。"""
    lengths, _ = tree_sizes(counts)
    group = np.repeat(np.arange(len(lengths)), lengths)
    col = np.arange(len(group)) - (lengths.cumsum()-lengths)[group]
    flat = torch.as_tensor(8*group + col, device=prediction.device)
    err = (prediction-target)*span
    grouped = err.new_zeros((8*len(lengths), 3)).index_copy(0, flat, err).view(-1, 8, 3)
    mean = grouped.sum(1) / err.new_tensor(lengths)[:, None]
    residual = err-mean[torch.as_tensor(group, device=err.device)]
    return residual.square().sum(-1)
