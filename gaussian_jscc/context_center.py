"""训练中心精修的末三个复符号。接收端只使用已知网络、接收码字和粗中心后验。"""
import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .center_link import noise

RESOLUTION = 262144
ARMS = {'dense6': 6, 'learned6': 6, 'dense9': 9, 'learned9': 9}


class CenterTail(nn.Module):
    """连续位置的正弦激活网络。每轴独立分配三个单位功率复符号。"""
    def __init__(self):
        super().__init__()
        self.frequency = nn.Linear(1, 24)
        self.mapping = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 6))
        nn.init.normal_(self.frequency.weight, std=65536.)
        nn.init.uniform_(self.frequency.bias, -math.pi, math.pi)

    def forward(self, unit):
        h = torch.sin(self.frequency(unit.unsqueeze(-1)-.5))
        return F.normalize(self.mapping(h), dim=-1)*math.sqrt(3.)


def subset(rx, ids):
    return replace(rx, coarse=rx.coarse[ids], direct=rx.direct[ids], tree=rx.tree[ids])


@torch.no_grad()
def tables(fine, frozen_tail=None):
    if fine.joint:
        raise ValueError('精修实验要求各轴等功率')
    table = fine.curve.dictionary()
    grid = torch.linspace(0., 1., RESOLUTION+1, device=table.device)
    lookup = table, fine.curve.encode(grid, table)
    if frozen_tail is None:
        return lookup
    if frozen_tail.training or any(p.requires_grad for p in frozen_tail.parameters()):
        raise ValueError('仅在中心网络冻结后可以缓存候选波形')
    # 频率很高。保持与接收端完全相同的矩阵形状，避免不同 GEMM 内核的相位误差。
    size = 32*3*1025
    padded = torch.nn.functional.pad(grid, (0, -len(grid) % size))
    waves = [frozen_tail(x).reshape(-1, 6) for x in padded.view(-1, 32, 3, 1025)]
    return (*lookup, torch.cat(waves)[:len(grid)])


def transmit(fine, table, net, target, span, db, seed, k):
    if k not in (6, 9) or target.ndim != 2 or target.shape[1] != 3:
        raise ValueError('中心链路的预算或形状无效')
    z = fine.encode(target, table, span, 10.**(-db/10.))
    # 与原链路按最长前缀取相同噪声，只有前 k 个复符号实际发送。
    y = z[..., :2*k] if net is None else torch.cat((z[..., :2*k-6], net(target)), -1)
    return y+noise(z, seed+12, db)[..., :2*k]


def receive(fine, dense, net, signal, rx, tail_grid=None):
    width = signal.shape[-1]
    if width not in (12, 18) or signal.shape[:2] != rx.coarse.shape or not rx.power > 0:
        raise ValueError('接收窗口、码字或估计功率无效')
    # 保持原解码窗口的两个端点，所有对照使用相同积分步长。
    base = (rx.coarse.clamp(0., 1.)*32768).round().long()*8
    ids = base[..., None]+torch.arange(-512, 513, device=base.device)
    safe = ids.clamp(0, RESOLUTION)
    grid = safe.float()/RESOLUTION
    cut = width if net is None else width-6
    score = (dense[:, :cut][safe]*signal[..., None, :cut]).sum(-1)
    if net is not None:
        candidates = net(grid) if tail_grid is None or len(grid) != 32 else tail_grid[safe]
        score = score+(candidates*signal[..., None, cut:]).sum(-1)
    features = torch.stack((torch.log1p(4096*(rx.direct-rx.tree).abs()),
                            torch.full_like(rx.coarse, rx.power), torch.full_like(rx.coarse, width/18)), -1)
    precision = fine.precision(features).squeeze(-1).clamp(-8., 8.).exp()
    penalty = .5*((grid-rx.coarse[..., None])*4096).square()*precision[..., None]
    mass = (score*(2./rx.power)-penalty).masked_fill(ids != safe, -torch.inf).softmax(-1)
    # 对局部残差积分，减少 float32 在大绝对坐标上的舍入。
    return rx.coarse+(mass*(grid-rx.coarse[..., None])).sum(-1)


def receive_batched(fine, dense, net, signal, rx, batch=32, tail_grid=None):
    out = []
    for i in range(0, len(signal), batch):
        sl = slice(i, i+batch)
        out.append(receive(fine, dense, net, signal[sl], subset(rx, sl), tail_grid))
    return torch.cat(out)


def estimate(fine, lookup, net, target, span, rx, db, seed, k, batch=32):
    table, dense = lookup[:2]
    tail_grid = lookup[2] if len(lookup) == 3 else None
    signal = transmit(fine, table, net, target, span, db, seed, k)
    return receive_batched(fine, dense, net, signal, rx, batch, tail_grid), signal.numel()//2


def risk(estimate, truth):
    # 以 XYZ16 的格距度量，训练时保留大偏移样本的梯度。
    squared = ((estimate-truth)*65535.).square().flatten()
    return torch.log1p(squared).mean()+.05*torch.log1p(squared.topk(max(1, len(squared)//50)).values).mean()


def ledger(fields, n, k, measured):
    if k not in (6, 9) or fields['refinement'] != n*18 or measured != 3*n*k:
        raise ValueError('共享中心的实发复符号数与账本不一致')
    return dict(fields, refinement=measured)
