"""双分支 q1 的接收端保护恢复。仅训练目标可访问真实方向、增益及噪声。"""
import math
from typing import NamedTuple

import torch
from torch import nn

from .attribute_neighborhood import neighborhood
from .data import Geometry
from .direction_distillation import transfer_amount
from .directional_power import energy, project, recover, transfer
from .online_geometry_scene import BLOCK
from .pointnet_context import gather


WIDTH = 16
SNR = 10.
SIGMA = math.sqrt(.5 * 10**(-SNR/10))


class Context(NamedTuple):
    """全 q1 收包的几何邻居、有效槽位和块增益。"""
    live: torch.Tensor
    ids: torch.Tensor
    valid: torch.Tensor
    position: torch.Tensor
    log_gain: torch.Tensor

    def select(self, rows):
        return Context(*(v[rows] for v in self))


@torch.no_grad()
def received_context(attr, rx, n, chunk):
    """整场按接收顺序分块，缓存可跨噪声重用的图。"""
    attr.set_scene_geometry(Geometry(rx.frame[:3], rx.frame[3:], 16))
    size = (n+BLOCK-1)//BLOCK
    if len(rx.unit) != n or len(rx.gains) != size or BLOCK != 256:
        raise ValueError('q1 方向实验需要完整的 256 点接收块和有效增益')
    xyz = nn.functional.pad(rx.unit, (0, 0, 0, size*BLOCK-n)).view(size, BLOCK, 3)
    slots = torch.arange(size*BLOCK, device=xyz.device).view(size, BLOCK)
    live = slots < n
    parts = []
    for i in range(0, size, chunk):
        sl = slice(i, i+chunk)
        g = neighborhood(attr.neighbor, xyz[sl], live[sl])
        # 邻居索引是块内槽位，取值范围为 0..255。
        parts.append((g.ids.to(torch.uint8), g.valid, g.position))
    ids, valid, position = (torch.cat(t) for t in zip(*parts))
    return Context(live, ids, valid, position, rx.gains[:, :1].log2().unsqueeze(1))


class ProtectionReceiver(nn.Module):
    """每份观测独立推理。只汇聚同一份收包内相邻高斯的观测。"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(WIDTH+3, 128), nn.SiLU(), nn.Linear(128, 128))
        self.qkv = nn.Linear(128, 96, bias=False)
        self.spatial = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 4))
        self.fuse = nn.Sequential(nn.Linear(160, 192), nn.SiLU(), nn.Linear(192, 128))
        self.readout = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, WIDTH))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, received, context, sigma):
        """[独立观测数, 块数, 槽位数, I/Q]，sigma 为每份观测的噪声标准差。"""
        t, b, n, width = received.shape
        if width != WIDTH or context.live.shape != (b, n) or sigma.shape != (t,):
            raise ValueError('q1 收包、几何或噪声条件尺寸错误')
        active = context.live[None, ..., None]
        z = received.masked_fill(~active, 0.)
        gain = context.log_gain[None].expand(t, b, n, 1)
        level = sigma[:, None, None, None].expand(t, b, n, 1)
        own = self.stem(torch.cat((z, energy(z).log1p(), gain, level), -1))
        q, kv = self.qkv(own).split((32, 64), -1)
        # 只合并观测和批次两个维度，邻域查询不跨块、也不跨噪声样本。
        ids = context.ids.long()[None].expand(t, -1, -1, -1).flatten(0, 1)
        peers = gather(kv.flatten(0, 1), ids).unflatten(0, (t, b))
        k, v = peers.unflatten(-1, (2, 4, 8)).unbind(-3)
        dot = (q.unflatten(-1, (4, 8)).unsqueeze(3) * k).sum(-1) / math.sqrt(8)
        score = dot + self.spatial(context.position)[None]
        valid = context.valid[None, ..., None]
        weight = score.masked_fill(~valid, torch.finfo(score.dtype).min).softmax(3)*valid
        message = (v * weight[..., None]).sum(3).flatten(-2)
        hidden = own + self.fuse(torch.cat((own, message), -1))
        # 无噪声时发送端也变换了信号，恢复量不能乘以 sigma。
        return (z + self.readout(hidden)).masked_fill(~active, 0.)


class Protection(NamedTuple):
    sent: torch.Tensor
    high_inv: torch.Tensor
    low_inv: torch.Tensor

    def select(self, rows):
        return Protection(*(v[rows] for v in self))

    def undo_noise(self, noise, basis):
        return self.low_inv*noise + (self.high_inv-self.low_inv)*project(noise, basis)


@torch.no_grad()
def protect(clean, basis, percent, chunk=32768):
    """沿用方向蒸馏回放 B 的逐点上限和能量预算，预先计算教师波形。"""
    parts = []
    sums = []
    for x, u in zip(clean.split(chunk), basis.split(chunk), strict=True):
        frame = u.double()
        amount = transfer_amount(x.double(), frame, percent)
        sent, hi, lo, _ = transfer(x, frame, amount)
        restored = recover(sent, frame, hi, lo)
        if not torch.allclose(restored, x, rtol=2.e-6, atol=2.e-6):
            raise ValueError('高质量方向的无噪声回放不一致')
        parts.append((sent, hi.reciprocal().float(), lo.reciprocal().float()))
        sums.append(torch.stack((amount.sum(), energy(x.double()).sum())))
    moved, total = torch.stack(sums).sum(0)
    return Protection(*(torch.cat(t) for t in zip(*parts))), float(100*moved/total)


def pair_losses(receiver, ctx, sigma, clean, protected, basis, eps):
    """中心与有限无噪声约束信号。半差只监督逆变换对噪声的作用。"""
    sent = protected.sent
    obs = torch.stack((sent+eps, sent-eps, sent))
    plus, minus, finite = receiver(obs, ctx, eps.new_tensor((sigma, sigma, 0.))).unbind()
    with torch.no_grad():
        true_noise = protected.undo_noise(eps, basis)
        # 分母是原样交给接收端时的修正量平方和，两项均以恒等映射的误差为单位。
        ds = (sent-clean).square().sum().clamp_min(1.e-12)
        dn = (true_noise-eps).square().sum().clamp_min(1.e-12)
    center = ((plus+minus)*.5-clean).square().sum()/ds
    noiseless = (finite-clean).square().sum()/ds
    noise = ((plus-minus)*.5-true_noise).square().sum()/dn
    return (center+noiseless)*.5, noise, center.detach(), noiseless.detach()


def balanced_backward(signal, noise, params):
    """每步在全部接收参数上等化两个梯度范数并记录方向。权重和为 2。"""
    params = tuple(params)
    a = torch.autograd.grad(signal, params, retain_graph=True)
    b = torch.autograd.grad(noise, params)
    aa, bb, ab = (
        torch.stack([torch.dot(x.flatten(), y.flatten()) for x, y in zip(g, h)]).sum()
        for g, h in ((a, a), (b, b), (a, b)))
    sa, sb = aa.sqrt(), bb.sqrt()
    denom = (sa+sb).clamp_min(1.e-20)
    # 单个目标已经完全拟合时保留另一项更新。
    wa = torch.where(sa*sb > 0, 2*sb/denom, torch.ones_like(sa))
    wb = torch.where(sa*sb > 0, 2*sa/denom, torch.ones_like(sb))
    for p, x, y in zip(params, a, b):
        p.grad = x*wa + y*wb
    return dict(signal_grad=sa, noise_grad=sb, signal_weight=wa, noise_weight=wb,
                grad_cos=ab/(sa*sb).clamp_min(1.e-20))
