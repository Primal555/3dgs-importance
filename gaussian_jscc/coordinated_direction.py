"""用实际前档的组均值和本段均值，在共享正交基上协调增强段的保护方向。"""
import torch
from torch import nn

from .block_direction import RATIO
from .independent_direction import LOCAL
from .mean_direction_model import grouped
from .mean_power import gain_map


VERSION = 'g2_coordinated_enhancement_v1'
FIXED = 1.45
MAX_SINE = .5  # 每条局部方向偏离公共轴最多 30 度。
CONSISTENCY = .20


def wire_mean(prefix, live):
    """按当前增强段的点序分组。低档独有的点和补齐行都不加入本段均值。"""
    return grouped(prefix, live)[1]


def similarity(a, b):
    # 不同轴拥有互相正交的四维空间，投影重叠只包含对应轴的项。
    return (a*b).sum(-1).square().mean(-1)


@torch.no_grad()
def average_projection(coefs, valid):
    """先以双精度累加投影矩阵，再按有效组数归一，避免大量近似相同的方向产生累加偏差。"""
    f = coefs.flatten(0, 1)
    outer = f.unsqueeze(-1)*f.unsqueeze(-2)
    total = (outer*valid.reshape(-1, 1, 1, 1)).sum(0, dtype=torch.float64)
    return total/valid.sum().clamp_min(1)


class CoordinatedDirection(nn.Module):
    """每条公共轴及其三个正交补方向构成一组。两端共享基，只读取各自收到或发出的波形。"""

    def __init__(self, stage, basis=None):
        super().__init__()
        if stage not in (1, 2, 3):
            raise ValueError('方向保护需要 q1、q2 或 q3')
        self.stage = stage
        self.width = w = 16*stage
        self.rank = r = w//4
        self.prefix_width = (0, 16, 48)[stage-1]
        if basis is None:
            basis = torch.eye(w)
        eye = torch.eye(w, device=basis.device, dtype=basis.dtype)
        if basis.shape != (w, w) or not torch.allclose(basis.T @ basis, eye, atol=2.e-5):
            raise ValueError('公共投影初始基必须正交')
        self.register_buffer('basis', basis.detach().clone())
        self.register_buffer('eye', torch.eye(w), persistent=False)
        inverse = torch.ones(w)
        inverse[:r] = 1/RATIO
        self.register_buffer('inverse', inverse, persistent=False)
        self.rotation = nn.Parameter(torch.zeros(w, w))
        self.local = nn.Sequential(nn.Linear(2*(self.prefix_width+w), 128), nn.SiLU(),
                                   nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3*r))
        nn.init.normal_(self.local[-1].weight, std=.002)
        nn.init.zeros_(self.local[-1].bias)

    def shared(self):
        # Cayley 变换使可训练的公共基始终保持正交。组均值自身沿用固定的可逆映射。
        k = self.rotation-self.rotation.T
        rotation = torch.linalg.solve_ex(self.eye-k, self.eye+k).result
        return self.basis @ rotation

    def evidence(self, prefix, mean, count, variance):
        if prefix.shape != (*mean.shape[:-1], self.prefix_width):
            raise ValueError('前档组均值与当前档不匹配')
        # 撤销均值的公共投影。只在本段需要消去尚未确定的整块倍率。
        cue = mean @ self.basis
        if variance is not None:
            cue = cue*self.inverse
        energy = count*cue.square().sum(-1, keepdim=True)
        if variance is not None:
            energy = energy-variance*(self.width-self.rank+self.rank/RATIO**2)*(count > 0)
        size = count.sum(1, keepdim=True).clamp_min(1)
        rms = (energy.sum(1, keepdim=True)/(self.width*size)).clamp_min(1.e-10).sqrt()
        # 先平均再做非线性映射，避免把一整块内的噪声强度作为分辨收发端的特征。
        x = torch.cat((prefix, cue/rms), -1).masked_fill(count == 0, 0.)
        block = (x*count).sum(1, keepdim=True)/size
        return torch.cat((x, block.expand_as(x)), -1).asinh()

    def choose(self, prefix, mean, count, variance):
        raw = self.local(self.evidence(prefix, mean, count, variance)).unflatten(-1, (self.rank, 3))
        tail = MAX_SINE*raw*torch.rsqrt(1+raw.square().sum(-1, keepdim=True))
        first = (1-tail.square().sum(-1, keepdim=True)).sqrt()
        return torch.cat((first, tail), -1)

    def axes(self, base, coefs):
        return torch.einsum('wkr,...rk->...wr', base.reshape(self.width, 4, self.rank), coefs)

    def transfer(self, code, live, prefix, variance=None, *, base=None):
        x, mean, count = grouped(code, live)
        coefs = self.choose(prefix, mean, count, variance)
        frame = self.axes(self.shared() if base is None else base, coefs)
        ratio = torch.full_like(count, FIXED)
        wave, _ = gain_map(x, mean, count, live, self.basis[:, :self.rank], frame, ratio, variance)
        return wave, coefs


def paired_directions(model, code, live, prefix, eps, variance, generator):
    """主支路对整段施加真实 AWGN。第二份独立观测只需抽样均值噪声，方差除以有效点数。"""
    base = model.shared()
    sent, u = model.transfer(code, live, prefix, base=base)
    _, mu, count = grouped(sent, live)
    std = (variance/count.clamp_min(1)).sqrt()

    def noisy_mean(x):
        noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
        return (x+noise*std).masked_fill(count == 0, 0.)

    recovered, v = model.transfer(sent+eps, live, noisy_mean(prefix), variance, base=base)
    v2 = model.choose(noisy_mean(prefix), noisy_mean(mu), count, variance)
    return direction_loss(model, code, live, recovered, count, u, v, v2)


def axis_misalignment(a, b):
    """单位轴的 sin²θ。先求轴差再平方，近似重合时保留损失和切向梯度。"""
    return .25*((a-b).square().sum(-1)*(a+b).square().sum(-1)).mean(-1)


def direction_loss(model, code, live, recovered, count, u, v, v2, *, stable=False):
    valid = count.squeeze(-1) > 1
    w = valid.to(code.dtype)
    w = w/w.sum().clamp_min(1.)
    if stable:
        distance = .5*(axis_misalignment(u, v)+axis_misalignment(u, v2))
        penalty = (w*distance).sum()
        alignment = 1.-distance.detach()
    else:
        alignment = .5*(similarity(u, v)+similarity(u, v2))
        penalty = (w*(1.-alignment)).sum()
    with torch.no_grad():
        # 比较随机配对和同组配对，避免把所有组都输出同一方向误判成内容协调。
        product = average_projection(u, valid)*average_projection(v, valid)
        unrelated = (product.sum()/model.rank).to(code.dtype)
        rx_pair = (w*similarity(v, v2)).sum()
        anchor = (w*u[..., 0].square().mean(-1)).sum()
        stats = torch.stack(((w*alignment).sum(), rx_pair, unrelated, anchor))
    return (recovered-code).masked_fill(~live[..., None], 0.), penalty, stats
