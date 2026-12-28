"""固定训练场景共有的初始方向，利用前档波形的组内离散程度调整增强段。"""
import torch
from torch import nn

from .coordinated_direction import (CoordinatedDirection, FIXED, MAX_SINE,
                                    direction_loss)
from .independent_direction import LOCAL
from .mean_direction_model import grouped
from .mean_power import gain_map


def prefix_moments(wave, count, variance):
    """本组已交付的前档码字均值和逐分量方差。尾组只统计有效点。"""
    n = count.clamp_min(1)
    x = wave.unflatten(1, (-1, LOCAL))
    mask = torch.arange(LOCAL, device=x.device) < count
    x = x.masked_fill(~mask[..., None], 0.)
    mean = x.sum(2)/n
    spread = x.square().sum(2)/n-mean.square()
    if variance is not None:
        # n 作分母时中心化后的噪声能量为 (n-1)/n 倍，保留有符号估计避免截断偏差。
        spread = spread-variance*(1-1/n)
    return mean, spread.masked_fill(count <= 1, 0.)


class AnchoredDirection(CoordinatedDirection):
    """每个四维子空间保留一个公共轴。仅学习各组相对该轴的偏移。"""

    def __init__(self, stage, basis=None, *, public=False):
        super().__init__(stage, basis)
        del self.rotation
        self.public = public
        features = 2*(self.prefix_width+self.width)+2
        self.local = nn.Sequential(nn.Linear(2*features, 128), nn.SiLU(),
                                   nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3*self.rank))
        nn.init.normal_(self.local[-1].weight, std=.002)
        nn.init.zeros_(self.local[-1].bias)

    def shared(self):
        return self.basis

    def choose(self, prefix, mean, count, variance):
        if self.public:
            coef = mean.new_zeros(*mean.shape[:-1], self.rank, 4)
            coef[..., 0] = 1.
            return coef
        if prefix.shape != (len(mean), mean.size(1)*LOCAL, self.prefix_width):
            raise ValueError('需要按本段有效高斯重排的逐点前档波形')
        # 前档在此层开始前已经确定。接收端直接使用其带噪波形，避免依赖本段逆变换。
        prior, spread = prefix_moments(prefix, count, variance)
        cue = mean @ self.basis
        if variance is not None:
            cue = cue*self.inverse
        size = count.sum(1, keepdim=True).clamp_min(1)
        power = cue.square()
        if variance is not None:
            power = power-variance*self.inverse.square()/count.clamp_min(1)
        # 本段的差异分量求和为零，均值只经历固定变换和整块缩放。
        # 组间相对能量可消去未知尺度，不将发送端独有的差异能量送给接收端。
        avg = ((count*power).sum(1, keepdim=True).mean(-1, keepdim=True)/size).clamp_min(1.e-10)
        x = torch.cat((prior, spread, cue*avg.rsqrt(), power/avg,
                       count/LOCAL, size.expand_as(count)/prefix.size(1)), -1)
        x = x.masked_fill(count == 0, 0.)
        block = (x*count).sum(1, keepdim=True)/size
        raw = self.local(torch.cat((x, block.expand_as(x)), -1).asinh()).unflatten(-1, (self.rank, 3))
        tail = MAX_SINE*raw*torch.rsqrt(1+raw.square().sum(-1, keepdim=True))
        return torch.cat(((1-tail.square().sum(-1, keepdim=True)).sqrt(), tail), -1)

    def apply_link(self, code, live, prefix, variance=None):
        x, mean, count = grouped(code, live)
        a = self.choose(prefix, mean, count, variance)
        axes = self.axes(self.basis, a)
        y, scale = gain_map(x, mean, count, live, self.basis[:, :self.rank], axes,
                            torch.full_like(count, FIXED), variance)
        return y, a, scale

    def transfer(self, code, live, prefix, variance=None, *, base=None):
        return self.apply_link(code, live, prefix, variance)[:2]


def paired(model, code, live, prefix, eps, variance, generator, *, observed_prefix=None, noise_std=None):
    """模拟两次独立接收。主观测可复用整场景实际收到的前档。"""
    sent, u, scale = model.apply_link(code, live, prefix)
    _, mu, count = grouped(sent, live)
    std = variance**.5 if noise_std is None else noise_std

    def noisy(x, sigma):
        return x+torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)*sigma

    if observed_prefix is None:
        observed_prefix = noisy(prefix, std)
    recovered, v, estimate = model.apply_link(sent+eps, live, observed_prefix, variance)
    v2 = model.choose(noisy(prefix, std), noisy(mu, std*count.clamp_min(1).rsqrt()), count, variance)
    residual, penalty, metrics = direction_loss(model, code, live, recovered, count, u, v, v2, stable=True)
    with torch.no_grad():
        # 轴首分量恒正，直接记录各组相对平均轴的偏差，避免用接近 1 的重合度反推差异。
        w = (count > 1).to(u.dtype).unsqueeze(-1)
        w = w/w.sum().clamp_min(1.)
        center = (w*u).sum((0, 1))
        scatter = ((u-center).square()*w).sum().div(model.rank).sqrt()
        extra = torch.stack((scale.square().mean(), (scale-estimate).square().mean().sqrt(), scatter))
    return residual, penalty, torch.cat((metrics, extra))


@torch.no_grad()
def projection_cost(model, source, seed):
    """复用半归一化探针，交换两种方向的整块缩放，分解一阶误差变化。"""
    from .enhancement_direction_audit import gram_parts, ideal_cost, mass

    code, live, prefix, rows = source.draw(torch.Generator().manual_seed(seed))
    common = model.basis[:, :model.rank]
    x, mu, count = grouped(code, live)
    _, coef, scale = model.apply_link(code, live, prefix)
    axes = model.axes(model.basis, coef)
    _, original = gain_map(x, mu, count, live, common, common, torch.full_like(count, FIXED), None)
    size = source.response_chunk or len(rows)
    while True:
        try:
            parts = []
            for i, idx in enumerate(rows.split(size)):
                sl = slice(i*size, (i+1)*size)
                g = source.factors.index_select(0, idx.flatten()).to(code)
                mean, diff = gram_parts(g.view(len(idx), live.size(1), 64, model.width), live[sl])
                del g
                s, t = original[sl].square(), scale[sl].square()
                one = torch.ones_like(s)
                a = ideal_cost(mean, diff, common, common, one).sum(1)
                b = ideal_cost(mean, diff, common, axes[sl], one).sum(1)
                total = (mass(mean)+mass(diff)).sum(1)
                parts.append(torch.stack([total, a*s, b*t, .5*(a-b)*(s+t), .5*(s-t)*(a+b)]).sum(1))
            break
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size//2)
            print('projection audit OOM, retry', size, flush=True)
        torch.cuda.empty_cache()
    sums = torch.stack(parts).sum(0)
    return dict(zip(('public_ratio', 'local_ratio', 'direction_saved', 'normalization_saved'),
                    (sums[1:]/sums[0].clamp_min(1.e-20)).tolist(), strict=True))
