"""双分支 G2 上的两项冻结检查。按段约束能量，按终点求 q1 保护参数的梯度。"""
import math

import torch

from .independent_direction import LOCAL
from .progressive_power import differentiable_transform, section


# 混档仅为 q1 保护检查提供训练梯度。共享矩阵只读三个整档的训练视角。
ENDPOINTS = ('q1', 'q2', 'q3', 'mixed')
VERSION = 'g2_power_cross_v1'


def moments(code, response, ids, blocks):
    """按物理块的渲染敏感度加权。空段没有贡献，码字二阶矩包含组均值。"""
    if len(code) != len(response) or code.shape[-1] != response.shape[-1] or len(ids) != len(code):
        raise ValueError('码字、雅可比列和物理块行号必须一致')
    # 高斯点数远大于段宽。先求每块的迹，再做一次矩阵乘法。
    x = code.double()
    j = response.double()
    totals = x.new_zeros(blocks, 2)
    totals.index_add_(0, ids, torch.stack((x.square().sum(-1), j.square().sum((1, 2))), 1))
    e, s = totals.unbind(1)
    if ((e == 0) & (s > 0)).any():
        raise ValueError('存在零能量但渲染响应非零的段')
    w = (s / e.clamp_min(1.e-30))[ids]
    jac = j.flatten(0, 1)
    return x.T @ (x*w[:, None]), jac.T @ jac


def _power(value, p):
    eig, vec = torch.linalg.eigh((value+value.T)*.5)
    if not torch.isfinite(eig).all() or eig[-1] <= 0 or eig[0] < -1.e-8*eig[-1]:
        raise ValueError('二阶矩必须为非零半正定矩阵')
    return (vec*eig.clamp_min(eig[-1]*1.e-9).pow(p)) @ vec.T


def shared_maps(c, s):
    """求解 M C M = S，T 为 M 的正平方根。单位行列式只为数值稳定。"""
    c, s = c.double(), s.double()
    root, inv = _power(c, .5), _power(c, -.5)
    m = inv @ _power(root @ s @ root, .5) @ inv
    t = _power(m, .5)
    spectrum = torch.linalg.eigvalsh(t)
    ratio = float(spectrum[-1]/spectrum[0])
    t = t / spectrum.log().mean().exp()
    alpha = math.log(1.45)/math.log(ratio) if ratio > 1.45 else 1.
    return {'cap145': _power(t, alpha), 'free': t}


class SharedLink:
    """对每块的当前增量段做收发。共享矩阵随模型预装，接收不读原始能量。"""

    def __init__(self, matrix):
        eig = torch.linalg.eigvalsh(matrix.double())
        if not torch.isfinite(eig).all() or eig[0] <= 0:
            raise ValueError('保护矩阵必须正定')
        self.forward = matrix.float()
        self.inverse = torch.linalg.inv(matrix.double()).float()
        self.lo, self.hi = eig[0].float(), eig[-1].float()
        self.trace = self.inverse.double().square().sum()

    @staticmethod
    def energy(x, live):
        return x.masked_fill(~live[..., None], 0.).double().square().sum((1, 2))

    def send(self, code, live):
        y = (code @ self.forward).masked_fill(~live[..., None], 0.)
        e = self.energy(code, live)
        scale = torch.where(e > 0, (self.energy(y, live)/e.clamp_min(1.e-30)).sqrt(), 1.).float()
        return y/scale[:, None, None], scale

    def receive(self, observation, live, variance):
        z = (observation @ self.inverse).masked_fill(~live[..., None], 0.)
        noise = live.sum(1).double()*variance
        numerator = self.energy(observation, live)-noise*z.size(-1)
        denominator = self.energy(z, live)-noise*self.trace
        valid = (numerator > 0) & (denominator > 0)
        estimate = torch.where(valid, numerator/denominator.clamp_min(1.e-30), 1.)
        estimate = estimate.sqrt().float().clamp(min=self.lo, max=self.hi)
        return z*estimate[:, None, None], estimate, ~valid


def centered_gram(g, live):
    """q1 的可学习轴只作用于每 16 个点去均值后的差异。相机及探针对应的列保持配对。"""
    padded = g.new_zeros(*live.shape, *g.shape[1:])
    padded[live] = g
    x = padded.unflatten(1, (-1, LOCAL))
    mask = live.unflatten(1, (-1, LOCAL))[..., None, None]
    x = (x-x.sum(2, keepdim=True)/mask.sum(2, keepdim=True).clamp_min(1))*mask
    x = x.flatten(2, 3)
    return x.transpose(-1, -2) @ x


@torch.enable_grad()
def q1_gradient(bank, code, tiers, counts, noise, variance, upstream):
    """整条链反传。增强段可通过发送及接收时读到的 q1 波形改变自身方向。"""
    sent = differentiable_transform(code, tiers, counts, bank, None, len(counts))
    received = differentiable_transform(sent+noise, tiers, counts, bank, variance, len(counts))
    g = torch.autograd.grad(received, tuple(bank[0].parameters()), upstream)
    return torch.cat([x.flatten() for x in g]), sent.detach(), received.detach()


def vector(model):
    return torch.cat([x.detach().flatten() for x in model.parameters()])


@torch.no_grad()
def move_q1(model, origin, delta):
    """始终基于同一份参数做一次虚拟更新。"""
    target = origin + delta
    if target.numel() != sum(p.numel() for p in model.parameters()) or not torch.isfinite(target).all():
        raise ValueError('q1 虚拟参数不匹配')
    offset = 0
    for p in model.parameters():
        p.copy_(target[offset:offset+p.numel()].view_as(p))
        offset += p.numel()


def comparison_steps(grads, reference, relative=.001):
    x = torch.stack([grads[k] for k in ENDPOINTS]).double()
    lengths = x.norm(dim=1, keepdim=True)
    if (lengths == 0).any() or not torch.isfinite(lengths).all() or not 0 < relative < 1:
        raise ValueError('虚拟步要求有限且非零的梯度和步长')
    unit = x/lengths
    return dict(zip(ENDPOINTS, (-relative*reference.double().norm()*unit).float())), (unit @ unit.T).tolist()
