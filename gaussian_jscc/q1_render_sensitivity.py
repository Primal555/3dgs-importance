"""用关闭保护的接收结果测量敏感度，方向估计与功率决策分别优化。"""
from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .direction_distillation import DirectionSender, RANK, WIDTH, mlp, orthogonal_frame
from .pointnet_context import gather


class Inputs(NamedTuple):
    features: torch.Tensor
    hidden: torch.Tensor
    ids: torch.Tensor
    valid: torch.Tensor
    position: torch.Tensor
    active: torch.Tensor


class Prediction(NamedTuple):
    basis: torch.Tensor
    mass: torch.Tensor    # 四个方向和各向同性底噪各占的迹份额
    scale: torch.Tensor   # log(trace / 1e-8) / 4
    context: torch.Tensor

    def shape_matrix(self):
        u, m = self.basis, self.mass
        eye = torch.eye(WIDTH, device=u.device, dtype=u.dtype)
        return (u*m[..., None, :RANK]) @ u.transpose(-2, -1) + eye*(m[..., -1:, None]/WIDTH)

    def sensitivity(self, v):
        """任意单位向量 v 上的预计渲染扰动能量。"""
        p = (self.basis*v.unsqueeze(-1)).sum(-2)
        share = (p.square()*self.mass[..., :RANK]).sum(-1) + self.mass[..., -1]/WIDTH
        return share * (4*self.scale.squeeze(-1)).exp() * 1.e-8


class SensitivityEstimator(DirectionSender):
    def __init__(self, hidden):
        super().__init__()
        self.channel_hidden = mlp(hidden, 256)
        self.spectrum = nn.Linear(256, RANK+2)

    def forward(self, inputs, snr):
        x = self.representation(inputs.features, inputs.ids, inputs.valid, inputs.position, snr,
                                hidden=self.channel_hidden(inputs.hidden))
        u = orthogonal_frame(self.output(x).unflatten(-1, (RANK, WIDTH)), self.axes)
        profile = self.spectrum(x)
        return Prediction(u, profile[..., :-1].softmax(-1), profile[..., -1:], x)


def sensitivity_loss(pred, active, gram):
    """以接收行序取有效点。归一化矩阵的迹相同，Frobenius 误差正比于
    均匀随机方向上二次型误差的期望，直接求期望避免额外方向抽样方差。
    """
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    valid = trace > 0
    if not valid.any():
        return None
    target = gram[valid] / trace[valid, None, None]
    shape = pred.shape_matrix()[active][valid]
    scale = pred.scale[active][valid, 0]
    fit = (shape-target).square().sum((-1, -2)).mean()
    magnitude = F.smooth_l1_loss(scale, (trace[valid].log() - trace.new_tensor(1.e-8).log())/4)
    with torch.no_grad():
        u = pred.basis[active][valid]
        cover = ((target @ u)*u).sum((-1, -2)).mean()
    return fit + magnitude, dict(shape_mse=fit.detach(), magnitude_loss=magnitude.detach(),
                                 coverage=cover, count=valid.sum())


def reallocate(z, u, gain):
    projected = (u*z.unsqueeze(-1)).sum(-2)
    scaled = z + (u*(gain*projected).unsqueeze(-2)).sum(-1)
    return scaled * (z.norm(dim=-1, keepdim=True) / scaled.norm(dim=-1, keepdim=True).clamp_min(1.e-20))


class SensitivitySender(nn.Module):
    """接收端无需方向或增益参数。关闭保护时返回原始码字。"""
    def __init__(self, hidden):
        super().__init__()
        self.estimator = SensitivityEstimator(hidden)
        self.policy = nn.Sequential(mlp(hidden + 56 + 128 + WIDTH + 256 + 2*RANK + 4, 192),
                                    mlp(192, 96))
        self.strength = nn.Linear(96, RANK)
        nn.init.normal_(self.strength.weight, std=.005)
        nn.init.constant_(self.strength.bias, -2.)
        self.bypass = False
        self.capture = None

    @contextmanager
    def route(self, *, bypass=False, capture=None):
        old = self.bypass, self.capture
        self.bypass, self.capture = bypass, capture
        try:
            yield
        finally:
            self.bypass, self.capture = old

    def forward(self, attributes, latent, hidden, z, graph, active, snr, details=None):
        if self.bypass and self.capture is None:
            return z
        if attributes is None or attributes.shape != (*active.shape, 56):
            raise ValueError('q1 敏感度预测需要 56 维发送端高斯属性')
        features = torch.cat((attributes, latent, z), -1).masked_fill(~active[..., None], 0.)
        with torch.no_grad():
            valid = graph.valid & active.unsqueeze(-1) & gather(active, graph.ids)
            inputs = Inputs(features.detach(), hidden.detach(), graph.ids, valid, graph.position.detach(), active)
            if self.bypass:
                self.capture(inputs)
                return z
            pred = self.estimator(inputs, snr)
        u = pred.basis
        energy = z.square().sum(-1, keepdim=True)
        shares = (u*z[..., None]).sum(-2).square()/energy.clamp_min(1.e-20)
        policy = torch.cat((hidden, features, pred.context, pred.mass, pred.scale, shares, energy.log1p(),
                            torch.full_like(energy, float(snr)/20)), -1)
        gain = self.strength(self.policy(policy)).sigmoid()
        sent = reallocate(z, u, gain).masked_fill(~active[..., None], 0.)
        if self.capture is not None:
            self.capture(z.detach()[active], u[active], gain.detach()[active])
        if details is not None:
            details.update(direction_basis=u, direction_gain=gain.detach(), unprotected=z.detach())
        return sent
