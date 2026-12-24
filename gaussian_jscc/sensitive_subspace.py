"""q1 逐点等能量保护。两端只从本地码字、已交付几何和协议条件预测正交基。"""
import math

import torch
from torch import nn

from .pointnet_context import gather


RANK = 4
WIDTH = 16
GAIN = math.sqrt(4 / 3)


def project(z, basis):
    """basis 的最后两维为 [4, 16]。"""
    return (((basis * z.unsqueeze(-2)).sum(-1, keepdim=True)) * basis).sum(-2)


def transform(z, basis, *, inverse=False):
    gain = 1 / GAIN if inverse else GAIN
    scaled = z + (gain-1)*project(z, basis)
    original = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    changed = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return scaled * (original.clamp_min(1.e-20) / changed.clamp_min(1.e-20))


class SensitiveSubspace(nn.Module):
    """四次 Householder 反射生成逐点正交基，避免逐点特征分解和病态 QR。"""

    def __init__(self):
        super().__init__()
        self.geometry = nn.Sequential(nn.Linear(11, 32), nn.SiLU())
        self.energy = nn.Sequential(nn.Linear(3, 16), nn.SiLU())
        self.condition = nn.Sequential(nn.Linear(2, 16), nn.SiLU())
        self.value = nn.Linear(64, 16)
        self.peer = nn.Linear(16, 64, bias=False)
        self.readout = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128),
                                     nn.SiLU(), nn.Linear(128, RANK*WIDTH))
        self.register_buffer('axes', torch.eye(WIDTH)[:RANK].contiguous(), persistent=False)

    def basis(self, z, graph, active, snr):
        # 只读本段。q0 和本点自身都不参与邻居归约。
        valid = graph.valid & active.unsqueeze(-1)
        count = valid.sum(-1, keepdim=True).to(z.dtype)
        weights = valid.to(z.dtype) / count.clamp_min(1.)

        def pool(values):
            return (values * weights.unsqueeze(-1)).sum(-2)

        offsets = graph.position.masked_fill(~valid.unsqueeze(-1), 0.)
        geo = torch.cat((pool(offsets), pool(offsets.square()), count.log1p()), -1)
        energy = z.square().sum(-1, keepdim=True).log1p()
        others = gather(energy, graph.ids)
        power = torch.cat((energy, pool(others), pool(others.square())), -1)
        cond = z.new_tensor([float(snr)/20, 1.])
        hidden = torch.cat((self.geometry(geo), self.energy(power),
                            self.condition(cond).expand(*active.shape, -1)), -1)
        values = self.value(hidden)
        diff = pool(gather(values, graph.ids)) - values
        fused = hidden + self.peer(diff.masked_fill(count == 0, 0.))
        rotations = self.readout(fused).unflatten(-1, (RANK, WIDTH))
        # 每个反射法向量的主分量至少为 0.2，四个基向量始终同时接受同一次反射。
        normals = nn.functional.normalize(self.axes + .8*rotations.tanh(), dim=-1)
        basis = self.axes
        for normal in normals.unbind(-2):
            v = normal.unsqueeze(-2)
            basis = basis - 2*(basis*v).sum(-1, keepdim=True)*v
        return basis

    def forward(self, z, graph, active, snr, *, inverse=False):
        return transform(z, self.basis(z, graph, active, snr), inverse=inverse)
