"""增强层共享可训练正交基，每组在全部补空间内联合调整受保护子空间。"""
import torch
from torch import nn

from .coordinated_direction import CoordinatedDirection


VERSION = 'g2_energy_cost_and_inverse_v1'
MAX_ANGLE = 60


def bounded_frame(raw, eye):
    """Cayley 图的前 r 列。主角为 2 atan(奇异值)，最大偏转为 60 度。"""
    gram = raw.mT @ raw
    gram2 = gram @ gram
    # ||G||₂ ≤ tr(G⁴)^(1/4)，用小矩阵乘法同时约束所有方向，避免逐组做 SVD。
    bound = (gram2.square().sum((-1, -2), keepdim=True)+1.e-24).pow(.25)
    alpha2 = (1./3)/(1+bound)
    z = raw*alpha2.sqrt()
    g = gram*alpha2
    # (I+G)⁻¹ 的乘积展开。谱半径至多 1/3，余项 G^16 的范数小于 2.4e-8。
    inv = eye-g
    power = gram2*alpha2.square()
    for i in range(3):
        inv = inv+inv @ power
        if i < 2:
            power = power @ power
    return torch.cat((2*inv-eye, 2*z @ inv), -2)


def mismatch(a, b):
    """方向的符号或基向量顺序不影响保护。计算未被对方子空间接住的投影比例。"""
    return (a-b @ (b.mT @ a)).square().sum((-1, -2))/a.size(-1)


class EfficientDirection(CoordinatedDirection):
    def __init__(self, stage, basis=None):
        super().__init__(stage, basis)
        r = self.rank
        self.register_buffer('unit', torch.eye(r), persistent=False)
        self.local[-1] = nn.Linear(self.local[-1].in_features, 3*r*r)
        nn.init.normal_(self.local[-1].weight, std=.002)
        nn.init.zeros_(self.local[-1].bias)

    def choose(self, prefix, mean, count, variance):
        raw = self.local(self.evidence(prefix, mean, count, variance))
        return bounded_frame(raw.unflatten(-1, (3*self.rank, self.rank)), self.unit)

    def axes(self, base, coefs):
        return base @ coefs
