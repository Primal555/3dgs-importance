"""分段等能量可逆变换。收发共用权重，逆变换只读取到达的本段码字。"""
import torch
from torch import nn


LOG_LIMIT = .2
ROUNDS = 2


def conditioner(half):
    head = nn.Sequential(nn.Linear(half, 32), nn.SiLU(), nn.Linear(32, 32),
                         nn.SiLU(), nn.Linear(32, half))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def redistribute(x, log_scale):
    """正缩放后恢复每个半向量的长度。零向量保持为零。"""
    scaled = x * log_scale.exp()
    before = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    after = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return scaled * (before.clamp_min(1.e-20) / after.clamp_min(1.e-20))


class Coupling(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(width, width))
        self.register_buffer('eye', torch.eye(width), persistent=False)
        self.first = conditioner(width//2)
        self.second = conditioner(width//2)

    def basis(self):
        # 反对称矩阵的 Cayley 变换。I + S 恒可逆，solve_ex 避免每个批次同步 GPU。
        skew = self.mix - self.mix.T
        return torch.linalg.solve_ex(self.eye + skew, self.eye - skew).result

    def forward(self, x, *, inverse=False, record=None, ideal=None):
        w = self.basis()
        rotated = x @ w.T
        a, b = rotated.chunk(2, dim=-1)
        if inverse:
            s2 = LOG_LIMIT * self.second(b).tanh() if ideal is None else ideal[1]
            a = redistribute(a, -s2)
            s1 = LOG_LIMIT * self.first(a).tanh() if ideal is None else ideal[0]
            b = redistribute(b, -s1)
        else:
            s1 = LOG_LIMIT * self.first(a).tanh()
            b = redistribute(b, s1)
            s2 = LOG_LIMIT * self.second(b).tanh()
            a = redistribute(a, s2)
            if record is not None:
                record.append((s1.detach(), s2.detach()))
        # 只将变化量转回原基，保证初始映射逐元素恒等。
        return x + (torch.cat((a, b), dim=-1) - rotated) @ w


class DirectionalProtection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(Coupling(width) for _ in range(ROUNDS))

    def forward(self, z):
        for layer in self.layers:
            z = layer(z)
        return z

    def inverse(self, received):
        for layer in reversed(self.layers):
            received = layer(received, inverse=True)
        return received

    @torch.no_grad()
    def ideal_conditions(self, clean, received):
        """仅供训练诊断。用干净条件重放同一带噪向量，长度仍由实际观测给出。"""
        record = []
        for layer in self.layers:
            clean = layer(clean, record=record)
        for layer, scales in zip(reversed(self.layers), reversed(record)):
            received = layer(received, inverse=True, ideal=scales)
        return received
