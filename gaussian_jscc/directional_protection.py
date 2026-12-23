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


def redistribute(x, log_scale, *, block_power=False):
    """分别保住每个半向量或每块这一半的总能量。零槽不参与功率分配。"""
    if block_power:
        if x.ndim != 3:
            raise ValueError('跨点功率调配需要保留原始块、点和码字三个维度')
        # 让初始恒等缩放前后的归约使用相同内存布局。
        x = x.contiguous()
    dims = (-2, -1) if block_power else -1
    scaled = x * log_scale.exp()
    before = torch.linalg.vector_norm(x, dim=dims, keepdim=True)
    after = torch.linalg.vector_norm(scaled, dim=dims, keepdim=True)
    return scaled * (before.clamp_min(1.e-20) / after.clamp_min(1.e-20))


@torch.no_grad()
def block_transfer(canonical, transmitted):
    """逐块返回原始能量、跨点转移量、相对守恒误差。输入仅包含同一个增量段。"""
    before = canonical.double().square().sum(-1)
    change = transmitted.double().square().sum(-1) - before
    total = before.sum(-1)
    # 取收、支两者的较小值，消除浮点归约的净漂移。
    moved = torch.minimum(change.clamp_min(0).sum(-1), (-change).clamp_min(0).sum(-1))
    return total, moved, change.sum(-1).abs() / total.clamp_min(1.e-30)


class Coupling(nn.Module):
    def __init__(self, width, *, block_power=False):
        super().__init__()
        self.block_power = block_power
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
            a = redistribute(a, -s2, block_power=self.block_power)
            s1 = LOG_LIMIT * self.first(a).tanh() if ideal is None else ideal[0]
            b = redistribute(b, -s1, block_power=self.block_power)
        else:
            s1 = LOG_LIMIT * self.first(a).tanh()
            b = redistribute(b, s1, block_power=self.block_power)
            s2 = LOG_LIMIT * self.second(b).tanh()
            a = redistribute(a, s2, block_power=self.block_power)
            if record is not None:
                record.append((s1.detach(), s2.detach()))
        # 只将变化量转回原基，保证初始映射逐元素恒等。
        return x + (torch.cat((a, b), dim=-1) - rotated) @ w


class DirectionalProtection(nn.Module):
    def __init__(self, width, *, block_power=False):
        super().__init__()
        self.block_power = block_power
        self.layers = nn.ModuleList(Coupling(width, block_power=block_power) for _ in range(ROUNDS))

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
