"""用同一次编码、同一坐标和增益收包以及同一属性噪声检查方向保护。"""
from copy import copy
from dataclasses import replace

import torch

from .q1_render_sensitivity import reallocate


def replaced(tx, signal):
    result = copy(tx)
    result.clean = replace(tx.clean, received=signal)
    return result


def matched_random(z, sent, rng):
    """以 z 为轴，在其正交补内随机旋转保护后的码字。

    对每个高斯存在正交矩阵 Q，满足 Qz=z。把预测基 U 换为 QU、保留增益
    等价于发送 Qs。四个方向在变换前后的投影、能量转移量和总功率均逐点匹配。
    这里只需生成垂直分量的随机像，无需存储 16×16 的 Q。
    """
    base = z.double()
    axis = base/base.norm(dim=-1, keepdim=True).clamp_min(1.e-30)
    radial = (axis*sent).sum(-1, keepdim=True)*axis
    orthogonal = (sent-radial).norm(dim=-1, keepdim=True)
    random = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng).double()
    tangent = random-(random*axis).sum(-1, keepdim=True)*axis
    out = radial + tangent * (orthogonal/tangent.norm(dim=-1, keepdim=True).clamp_min(1.e-30))
    return torch.where(orthogonal > 1.e-14, out, sent).to(z)


def variants(tx, chunks, seed, chunk=32768):
    """方向随高斯一起采集。打乱时只交换四根基向量，保留本点的四个增益。"""
    z, basis, gains = (torch.cat(t) for t in zip(*chunks))
    chunks.clear()
    if z.shape != tx.clean.received.shape or len(z) < 2:
        raise ValueError('四路回放缺少有效 q1 码字')
    rng = torch.Generator(device=z.device).manual_seed(seed)
    perm = torch.randperm(len(z), device=z.device, generator=rng)
    donor = torch.empty_like(perm)
    donor[perm] = perm.roll(1)
    shuffled, random = torch.empty_like(z), torch.empty_like(z)
    errors = []
    moved = []
    for i in range(0, len(z), chunk):
        sl = slice(i, i+chunk)
        x, sent = z[sl], tx.clean.received[sl]
        u, g = basis[sl], gains[sl]
        other = basis[donor[sl]]
        shuffled[sl] = reallocate(x, other, g)
        random[sl] = matched_random(x, sent, rng)
        def delta(wave, frame):
            def projection(v):
                return (v[..., None]*frame).sum(-2).square().sum()
            return projection(wave)-projection(x)
        norm = x.square().sum(-1).clamp_min(1.e-20)
        moved.append(torch.stack([norm.sum(), delta(sent, u), delta(shuffled[sl], other)]))
        for wave in (sent, shuffled[sl], random[sl]):
            errors.append(((wave.square().sum(-1)-norm).abs()/norm).masked_fill(norm == 1.e-20, 0).max())
        errors.append((((sent-random[sl])*x).sum(-1).abs()/norm).max())
        errors.append((reallocate(x, u, g)-sent).abs().max())
    peak = float(torch.stack(errors).max())
    if not 0 <= peak < 1.e-4:
        raise ValueError(f'四路回放码字顺序、能量或角度校验失败 {peak}')
    total, learned, swapped = torch.stack(moved).double().sum(0).tolist()
    variants = dict(off=replaced(tx, z), shuffled=replaced(tx, shuffled), random_matched=replaced(tx, random))
    return variants, dict(seed=seed, max_error=peak, transferred=learned/total,
                          shuffled_transferred=swapped/total, random_matched_transferred=learned/total)
