"""在冻结的 G2 收发链上测量各属性对实发波形的依赖和对共享编码器的更新方向。"""
from itertools import combinations

import numpy as np
import torch

from .online_geometry_scene import BLOCK, encode_block_batch
from .progressive_power import differentiable_transform, section
from .semantic_attribute_codec import shape_opacity_errors
from .data import to_raw


GROUPS = ('geometry', 'dc', 'sh')
SWAPS = {
    'shape': ((4, 11),), 'geometry': ((3, 11),), 'dc': ((11, 14),), 'sh': ((14, 59),),
    'geometry_sh': ((3, 11), (14, 59)), 'all_attributes': ((3, 59),),
}


def replace_fields(received, direct, group):
    if received.shape != direct.shape or received.ndim != 2 or received.shape[1] != 59:
        raise ValueError('替换需要相同行序的两份 3DGS 属性')
    hybrid = received.clone()
    for start, stop in SWAPS[group]:
        hybrid[:, start:stop] = direct[:, start:stop]
    return hybrid


def drop_axes(signal, segment, axes):
    """仅在收包后屏蔽当前增量的投影。前缀、其他方向以及发射功率不变。"""
    z = signal[..., segment]
    result = signal.clone()
    result[..., segment] -= (z @ axes) @ axes.T
    return result


def normalized(gram):
    traces = gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    if not torch.isfinite(gram).all() or (traces <= 0).any():
        raise ValueError('属性雅可比为空或非有限')
    return gram / traces[:, None, None]


def coverage(gram, axes):
    a = axes.to(gram)
    share = (a * (normalized(gram) @ a)).sum((-2, -1))
    return dict(zip(GROUPS, share.tolist()))


def signal_moment(wave, tier):
    """整场未加噪的物理增量段二阶矩，逐片累加以减少峰值显存。"""
    segment = section(tier)
    m = torch.zeros((segment.stop-segment.start,)*2, dtype=torch.float64, device=wave.device)
    for z in wave[:, segment].split(65536):
        m.add_(z.T @ z)
    return m.cpu()


def select_axes(gram, moment, seed):
    """校准块选两个实方向。对照只匹配整场发射能量，不读渲染标签。"""
    g, dc, sh = normalized(gram.cpu().double())
    score, vectors = torch.linalg.eigh(sh - .5*(g+dc))
    axes = vectors[:, -2:]
    m = moment.cpu().double()
    rng = torch.Generator().manual_seed(seed)
    candidates = torch.randn(2048, len(m), 2, dtype=m.dtype, generator=rng)
    random = torch.linalg.qr(candidates, mode='reduced').Q

    def energy(u):
        return ((m @ u)*u).sum((-2, -1))/m.trace().clamp_min(1.e-30)

    ref = energy(axes)
    # 低能量方向在随机样本中很少。由独立随机平面向能量界限连续旋转，
    # 即使没有随机样本落在目标两侧，也能保持秩和投影能量同时匹配。
    start = random[(energy(random)-ref).abs().argmin()]
    lower = energy(start) < ref
    basis = torch.linalg.eigh(m).eigenvectors
    end = basis[:, -2:] if lower else basis[:, :2]
    u, _, vh = torch.linalg.svd(end.T @ start)
    end = end @ u @ vh
    lo, hi = 0., 1.
    for _ in range(42):
        t = .5*(lo+hi)
        control = torch.linalg.qr(start.lerp(end, t), mode='reduced').Q
        if abs(energy(start)-ref) < 1.e-12:
            control = start
            break
        if (energy(control) < ref) == lower:
            lo = t
        else:
            hi = t
    if not torch.isclose(energy(control), ref, atol=1.e-10, rtol=1.e-8):
        raise ValueError('等能量对照投影求解失败')
    return (dict(sh=axes, random=control),
            dict(eigenvalues=score[-2:].tolist(), sh=float(ref), random=float(energy(control))))


def gradient_report(grads):
    matrix = torch.stack(grads)
    dot = (matrix.double() @ matrix.T.double()).cpu()
    norms = dot.diagonal().clamp_min(0).sqrt()
    if not torch.isfinite(dot).all() or (norms == 0).any():
        raise ValueError('共享编码器梯度为空或非有限')
    cosine = dot / norms[:, None] / norms[None, :]
    return dict(norm=dict(zip(GROUPS, norms.tolist())),
                cosine={f'{GROUPS[i]}_{GROUPS[j]}': float(cosine[i, j]) for i, j in combinations(range(3), 2)})


def auxiliary_parts(attr, scales, settings, pred, raw, target, restored, y):
    """拆出可独立归属的辅助项。跨组方向 RGB、渲染、码字及局部监督不计入这三个梯度。"""
    errors = shape_opacity_errors(raw, target)
    standardized = pred[:, 11:] - (target[:, 11:] - attr.attr_mean[8:])/attr.attr_std[8:]
    parts = (sum(errors[k].mean()/scales[k] for k in ('shape', 'opacity')),
             standardized[:, :3].square().mean()/scales['dc'],
             standardized[:, 3:].square().mean()/scales['sh'])
    latent = (restored-y).square()
    return [settings['latent_weight']*piece.sum()/latent.numel() + settings['attribute_weight']*term/5
            for piece, term in zip(latent.split((40, 16, 72), -1), parts)]


def receive(attr, wave, q, gains, xyz, variance):
    """均匀档位的完整块。顺序与实际包一致，反传穿过方向逆变换和码字修复。"""
    protection = attr.allocation_protection
    w = wave.reshape(-1, wave.size(-1))
    counts = np.full(len(q), BLOCK, dtype=np.int64)
    unprotected = differentiable_transform(w, q.flatten(), counts, protection.bank[:gains.size(1)],
                                           variance, protection.chunk)
    restored, _ = attr.receive(unprotected.view_as(wave), gains, q, xyz, 10., noise_variance=variance)
    pred = attr.semantic.decode(restored, q > 0, xyz)
    return pred.flatten(0, 1), restored


def response_gram(pred, wave, segment, generator):
    # 独立 Rademacher 投影覆盖全部点及其邻居。按组估计标准化输出对增量的 J^T J。
    grams = []
    for group in pred[:, 3:].split((8, 3, 45), -1):
        gram = 0.
        for _ in range(4):
            sign = torch.empty_like(group).bernoulli_(.5, generator=generator).mul_(2).sub_(1)
            grad, = torch.autograd.grad(group, wave, sign, retain_graph=True)
            rows = grad[..., segment].flatten(0, 1).detach()
            gram = gram + rows.T @ rows
        grams.append(gram/(4*group.numel()))
    return torch.stack(grams).cpu().double()


@torch.enable_grad()
def probe_blocks(attr, scene, tier, packet, rx, index, state, seed):
    """固定收端坐标、块增益和噪声，求传输内容路径对当前增量编码器的梯度。"""
    device = packet.received.device
    geom = rx.geometry
    rows = (index[:, None]*BLOCK+torch.arange(BLOCK)).flatten()
    target = scene.raw[rows].to(device)
    ids = rows.to(device)
    q = packet.tiers[ids].view(-1, BLOCK)
    wave = packet.received[ids].view(len(q), BLOCK, -1).detach().requires_grad_(True)
    xyz = rx.unit[ids].view(len(q), BLOCK, 3)
    gains = rx.gains[index.to(device), :tier]
    attr.set_scene_geometry(geom)
    pred, restored = receive(attr, wave, q, gains, xyz, rx.variance)
    raw = to_raw(pred, geom, attr)
    segment = section(tier)
    rng = torch.Generator(device=device).manual_seed(seed)
    gram = response_gram(pred, wave, segment, rng)
    active = attr.encoders[tier-1]
    params = tuple(active.parameters())
    if any(p.requires_grad for p in params):
        raise ValueError('检查只接受冻结权重')
    active.requires_grad_(True)
    try:
        attr.set_scene_geometry(scene.geom)
        code, _, y, _ = encode_block_batch(scene, attr, target, q, 0)
        layer = attr.allocation_protection
        tx = differentiable_transform(code.flatten(0, 1), q.flatten(), np.full(len(q), BLOCK),
                                      layer.bank[:tier], None, layer.chunk).view_as(wave)
        losses = auxiliary_parts(attr, state['loss_scales'], state['plan']['settings'],
                                pred, raw, target, restored, y.detach())
        grads = []
        for loss in losses:
            signal_grad, = torch.autograd.grad(loss, wave, retain_graph=True)
            gradient = torch.autograd.grad(tx, params, signal_grad, retain_graph=True)
            grads.append(torch.cat([v.flatten() for v in gradient]))
        delta = float((tx.detach()-wave.detach()).abs().max())
        report = gradient_report(grads)
        report.update(loss=dict(zip(GROUPS, [float(v.detach()) for v in losses])),
                      mean_square_sensitivity=gram.diagonal(dim1=-2, dim2=-1).sum(-1).tolist(),
                      max_wave_difference=delta)
        return gram, report
    finally:
        active.requires_grad_(False)
        attr.set_scene_geometry(geom)


def audit(attr, scene, tier, packet, rx, state, seed, axes):
    # 校准与复核使用互不重叠的完整原始 Morton 块。各档、条件及噪声试次复用同一组位置。
    full = len(scene.raw)//BLOCK
    if full < 64:
        raise ValueError('需要至少 64 个完整块')
    indices = torch.randperm(full, generator=torch.Generator().manual_seed(seed))[:64].view(2, 32)
    result = []
    fit = None
    for i, index in enumerate(indices):
        g, report = probe_blocks(attr, scene, tier, packet, rx, index, state, seed+1+i)
        if axes is None:
            if rx.variance != 0. or report['max_wave_difference'] > 1.e-3:
                raise ValueError('无噪声校准收包与重编码不一致')
            axes, fit = select_axes(g, signal_moment(packet.received, tier), seed+3)
        report['blocks'] = index.tolist()
        report['coverage'] = {name: coverage(g, a) for name, a in axes.items()}
        result.append(report)
    return dict(calibration=result[0], heldout_blocks=result[1], fit=fit), axes
