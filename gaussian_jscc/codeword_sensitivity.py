"""双分支 q1 的逐点渲染雅可比谱和独立收包回放。"""
from dataclasses import replace
import math
import time

import torch

from .data import Geometry, to_raw
from .online_geometry_scene import decoded_scene, receiver_batches
from .online_geometry_training import render, write
from .spatial_protection import render_errors


WIDTH = 16
RANKS = (2, 4, 8)


def protocol(plan, reference):
    """沿用历史相机和验证试次，另取训练相机上的八份噪声拟合方向。"""
    fit = plan['pilot_draws']
    fit = fit + [v+4*8192 for v in fit]
    if (len(set(fit)) != 8 or set(fit).intersection(plan['attribute_draws'])
            or set(plan['pilot_views']).intersection(plan['views'])):
        raise ValueError('拟合和验证必须使用独立噪声及相机')
    return dict(version='split_q1_sensitivity_v1', reference=reference, ranks=list(RANKS),
                pilot_draws=fit, fit_probes_per_draw=8, validation_probes_per_draw=4,
                estimator='per Gaussian J^T J from independent pixel signs, equal camera and draw weights',
                directions='fit on training cameras only, per point or pooled per scene, random orthonormal control',
                intervention='offline removal of projected AWGN only, fixed received geometry, gains and noise estimate',
                denominator='mean noisy MSE minus mean zero attribute noise MSE at the same receiver condition')


@torch.enable_grad()
def pixel_probes(points, cameras, scene, count, rng):
    """将独立的 RGB 随机投影反传至高斯。每个探针覆盖所有相机，逐个视角释放计算图。"""
    points = points.detach().requires_grad_()
    probes = points.new_zeros(count, *points.shape)
    for camera in cameras:
        rgb = render(points, camera, scene.degree, scene.record['white_background'])
        scale = 1/math.sqrt(rgb.numel()*len(cameras))
        for i in range(count):
            signs = torch.empty_like(rgb).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
            grad, = torch.autograd.grad(rgb, points, signs.mul_(scale), retain_graph=i+1 < count)
            probes[i].add_(grad)
        del rgb, grad
    return probes


@torch.enable_grad()
def pullback(attr, z, scales, q, xyz, live, rx, geom, probes):
    """完整解码后再求导，邻居的渲染响应同样回传到被读取的码字。"""
    z = z.detach().requires_grad_()
    y, _ = attr.receive(z, scales, q, xyz, 10., noise_variance=rx.power*.5)
    raw = to_raw(attr.semantic.decode(y, live, xyz)[live], geom, attr)
    gradients = []
    for i, v in enumerate(probes):
        g, = torch.autograd.grad(raw, z, v, retain_graph=i+1 < len(probes))
        gradients.append(g[live])
    return torch.stack(gradients, 1)


@torch.no_grad()
def estimate(attr, tx, rx, scene, cameras, draws, count, chunk, seed, label, *, return_factors=False):
    device = tx.clean.received.device
    rng = torch.Generator(device=device).manual_seed(seed)
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    gram = tx.clean.received.new_zeros(len(tx.ids), WIDTH, WIDTH)
    if return_factors:
        # 同一列对应全场景同一份噪声和同一个像素探针。各点必须保留共同的符号。
        factors = gram.new_empty(len(tx.ids), len(draws)*count, WIDTH)
    start = time.monotonic()
    for i, draw in enumerate(draws):
        packet = tx.draw(attr, draw)
        points = decoded_scene(attr, packet, rx, chunk)
        probes = pixel_probes(points, cameras, scene, count, rng)
        for rows, _, live, z, scales, q, xyz in receiver_batches(packet, rx, chunk, rx.unit):
            g = pullback(attr, z, scales, q, xyz, live, rx, geom, probes[:, rows])
            gram[rows].baddbmm_(g.transpose(1, 2), g)
            if return_factors:
                factors[rows, i*count:(i+1)*count] = g
        del points, probes, packet
        torch.cuda.synchronize(device)
        print(scene.name, label, i+1, '/', len(draws), round(time.monotonic()-start, 1), 'sec',
              torch.cuda.max_memory_reserved(device)//2**20, 'MiB', flush=True)
    result = gram.div_(len(draws)*count).cpu()
    return (result, factors.cpu()) if return_factors else result


def leading(gram, *, batch=8192):
    """离线分块分解，按特征值降序排列列向量。"""
    if gram.ndim != 3 or gram.shape[1:] != (WIDTH, WIDTH):
        raise ValueError('需要逐点的 16 维雅可比 Gram 矩阵')
    result = gram.new_empty(len(gram), WIDTH, max(RANKS))
    for b, out in zip(gram.split(batch), result.split(batch), strict=True):
        if not torch.isfinite(b).all():
            raise FloatingPointError('渲染雅可比出现非有限值')
        _, vec = torch.linalg.eigh(b.double())
        out.copy_(vec[..., -max(RANKS):].flip(-1))
    return result


def random_frame(n, seed):
    rng = torch.Generator().manual_seed(seed)
    out = torch.empty(n, WIDTH, max(RANKS))
    for b in out.split(8192):
        b.copy_(torch.linalg.qr(torch.randn(b.shape, generator=rng, dtype=torch.float64)).Q)
    return out


def shares(gram, frame):
    """按实际渲染敏感度加权。无响应点不参与逐点中位数。"""
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    weight = trace.double().sum()
    if not torch.isfinite(weight) or weight <= 0:
        raise ValueError('没有有效渲染响应')
    modes = []
    for start in range(0, len(gram), 8192):
        b = gram[start:start+8192]
        u = frame if len(frame) == 1 else frame[start:start+len(b)]
        modes.append(((b @ u)*u).sum(1))
    top = torch.cat(modes).cumsum(-1)[:, [k-1 for k in RANKS]]
    valid = trace > 0
    return dict(weighted=(top.double().sum(0)/weight).tolist(),
                median=(top[valid]/trace[valid, None]).median(0).values.tolist())


def spectrum(gram, frames):
    total = gram.sum(0, dtype=torch.float64)
    return dict(aggregate=total.tolist(), points=len(gram),
                responsive=int((gram.diagonal(dim1=-2, dim2=-1).sum(1) > 0).sum()),
                **{name: shares(gram, frame) for name, frame in frames.items()})


def remove(clean, observed, frame, rank):
    """已知干净波形的诊断操作。只去掉选定子空间内的噪声分量。"""
    u = frame[..., :rank]
    noise = (observed-clean).unsqueeze(-1)
    return observed-(u @ (u.transpose(-2, -1) @ noise)).squeeze(-1)


def scores(errors):
    mse = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in errors.items()}
    if any(not torch.isfinite(v).all() or (v <= 0).any() for v in mse.values()):
        raise ValueError('渲染 MSE 异常')
    psnr = {k: (-10*v.log10()).mean((0, 1)) for k, v in mse.items()}
    base = mse['natural'].mean((0, 1))
    gap = base-mse['zero'].mean((0, 1))
    reduction = {k: [float(s/g) if g > 0 else None for s, g in zip(base-v.mean((0, 1)), gap)]
                 for k, v in mse.items()}
    return dict(psnr={k: v.tolist() for k, v in psnr.items()},
                delta={k: (v-psnr['natural']).tolist() for k, v in psnr.items()},
                noise_mse=gap.tolist(), noise_mse_reduction=reduction)


@torch.no_grad()
def fit_directions(attr, tx, rx, scene, chunk, plan, pilots):
    clean = tx.clean.received
    if clean.shape != (len(tx.ids), WIDTH) or attr.training or any(p.requires_grad for p in attr.parameters()):
        raise ValueError('需要冻结的全 q1 双分支模型')
    seed = plan['selection_seed']
    fit = estimate(attr, tx, rx, scene, pilots, plan['pilot_draws'], plan['fit_probes_per_draw'],
                   chunk, seed+1, 'fit')
    frames = dict(local=leading(fit), shared=leading(fit.sum(0, keepdim=True, dtype=torch.float64)).float(),
                  random=random_frame(len(fit), seed+2))
    visible = fit.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
    frames['local'][~visible] = frames['random'][~visible]
    training = spectrum(fit, frames)
    print(scene.name, 'fit local', training['local']['weighted'], flush=True)
    return frames, training, visible


@torch.no_grad()
def check(attr, tx, rx, scene, views, chunk, plan, pilots, reference, out):
    clean = tx.clean.received
    seed = plan['selection_seed']
    frames, training, visible = fit_directions(attr, tx, rx, scene, chunk, plan, pilots)
    val = estimate(attr, tx, rx, scene, [cam for cam, _, _ in views], plan['attribute_draws'],
                   plan['validation_probes_per_draw'], chunk, seed+3, 'validation')
    validation = spectrum(val, frames)
    tr = val.diagonal(dim1=-2, dim2=-1).sum(-1).double()
    validation['covered_mass'] = float(tr[visible].sum()/tr.sum())
    del val
    write(out/'spectrum.json', dict(training=training, validation=validation))
    for name in frames:
        print(scene.name, 'validation', name, validation[name]['weighted'], flush=True)

    observations = [tx.draw(attr, draw).received for draw in plan['attribute_draws']]
    noise_energy = sum((x-clean).double().square().sum() for x in observations)
    errors, removed = {}, {}

    def replay(name, signals):
        pts = torch.stack([decoded_scene(attr, replace(tx.clean, received=z), rx, chunk) for z in signals])
        errors[name] = render_errors(pts, scene, views).tolist()
        if name == 'natural':
            old = torch.tensor(reference['mse_view_trial_reference']['natural'], dtype=torch.float64)
            actual = torch.tensor(errors[name], dtype=torch.float64)
            if old.shape != actual.shape or (10*(actual/old).log10()).abs().max() > .01:
                raise ValueError('未改动的收包与历史同视角同试次的 PSNR 不匹配')
        print(scene.name, name, scores(errors)['delta'][name] if 'zero' in errors else 'verified', flush=True)

    replay('natural', observations)
    replay('zero', [clean])
    for label, frame in frames.items():
        u = frame.to(clean.device)
        for k in RANKS:
            name = f'{label}_{k}'
            signals = [remove(clean, x, u, k) for x in observations]
            remaining = sum((x-clean).double().square().sum() for x in signals)
            removed[name] = float(1-remaining/noise_energy)
            replay(name, signals)
            del signals
        del u
    return dict(training=training, validation=validation, removed_energy=removed,
                references=['source', 'photo'], mse_view_trial_reference=errors, **scores(errors))
