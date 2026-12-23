"""冻结双分支收发器，只改变当前段的逐点功率，验证选点的渲染价值。"""
import numpy as np
import torch

from .data import Geometry, to_raw
from .online_geometry_scene import BLOCK, decoded_scene, receiver_batches
from .online_geometry_training import render
from .semantic_attribute_codec import reuse_decoder_geometry
from .spatial_noise_paths import Receiver, pack, raw


def calibration(scene, specs):
    seed = specs[0].draw + 10000000
    names = scene.record['train_view_names']
    views = np.random.default_rng(seed).choice(names, min(len(names), 16), replace=False).tolist()
    draws = [seed + 8192*i for i in range(4)]
    if not views or set(views).intersection(specs[0].views) or set(draws).intersection(s.draw for s in specs):
        raise ValueError('校准必须使用独立视角和独立噪声')
    return dict(pilot_views=views, pilot_draws=draws, selection_seed=seed+11,
                ranking='current tier first exchange incoming mass, random, source MSE noise derivative per energy',
                protection='top eighth in each block, up to 3% energy moved, recipient <=2x, donors >=0.75x',
                matched='diagnostic only, receiver given exact per-point power factors at no cost',
                direct='frozen receiver sees modified code plus same AWGN without any power factors')


def top_eighth(live, score):
    k = (live.sum(1, keepdim=True)+7)//8
    order = score.masked_fill(~live, -torch.inf).argsort(1, descending=True)
    return torch.zeros_like(live).scatter_(1, order, torch.arange(live.size(1), device=live.device)[None] < k)


def allocate(energy, eligible, scores):
    """所有排序每块转移相同的能量。零功率点、无供受配对的块维持原状。"""
    live = eligible & (energy > 0)
    e = energy.double().masked_fill(~live, 0)
    total = e.sum(1, keepdim=True)
    selected, budgets = {}, {}
    move = .03*total
    for key, score in scores.items():
        mask = top_eighth(live, score)
        high, low = (e*mask).sum(1, keepdim=True), (e*~mask).sum(1, keepdim=True)
        move = torch.minimum(move, torch.minimum(high, .25*low))
        selected[key] = mask
        budgets[key] = high, low
    gains = {}
    for key, (high, low) in budgets.items():
        up, down = move/high.clamp_min(1.e-30), move/low.clamp_min(1.e-30)
        ratio = torch.where(selected[key], up, -down).masked_fill(~live, 0)
        gains[key] = (1 + ratio).sqrt().to(energy.dtype)
    return gains, selected, move


SCAN_PERCENT = (5, 12)


def scan_factors(clean, counts, value):
    """共用一次排序。各块独立转移指定比例，供能点保留至少 75% 的原功率。"""
    slots = torch.arange(BLOCK, device=clean.device)
    live = slots[None] < torch.as_tensor(counts, device=clean.device)[:, None]
    energy = clean.square().sum(1)
    score = pack((value/energy.clamp_min(1.e-12))[:, None], live).squeeze(-1)
    # 选点沿用原版的 float32 计算，实际 I/Q 能量用双精度核算。
    e = pack(clean.double().square().sum(1, keepdim=True), live).squeeze(-1)
    valid = e > 0
    mask = top_eighth(valid, score)
    high = (e*mask).sum(1, keepdim=True)
    low = (e*~mask).sum(1, keepdim=True)
    total = high+low
    if not torch.isfinite(value).all() or not torch.isfinite(total).all() or not total.sum() > 0:
        raise ValueError('校准分数或发送能量异常')
    grants = {}
    audit = dict(points=int(mask.sum()), eligible=int(valid.sum()), blocks=int((total > 0).sum()))
    for pct in SCAN_PERCENT:
        name = f'render_{pct}_matched'
        requested = total*(pct/100)
        # 旧版 2 倍限制会让低能量接收组提前饱和。记录超限情况，检查实际转移量。
        move = torch.minimum(requested, .25*low).masked_fill(high == 0, 0)
        up = move/high.clamp_min(1.e-30)
        down = move/low.clamp_min(1.e-30)
        ratio = torch.where(mask, up, -down).masked_fill(~valid, 0)
        g = (1 + ratio).sqrt().to(clean.dtype)[live]
        after = pack((g[:, None]*clean).double().square().sum(1, keepdim=True), live).squeeze(-1)
        difference = after-e
        received = (difference*mask).sum(1, keepdim=True)
        error = torch.maximum(difference.sum(1, keepdim=True).abs(), (received-move).abs())
        peak = (error/total.clamp_min(1.e-30)).max()
        if not torch.isfinite(peak) or peak > 1.e-6:
            raise ValueError('逐块总能量或保护点能量增量与计划不符')
        grants[name] = g
        audit[name] = dict(target_percent=pct, actual_percent=float(100*received.sum()/total.sum()),
                           peak_relative_error=float(peak), limited_blocks=int((move < requested).sum()),
                           over_double_blocks=int((move > high).sum()), max_power_ratio=float(1+up.max()),
                           min_power_ratio=float(1-down.max()))
    return grants, audit


def observation(observed, clean, gain, start, *, matched):
    """按实际 I/Q 幅度缩放后加入原噪声。理想对齐时在接收端抵消缩放。"""
    z = clean[..., start:]
    noise = observed[..., start:] - z
    a = gain[..., None]
    changed = z + noise/a if matched else a*z + noise
    changed = torch.where(a == 1, observed[..., start:], changed)
    return torch.cat((observed[..., :start], changed), -1)


def marginal(attr, tx, first, rx, geom, scene, plan, pilots, chunk, start):
    """训练相机上逐点估计源图 MSE 对 log 噪声幅度的导数，包含邻居读取产生的梯度。"""
    score = rx.unit.new_zeros(len(first.tiers))
    for draw in plan['pilot_draws']:
        p = tx.draw(attr, draw)
        points = decoded_scene(attr, p, rx, chunk).requires_grad_()
        with torch.enable_grad():
            for cam, source in pilots:
                pred = render(points, cam, scene.degree, scene.record['white_background'])
                ((pred-source).square().mean()/len(pilots)).backward()
            for rows, _, live, z, scales, q, xyz in receiver_batches(p, rx, chunk, rx.unit):
                if z.size(-1) <= start:
                    continue
                z.requires_grad_()
                y, _ = attr.receive(z, scales, q, xyz, 10., noise_variance=rx.power*.5)
                out = to_raw(attr.semantic.decode(y, live, xyz)[live], geom, attr)
                grad, = torch.autograd.grad(out, z, points.grad[rows])
                noise = p.received[rows, start:] - tx.clean.received[rows, start:]
                score[rows] += (grad[live][:, start:]*noise).sum(1)
        del points, p
    if not torch.isfinite(score).all() or not score.abs().sum():
        raise FloatingPointError('渲染校准梯度异常')
    return score/len(plan['pilot_draws'])


def factors(attr, tx, first, rx, chunk, plan, value, start):
    device = first.tiers.device
    random = torch.rand(len(value), generator=torch.Generator().manual_seed(plan['selection_seed'])).to(device)
    keys = ('random', 'attention', 'render')
    gains = {key: torch.ones_like(value) for key in keys}
    masks = {key: torch.zeros_like(value, dtype=torch.bool) for key in keys}
    energy = tx.clean.received[:, start:].square().sum(1)
    # 对 1 单位功率的保护收益排序。每个高斯当前段的实际能量随内容变化。
    score = value/energy.clamp_min(1.e-12)
    moved = energy.new_zeros((), dtype=torch.float64)
    error = moved.clone()
    for rows, _, live, z, scales, q, xyz in receiver_batches(first, rx, chunk, rx.unit):
        if z.size(-1) <= start:
            continue
        r = Receiver(attr, q, xyz, scales, float(rx.power), 1)
        clean = pack(tx.clean.received[rows], live)
        mass = r.attention_mass(clean, tier=r.last)
        def place(v):
            return pack(v[rows, None], live).squeeze(-1)
        weights = dict(random=place(random), attention=mass, render=place(score))
        g, selected, delta = allocate(place(energy), q >= r.last, weights)
        moved += delta.sum()
        segment = clean[..., start:]
        before = segment.double().square().sum((1, 2))
        for key in keys:
            gains[key][rows] = g[key][live]
            masks[key][rows] = selected[key][live]
            after = (g[key][..., None]*segment).double().square().sum((1, 2))
            error = torch.maximum(error, ((after-before).abs()/before.clamp_min(1.e-12)).max())
    if error > 1.e-6 or not torch.isfinite(error) or not moved > 0:
        raise ValueError('分段功率守恒检查失败')
    count = int(masks['render'].sum())
    audit = dict(points=count, eligible=int((energy > 0).sum()), moved_fraction=float(moved/energy.double().sum()),
                 peak_relative_error=float(error),
                 overlap_with_render={k: int((m & masks['render']).sum())/count for k, m in masks.items()},
                 pilot_estimated_mse_reduction={k: float((g.log()*value).sum()) for k, g in gains.items()})
    return gains, audit


def render_errors(points, scene, views):
    """按视角、噪声试次、对源图和照片的顺序保留 MSE。"""
    rows = []
    for cam, source, photo in views:
        images = torch.stack([render(x, cam, scene.degree, scene.record['white_background']) for x in points])
        rows.append(torch.stack([(images-ref).square().mean((1, 2, 3)) for ref in (source, photo)], -1))
    errors = torch.stack(rows)
    if not torch.isfinite(errors).all():
        raise FloatingPointError('保护组渲染错误')
    return errors.cpu().double()


@torch.no_grad()
def power_check(attr, tx, first, rx, scene, specs, views, chunk, plan, pilots, *, reference=None):
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    start = attr.prefix_widths[int(first.tiers.max())-1]
    value = marginal(attr, tx, first, rx, geom, scene, plan, pilots, chunk, start)
    errors = {}
    if reference is None:
        gains, audit = factors(attr, tx, first, rx, chunk, plan, value, start)
        modes = [('natural', None, False)]
        modes.extend((key + suffix, gain, matched) for suffix, matched in [('_matched', True), ('_direct', False)]
                     for key, gain in gains.items())
    else:
        gains, audit = scan_factors(tx.clean.received[:, start:], first.counts, value)
        if any(audit[k] != reference['audit'][k] for k in ('points', 'eligible')):
            raise ValueError('受保护点数或有效点数与历史布局不同')
        modes = [(key, g, True) for key, g in gains.items()]
        errors = {k: reference['mse_view_trial_reference'][k] for k in ('natural', 'render_matched')}
    print(scene.name, 'allocation', audit, flush=True)
    observed = torch.stack([first.received]+[tx.draw(attr, s.draw).received for s in specs[1:]])
    trials = len(specs)
    samples = {k: torch.empty(trials, len(value), scene.raw.size(-1), device='cpu') for k, _, _ in modes}
    for rows, _, live, _, scales, q, xyz in receiver_batches(first, rx, chunk, rx.unit):
        r = Receiver(attr, q, xyz, scales, float(rx.power), trials)
        with reuse_decoder_geometry(attr.semantic):
            for key, g, matched in modes:
                block = observed[:, rows]
                if g is not None:
                    block = observation(block, tx.clean.received[rows], g[rows], start, matched=matched)
                z = pack(block.flatten(0, 1)[:, :attr.prefix_widths[r.last]], r.q > 0)
                f = r.trace(z)['semantic']
                samples[key][:, rows].copy_(raw(attr, geom, f, live, trials))
    del observed
    for key, _, _ in modes:
        errors[key] = render_errors(samples.pop(key).to(first.tiers.device), scene, views).tolist()
    delta, psnr = {}, {}
    for key, data in errors.items():
        e = torch.tensor(data, dtype=torch.float64)
        if e.shape != (len(views), trials, 2) or not torch.isfinite(e).all() or (e < 0).any():
            raise ValueError('配对验证的视角、试次或 MSE 异常')
        dB = -10*e.clamp_min(1.e-12).log10()
        psnr[key] = dB.mean((0, 1)).tolist()
        if key == 'natural':
            base = dB
        else:
            delta[key] = (dB-base).mean((0, 1)).tolist()
    return dict(audit=audit, mse_view_trial_reference=errors, references=['source', 'photo'],
                psnr=psnr, delta=delta)
