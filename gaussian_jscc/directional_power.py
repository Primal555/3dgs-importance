"""冻结双分支 q1，在每个高斯内部重新分配功率，配对回放同一份 AWGN。"""
import torch

from .codeword_sensitivity import RANKS, WIDTH, fit_directions, scores
from .data import Geometry
from .online_geometry_scene import receiver_batches
from .online_geometry_training import digest, load, read, write
from .semantic_attribute_codec import reuse_decoder_geometry
from .spatial_noise_paths import Receiver, pack, raw
from .spatial_protection import SCAN_PERCENT, render_errors


RANK = 4
LABELS = ('local', 'shared', 'random')
MAX_RATIO = 4.
DONOR_FLOOR = .75


def power_protocol(plan, archive):
    if archive is None or read(archive/'plan.json') != dict(plan, task='spectrum'):
        raise ValueError('需要相同场景、权重、相机、噪声及批次的 q1 方向检查')
    return dict(version='split_q1_directional_power_v1', spectrum_sha256=digest(archive/'q1.json'),
                rank=RANK, target_percent=list(SCAN_PERCENT), controls=list(LABELS),
                max_power_ratio=MAX_RATIO, min_donor_ratio=DONOR_FLOOR,
                intervention='same energy transfer per Gaussian for all three subspaces, no transfer across points',
                receiver='offline diagnostic, exact bases and gains known at no cost, fixed receiver noise condition')


@torch.no_grad()
def cached_directions(attr, tx, rx, scene, chunk, plan, pilots, out):
    """只从训练视角和校准噪声拟合一次。保存全精度正交基，避免回放时重新求导。"""
    path = out/'directions.pt'
    if path.exists():
        saved = load(path)
        if saved['plan'] != plan:
            raise ValueError('方向缓存与本轮实验配置不一致')
        frames = saved['frames']
    else:
        frames, training, _ = fit_directions(attr, tx, rx, scene, chunk, plan, pilots)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(plan=plan, frames=frames, training=training), tmp)
        tmp.replace(path)
        write(out/'fit.json', training)
    if set(frames) != set(LABELS):
        raise ValueError('缺少逐点、共享或随机方向')
    for label, frame in frames.items():
        if frame.shape != (1 if label == 'shared' else len(tx.ids), WIDTH, max(RANKS)):
            raise ValueError('方向与 q1 收包行数或维度不匹配')
    print(scene.name, 'directions ready', digest(path), flush=True)
    return {k: v[..., :RANK].contiguous() for k, v in frames.items()}


def project(x, u):
    """沿正交基的投影。u 的第一维可为 1，表示全场景共享。"""
    return (u @ (u.transpose(-2, -1) @ x.unsqueeze(-1))).squeeze(-1)


def scale(x, u, high, low):
    return low*x+(high-low)*project(x, u)


def energy(x):
    return x.square().sum(-1, keepdim=True)


def budgets(clean, frames):
    """每个点的三种选法共用同一转移量。任一子空间能量为零时保留原码字。"""
    z = clean.double()
    total = energy(z)
    if set(frames) != set(LABELS) or not torch.isfinite(total).all() or total.sum() <= 0:
        raise ValueError('校准方向或发射能量异常')
    limit = total.clone()
    for frame in frames.values():
        u = frame.double()
        if u.shape[-2:] != (WIDTH, RANK) or len(u) not in (1, len(z)):
            raise ValueError('方向与 q1 收包不一致')
        eye = torch.eye(RANK, device=u.device, dtype=u.dtype)
        if not torch.isfinite(u).all() or (u.transpose(-2, -1) @ u - eye).abs().max() > 1.e-6:
            raise ValueError('方向必须正交归一')
        part = project(z, u)
        # 共同上限防止接近零的分量被无限放大，也给未保护方向保留最低能量。
        limit = torch.minimum(limit, (MAX_RATIO-1)*energy(part))
        limit = torch.minimum(limit, (1-DONOR_FLOOR)*energy(z-part))
    limit = limit.masked_fill(limit < 1.e-12*total, 0.)
    return {pct: torch.minimum(total*(pct/100), limit) for pct in SCAN_PERCENT}


def transfer(z, u, moved):
    """实际发送缩放后的 I/Q 分量。无噪声时接收端用同一基和缩放系数还原。"""
    x = z.double()
    part = project(x, u)
    high = (1+moved/energy(part).clamp_min(1.e-30)).sqrt()
    low = (1-moved/energy(x-part).clamp_min(1.e-30)).sqrt()
    sent = (high*part+low*(x-part)).to(z.dtype)
    total, after = energy(x), energy(sent.double())
    added = energy(project(sent.double(), u))-energy(part)
    error = torch.maximum((after-total).abs(), (added-moved).abs())
    peak = (error/total.clamp_min(1.e-30)).max()
    if not torch.isfinite(peak) or peak > 2.e-6:
        raise ValueError('发射端的逐点总能量或方向能量变化不符合计划')
    audit = dict(before_share=float(energy(part).sum()/total.sum()),
                 actual_percent=float(100*added.sum()/total.sum()),
                 peak_point_error=float(peak), total_relative_error=float((after.sum()/total.sum()-1).abs()),
                 max_power_ratio=float(high.square().max()), min_donor_ratio=float(low.square().min()))
    return sent, high, low, audit


def recover(received, u, high, low):
    """诊断假设接收端已知基和增益。解调过程只读取实际收包。"""
    return scale(received.double(), u, high.reciprocal(), low.reciprocal()).to(received.dtype)


def packets(clean, observations, frames):
    """各方法先变换发送信号、叠加同一信道噪声，再逆变换。"""
    moved = budgets(clean, frames)
    total = energy(clean.double())
    noise = observations-clean
    result = {'natural': observations}
    audit = dict(points=len(clean), rank=RANK)
    noise_total = noise.double().square().sum()
    for label in LABELS:
        u = frames[label].double()
        baseline = torch.stack([energy(project(n.double(), u)).sum() for n in noise]).sum()
        other = noise_total-baseline
        for pct, amount in moved.items():
            name = f'{label}_{pct}'
            sent, high, low, info = transfer(clean, u, amount)
            zero = recover(sent, u, high, low)
            peak = (zero-clean).abs().max()
            if not torch.allclose(zero, clean, rtol=2.e-6, atol=2.e-6):
                raise ValueError('无噪声逆变换未能还原原始码字')
            received = torch.stack([recover(sent+n, u, high, low) for n in noise])
            eps = received-clean
            protected = torch.stack([energy(project(n.double(), u)).sum() for n in eps]).sum()
            info.update(limited_points=int((amount < total*(pct/100)).sum()), target_percent=pct,
                        clean_max_error=float(peak), protected_noise_ratio=float(protected/baseline),
                        remaining_noise_ratio=float((eps.double().square().sum()-protected)/other))
            result[name] = received
            audit[name] = info
            print(name, 'moved %.4f%%, noise %.4f / %.4f' %
                  (info['actual_percent'], info['protected_noise_ratio'], info['remaining_noise_ratio']), flush=True)
    return result, audit


@torch.no_grad()
def evaluate(attr, tx, rx, scene, views, chunk, plan, frames, archive):
    if (attr.training or any(p.requires_grad for p in attr.parameters()) or
            tx.clean.received.shape != (len(tx.ids), WIDTH) or not (tx.clean.tiers == 1).all()):
        raise ValueError('需要冻结的全 q1 收发器')
    device = tx.clean.received.device
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    observations = torch.stack([tx.draw(attr, seed).received for seed in plan['attribute_draws']])
    trials = len(observations)
    signals, audit = packets(tx.clean.received, observations, {k: u.to(device) for k, u in frames.items()})
    del observations
    # 同一收包布局复用接收端几何信息，解码结果逐批放入主存，每次只将一组送回显卡渲染。
    samples = {k: torch.empty(trials, len(tx.ids), scene.raw.shape[-1], device='cpu') for k in signals}
    for rows, _, live, _, scales, q, xyz in receiver_batches(tx.clean, rx, chunk, rx.unit):
        r = Receiver(attr, q, xyz, scales, float(rx.power), trials)
        with reuse_decoder_geometry(attr.semantic):
            for name, signal in signals.items():
                z = pack(signal[:, rows].flatten(0, 1), r.q > 0)
                decoded = r.trace(z)['semantic']
                samples[name][:, rows].copy_(raw(attr, geom, decoded, live, trials))
    del signal, signals
    ref = archive['mse_view_trial_reference']
    errors = {'zero': ref['zero']}
    for name in list(samples):
        mse = render_errors(samples.pop(name).to(device), scene, views)
        errors[name] = mse.tolist()
        if name == 'natural':
            old = torch.tensor(ref['natural'], dtype=torch.float64)
            if old.shape != mse.shape or (10*(mse/old).log10()).abs().max() > .01:
                raise ValueError('原始收包与上轮同视角同试次的 PSNR 不一致')
            audit['baseline_max_db_error'] = float((10*(mse/old).log10()).abs().max())
        print(scene.name, name, scores(errors)['delta'][name], flush=True)
    return dict(audit=audit, references=['source', 'photo'], mse_view_trial_reference=errors, **scores(errors))
