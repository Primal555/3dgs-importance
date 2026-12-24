"""同一份 q1 权重上的四种方向回放。参考方向仅出现在训练场景的诊断中。"""
import json

import torch

from .attribute_neighborhood import neighborhood
from .codeword_sensitivity import leading, pixel_probes
from .data import to_raw
from .modular_experiment import json_write
from .position_delivery import delivered_positions
from .progressive_attribute_channel import spatial_batches
from .progressive_attribute_evaluation import layout_for, render_metrics
from .sensitive_subspace import RANK, WIDTH, project, transform
from .subspace_training import GROUPS, VIEWS


def decode(model, scene, signal, scales, q, side, snr, graph):
    y, _ = model.receive(signal, scales, q, side, snr, graph=graph)
    active = q > 0
    return to_raw(model.semantic.decode(y, active, side)[active], scene.geometry, model)


@torch.no_grad()
def fit(model, scene, packets, args):
    """训练相机和独立噪声拟合参考基，完整信道解码器参与梯度回传。"""
    device = next(model.parameters()).device
    n = len(scene.raw)
    gram = torch.zeros(n, WIDTH, WIDTH)
    pilot = torch.Generator(device=device).manual_seed(args.seed+810003)
    groups = []
    for draw in range(GROUPS):
        seed = args.seed+920003+draw
        rng = torch.Generator(device=device).manual_seed(seed)
        order = torch.randperm(len(scene.cameras), generator=torch.Generator().manual_seed(seed))
        cameras = [scene.cameras[i] for i in order[:VIEWS].tolist()]
        groups.append(dict(seed=seed, cameras=[str(c.image_name) for c in cameras]))
        rows, observations = [], []
        for z, scales, q, side, chunks in packets:
            obs = model.transmit(z.to(device), args.snr, generator=rng, chunks=chunks)
            observations.append(obs.cpu())
            rows.append(decode(model, scene, obs, scales.to(device), q.to(device),
                               side.to(device), args.snr, None).cpu())
        probes = pixel_probes(torch.cat(rows).to(device), cameras, scene, 8, pilot).cpu()
        del rows
        offset = 0
        for (_, scales, q, side, _), obs in zip(packets, observations, strict=True):
            with torch.enable_grad():
                active = q.to(device) > 0
                z = obs.to(device).requires_grad_()
                raw = decode(model, scene, z, scales.to(device), q.to(device), side.to(device), args.snr, None)
                sl = slice(offset, offset+len(raw))
                gradients = torch.stack([torch.autograd.grad(raw, z, v, retain_graph=i < len(probes)-1)[0][active]
                                         for i, v in enumerate(probes[:, sl].to(device))], dim=1)
            gram[sl].add_((gradients.transpose(1, 2) @ gradients).cpu())
            offset += len(raw)
        if offset != n:
            raise RuntimeError('参考方向的整场点数不一致')
        del probes, observations
    # 无可见响应的点没有参考基，回放时沿用发送端预测。
    visible = gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
    return leading(gram)[..., :RANK].transpose(1, 2).contiguous(), visible, groups


@torch.no_grad()
def audit(model, scene, cached, args, folder, validated):
    """正式路径的结果来自原收包验证。三条反事实回放都使用原始分批的噪声序列。"""
    path = folder/'subspace_replay.json'
    identity = model.identity()
    if path.exists():
        report = json.loads(path.read_text(encoding='utf8'))
        if report['codec_id'] != identity:
            raise ValueError('方向回放权重与存档不一致')
        return report
    device = next(model.parameters()).device
    layout = layout_for(scene, 1, args.seed)
    paired = {r['seed']: r for r in validated if r['layer'] == 1 and r['path'] == 'awgn'}
    if model.training or len(paired) != args.trials:
        raise ValueError('需要已完成的同权重 q1 验证')
    protection = model.protection
    packets = []
    try:
        # 仅诊断时在外部施加正逆变换，真实收包接口不提供任何方向或增益字典。
        model.protection = None
        for data, q, chunks in spatial_batches(cached, layout, 6):
            data, q = data.to(device), q.to(device)
            side = delivered_positions(data[..., :3], q, model.cfg)
            z, scales = model.encode(data[..., 59:], q, args.snr, xyz=side)
            packets.append((z.cpu(), scales.cpu(), q.cpu(), side.cpu(), chunks))
        reference, visible, groups = fit(model, scene, packets, args)
        rows = []
        for seed, actual in paired.items():
            rng = torch.Generator(device=device).manual_seed(seed)
            images = {key: [] for key in ('bypass', 'independent', 'shared_tx', 'reference')}
            offset = 0
            totals = torch.zeros(4, device=device, dtype=torch.float64)
            for z, scales, q, side, chunks in packets:
                z, scales, q, side = (t.to(device) for t in (z, scales, q, side))
                active = q > 0
                graph = neighborhood(model.neighbor, side, active)
                tx = protection[0].basis(z, graph, active, args.snr)
                noise = model.transmit(torch.zeros_like(z), args.snr, generator=rng, chunks=chunks)
                noise.masked_fill_(~active.unsqueeze(-1), 0.)
                sent = transform(z, tx)
                received = sent+noise
                rx = protection[0].basis(received, graph, active, args.snr)
                sl = slice(offset, offset+int(active.sum()))
                ref = tx.clone()
                keep = visible[sl].to(device)
                ref[active] = torch.where(keep[:, None, None], reference[sl].to(device), tx[active])
                obs = transform(received, rx, inverse=True)
                def energy(x):
                    return x[active][keep].square().sum()
                totals.add_(torch.stack((energy(project(sent, ref))-energy(project(z, ref)), energy(z),
                                         energy(project(obs-z, ref)), energy(project(noise, ref)))).double())
                signals = dict(bypass=z+noise, independent=obs, shared_tx=transform(received, tx, inverse=True),
                               reference=transform(transform(z, ref)+noise, ref, inverse=True))
                for key, x in signals.items():
                    images[key].append(decode(model, scene, x, scales, q, side, args.snr, graph).cpu())
                offset = sl.stop
            scores = {}
            for key, parts in images.items():
                metrics = render_metrics(torch.cat(parts), model, scene, scene.val_cameras, None)
                scores[key] = {k: metrics[k] for k in ('source_psnr', 'photo_psnr')}
            gap = max(abs(v-actual[k]) for k, v in scores['independent'].items())
            moved, power, residual, original = totals.tolist()
            rows.append(dict(seed=seed, scores=scores, replay_max_error_db=gap,
                             reference_transfer=moved/power if power else None,
                             reference_noise_ratio=residual/original if original else None))
        report = dict(codec_id=identity, scene=scene.name, trials=rows, training_probes=groups,
                      reference_points=int(visible.sum()), scope='diagnostic only, same q1 AWGN, validation cameras',
                      replay_verified=all(r['replay_max_error_db'] < 1.e-3 for r in rows))
        json_write(path, report)
        print(f"{scene.name} 四路方向回放完成，配对核验 {report['replay_verified']}", flush=True)
        return report
    finally:
        model.protection = protection
