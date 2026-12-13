"""冻结三档属性模型，测量同一邻域内集中分配符号的代价和外溢收益。"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch

from comparison_baselines.side_information_accounting import side_information_cost
from .data import to_raw
from .modular_experiment import json_write
from .position_delivery import delivered_positions, encode_positions
from .progressive_attribute_packet import packet_metadata, scale_frame
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .rendering import render
from .stable_raster import stable_rasterization


def center_layout(xyz, active, neighbor_ids):
    """每个 Morton 块内连续五点，选一对可覆盖其余三点且距离和最小的代表。"""
    layout = active.long() * 2
    width = active.shape[1] // 5 * 5
    if width == 0:
        return layout
    groups = xyz[:, :width].reshape(-1, 5, 3)
    ids = neighbor_ids[:, :width].reshape(len(active), -1, 5, neighbor_ids.shape[-1])
    local = torch.arange(width, device=xyz.device).reshape(-1, 5)
    visible = (ids[..., None] == local[None, :, None, None, :]).any(-2).reshape(-1, 5, 5)
    visible |= torch.eye(5, dtype=torch.bool, device=xyz.device)
    dist = torch.cdist(groups, groups, compute_mode='donot_use_mm_for_euclid_dist')
    dist.masked_fill_(~visible, torch.inf)
    i, j = torch.triu_indices(5, 5, offset=1, device=xyz.device)
    costs = torch.minimum(dist[:, :, i], dist[:, :, j]).sum(1)
    best, pair = costs.min(1)
    rows = active[:, :width].reshape(-1, 5).all(1) & best.isfinite()
    selected = torch.ones_like(groups[..., 0], dtype=torch.long)
    selected.scatter_(1, torch.stack((i[pair], j[pair]), 1), 3)
    base = layout[:, :width].reshape(-1, 5)
    layout[:, :width] = torch.where(rows[:, None], selected, base).reshape(len(active), width)
    return layout


def layouts(mix):
    # 首位表示中心档位，第二位表示外围档位。未入组点固定为 q2。
    return {'22': (mix > 0).long() * 2, '32': torch.where(mix == 1, 2, mix),
            '21': mix.clamp_max(2), '31': mix}


def prepare(model, scene, snr):
    device = next(model.parameters()).device
    entries = []
    frames = {k: [] for k in ('22', '32', '21', '31')}
    energy = dict.fromkeys(frames, 0.)
    for f, ids in zip(scene.groups, scene.group_ids):
        f, active = f.to(device), (ids >= 0).to(device)
        xyz = delivered_positions(f[..., :3], active.long(), model.cfg)
        neighbors, _, _ = model.neighbor.neighborhood(xyz, active)
        mix = center_layout(xyz * scene.geometry.span.to(xyz), active, neighbors)
        plans = layouts(mix)
        y = model.semantic.encode(f, active)
        # 两条完整发送序列各取一个真实前缀，避免改变基础层噪声、块尺度或点序。
        packets = {}
        for key in ('32', '31'):
            z, gains = model.encode(y, plans[key], snr, xyz=xyz)
            packets[key] = (z.cpu(), gains.cpu())
            for name in (key, '2' + key[1]):
                q = plans[name]
                tier = int(q.max())
                frames[name].append(scale_frame(gains[:, :tier], q, magic=b'SCE3'))
                energy[name] += float(z[..., :model.prefix_widths[tier]].square().sum())
        first = model.prefix_widths[1]
        if (not torch.equal(packets['32'][0][..., :first], packets['31'][0][..., :first])
                or not torch.equal(packets['32'][1][:, 0], packets['31'][1][:, 0])):
            raise ValueError('q1 prefix changed across layouts')
        entries.append((xyz.cpu(), mix.cpu(), packets))
    table = torch.cat([q[q > 0] for _, q, _ in entries])
    units = torch.cat([f[..., :3][ids >= 0] for f, ids in zip(scene.groups, scene.group_ids)])
    xyz_bytes = len(encode_positions(units, table, model.cfg))
    if not (len(table) == len(scene.raw) and (table == 3).any()
            and 3 * int((table == 3).sum()) == 2 * int((table == 1).sum())):
        raise ValueError('no usable groups or invalid 2:3 split')
    accounts = {}
    for key, q in layouts(table).items():
        count = int(torch.tensor(model.layer_config.rates)[q].sum())
        accounts[key] = dict(tiers=torch.bincount(q, minlength=4).tolist(),
            tier_sha256=hashlib.sha256(q.byte().numpy().tobytes()).hexdigest(), power=energy[key]/count)
        for label, variance in [('accounting', None), ('finite_accounting', 0.)]:
            metadata = packet_metadata(model, scene, q, snr, len(scene.groups[0]), model.identity(),
                                       noise_variance=variance)
            accounts[key][label] = side_information_cost(dict(payload_complex_symbols=count, xyz_bytes=xyz_bytes,
                metadata_bytes=len(metadata), scale_stream_bytes=len(b''.join(frames[key]))))
    return entries, accounts


def batches(entries, limit=6):
    """仅合并尺寸一致的独立块。每个原始批次仍单独取噪声和计费。"""
    start = 0
    while start < len(entries):
        end = start + 1
        shape = entries[start][2]['32'][0].shape
        while end < min(start + limit, len(entries)) and entries[end][2]['32'][0].shape == shape:
            end += 1
        yield entries[start:end]
        start = end


def decode_group(model, scene, batch, snr, rng, clean):
    device = next(model.parameters()).device
    xyz, mix = [torch.cat([e[i] for e in batch]).to(device) for i in (0, 1)]
    plans = layouts(mix)
    noise = torch.cat([model.transmit(torch.zeros_like(e[2]['32'][0], device=device),
                                      snr, noiseless=clean, generator=rng) for e in batch])
    sigma2 = 0. if clean else 10 ** (-snr / 10) / 2
    active = mix > 0

    def raw(y):
        return to_raw(model.semantic.decode(y, active, xyz)[active], scene.geometry, model)

    decoded, states = {}, {}
    for key in ('32', '31'):
        z, gains = [torch.cat([e[2][key][i] for e in batch]).to(device) for i in (0, 1)]
        r = z + noise
        for name in (key, '2' + key[1]):
            q = plans[name]
            top = int(q.max())
            signal = r[..., :model.prefix_widths[top]]
            y, _ = model.receive(signal, gains[:, :top], q, xyz, snr, noise_variance=sigma2)
            decoded[name] = raw(y)
            states[name] = y

    # 只替换外围点。中心点保留完整 q3 渲染属性，所有分支复用同一份接收信号。
    low = mix == 1
    recipients = low[active][:, None]

    def patch(full, alternative):
        return torch.where(recipients, alternative, decoded[full])

    direct = torch.where(low[..., None], states['21'], states['31'])
    decoded['31_cap_attribute'] = patch('31', raw(direct))
    decoded['31_cap_all'] = patch('31', decoded['21'])
    decoded['32_cap_all'] = patch('32', decoded['22'])
    base, _ = model.receive(r[..., :model.prefix_widths[1]], gains[:, :1], active.long(), xyz,
                            snr, noise_variance=sigma2)
    decoded['31_base_only'] = patch('31', raw(base))
    return {k: v.cpu() for k, v in decoded.items()}


def measure(raw, scene, photos):
    raw = raw.cuda()
    if not torch.isfinite(raw).all():
        raise ValueError('nonfinite reconstruction')
    rows = []
    for camera, photo in zip(scene.test_cameras, photos):
        img = render(raw, camera, scene.degree, scene.white_background)
        row = dict(view=str(camera.image_name))
        for label, target in [('source', scene.reference.get(camera, raw.device)), ('photo', photo.cuda())]:
            mse = (img - target).square().mean()
            row[label+'_mse'] = float(mse)
            row[label+'_psnr'] = float(-10 * mse.clamp_min(1e-12).log10())
        rows.append(row)
    return dict(views=rows, **{k: fmean(r[k] for r in rows) for k in rows[0] if k != 'view'})


def paired_effects(metrics, key):
    # 正数统一表示改善。原始 MSE 也保留，用于判断交互效应。
    x = {k: r[key] * (-1 if key.endswith('_mse') else 1) for k, r in metrics.items()}
    return dict(concentration=x['31']-x['22'], downgrade_at_q2=x['21']-x['22'],
                downgrade_at_q3=x['31']-x['32'],
                interaction=(x['31']-x['32'])-(x['21']-x['22']),
                q3_to_q1_attribute=x['31']-x['31_cap_attribute'],
                q3_to_q1_total=x['31']-x['31_cap_all'], q3_to_q2_total=x['32']-x['32_cap_all'],
                all_enhancements_to_q1=x['31']-x['31_base_only'])


def evaluate_scene(run, out, model, plan, spec, settings):
    name, snr = spec['name'], settings.snr
    scene = endpoint_scene(spec, plan, model, out, stream_images=True)
    model.set_scene_geometry(scene.geometry)
    print(name, 'prepare', len(scene.raw), flush=True)
    entries, accounts = prepare(model, scene, snr)
    json_write(out/name/'accounting.json', accounts)
    photos = [cam.original_image[:3].cpu() for cam in scene.test_cameras]
    print(name, 'tiers', accounts['31']['tiers'], flush=True)
    for index in range(settings.trials + 1):
        clean = index == settings.trials
        path = 'finite_noiseless' if clean else 'awgn'
        trial = 0 if clean else index
        archived = json.loads((run/'evaluation/final'/name/'2'/path/str(trial)/'result.json').read_text())
        rng = torch.Generator(device='cuda').manual_seed(archived['seed'])
        buffers = {}
        start = 0
        for batch in batches(entries):
            part = decode_group(model, scene, batch, snr, rng, clean)
            if not buffers:
                buffers = {k: torch.empty_like(scene.raw) for k in part}
            end = start + len(part['22'])
            for k, v in part.items():
                buffers[k][start:end].copy_(v)
            start = end
        if start != len(scene.raw):
            raise ValueError('decoded point count changed')
        metrics = {key: measure(v, scene, photos) for key, v in buffers.items()}
        del buffers
        views = metrics['22']['views']
        delta = max(abs(a[k]-b[k]) for a, b in zip(views, archived['views'], strict=True)
                    for k in ('source_psnr', 'photo_psnr'))
        ledger = accounts['22']['finite_accounting' if clean else 'accounting']
        if (archived['codec_id'] != model.identity() or archived['snr_db'] != snr or delta > .005
                or [r['view'] for r in views] != [r['view'] for r in archived['views']]
                or archived['accounting']['total_channel_uses'] != ledger['total_channel_uses']):
            raise ValueError(f'uniform q2 differs from archive, maximum {delta} dB')
        effects = {k: paired_effects(metrics, k) for k in ('source_psnr', 'photo_psnr', 'source_mse', 'photo_mse')}
        json_write(out/name/f'{path}_{trial}.json', dict(metrics=metrics, effects=effects,
            seed=archived['seed'], archive_max_db=delta))
        print(name, path, trial, 'source', round(metrics['22']['source_psnr'], 5),
              {k: round(v, 5) for k, v in effects['source_psnr'].items()}, flush=True)


@torch.inference_mode()
def main(run, out, names):
    model, plan, settings, codec_id = load_endpoint(run)
    if not model.layer_config.attribute_context or model.layer_config.q2_proxy_samples:
        raise ValueError('requires prefix-causal three-tier attribute context')
    scenes = {s['name']: s for s in plan['selected_scenes']}
    selected = names or list(scenes)
    if not set(selected) <= scenes.keys() or len(set(selected)) != len(selected):
        raise ValueError('invalid scene list')
    out.mkdir(parents=True, exist_ok=False)
    json_write(out/'plan.json', dict(run=str(run.resolve()), codec_id=codec_id, scenes=selected,
        snr=settings.snr, trials=settings.trials, side='reliable XYZ16, serialized reference accounting',
        layout='Morton quintets, nearest covering medoid pair; other points remain q2'))
    torch.set_num_threads(settings.cpu_threads)
    model.cuda().eval().requires_grad_(False)
    with stable_rasterization(plan['render_stability']['bin_budget_bytes']):
        for name in selected:
            evaluate_scene(run, out, model, plan, scenes[name], settings)
    json_write(out/'complete.json', dict(scenes=selected, codec_id=codec_id, status='complete'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+')
    args = parser.parse_args()
    main(args.run, args.out, args.scenes)
