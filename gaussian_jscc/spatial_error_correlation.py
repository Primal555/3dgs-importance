"""固定坐标 JSCC 收包，在同一高斯的多次属性恢复之间按块、按点重排，再配对渲染。"""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .allocation import scene_fingerprint
from .attribute_context_layout import sample_layout
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for, start
from .context_keep_experiment import photo
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive
from .displacement_evaluation import restore_context
from .displacement_experiment import base_args
from .online_geometry_scene import BLOCK, decoded_scene, sources
from .online_geometry_training import digest, load, read, render, write
from .progressive_attribute_experiment import _same_q1_inputs
from .tier_messages import MODE as TIER_HEADS
from .value_experiment import codec


NAMES = (*SCENES[:2], 'bonsai')
ARMS = ('baseline', 'spatial', 'heads')
METRICS = ('source_mse', 'photo_mse', 'source_psnr', 'photo_psnr',
           'variance', 'mean_to_source_mse', 'mean_to_photo_mse')


def validation_layout(scene, tier, mixed, seed, *, blocks_per_batch):
    """复用信道验证的批次、归一化坐标、补齐和抽样顺序，结果转回原 PLY 行号。"""
    if not mixed:
        return torch.full((len(scene.raw),), tier, dtype=torch.long)
    rng = torch.Generator().manual_seed(seed + 700001)
    blocks = scene.geom.normalize(scene.raw[:, :3]).split(BLOCK)
    parts = []
    for i in range(0, len(blocks), blocks_per_batch):
        group = blocks[i:i+blocks_per_batch]
        xyz = pad_sequence(group, batch_first=True)
        active = torch.arange(xyz.shape[1])[None] < torch.tensor([len(b) for b in group])[:, None]
        q = sample_layout(xyz, active, tier, scene.geom.span, rng)
        parts.append(q[active])
    result = torch.empty(len(scene.raw), dtype=torch.long)
    result[scene.order] = torch.cat(parts)
    return result


def regroup(samples, counts, scale, seed):
    """每个单位独立置换试次。相同接收行的整套属性一起移动，删点后的块长可以不同。"""
    draws, points, _ = samples.shape
    counts = np.asarray(counts)
    if (draws < 2 or counts.ndim != 1 or counts.dtype.kind not in 'iu' or
            (counts < 1).any() or counts.sum() != points or scale not in ('block', 'point')):
        raise ValueError('重排单位、试次或收包块长无效')
    # 在 CPU 上用相同种子生成置换，使不同 GPU 的三套模型共享同一重排。
    units = len(counts) if scale == 'block' else points
    order = np.broadcast_to(np.arange(draws), (units, draws))
    shuffled = np.random.default_rng(seed).permuted(order, axis=1)
    if scale == 'block':
        shuffled = np.repeat(shuffled, counts, axis=0)
    trials = torch.as_tensor(shuffled.T, device=samples.device)
    return samples[trials, torch.arange(points, device=samples.device)]


def image_moments(images, source, picture):
    """逐试次算 PSNR，另将样本 MSE 分解为样本方差和均值图的误差。"""
    center = images.mean(0)
    src = (images-source).square().mean((1, 2, 3))
    pic = (images-picture).square().mean((1, 2, 3))
    return torch.stack((src.mean(), pic.mean(),
                        -10*src.clamp_min(1.e-12).log10().mean(),
                        -10*pic.clamp_min(1.e-12).log10().mean(),
                        (images-center).square().mean(),
                        (center-source).square().mean(), (center-picture).square().mean()))


def measure(samples, views, scene):
    rows = []
    for cam, source, picture in views:
        images = torch.stack([render(raw, cam, scene.degree, scene.record['white_background'])
                              for raw in samples])
        rows.append(image_moments(images, source, picture))
        del images
    values = torch.stack(rows)
    if not torch.isfinite(values).all():
        raise ValueError('渲染产生非有限数值')
    return [dict(zip(METRICS, row)) for row in values.tolist()]


def summarize(scores):
    """先逐视角平均重复置换，再对视角等权平均。每个差值均为重排后减原始收包。"""
    avg, delta = {}, {}
    for arm, repeats in scores.items():
        if not repeats or any(len(r) != len(scores['natural'][0]) for r in repeats):
            raise ValueError('不同重排的视角数量不一致')
        avg[arm] = {k: mean(v[k] for rows in repeats for v in rows) for k in METRICS}
    for arm in ('block', 'point'):
        delta[arm] = {k: avg[arm][k]-avg['natural'][k] for k in METRICS}
        delta[arm]['improved_source_views'] = sum(
            mean(r[i]['source_mse'] for r in scores[arm]) < v['source_mse']
            for i, v in enumerate(scores['natural'][0]))
    return dict(means=avg, change=delta)


def restore_models(paths, tier, records, device):
    models = {}
    for name, folder in paths.items():
        saved = load(folder/f'layer_{tier:02d}.pt')
        plan = saved['plan']
        if name == 'baseline':
            base = plan
        extra = dict(spatial_content=True) if name != 'baseline' else {}
        if name == 'heads':
            extra['message_mode'] = TIER_HEADS
        if (base['channel'].get('spatial_content') or plan['channel'] != dict(base['channel'], **extra)
                or not _same_q1_inputs(base, plan) or plan['schedule'] != base['schedule']):
            raise ValueError('需要同步数、语义底座、视角和训练设置的原版、内部空间组、四头组')
        models[name] = restore_context(saved, records, device, through=tier)
    return models


def check_layout(model, attr, scene, q, config, args, fields, specs, views, *, probe=None):
    tx = Transmission(attr, scene, q, config.attribute_batch, args.batch)
    first, rx = receive(model, attr, scene, tx, specs[0].draw, fields)
    # 只出一次坐标、量程和增益观测。无噪声参照和所有带噪样本共用接收点序。
    clean = decoded_scene(attr, tx.clean, replace(rx, power=0.), args.batch)
    scores = {'finite_attribute': [measure(clean[None], views, scene)]}
    samples = clean.new_empty(len(specs), *clean.shape)
    for i, spec in enumerate(specs):
        packet = first if not i else tx.draw(attr, spec.draw)
        samples[i].copy_(decoded_scene(attr, packet, rx, args.batch))
        del packet
    if not torch.equal(samples[..., :3], clean[None, :, :3].expand_as(samples[..., :3])):
        raise ValueError('同一高斯在不同试次中的坐标不一致')
    counts, power = first.counts, float(rx.power)
    extra = {} if probe is None else dict(paths=probe(attr, tx, first, rx))
    del first, tx, clean, rx
    scores['natural'] = [measure(samples, views, scene)]
    for offset, scale in enumerate(('block', 'point')):
        scores[scale] = []
        for repeat in range(args.repeats):
            seed = specs[0].draw + 2*repeat + offset
            scores[scale].append(measure(regroup(samples, counts, scale, seed), views, scene))
    return dict(scores=scores, noise_power=power, **summarize(scores), **extra)


@torch.no_grad()
def run(args):
    if not (0 < args.memory_fraction <= 1 and 4 <= args.trials <= 8 and args.repeats >= 1 and args.batch > 0):
        raise ValueError('显存比例、试次、重复次数或批量无效')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.phase = 'check'
    model, _, records, config, _, geometry = codec(args, SCENES[:2])
    paths = {name: getattr(args, name) for name in ARMS}
    base = load(paths['baseline']/'layer_01.pt')['plan']
    # 坐标模型只保存了相机和点云记录。混档采样的批次来自属性信道验证配置。
    batch_blocks = base['scene_records'][args.scene]['blocks_per_batch']
    entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == args.scene)
    if args.scene == 'bonsai':
        records[args.scene] = dict(base['scene_records'][args.scene], ply_sha256=digest(args.root/entry['ply']))
    records = {args.scene: records[args.scene]}
    scene, = sources(args.manifest, args.root, records)
    if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != base['scene_records'][scene.name]['fingerprint']:
        raise ValueError('点云与信道训练存档不一致')
    specs = specs_for(scene, 'validation', config, args.trials, scenes=(*SCENES, 'bonsai'))
    plan = dict(version='spatial_error_correlation_v1', scene=args.scene, geometry=geometry,
                checkpoints={n: [digest(p/f'layer_{t:02d}.pt') for t in (1, 2)] for n, p in paths.items()},
                batch=args.batch, snr_db=10., split='validation', views=list(specs[0].views),
                geometry_draw=specs[0].draw, attribute_draws=[s.draw for s in specs],
                repeats=args.repeats, layout_seed=base['settings']['seed']+700001,
                cost='complex channel uses per delivery, public tier order and block lengths',
                scope='fixed received XYZ, frame, gains and noise estimate within each codec and layout',
                change='regrouped minus natural, same received Gaussian rows and attributes')
    start(args, plan)
    lookup, ref = scene.views(selected=specs[0].views)
    views = [(lookup[k], ref.get(lookup[k], args.device), photo(lookup[k], args.device)) for k in specs[0].views]
    results = {}
    for tier in (1, 2):
        models = restore_models(paths, tier, records, args.device)
        for mixed in (False, True):
            layout = f'q{tier}' + ('_mixed' if mixed else '')
            q = validation_layout(scene, tier, mixed, base['settings']['seed'], blocks_per_batch=batch_blocks)
            fields = AllocationUses(scene, q, 3).fields
            meta = dict(layout=layout, tier_sha256=tier_hash(q), counts=torch.bincount(q, minlength=4).tolist(),
                        fields=fields, uses=sum(fields.values()))
            results[layout] = {}
            for name, attr in models.items():
                path = args.out/f'{layout}_{name}.json'
                if path.exists():
                    row = read(path)
                    if any(row[k] != v for k, v in meta.items()):
                        raise ValueError('续测布局或通信成本不同')
                else:
                    print(scene.name, layout, name, meta['counts'], flush=True)
                    row = dict(meta, **check_layout(model, attr, scene, q, config, args, fields, specs, views))
                    write(path, row)
                results[layout][name] = {k: v for k, v in row.items() if k != 'scores'}
                write(args.out/'progress.json', results)
                print('原场景 PSNR 变化', {k: round(v['source_psnr'], 5) for k, v in row['change'].items()},
                      flush=True)
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', *ARMS):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--memory-fraction', type=float, default=.5)
    parser.add_argument('--trials', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
