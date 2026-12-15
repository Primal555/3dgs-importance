"""用同一条坐标与属性链路核对真实分配表、等档基线和混档压力测试。"""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .attribute_context_layout import sample_layout
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .displacement_evaluation import presentation, real_cost, reference_views, snapshot
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import BLOCK, decoded_scene, sources
from .online_geometry_training import digest, write
from .progressive_allocation_codec import allocated_packet, allocation_endpoint, checked_tiers
from .progressive_allocation_objective import CleanPhotoDistortion


def stress_layout(scene, through, seed):
    # Match attribute_context_layout.scene_layout, including the original unquantized
    # coordinates for anchor ranking. Restore PLY order before calling the allocator.
    xyz = scene.geom.normalize(scene.raw[:, :3])
    xyz = F.pad(xyz, (0, 0, 0, -len(xyz) % BLOCK)).reshape(-1, BLOCK, 3)
    live = torch.arange(xyz.shape[0]*BLOCK).reshape(-1, BLOCK) < len(scene.raw)
    q = sample_layout(xyz, live, through, scene.geom.span, torch.Generator().manual_seed(seed+700001))
    original = torch.empty(len(scene.raw), dtype=torch.long)
    original[scene.order] = q[live]
    return original


def layouts(scene, info, table=None):
    n, through = len(scene.raw), info['through']
    candidates = dict(stress=stress_layout(scene, through, info['seed']))
    if table is not None:
        candidates['policy'] = checked_tiers(table, n, through)
    result = {f'q{k}': torch.full((n,), k, dtype=torch.long) for k in range(1, through+1)}
    for key, q in candidates.items():
        if not q.any():
            raise ValueError('整场景均为 q0，没有可发送的点')
        result[key+'_keep_q1'] = q.clamp_max(1)
        result[key] = q
        if key == 'policy' and through > 1:
            # Hold every retained ID and the attribute rate histogram fixed.
            permuted = q.clone()
            ids = torch.where(q > 0)[0]
            g = torch.Generator().manual_seed(info['seed']+700002)
            permuted[ids] = q[ids[torch.randperm(len(ids), generator=g)]]
            result['shuffled_positive'] = permuted
    return result


def read_policy(path, scene, through):
    q = checked_tiers(np.load(path, allow_pickle=False), len(scene.raw), through)
    # A table may come from another codec. Only the source rows and the table
    # identity are shared. Its historical rate, distortion and C_ref do not transfer.
    if path.name == 'selected_tiers.npy' and path.parent.name == 'deployment':
        run = path.parent.parent
        if (run/'complete.json').is_file():
            complete = json.loads((run/'complete.json').read_text(encoding='utf8'))
            if 'tier_sha256' in complete and tier_hash(q) != complete['tier_sha256']:
                raise ValueError('归档分配表摘要不匹配')
        if (run/'plan.json').is_file():
            plan = json.loads((run/'plan.json').read_text(encoding='utf8'))
            source = plan.get('spec', {})
            if source.get('name', scene.name) != scene.name:
                raise ValueError('分配表来自其他场景')
    return q


@torch.no_grad()
def assess_layout(model, attr, scene, q, through, spec, batch, measure, objective, clean=None):
    """The renderer always compares against the full original PLY, including deleted rows."""
    p, direct = allocated_packet(scene, attr, q, through, spec.snr, spec.draw, batch, clean=clean is None)
    if clean is None:
        clean = measure(direct)
    del direct
    widths = p.gain_counts()
    rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw, gain_counts=widths)
    fields = real_cost(p, rx)
    if fields != AllocationUses(scene, q, through).fields:
        raise ValueError('分配器预计的各路开销与逐路实发复信道使用次数不符')
    if fields['gain'] != 6*int(widths.sum()) or int(p.counts.sum()) != int((q > 0).sum()):
        raise ValueError('实发增益数或接收点数与分配表不一致')
    full = measure(decoded_scene(attr, p, rx, batch))
    components = objective.with_clean(full['source_mse'], full['structure_error'], clean['photo_mse'])
    return dict(tier_sha256=tier_hash(q), tiers=torch.bincount(q, minlength=4).tolist(),
                live_blocks=len(widths), fields=fields, measured_uses=sum(fields.values()),
                snr_db=spec.snr, draw=spec.draw, clean=clean, received=full, **components)


def summarize(rows):
    if not rows:
        raise ValueError('缺少配对结果')
    summary = {}
    for key in rows[0]:
        samples = [r[key] for r in rows]
        first = samples[0]
        if any((s['tier_sha256'], s['fields']) != (first['tier_sha256'], first['fields']) for s in samples):
            raise ValueError('重复试次的分配表或发送成本发生变化')
        summary[key] = dict(uses=first['measured_uses'], attributes=first['fields']['attributes'],
                            source_psnr=mean(s['received']['source_psnr'] for s in samples),
                            photo_psnr=mean(s['received']['photo_psnr'] for s in samples),
                            clean_photo_psnr=first['clean']['photo_psnr'],
                            distortion=mean(s['allocation_distortion'] for s in samples))
    deltas = {}
    for key in ('stress', 'policy'):
        if key not in summary:
            continue
        keep = key+'_keep_q1'
        for label, left, right in [('drop', 'q1', keep), ('upgrade', keep, key), ('total', 'q1', key)]:
            deltas[key+'_'+label] = {k: v-summary[left][k] for k, v in summary[right].items()}
    if 'shuffled_positive' in summary:
        deltas['policy_vs_shuffle'] = {k: v-summary['shuffled_positive'][k] for k, v in summary['policy'].items()}
    return dict(layouts=summary, deltas=deltas)


@torch.no_grad()
def run(args):
    if args.device != 'cuda' or not 1 <= args.trials <= 32:
        raise ValueError('渲染需 CUDA，独立试次数为 1 至 32')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    model, _, records, config, _ = frozen_base(args, device)
    index = list(records).index(args.scene)
    records = {args.scene: records[args.scene]}
    attr, info = allocation_endpoint(args.attribute, records, device)
    scene, = sources(args.manifest, args.root, records)
    model.fine.dense_grid = True
    source_hash = digest(args.source)
    _, arms = snapshot(args.snapshot, source_hash, device, model)
    if args.arm not in arms:
        raise ValueError(f'坐标存档没有 {args.arm} 分支')
    install(model, arms[args.arm])
    objective = CleanPhotoDistortion('mse_ssim', info['ssim_weight'], 1.)
    table = read_policy(args.tiers, scene, info['through']) if args.tiers else None
    choices = layouts(scene, info, table)
    specs = [presentation(scene, index, config, trial, 10.) for trial in range(args.trials)]
    measure = reference_views(scene, specs[0], device, objective=objective)
    plan = dict(version='context_allocation_v1', endpoint=info, scene=scene.name,
                ply_sha256=scene.record['ply_sha256'], coordinate_sha256=source_hash,
                snapshot_sha256=digest(args.snapshot), arm=args.arm,
                tiers_sha256={k: tier_hash(v) for k, v in choices.items()}, trials=args.trials,
                scope='validation', views=list(specs[0].views), objective=objective.identity(),
                cost='measured JSCC complex channel uses, public tier sequence and block lengths',
                pairing='attribute noise by original Morton slot and prefix, geometry noise by stream slot')
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'plan.json', plan)
    if table is not None:
        costs = AllocationUses(scene, table, info['through'])
        write(args.out/'action_uses.json', costs.histogram())
    rows, clean_by_mask = [], {}
    for i, spec in enumerate(specs):
        trial = {}
        for key, q in choices.items():
            mask = tier_hash(q > 0)
            row = assess_layout(model, attr, scene, q, info['through'], spec, config.attribute_batch,
                                measure, objective, clean_by_mask.get(mask))
            clean_by_mask[mask] = row['clean']
            trial[key] = row
            write(args.out/f'{key}_{i}.json', row)
            print(i, key, row['measured_uses'], row['received']['source_psnr'],
                  row['received']['photo_psnr'], flush=True)
        rows.append(trial)
    write(args.out/'complete.json', summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    parser.add_argument('--attribute', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--arm', default='vector', choices=('vector', 'relative', 'render'))
    parser.add_argument('--scene', required=True)
    parser.add_argument('--tiers', type=Path, help='原始 PLY 行序的 selected_tiers.npy')
    parser.add_argument('--trials', type=int, default=3)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
