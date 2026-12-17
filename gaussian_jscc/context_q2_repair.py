"""复用实验 A 的档位表和实际 JSCC 收包，配对开关 q2 的 16 个增量复符号修复。"""
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_center_transfer import check_archive
from .context_curve_experiment import SCENES, arguments, specs_for, start, timer
from .displacement_evaluation import real_cost, reference_views
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, read, write
from .progressive_allocation_codec import allocated_packet, checked_tiers
from .relative_impact import prepare


LAYOUTS = ('q2', 'keep_q2', 'keep_q23', 'b80')
METRICS = ('source_psnr', 'photo_psnr', 'source_mse', 'photo_mse', 'structure_error')


@torch.no_grad()
def paired(model, attr, scene, q, spec, batch, measure):
    """同一组坐标、增益、估计噪声功率和属性观测只发送一次。"""
    wire = attr.wire_repair
    if (wire is None or wire.training or wire.mode != 'full' or wire.disabled_tiers
            or wire.repaired_prefix or tuple(attr.prefix_widths) != (0, 16, 48, 96)):
        raise ValueError('需要实验 A 的三档评估模型，初始各段修复均开启')
    packet, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, batch)
    rx = model(packet.points, packet.counts, scene.geom, packet.gains, spec.snr, spec.draw,
               gain_counts=packet.gain_counts())
    fields = real_cost(packet, rx)
    scores = {}
    previous = wire.disabled_tiers
    try:
        for key, disabled in (('on', ()), ('off', (2,))):
            wire.disabled_tiers = disabled
            scores[key] = measure(decoded_scene(attr, packet, rx, batch))
    finally:
        wire.disabled_tiers = previous
    return dict(draw=spec.draw, snr_db=spec.snr, tier_sha256=tier_hash(q), fields=fields,
                measured_uses=sum(fields.values()), scores=scores)


def verify(row, archive, spec, identity, fields):
    for key in ('on', 'off'):
        scores = row['scores'][key]
        check_archive(dict(row, received=scores), spec, identity, fields)
        if not all(np.isfinite(scores[m]) for m in METRICS):
            raise ValueError('配对渲染指标无效')
    check_archive(archive, spec, identity, fields, row['scores']['on'])
    # 同卡复现时同时核对逐视角结果，避免正负误差在平均时相互抵消。
    for a, b in zip(archive['received']['views'], row['scores']['on']['views'], strict=True):
        if any(abs(a[m]-b[m]) > .002 for m in ('source_psnr', 'photo_psnr')):
            raise ValueError('开启修复时未复现实验 A 的逐视角 PSNR')


def summarize(rows):
    first = rows[0]
    if (len({r['draw'] for r in rows}) != len(rows)
            or any(r[k] != first[k] for r in rows for k in ('fields', 'tier_sha256', 'snr_db'))):
        raise ValueError('重复试次或布局与成本变化')
    result = dict(uses=first['measured_uses'], fields=first['fields'], tier_sha256=first['tier_sha256'],
                  trials=len(rows), views=len(first['scores']['on']['views']), off_minus_on={})
    for key in ('on', 'off'):
        result[key] = {m: mean(r['scores'][key][m] for r in rows) for m in METRICS}
    for m in METRICS:
        diff = [r['scores']['off'][m]-r['scores']['on'][m] for r in rows]
        result['off_minus_on'][m] = dict(mean=mean(diff), draws=diff)
    return result


@torch.no_grad()
def run(args):
    model, attr, records, config, objective, plan = prepare(args, (args.scene,))
    scene, = sources(args.manifest, args.root, records)
    specs = specs_for(scene, 'validation', config, args.trials)
    base = args.reference/scene.name
    ref = read(base/'plan.json')
    if (ref['version'] != 'context_tier_value_v1' or ref['scene'] != scene.name
            or ref['split'] != 'validation' or ref['views'] != list(specs[0].views)
            or ref['draws'] != [s.draw for s in specs] or any(ref[k] != v for k, v in plan.items())
            or len(set(args.layouts)) != len(args.layouts)):
        raise ValueError('需要实验 A 原始模型、场景、视角和噪声试次，每个布局只测一次')
    plan.update(version='context_q2_repair_v1', scene=scene.name, split='validation',
                reference_plan=digest(base/'plan.json'), draws=ref['draws'], views=ref['views'],
                layouts=args.layouts, disabled_tiers=[2], difference='off minus on')
    start(args, plan)
    device = attr.attr_mean.device
    measure = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
    results = {}
    for key in args.layouts:
        root = base/key
        q = checked_tiers(np.load(root/'tiers.npy', allow_pickle=False), len(scene.raw), 3)
        identity = tier_hash(q)
        fields = AllocationUses(scene, q, 3).fields
        if identity != ref['tier_sha256'][key]:
            raise ValueError('实验 A 的档位表已改变')
        path = args.out/key
        path.mkdir(exist_ok=True)
        rows = []
        for i, spec in enumerate(specs):
            file = path/f'{i}.json'
            archive = read(root/file.name)
            check_archive(archive, spec, identity, fields)
            if not file.exists():
                t0 = timer(device)
                row = paired(model, attr, scene, q, spec, config.attribute_batch, measure)
                row['seconds'] = timer(device)-t0
                verify(row, archive, spec, identity, fields)
                write(file, row)
            else:
                row = read(file)
                verify(row, archive, spec, identity, fields)
            rows.append(row)
            results[key] = summarize(rows)
            write(args.out/'progress.json', results)
            diff = results[key]['off_minus_on']
            print(scene.name, key, len(rows), 'off-on mean source/photo',
                  *(round(diff[m]['mean'], 6) for m in METRICS[:2]),
                  'uses', row['measured_uses'], 'seconds', round(row['seconds'], 1), flush=True)
    write(args.out/'complete.json', results)
    print('complete', scene.name, args.layouts, flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--scene', choices=SCENES[:2], required=True)
    parser.add_argument('--center-run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='实验 A 结果根目录')
    parser.add_argument('--layouts', nargs='+', choices=LAYOUTS, default=list(LAYOUTS))
    run(parser.parse_args())
