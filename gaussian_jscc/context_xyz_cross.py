"""校准增益后固定同一收包结果，分开检查坐标对属性解码和渲染位置的影响。"""
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, arguments, bundle, specs_for, start
from .displacement_evaluation import real_cost, reference_views, split_relative_errors
from .online_geometry import tree_sizes, upper_batch
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, read, write
from .progressive_allocation_codec import allocated_packet


def cross(actual, exact):
    if actual.shape != exact.shape or actual.ndim != 2 or actual.shape[1] < 4:
        raise ValueError('要求同一收包中保留高斯的原始行序')
    return dict(received=actual, position=torch.cat((exact[:, :3], actual[:, 3:]), 1),
                context=torch.cat((actual[:, :3], exact[:, 3:]), 1), exact=exact)


def effects(rows):
    result = {}
    for metric in ('source_psnr', 'photo_psnr', 'source_mse', 'structure_error'):
        values = {k: mean(r['scores'][k][metric] for r in rows) for k in rows[0]['scores']}
        direct = values['position']-values['received']
        context = values['context']-values['received']
        total = values['exact']-values['received']
        result[metric] = dict(values=values, position=direct, context=context,
                              interaction=total-direct-context, total=total)
    return result


def positions(model, scene, packet, rx, spec):
    """逐一替换落点里的量程、共享中心与两组相对位移。属性固定，保持原始点序。"""
    xyz = rx.unit.new_tensor(packet.points)
    low = scene.geom.lower.to(xyz)
    span = scene.geom.span.to(xyz)
    exact = replace(rx, unit=xyz, frame=torch.cat((low, span)))
    group, _ = tree_sizes(packet.counts)
    owner = torch.as_tensor(np.repeat(np.arange(len(group))//32, group), device=xyz.device)
    center = upper_batch(packet.points, packet.counts, scene.geom)[0].reshape(-1, 3).to(xyz)
    est = model.upper(packet.points, packet.counts, scene.geom, rx.frame, rx.power, spec.snr, spec.draw)[0]
    error = (est-center[:len(est)])[owner]
    relative = xyz+error
    swaps = dict(frame=exact.xyz(rx.unit), center=rx.xyz(rx.unit-error), relative=rx.xyz(relative))
    swaps.update({k: rx.xyz(v) for k, v in split_relative_errors(rx.unit, relative, packet.counts).items()})
    return exact, swaps


@torch.no_grad()
def paired(model, attr, scene, spec, config, q, measure, archived):
    packet, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, config.attribute_batch)
    rx = model(packet.points, packet.counts, scene.geom, packet.gains, spec.snr, spec.draw,
               gain_counts=packet.gain_counts())
    fields = real_cost(packet, rx)
    if (archived['draw'] != spec.draw or archived['snr_db'] != spec.snr
            or archived['tier_sha256'] != tier_hash(q) or archived['fields'] != fields
            or archived['measured_uses'] != sum(fields.values()) or fields != AllocationUses(scene, q, 3).fields
            or [t['name'] for t in archived['received']['views']] != list(spec.views)):
        raise ValueError('预算、档位、噪声或相机不同')
    actual = decoded_scene(attr, packet, rx, config.attribute_batch)
    exact, swaps = positions(model, scene, packet, rx, spec)
    target = decoded_scene(attr, packet, exact, config.attribute_batch)
    scores = {}
    for key, raw in cross(actual, target).items():
        scores[key] = measure(raw)
    if any(abs(scores['received'][k]-archived['received'][k]) > .002
           for k in ('source_psnr', 'photo_psnr')):
        raise ValueError('未复现校准增益后的完整链路')
    print('cross', scene.name, spec.draw, {k: round(v['source_psnr'], 4) for k,v in scores.items()}, flush=True)
    for key, xyz in swaps.items():
        scores[key] = measure(torch.cat((xyz, actual[:, 3:]), 1))
    return dict(scores=scores, fields=fields, draw=spec.draw, tier_sha256=tier_hash(q))


@torch.no_grad()
def run(args):
    if args.gain_checkpoint is None:
        raise ValueError('需要锁定增益校准模型')
    model, attr, _, records, config, objective, plan = bundle(args, SCENES[:2])
    old = read(args.curve/'plan.json')
    if (old['version'] != 'context_curve_v1' or old['split'] != 'validation'
            or any(old[k] != v for k,v in plan.items())):
        raise ValueError('配对参照与收发模型或场景不符')
    plan.update(version='context_xyz_cross_v1', reference_plan=digest(args.curve/'plan.json'),
                keys=['q3', 'b80', 'q2', 'q1'], diagnostics='XYZ16 oracle, gains always received')
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records):
        specs = specs_for(scene, 'validation', config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        results[scene.name] = {}
        for key in plan['keys']:
            base = args.curve/scene.name/key
            folder = args.out/scene.name/key
            folder.mkdir(parents=True, exist_ok=True)
            q = torch.as_tensor(np.load(base/'tiers.npy', allow_pickle=False)).long()
            rows = []
            for i, spec in enumerate(specs):
                path = folder/f'{i}.json'
                if not path.exists():
                    print('pair', scene.name, key, i, flush=True)
                    row = paired(model, attr, scene, spec, config, q, measure, read(base/path.name))
                    write(path, row)
                item = read(path)
                if item['draw'] != spec.draw or item['tier_sha256'] != tier_hash(q):
                    raise ValueError('恢复运行时布局或试次不同')
                rows.append(item)
            stats = results[scene.name][key] = effects(rows)
            print('source', scene.name, key, stats['source_psnr'], flush=True)
            write(args.out/'progress.json', results)
        del measure
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--curve', type=Path, required=True)
    run(parser.parse_args())
