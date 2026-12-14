"""冻结坐标和属性网络，检验同档点对的发送顺序对三轮 JSCC 的影响。"""

import argparse
from dataclasses import replace
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from .displacement_cooperation import leaf_errors
from .displacement_evaluation import (context_endpoint, inspect, presentation, real_cost,
                                      reference_views, snapshot)
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import decoded_scene, layout, packet, sources
from .online_geometry_training import digest, read, write
from .pair_frame import source_order
from .pair_locality import check_order, compact_order
from .sibling_position_channel import analyze


def geometry_profile(points, counts, span):
    result = []
    for j, band in enumerate(analyze(points, counts)[:8]):
        v = np.abs(band * span)
        lengths = np.linalg.norm(v, axis=1)
        sizes = counts // (2 << j)
        starts = (np.cumsum(sizes) - sizes)[sizes > 0] if j < 3 else np.arange(0, len(v), 32)
        peaks = np.maximum(np.maximum.reduceat(v, starts, axis=0), span / 65535.)
        result.append(dict(level=j+1, count=len(v), over_5=int((lengths > 5.).sum()),
                           p99=float(np.quantile(lengths, .99)), maximum=float(lengths.max()),
                           sum_squared=float((v**2).sum()), range_squared=float((peaks**2).sum())))
    return result


def prepare(scene, spec):
    sl, q = layout(scene, spec.start, spec.blocks, spec.layout)
    labels = q.flatten()[:len(scene.grid[sl])].numpy()
    ids, _, counts = source_order(labels)
    xyz, tiers = scene.grid[sl][ids] / 65535., labels[ids]
    span = scene.geom.span.numpy()
    start = time.monotonic()
    order = compact_order(xyz, counts, tiers, span)
    seconds = time.monotonic() - start
    check_order(order, counts, tiers)
    report = dict(layout=spec.layout, points=len(xyz), moved=int((order != np.arange(len(xyz))).sum()),
                  order_sha256=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
                  seconds=seconds, original=geometry_profile(xyz, counts, span),
                  compact=geometry_profile(xyz[order], counts, span))
    return xyz, order, report


def tails(scene, xyz, counts, rx):
    truth = rx.unit.new_tensor(xyz)
    span = scene.geom.span.to(truth)
    world = (rx.xyz(rx.unit) - (scene.geom.lower.to(truth) + span * truth)).square().sum(1)
    leaf = leaf_errors(rx.unit, truth, span, counts)
    result = {}
    for name, error in [('leaf', leaf), ('world', world)]:
        result[name] = dict(rmse=float(error.mean().sqrt()), maximum=float(error.max().sqrt()),
                            worst_1pct_mse=float(error.topk(max(1, len(error)//100)).values.mean()),
                            top8_share=float(error.topk(8).values.sum()/error.sum().clamp_min(1.e-20)))
    return result


def verify_pair(archive, scene_name, step, trial, spec, points, fields):
    expected = dict(scene=scene_name, step=step, trial=trial, snr=spec.snr, layout=spec.layout,
                    draw=spec.draw, views=list(spec.views), points=points, fields=fields,
                    uses=sum(fields.values()))
    for key, value in expected.items():
        if archive[key] != value:
            raise ValueError(f'与整组位移归档不匹配，字段 {key}')
    return expected


def evaluate(model, attr, scene, spec, step, trial, config, measure, xyz, order, archive):
    p = packet(scene, attr, spec.start, spec.blocks, spec.layout, spec.snr, spec.draw,
               config.attribute_batch, attributes=True, sender_order=order)
    if not np.array_equal(p.points, xyz[order]):
        raise ValueError('重排点集和原始布局不匹配')
    # 按点配对属性噪声，按物理槽配对几何噪声。对照组的渲染使用同权重的完整归档。
    ref = archive['arms']['vector']
    old = model(xyz, p.counts, scene.geom, p.gains, spec.snr, spec.draw)
    original = tails(scene, xyz, p.counts, old)
    for key in ('world', 'leaf'):
        if not np.isclose(original[key]['rmse'], ref[key+'_rmse'], rtol=1.e-4, atol=1.e-7):
            raise ValueError(f'原顺序下的 {key} RMSE 复现失败')
    rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw)
    fields = real_cost(p, rx)
    if fields != real_cost(p, old):
        raise ValueError('交换点对改变了实际发送符号数')
    row = verify_pair(archive, scene.name, step, trial, spec, len(xyz), fields)
    compact = inspect(model, attr, p, scene, spec, config, measure, rx, False)
    # 保留实收属性与增益，代入精确坐标，测量重排本身造成的邻域并列和光栅化差异。
    exact = replace(rx, unit=rx.unit.new_tensor(p.points),
                    frame=torch.cat((scene.geom.lower, scene.geom.span)).to(rx.frame))
    compact['exact_xyz'] = measure(decoded_scene(attr, p, exact, config.attribute_batch))
    row.update(original={k: ref[k] for k in ('full', 'exact_xyz', 'neighbors', 'p99')},
               compact=compact, power=model.vector.energy_report())
    row['original']['tails'] = original
    compact['tails'] = tails(scene, p.points, p.counts, rx)
    row['delta'] = {path: {metric: compact[path][metric] - ref[path][metric]
                           for metric in ('source_psnr', 'photo_psnr')} for path in ('full', 'exact_xyz')}
    return row


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('完整场景渲染需要 CUDA')
    torch.cuda.set_per_process_memory_fraction(.14, device.index)
    model, _, records, config, _ = frozen_base(args, device)
    attr = context_endpoint(args.context, records, device)
    src = digest(args.source)
    step, arms = snapshot(args.snapshot, src, device, model)
    install(model, arms['vector'])
    reference = read(args.reference/'plan.json')
    done = read(args.reference/'complete.json')
    if (reference['source_sha256'] != src or reference['snapshot_sha256'] != digest(args.snapshot)
            or reference['attribute_id'] != attr.identity() or not reference['context']
            or reference.get('center_grid_factor', 1) != 1
            or not reference['diagnostics'] or done['step'] != step or done['arms'] != ['vector']
            or done['trials'] != reference['trials']):
        raise ValueError('需要同一坐标存档、属性模型及完整验证归档')
    plan = dict(version='pair_locality_v1', reference=reference, scenes=list(records),
                snrs=list(config.validation_snr), noise='same Gaussian for attributes, same slot for geometry',
                scope='frozen validation, public tier order and block sizes, actual transmitted I/Q pairs')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'plan.json').exists() and read(args.out/'plan.json') != plan:
        raise ValueError('输出目录已有其他配置的实验')
    write(args.out/'plan.json', plan)
    scenes = list(sources(args.manifest, args.root, records))
    inputs = []
    for i, scene in enumerate(scenes):
        spec = presentation(scene, i, config, 0, 10.)
        xyz, order, report = prepare(scene, spec)
        path = args.out/f'{scene.name}_order.json'
        if path.exists() and read(path)['order_sha256'] != report['order_sha256']:
            raise ValueError('续测时发送顺序发生变化')
        write(path, report)
        print(scene.name, 'moved', report['moved'], 'of', len(order), 'seconds', report['seconds'], flush=True)
        inputs.append((reference_views(scene, spec, device), xyz, order))
    # 先覆盖出现过大误差的两个信噪比，全部试次复用相同的相机和档位布局。
    snrs = sorted(config.validation_snr, key=lambda v: v not in (7.25, 10.))
    for trial in range(reference['trials']):
        for db in snrs:
            for i in reversed(range(len(scenes))):
                scene = scenes[i]
                name = f'{scene.name}_{trial}_{db:g}.json'
                path = args.out/name
                if path.exists():
                    continue
                spec = presentation(scene, i, config, trial, db)
                row = evaluate(model, attr, scene, spec, step, trial, config,
                               *inputs[i], read(args.reference/name))
                write(path, row)
                print(name, 'delta', row['delta']['full'], 'MiB',
                      round(torch.cuda.max_memory_allocated()/2**20), flush=True)
    write(args.out/'complete.json', dict(step=step, trials=reference['trials'], scenes=list(records)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    run(parser.parse_args())
