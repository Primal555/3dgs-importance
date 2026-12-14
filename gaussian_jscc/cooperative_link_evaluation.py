"""在相同 q0/q1/q2 布局上交叉验证两种属性收发端和位移网络。"""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .displacement_evaluation import (context_endpoint, neighbor_change, presentation, real_cost,
                                      reference_views, snapshot)
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import decoded_scene, packet, sources
from .online_geometry_training import digest, load, read, write
from .progressive_attribute_channel import state_digest


def endpoint_pair(base, run, records, device):
    paths = [folder/'checkpoints/layer_02.pt' for folder in (base, run)]
    left, right = [load(path)['plan'] for path in paths]
    channel = dict(right['channel'])
    if (channel.pop('cooperative_through', 0) != 2 or channel != left['channel']
            or left['schedule'][:4] != right['schedule']
            or any(left.get(k) != right.get(k) for k in ('semantic_slot', 'settings', 'selected_scenes',
                   'scene_records', 'local_response', 'render_stability', 'wire_repair'))):
        raise ValueError('两组 q2 的条件不匹配')
    models = {key: context_endpoint(path, records, device, through=2)
              for key, path in zip(('native', 'cooperative'), paths)}
    prefixes = ('semantic.', 'attribute_context.0.', 'encoders.0.', 'decoders.0.', 'wire_repair.layers.0.')
    hashes = {state_digest({k: v for k, v in m.state_dict().items() if k.startswith(prefixes)})
              for m in models.values()}
    if len(hashes) != 1:
        raise ValueError('语义或 q1 权重发生变化')
    return models, left


def same_prefix(a, b):
    if (not np.array_equal(a.points, b.points) or not np.array_equal(a.counts, b.counts)
            or not torch.equal(a.tiers, b.tiers) or a.attribute_uses != b.attribute_uses
            or not torch.equal(a.gains[:, 0], b.gains[:, 0])
            or not torch.equal(a.received[:, :16], b.received[:, :16])):
        raise ValueError('布局、q1 前缀或通信预算不一致')


def paired_deltas(data):
    # 每份实收信号只替换坐标及其场景范围，保留该信号自己的块增益和噪声估计。
    result = {}
    for metric in ('photo_psnr', 'source_psnr'):
        diff = result[metric] = {}
        for arm in data['native']:
            delta = [data['cooperative'][arm][key][metric]-data['native'][arm][key][metric]
                     for key in ('exact_xyz', 'full')]
            diff[arm] = dict(exact_xyz=delta[0], full=delta[1], interaction=delta[1]-delta[0])
            for endpoint in data:
                d = data[endpoint][arm]
                diff[arm][endpoint+'_xyz_loss'] = d['exact_xyz'][metric]-d['full'][metric]
                diff[arm][endpoint+'_vs_initial'] = d['full'][metric]-data[endpoint]['initial']['full'][metric]
    return result


@torch.no_grad()
def cross(model, arms, endpoints, scene, spec, config, measure):
    packets = {k: packet(scene, m, spec.start, spec.blocks, spec.layout, spec.snr, spec.draw,
                         config.attribute_batch, attributes=True, highest=2) for k, m in endpoints.items()}
    same_prefix(packets['native'], packets['cooperative'])
    fields = None
    data = {}
    for key, attr in endpoints.items():
        p = packets[key]
        if p.gains.shape != (len(p.counts), 2) or p.received.shape != (len(p.points), 48):
            raise ValueError('交付只能包含 q1 和 q2 的增益及符号')
        actual = data[key] = {}
        for name, module in arms.items():
            install(model, module)
            rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw)
            bill = real_cost(p, rx)
            if bill['gain'] != 12*len(p.counts) or (fields is not None and fields != bill):
                raise ValueError('实发增益或整次复信道使用次数不一致')
            fields = bill
            truth = rx.unit.new_tensor(p.points)
            if name == 'initial':
                exact = replace(rx, unit=truth, frame=torch.cat((scene.geom.lower, scene.geom.span)).to(truth))
                ref = measure(decoded_scene(attr, p, exact, config.attribute_batch))
                original = rx
            elif (rx.power != original.power or not torch.equal(rx.gains, original.gains) or
                  not torch.equal(rx.frame, original.frame)):
                raise ValueError('位移网络改变了场景范围、增益或噪声估计')
            actual[name] = dict(full=measure(decoded_scene(attr, p, rx, config.attribute_batch)),
                                exact_xyz=ref, neighbors=neighbor_change(attr, p, rx, scene, truth),
                                power=rx.power, vector=module.energy_report())
    return dict(scene=scene.name, snr=spec.snr, draw=spec.draw, layout=spec.layout,
                points=len(p.points), views=list(spec.views), fields=fields, uses=sum(fields.values()),
                tiers=torch.bincount(p.tiers, minlength=3).tolist(),
                tier_sha256=hashlib.sha256(p.tiers.byte().cpu().numpy().tobytes()).hexdigest(),
                data=data, paired=paired_deltas(data))


def open_run(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out/'plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('原目录中的评估计划不同')
    write(path, plan)


def summary(rows):
    report = {}
    for name, db in sorted({(r['scene'], r['snr']) for r in rows}):
        group = [r for r in rows if (r['scene'], r['snr']) == (name, db)]
        report.setdefault(name, {})[str(db)] = {
            metric: {arm: {k: fmean(r['paired'][metric][arm][k] for r in group) for k in item}
                     for arm, item in by_arm.items()} for metric, by_arm in group[0]['paired'].items()}
    return report


def run(args):
    if args.device != 'cuda':
        raise ValueError('端到端渲染评估需要 CUDA')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.24)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    model, _, records, config, _ = frozen_base(args, device)
    model.fine.dense_grid = True
    endpoints, _ = endpoint_pair(args.base, args.run, records, device)
    h = digest(args.source)
    start, frozen = snapshot(args.snapshot, h, device, model)
    arms = dict(initial=frozen['vector'])
    if args.tuned:
        parent = load(args.tuned)['plan']
        done, tuned = snapshot(args.tuned, h, device, model)
        if (parent['version'] != 'vector_render_v1' or parent['snapshot_sha256'] != digest(args.snapshot)
                or done != parent['steps'] or parent['center_grid_factor'] != 4):
            raise ValueError('位移微调存档或起点不匹配')
        arms.update(tuned)
    plan = dict(version='q2_geometry_cross_v1', source_sha256=h, snapshot_sha256=digest(args.snapshot),
                tuned_sha256=digest(args.tuned) if args.tuned else None, step=start, trials=args.trials,
                models={k: m.identity() for k, m in endpoints.items()}, centers=4, arms=list(arms),
                costs='measured I/Q pairs for q1, q2, gains, pilot, frame, centers and displacements',
                scope='validation views, public tier order and lengths, exact XYZ16 only for diagnosis',
                condition='frozen 10 dB attribute inputs, observed power at receiver, actual channel SNR varied')
    open_run(args.out, plan)
    rows = []
    for i, scene in enumerate(sources(args.manifest, args.root, records)):
        measure = reference_views(scene, presentation(scene, i, config, 0, 10.), device)
        for t in range(args.trials):
            for db in config.validation_snr:
                path = args.out/f'{scene.name}_{t}_{db:g}.json'
                spec = presentation(scene, i, config, t, db)
                if not path.exists():
                    row = cross(model, arms, endpoints, scene, spec, config, measure)
                    write(path, dict(row, trial=t))
                row = read(path)
                rows.append(row)
                print(scene.name, db, t, 'photo', {a: round(v['full'], 5)
                      for a, v in row['paired']['photo_psnr'].items()}, flush=True)
        del measure
    write(args.out/'complete.json', dict(trials=len(rows), paired=summary(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for flag in ('base', 'run', 'snapshot'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--tuned', type=Path)
    parser.add_argument('--trials', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.trials <= 32:
        parser.error('试次超出独立噪声范围')
    run(args)


if __name__ == '__main__':
    main()
