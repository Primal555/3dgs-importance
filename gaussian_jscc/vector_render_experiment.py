"""冻结属性链路，对照相同位移网络继续学习坐标或接收源场景的渲染梯度。"""
import argparse
import copy
from dataclasses import asdict
from functools import partial
from pathlib import Path
import time

import torch

from .displacement_evaluation import (context_endpoint, presentation, real_cost, reference_views,
                                      snapshot)
from .displacement_experiment import (base_args, frozen_base, install, resume, save, update,
                                      vector_optimizer)
from .online_geometry_scene import decoded_scene, packet, sources
from .online_geometry_training import append, backward_render, digest, read, visit, write
from .pair_locality_evaluation import tails, verify_pair
from .progressive_attribute_channel import THREE_RATES


def pair_step(model, attr, scene, spec, config, views, arms, opts, p):
    if int(p.tiers.new_tensor(THREE_RATES)[p.tiers].sum()) != p.attribute_uses or p.received is None:
        raise ValueError('属性信号或计费不匹配')
    backward = partial(backward_render, attr, scene, spec, config, views)
    stats = {}
    for name in ('relative', 'render'):
        row = update(model, scene, spec, p, arms[name], opts[name],
                     render_backward=backward if name == 'render' else None)
        row.pop('uses')
        stats[name] = row
    fields = stats['relative'].pop('fields')
    if (stats['render'].pop('fields') != fields or
            stats['relative']['vector']['leaf_uses'] != stats['render']['vector']['leaf_uses']):
        raise ValueError('两种目标的实际复符号数不同')
    fields = dict(fields, attributes=p.attribute_uses)
    return dict(**asdict(spec), points=len(p.points), fields=fields, uses=sum(fields.values()), arms=stats)


def check_reference(args, attr, source_hash, step):
    plan = read(args.reference/'plan.json')
    complete = read(args.reference/'complete.json')
    if (plan.get('center_grid_factor') != 4 or plan['attribute_id'] != attr.identity()
            or plan['source_sha256'] != source_hash or plan['snapshot_sha256'] != digest(args.snapshot)
            or complete['step'] != step or complete['trials'] < 3 or complete['arms'] != ['vector']):
        raise ValueError('归档参照的模型、中心网格或试验次数不匹配')


def get_packet(scene, attr, spec, config):
    return packet(scene, attr, spec.start, spec.blocks, spec.layout, spec.snr, spec.draw,
                  config.attribute_batch, attributes=True)


@torch.no_grad()
def validate(args, model, attr, scenes, config, arms, done, start):
    trials = 3 if done == args.steps else 1
    for i, scene in enumerate(scenes):
        measure = reference_views(scene, presentation(scene, i, config, 0, 10.), attr.attr_mean.device)
        for trial in range(trials):
            for db in config.validation_snr:
                spec = presentation(scene, i, config, trial, db)
                p = get_packet(scene, attr, spec, config)
                archive = read(args.reference/f'{scene.name}_{trial}_{db:g}.json')
                full = archive['arms']['vector']['full']
                data = {}
                for name, module in arms.items():
                    install(model, module)
                    rx = model(p.points, p.counts, scene.geom, p.gains, db, spec.draw)
                    row = verify_pair(archive, scene.name, start, trial, spec, len(p.points), real_cost(p, rx))
                    actual = measure(decoded_scene(attr, p, rx, config.attribute_batch))
                    delta = {k: actual[k]-full[k] for k in ('photo_psnr', 'source_psnr')}
                    data[name] = dict(full=actual, delta=delta, vector=module.energy_report(),
                                      error=tails(scene, p.points, p.counts, rx))
                    del rx
                row.update(start_step=start, step=done, baseline=full, arms=data)
                append(args.out/'validation.jsonl', row)
                print('validation', done, scene.name, db, trial,
                      {k: round(v['delta']['photo_psnr'], 5) for k, v in data.items()}, flush=True)
                del p
        del measure


def run(args):
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('全场景渲染需要 CUDA')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _, records, config, origin = frozen_base(args, device)
    model.fine.dense_grid = True
    attr = context_endpoint(args.context, records, device)
    source_hash = digest(args.source)
    start, weights = snapshot(args.snapshot, source_hash, device, model)
    check_reference(args, attr, source_hash, start)
    first = weights['vector'].requires_grad_(True)
    arms = {'relative': first, 'render': copy.deepcopy(first)}
    opts = {k: vector_optimizer(v, args.lr, args.feature_lr) for k, v in arms.items()}
    scenes = list(sources(args.manifest, args.root, records))
    cameras = {s.name: s.views() for s in scenes}
    checks = sorted({k for k in (100, 250, 500, 750, args.steps) if k <= args.steps})
    plan = dict(version='vector_render_v1', source_sha256=source_hash, snapshot_sha256=digest(args.snapshot),
                attribute_id=attr.identity(), start_step=start, start_plan=vars(config),
                first_visit=origin+start, steps=args.steps, lr=args.lr, feature_lr=args.feature_lr,
                validation_steps=checks, render_every=50, save_every=10, center_grid_factor=4,
                trainable='vector levels 1..3 only, same initialization, full scene and channel draws',
                relative='log1p(leaf MSE / XYZ16 cell diagonal squared)',
                render='source MSE + (1-SSIM)/3 + xyz_weight * log1p(world MSE / XYZ16 cell diagonal squared)',
                costs='actual complex uses including attributes, public tier order and lengths')
    if args.resume:
        begin = resume(args.out, plan, arms, opts)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out/'plan.json', plan)
        for name in ('training.jsonl', 'validation.jsonl'):
            (args.out/name).touch()
        begin = 0
    for i in range(begin, args.steps):
        t = time.monotonic()
        scene = scenes[i % len(scenes)]
        spec = visit(scene, 'render', plan['first_visit']+i, config)
        p = get_packet(scene, attr, spec, config)
        row = pair_step(model, attr, scene, spec, config, cameras[scene.name], arms, opts, p)
        del p
        done = i+1
        if i == 0:
            a, b = row['arms'].values()
            if (not all(v[k] > 0. for v in (a, b) for k in ('sender_grad', 'receiver_grad'))
                    or not b['xyz_image_grad'] > 0.):
                raise FloatingPointError('缺失位移收发或渲染梯度')
            for k in ('leaf_rmse', 'world_rmse'):
                if abs(a[k]-b[k]) > max(1.e-7, 2.e-5*a[k]):
                    raise ValueError('起点或配对噪声不一致')
        row.update(step=done, seconds=time.monotonic()-t, peak_cuda_mb=torch.cuda.max_memory_allocated()/2**20)
        append(args.out/'training.jsonl', row)
        if done == begin+1 or done % 5 == 0:
            print(done, scene.name, round(spec.snr, 3), 'sec', round(row['seconds'], 2),
                  'MB', round(row['peak_cuda_mb']), flush=True)
        if done in checks:
            validate(args, model, attr, scenes, config, arms, done, start)
        if done == 1 or done % plan['save_every'] == 0 or done in checks:
            save(args.out, plan, arms, opts, done)
    write(args.out/'complete.json', dict(step=args.steps, arms=list(arms), trials=3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('snapshot', 'context', 'reference'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=2.e-5)
    parser.add_argument('--feature-lr', type=float, default=1.e-6)
    parser.add_argument('--memory-fraction', type=float, default=.22)
    args = parser.parse_args()
    if (not 0. < args.memory_fraction <= 1. or not 1 <= args.steps < 1400000
            or not 0. < args.lr < 1. or not 0. < args.feature_lr < 1.):
        parser.error('显存比例、步数或学习率错误')
    run(args)


if __name__ == '__main__':
    main()
