"""固定分配器及两路 JSCC，测量完整场景的实发成本与渲染质量。"""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from .context_allocation_cost import AllocationUses
from .context_budget import GlobalPolicy
from .context_budget_experiment import checked_layout, evaluate, read
from .context_keep import ContextKeep, blocks, original_order, prepare
from .displacement_evaluation import presentation, reference_views, snapshot
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import sources
from .online_geometry_training import Visit, digest, load, write
from .progressive_allocation_codec import allocation_endpoint
from .progressive_allocation_objective import CleanPhotoDistortion

SCENES = ('truck', 'playroom', 'drjohnson')
PERCENT = (90, 80, 70, 100, 60, 50, 40, 120, 140)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'budget'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--memory-fraction', type=float, default=.18)
    parser.add_argument('--gain-checkpoint', type=Path)
    return parser


def bundle(args, names):
    device = torch.device(args.device)
    if not 0 < args.memory_fraction <= 1 or not 1 <= args.trials <= 32:
        raise ValueError('显存比例或试次数无效')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    ck = load(args.budget)
    ref = ck['plan']
    if (ref['version'] != 'context_scene_budget_v1' or ref['snr_db'] != 10.
            or ref['training_scene'] != 'truck' or ref['coordinate_sha256'] != digest(args.source)
            or ref['snapshot_sha256'] != digest(args.snapshot)):
        raise ValueError('预算策略与坐标检查点不匹配')
    model, _, records, config, _ = frozen_base(args, device)
    if 'drjohnson' in names:
        entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == 'drjohnson')
        dr = load(args.attribute)['plan']['scene_records']['drjohnson']
        if entry['role'] != 'heldout' or dr['train_view_names'] or dr['validation_view_names']:
            raise ValueError('DrJohnson 应只用于独立测试')
        records['drjohnson'] = dict(dr, ply_sha256=digest(args.root/entry['ply']))
    records = {k: records[k] for k in names}
    attr, info = allocation_endpoint(args.attribute, records, device)
    if info != ref['endpoint'] or any(
            r['ply_sha256'] != ref['ply_sha256'][k] for k, r in records.items() if k != 'drjohnson'):
        raise ValueError('属性模型或点云与评分器来源不匹配')
    model.fine.dense_grid = True
    step, arms = snapshot(args.snapshot, ref['coordinate_sha256'], device, model)
    install(model, arms['vector'])
    net = ContextKeep()
    net.load_state_dict(ck['policy'])
    net.to(device).eval().requires_grad_(False)
    objective = CleanPhotoDistortion('mse_ssim', info['ssim_weight'], 1.)
    if step != ref['snapshot_step'] or objective.identity() != ref['objective']:
        raise ValueError('坐标步数或损失口径不匹配')
    plan = dict(endpoint=info, objective=objective.identity(), policy_sha256=digest(args.budget),
                coordinate_sha256=ref['coordinate_sha256'], snapshot_sha256=ref['snapshot_sha256'],
                snr_db=10., trials=args.trials, batch=ref['batch'], gaps=list(ck['gaps']),
                cost=ref['cost'], reference='per-scene measured full q2 at 10 dB',
                ply_sha256={k: r['ply_sha256'] for k, r in records.items()})
    if getattr(args, 'gain_checkpoint', None) is not None:
        from .context_gain import configure
        gains = load(args.gain_checkpoint)
        configure(model, gains, gains['selected'], plan)
        plan.update(gain_sha256=digest(args.gain_checkpoint), gain_mode=gains['selected'])
    return model, attr, net, records, config, objective, plan


def start(args, plan):
    args.out.mkdir(parents=True, exist_ok=args.resume)
    path = args.out/'plan.json'
    if path.exists():
        if read(path) != plan:
            raise ValueError('续跑配置、基线或模型已改变')
    else:
        if any(args.out.iterdir()):
            raise ValueError('实验目录已包含未知数据')
        write(path, plan)


def specs_for(scene, split, config, trials, *, scenes=SCENES):
    names = tuple(scene.record[split+'_view_names'])
    if split not in ('validation', 'test') or not names or len(set(names)) != len(names):
        raise ValueError('需要完整且互不重复的评估视角')
    for other in ('train', 'validation', 'test'):
        if other != split and set(names).intersection(scene.record[other+'_view_names']):
            raise ValueError('相机分组重叠')
    index = scenes.index(scene.name)
    if split == 'validation':
        # 原场景相隔 1024，试次相隔 8192。第九个场景会和首场景的第二次重叠。
        # 保留前三个场景的历史种子，为新增场景各预留 32 次试验。
        if index >= len(SCENES):
            index = (index-len(SCENES)+1)*256
        return [replace(presentation(scene, index, config, i, 10.), views=names) for i in range(trials)]
    # 独立测试使用独立的噪声种子段，每个档位方案按相同试次配对。
    return [Visit(scene.name, 0, scene.blocks, 0, 1200000000+index*1000000+8192*i, 10., names)
            for i in range(trials)]


def adjacency(layout, data):
    """发送端原始近邻图。行是中心点档位，列是近邻档位，包含被删点。"""
    edges = torch.zeros(16, dtype=torch.long)
    coverage = torch.zeros(16, dtype=torch.long)
    for start_at in range(0, len(layout), 128):
        rows = slice(start_at, start_at+128)
        q = layout[rows]
        ids = data.ids[rows].long()
        peer = q.gather(1, ids.flatten(1)).view_as(ids)
        valid = (data.edges[rows] > 0) & data.valid[rows, :, None]
        edges += torch.bincount((4*q[..., None]+peer)[valid], minlength=16)
        for k in range(4):
            coverage[k::4] += torch.bincount(q[(valid & (peer == k)).any(2)], minlength=4)
    return dict(source_neighbor_edges=edges.view(4, 4).tolist(),
                source_points_with_neighbor=coverage.view(4, 4).tolist())


def point_report(rows, ref):
    first = rows[0]
    if any((r['tier_sha256'], r['fields']) != (first['tier_sha256'], first['fields'])
           or sum(r['fields'].values()) != r['measured_uses'] for r in rows):
        raise ValueError('重试的档位表或实发账本不一致')
    fields = first['fields']
    uses = first['measured_uses']
    metrics = {k: mean(r['received'][k] for r in rows)
               for k in ('source_psnr', 'photo_psnr', 'source_photo_psnr', 'source_mse', 'structure_error')}
    return dict(**metrics, clean_photo_psnr=first['clean']['photo_psnr'],
                clean_source_psnr=first['clean']['source_psnr'],
                distortion=mean(r['allocation_distortion'] for r in rows),
                uses=uses, ref_fraction=uses/ref, attributes=fields['attributes'], gain=fields['gain'],
                geometry=uses-fields['attributes']-fields['gain'], tiers=first['tiers'],
                tier_sha256=first['tier_sha256'], trials=len(rows), views=len(first['received']['views']))


def crossings(points):
    """只报告已经实测的预算点，逐指标检查，另报两项同时达到的点。"""
    report = {}
    for target in ('q1', 'q2', 'q3'):
        if target not in points:
            continue
        base = points[target]
        report[target] = {}
        for mode in ('source_psnr', 'photo_psnr', 'both'):
            keys = ('source_psnr', 'photo_psnr') if mode == 'both' else (mode,)
            choices = [(v['uses'], k) for k, v in points.items() if k.startswith('b')
                       and all(v[m] >= base[m] for m in keys)]
            best = None
            if choices:
                count, name = min(choices)
                best = dict(point=name, uses=count, saved_fraction=1-count/base['uses'])
            report[target][mode] = best
    return report


def timer(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def make_policy(scene, attr, net, config, plan):
    device = attr.attr_mean.device
    t0 = timer(device)
    valid = blocks(torch.ones(len(scene.raw), dtype=torch.bool))
    data = prepare(scene, attr, valid.sum(1), config.attribute_batch)
    t1 = timer(device)
    policy = GlobalPolicy(net, data, plan['batch'])
    t2 = timer(device)
    ref = sum(AllocationUses(scene, original_order(scene, 2*valid.long()), 3).fields.values())
    return policy, ref, dict(features_seconds=t1-t0, first_pass_seconds=t2-t1)


def measure_point(directory, model, attr, scene, layout, cap, ref, specs, config, objective, measure,
                  data, timing=None):
    directory.mkdir(parents=True, exist_ok=True)
    q, used = checked_layout(scene, layout, cap)
    meta = directory/'layout.json'
    if meta.exists():
        previous = read(meta)
        if (previous['cap'] != cap or previous['uses'] != used or
                not np.array_equal(q.numpy(), np.load(directory/'tiers.npy', allow_pickle=False))):
            raise ValueError('续跑时分配结果发生改变')
    else:
        np.save(directory/'tiers.npy', q.numpy().astype(np.uint8))
        write(meta, dict(cap=cap, uses=used, timing=timing, **adjacency(layout, data)))
    rows = evaluate(model, attr, scene, layout, cap, specs, config, objective, measure, directory)
    result = point_report(rows, ref)
    write(directory/'summary.json', result)
    return result


def curve_scene(args, scene, model, attr, net, config, objective, plan):
    policy, ref, timing = make_policy(scene, attr, net, config, plan)
    device = attr.attr_mean.device
    specs = specs_for(scene, args.split, config, args.trials)
    measure = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
    root = args.out/scene.name
    print('scene', scene.name, 'points', len(scene.raw), 'C_ref', ref, 'views', len(specs[0].views),
          'draws', [s.draw for s in specs], flush=True)
    points = {}
    # 先给出 q2 与相近预算结果，再延伸到低预算和高预算。
    keys = ['q2', *('b'+str(n) for n in args.percent[:3]), 'q1', 'q3',
            *('b'+str(n) for n in args.percent[3:])]
    for key in keys:
        before = timer(device)
        if key.startswith('q'):
            layout = policy.data.valid.long()*int(key[1:])
            cap = sum(AllocationUses(scene, original_order(scene, layout), 3).fields.values())
            times = None
        else:
            cap = ref*int(key[1:])//100
            layout = policy.allocate(plan['gaps'], cap)
            times = dict(**timing, allocation_after_first_pass_seconds=timer(device)-before)
        print('evaluating', scene.name, key, 'cap', cap, flush=True)
        item = measure_point(root/key, model, attr, scene, layout, cap, ref, specs, config, objective,
                             measure, policy.data, times)
        if key == 'q2' and item['uses'] != ref:
            raise ValueError('全 q2 的实发参考成本未通过核验')
        points[key] = item
        result = dict(points=points, ref=ref, crossings=crossings(points))
        write(root/'progress.json', result)
        print('point', scene.name, key, 'sec', round(timer(device)-before, 2),
              'source', round(item['source_psnr'], 4), 'photo', round(item['photo_psnr'], 4), flush=True)
    write(root/'complete.json', result)
    return result


@torch.no_grad()
def run(args):
    begin = time.monotonic()
    if (not args.percent or min(args.percent) <= 0 or len(set(args.percent)) != len(args.percent)
            or len(set(args.scenes)) != len(args.scenes)
            or ('drjohnson' in args.scenes and args.split != 'test')):
        raise ValueError('场景、预算或评估分组无效')
    model, attr, net, records, config, objective, plan = bundle(args, args.scenes)
    plan.update(version='context_curve_v1', scenes=args.scenes, percent=args.percent, split=args.split,
                views={k: r[args.split+'_view_names'] for k, r in records.items()})
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        results[scene.name] = curve_scene(args, scene, model, attr, net, config, objective, plan)
    write(args.out/'complete.json', dict(results=results, seconds=time.monotonic()-begin,
                                         peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('complete', args.out, flush=True)


def main():
    parser = arguments()
    parser.add_argument('--scenes', choices=SCENES, nargs='+', default=list(SCENES[:2]))
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--percent', nargs='+', type=int, default=list(PERCENT))
    run(parser.parse_args())


if __name__ == '__main__':
    main()
