"""以混档前后配对渲染的梯度训练交换决策，独立检验同块其余点对监督的作用。"""
from pathlib import Path
import random

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import (SCENES, arguments, bundle, make_policy, measure_point, point_report,
                                       specs_for, start)
from .context_exchange import HEADS, choose, group_ids, labels, proposals, train_heads
from .context_joint_experiment import deliver
from .context_keep import original_order
from .context_search_experiment import directional, screen
from .context_threshold_experiment import compare
from .displacement_evaluation import reference_views
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write

VERSION = 'context_exchange_v1'
TRAIN = SCENES[:2]
BUDGETS = (60, 80, 100)
TEST = (80, 70, 90)


def cached(path, value):
    torch.save(value, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def proposal_set(scene, policy, plan, percent, cap, seed):
    current = policy.allocate(plan['gaps'], cap)
    score = screen(scene, current, policy, plan['gaps'], cap)
    swaps = proposals(policy.data, current, score, seed)
    fields = AllocationUses(scene, original_order(scene, current), 3).fields
    for opt in swaps:
        if AllocationUses(scene, original_order(scene, opt.new), 3).fields != fields:
            raise ValueError('提议改变了实发分项账本')
    print(scene.name, percent, 'proposals', [int(v.active.sum()) for v in swaps], flush=True)
    return current, swaps


def example(args, scene, percent, policy, ref, plan, model, attr, config, objective):
    folder = args.out/scene.name/f'b{percent}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'examples.pt'
    if path.exists():
        return load(path)
    index = len(BUDGETS)*TRAIN.index(scene.name)+BUDGETS.index(percent)
    current, swaps = proposal_set(scene, policy, plan, percent, ref*percent//100, args.seed+index*10)
    ids = [group_ids(current, opt.new) for opt in swaps]
    samples = []
    for t in range(args.draws):
        draw = 1800000000+1000000*index+8192*t
        chunk = folder/f'draw_{t}.pt'
        if chunk.exists():
            samples.append(load(chunk))
            continue
        names = random.Random(args.seed+index*101+t).sample(scene.record['train_view_names'], args.views)
        if set(names) & set(scene.record['validation_view_names']+scene.record['test_view_names']):
            raise ValueError('用于梯度监督的相机同评估集重叠')
        lookup, reference = scene.views(selected=names)
        cameras = [lookup[n] for n in names]
        base, _ = deliver(model, attr, scene, current, draw, config.attribute_batch, clean=False)
        deltas = []
        for j, opt in enumerate(swaps):
            alternative, _ = deliver(model, attr, scene, opt.new, draw, config.attribute_batch, clean=False)
            # q0 未变，纯语义照片项在两份布局中完全相同。
            effect = directional(base, alternative, ids[j], 2*len(current), cameras, reference, objective,
                                 clean=False)
            deltas.append(effect)
            del alternative
            print('label', scene.name, percent, t, j, int(effect.count_nonzero()), flush=True)
        del base, lookup, reference, cameras
        sample = torch.stack(deltas)
        write(folder/f'draw_{t}.json', dict(draw=draw, views=names))
        cached(chunk, sample)
        samples.append(sample)
    # 每一列表示一个块的候选。先在配对噪声上取平均，随后按训练目标分开。
    y = labels(torch.stack(samples).mean(0)).flatten(0, 1)
    valid = torch.cat([v.active for v in swaps])
    x = torch.cat([v.features for v in swaps])
    examples = (x[valid], y[valid])
    cached(path, examples)
    return examples


def fit(args, model, attr, net, records, config, objective, plan):
    if args.views < 1 or not 2 <= args.draws <= 8:
        raise ValueError('训练需要正数视角与至少两组配对噪声')
    plan.update(version=VERSION, seed=args.seed, training_scenes=list(TRAIN), budgets=list(BUDGETS),
                supervision='paired endpoints of received source render, fixed q0 and block histogram',
                heads=list(HEADS), views=args.views, draws=args.draws)
    start(args, plan)
    all_data = []
    for scene in sources(args.manifest, args.root, records):
        policy, ref, _ = make_policy(scene, attr, net, config, plan)
        for p in BUDGETS:
            all_data.append(example(args, scene, p, policy, ref, plan, model, attr, config, objective))
        del policy
    features, targets = (torch.cat(col) for col in zip(*all_data))
    with torch.enable_grad():
        fitted = train_heads(features, targets, args.seed)
    cached(args.out/'exchange.pt', dict(plan=plan, fitted=fitted))
    visible = (targets != 0).all(1)
    disagree = float((targets[visible, 0]*targets[visible, 1] < 0).float().mean()) if visible.any() else None
    write(args.out/'complete.json', dict(rows=len(targets), visible=int(visible.sum()),
                                         disagreement=disagree))
    print('trained', len(features), 'sign disagreement', disagree, flush=True)


def archived(folder, scene, layout, specs, ref):
    q = original_order(scene, layout)
    if not np.array_equal(q.numpy(), np.load(folder/'tiers.npy', allow_pickle=False)):
        raise ValueError('原始分配器未复现参考名单')
    rows = []
    fields = AllocationUses(scene, q, 3).fields
    identity = tier_hash(q)
    for i, spec in enumerate(specs):
        row = read(folder/f'{i}.json')
        if (row['tier_sha256'] != identity or row['fields'] != fields or row['snr_db'] != spec.snr
                or row['draw'] != spec.draw or [v['name'] for v in row['received']['views']] != list(spec.views)):
            raise ValueError('参照的相机、噪声或账本不匹配')
        rows.append(row)
    return point_report(rows, ref)


def evaluate(args, model, attr, net, records, config, objective, plan):
    snapshot = load(args.policy)
    if snapshot['plan']['version'] != VERSION or snapshot['plan']['training_scenes'] != list(TRAIN):
        raise ValueError('需要从两个训练场景学出的换档权重')
    compare(plan, snapshot['plan'], calibrated=True)
    old = read(args.reference/'plan.json')
    compare(plan, old, calibrated=True)
    validation = args.phase == 'validation'
    split = 'validation' if validation else 'test'
    if (old['split'] != split or old['trials'] != args.trials
            or old['ply_sha256'] != plan['ply_sha256'] or not set(TEST).issubset(old['percent'])):
        raise ValueError('对照预算、场景、试次或拆分发生改变')
    plan.update(version=VERSION+'_eval', split=split, budgets=list(TEST), exchange=digest(args.policy),
                reference_sha256=digest(args.reference/'plan.json'))
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        policy, ref, _ = make_policy(scene, attr, net, config, plan)
        specs = specs_for(scene, split, config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        report = results[scene.name] = {}
        for p in TEST:
            key, cap = 'b'+str(p), ref*p//100
            seed = snapshot['plan']['seed']+5000+SCENES.index(scene.name)*1000+10*p
            current, options = proposal_set(scene, policy, plan, p, cap, seed)
            folder = args.reference/scene.name/key
            if not validation:
                folder = folder/'frozen'
            base = archived(folder, scene, current, specs, ref)
            scores = report[key] = dict(frozen=base)
            cache = {base['tier_sha256']: base}
            for head in HEADS:
                proposed = choose(current, options, snapshot['fitted'][head])
                identity = tier_hash(original_order(scene, proposed))
                if identity not in cache:
                    cache[identity] = measure_point(args.out/scene.name/key/head, model, attr, scene, proposed,
                                                    cap, ref, specs, config, objective, measure, policy.data)
                result = cache[identity]
                if any(result[m] != base[m] for m in ('uses', 'tiers', 'gain', 'geometry', 'attributes')) or abs(
                        result['clean_photo_psnr']-base['clean_photo_psnr']) > .002:
                    raise ValueError('换档改变了点数、干净照片旁路或通信开销')
                change = proposed != current
                scores[head] = dict(**result, changed=int(change.sum()), blocks=int(change.any(1).sum()))
                print('measured', scene.name, key, head, int(change.sum()),
                      'source', result['source_psnr']-base['source_psnr'],
                      'photo', result['photo_psnr']-base['photo_psnr'], flush=True)
                write(args.out/'progress.json', results)
        del policy, measure
    write(args.out/'complete.json', dict(results=results))
    print('complete', args.out, flush=True)


@torch.no_grad()
def run(args):
    if args.gain_checkpoint is None or (args.phase != 'fit' and (not args.policy or not args.reference)):
        raise ValueError('使用校准增益，评估需要冻结的换档模型和实发基线')
    names = SCENES[2:] if args.phase == 'transfer' else TRAIN
    function = fit if args.phase == 'fit' else evaluate
    function(args, *bundle(args, names))


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('phase', choices=['fit', 'validation', 'test', 'transfer'])
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--seed', type=int, default=8475)
    parser.add_argument('--views', type=int, default=16)
    parser.add_argument('--draws', type=int, default=3)
    run(parser.parse_args())
