"""冻结坐标、属性和 q0 策略，学习同一块内的等成本档位组合。"""
from pathlib import Path
import random

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, arguments, make_policy, measure_point, specs_for, start
from .context_exchange_experiment import cached
from .context_joint_experiment import deliver
from .context_keep import ContextKeep, original_order
from .context_search_experiment import directional
from .context_threshold_experiment import compare
from .displacement_evaluation import reference_views
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .region_mix import ACTIONS, alternatives, describe, fit, group_ids, select, verify
from .relative_impact import prepare


TRAIN = SCENES[:2]
BUDGETS = (80, 60, 100)
VERSION = 'region_mix_v1'


def propose(scene, policy, ref, gaps, percent):
    cap = ref*percent//100
    first = policy.own.project(gaps, cap)
    ranking = policy.contextual(first[0])
    base = ranking.layout(ranking.project(gaps, cap))
    score = torch.zeros_like(base, dtype=torch.float32)
    score.view(-1)[ranking.ids] = torch.as_tensor(ranking.value, dtype=score.dtype)
    plans = alternatives(base, score)
    fields = AllocationUses(scene, original_order(scene, base), 3).fields
    if sum(fields.values()) > cap:
        raise ValueError('初始布局超支')
    for q in plans.unbind(1)[1:]:
        if AllocationUses(scene, original_order(scene, q), 3).fields != fields:
            raise ValueError('区域换档改变了实发预算')
    return plans, describe(policy.data, plans, score), fields


def training_draws(scene, index, seed, draws, views):
    pool = scene.record['train_view_names']
    excluded = set(scene.record['validation_view_names']+scene.record['test_view_names'])
    if len(set(pool)) != len(pool) or excluded.intersection(pool) or len(pool) < draws*views:
        raise ValueError('训练视角重复、交叉或数量不足')
    order = random.Random(seed+index).sample(pool, draws*views)
    return [(1900000000+1000000*index+8192*i, order[i*views:(i+1)*views]) for i in range(draws)]


def examples(args, model, attr, scene, config, objective, percent, plans, x, fields):
    folder = args.out/scene.name/f'b{percent}'
    folder.mkdir(parents=True, exist_ok=True)
    base = plans[:, 0]
    active = (plans[:, 1:] != base[:, None]).any(2)
    ids = [group_ids(base, q) for q in plans.unbind(1)[1:]]
    index = len(BUDGETS)*TRAIN.index(scene.name)+BUDGETS.index(percent)
    trials = training_draws(scene, index, args.seed, args.draws, args.views)
    identity = dict(tiers=[tier_hash(q.contiguous()) for q in plans.unbind(1)], fields=fields)
    labels = []
    for i, (draw, names) in enumerate(trials):
        path = folder/f'draw_{i}.pt'
        meta = dict(**identity, draw=draw, views=names)
        if not path.exists():
            lookup, reference = scene.views(selected=names)
            cameras = [lookup[n] for n in names]
            before, _ = deliver(model, attr, scene, base, draw, config.attribute_batch, clean=False)
            changes = []
            for j, candidate in enumerate(plans.unbind(1)[1:]):
                after, _ = deliver(model, attr, scene, candidate, draw, config.attribute_batch, clean=False)
                # 同一 q0 名单的纯语义照片损失相消。两端的渲染导数涵盖同块所有保留点。
                delta = directional(before, after, ids[j], len(base), cameras, reference, objective, clean=False)
                changes.append(-delta)
                del after
            del before, lookup, cameras, reference
            gain = torch.stack(changes, 1)
            if not gain.isfinite().all() or gain[~active].count_nonzero():
                raise ValueError('未换档块的监督必须为零，所有收益必须有限')
            cached(path, dict(meta=meta, gain=gain))
        saved = load(path)
        if saved['meta'] != meta or saved['gain'].shape != active.shape:
            raise ValueError('训练断点的名单、相机、噪声或账本不一致')
        labels.append(saved['gain'])
        print(scene.name, percent, 'draw', i+1, 'active blocks', active.sum(0).tolist(),
              'positive', (labels[-1] > 0).sum(0).tolist(), 'peak MiB',
              round(torch.cuda.max_memory_allocated()/2**20) if torch.cuda.is_available() else 0, flush=True)
        if args.pause_after_first:
            return None
    return x[active], torch.stack(labels).mean(0)[active]


def train(args, model, attr, net, records, config, objective, plan):
    plan.update(version=VERSION, training_scenes=list(TRAIN), budgets=list(BUDGETS),
                actions=list(ACTIONS), seed=args.seed, draws=args.draws, views=args.views,
                supervision='paired source rendering derivatives for all retained rows in each original block',
                selection='fixed 24 epochs, no validation or test selection')
    start(args, plan)
    samples = []
    for scene in sources(args.manifest, args.root, records):
        policy, ref, _ = make_policy(scene, attr, net, config, plan)
        for percent in BUDGETS:
            plans, x, fields = propose(scene, policy, ref, plan['gaps'], percent)
            print('layout', scene.name, percent, 'uses', sum(fields.values()), flush=True)
            sample = examples(args, model, attr, scene, config, objective, percent, plans, x, fields)
            if sample is None:
                print('paused after first saved draw', flush=True)
                return
            samples.append(sample)
        del policy
    x, gain = (torch.cat(v) for v in zip(*samples))
    state = fit(x, gain, args.seed)
    cached(args.out/'region.pt', dict(plan=plan, state=state))
    write(args.out/'complete.json', dict(rows=len(gain), positive=int((gain > 0).sum()),
                                        sha256=digest(args.out/'region.pt')))
    print('trained', len(gain), flush=True)


def evaluate(args, model, attr, net, records, config, objective, plan):
    saved = load(args.policy)
    trained = saved['plan']
    compare(plan, trained, calibrated=True)
    if (trained != read(args.policy.parent/'plan.json') or trained['version'] != VERSION
            or trained['training_scenes'] != list(TRAIN) or plan['center_sha256'] != trained['center_sha256']
            or digest(args.policy) != read(args.policy.parent/'complete.json')['sha256']):
        raise ValueError('区域打分权重与训练端点不一致')
    split = 'validation' if args.phase == 'validation' else 'test'
    validation = split == 'validation'
    archive = args.curve if validation else args.reference/args.phase
    frozen = read(archive/'plan.json')
    compare(plan, frozen, calibrated=True)
    if frozen['split'] != split or frozen['trials'] != args.trials or frozen['ply_sha256'] != plan['ply_sha256']:
        raise ValueError('原布局参照的场景、试次或视角划分不匹配')
    plan.update(version=VERSION+'_eval', split=split, phase=args.phase, percent=80,
                policy=digest(args.policy), reference_plan=digest(archive/'plan.json'))
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        policy, ref, _ = make_policy(scene, attr, net, config, plan)
        plans, x, fields = propose(scene, policy, ref, plan['gaps'], 80)
        base = plans[:, 0]
        path = archive/scene.name/'b80'
        baseline = path if validation else path/'frozen'
        if not np.array_equal(original_order(scene, base).numpy(), np.load(baseline/'tiers.npy', allow_pickle=False)):
            raise ValueError('未能逐点复现 B80 名单')
        adaptive, choice = select(plans, x, saved['state'])
        specs = specs_for(scene, split, config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        counts = torch.bincount(choice, minlength=3).tolist()
        report = results[scene.name] = dict(decisions=dict(zip(ACTIONS, counts)), fields=fields, points={})
        metrics = report['points']
        outputs = dict(zip(ACTIONS, plans.unbind(1)), adaptive=adaptive)
        cache = {}
        for key, q in outputs.items():
            verify(base, q)
            original = original_order(scene, q)
            if AllocationUses(scene, original, 3).fields != fields:
                raise ValueError('实际分配改变了坐标、属性或增益开销')
            tag = tier_hash(original)
            if tag not in cache:
                cache[tag] = measure_point(args.out/scene.name/key, model, attr, scene, q, sum(fields.values()),
                                           ref, specs, config, objective, measure, policy.data)
            value = cache[tag]
            if (value['uses'] != sum(fields.values()) or
                    key != 'base' and abs(value['clean_photo_psnr']-metrics['base']['clean_photo_psnr']) > .002):
                raise ValueError('换档后总成本或纯语义直解发生变化')
            metrics[key] = dict(value, changed=int((base != q).sum()))
            print(args.phase, scene.name, key, 'blocks', counts, 'source', value['source_psnr'],
                  'photo', value['photo_psnr'], 'D', value['distortion'], 'uses', value['uses'], flush=True)
            write(args.out/'progress.json', results)
        report['delta'] = {k: {m: v[m]-metrics['base'][m] for m in ('source_psnr','photo_psnr','distortion')}
                           for k, v in metrics.items() if k != 'base'}
        del policy, measure
    write(args.out/'complete.json', dict(results=results))
    print('complete', args.phase, flush=True)


@torch.no_grad()
def run(args):
    if (not args.gain_checkpoint or (args.phase != 'fit' and not args.policy)
            or (args.pause_after_first and args.phase != 'fit') or not 1 <= args.draws <= 32
            or not 1 <= args.views <= 128):
        raise ValueError('需要校准块增益、有效的训练试次及冻结评估权重')
    names = SCENES[2:] if args.phase == 'transfer' else TRAIN
    model, attr, records, config, objective, plan = prepare(args, names)
    net = ContextKeep()
    net.load_state_dict(load(args.budget)['policy'])
    net.to(attr.attr_mean.device).eval().requires_grad_(False)
    function = train if args.phase == 'fit' else evaluate
    function(args, model, attr, net, records, config, objective, plan)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('phase', choices=('fit', 'validation', 'test', 'transfer'))
    for key in ('center-run', 'curve', 'reference'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--draws', type=int, default=4)
    parser.add_argument('--views', type=int, default=32)
    parser.add_argument('--seed', type=int, default=8475)
    parser.add_argument('--pause-after-first', action='store_true')
    run(parser.parse_args())
