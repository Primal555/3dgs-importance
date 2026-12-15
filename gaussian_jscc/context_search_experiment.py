"""固定编解码器的场景专项搜索。只在训练相机上提议、确认，再独立检查验证集。"""
from dataclasses import replace
from pathlib import Path
import random
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_budget import neighborhood
from .context_budget_experiment import checked_layout, evaluate, movement, read
from .context_curve_experiment import (SCENES, arguments, bundle, make_policy, measure_point, point_report,
                                       specs_for, start)
from .context_joint_experiment import deliver
from .context_keep import original_order, scores
from .context_keep_experiment import photo
from .context_search import POSITIVE, REENTRY, combine, group_index, proposals, verify
from .displacement_evaluation import reference_views
from .online_geometry_scene import sources
from .online_geometry_training import Visit, digest, write
from .rendering import render


def training(scene, args):
    # 两套训练相机分别用于梯度提议与实发确认。测试集和验证集都不参与搜索。
    cameras = scene.record['train_view_names']
    names = random.Random(args.seed).sample(cameras, args.probe_views+args.views)
    withheld = set(scene.record['test_view_names']+scene.record['validation_view_names'])
    if withheld.intersection(names) or len(set(names)) != len(names):
        raise ValueError('相机划分冲突')
    base = 1400000000+1000000*SCENES.index(scene.name)
    probe = names[:args.probe_views]
    accepted = [Visit(scene.name, 0, scene.blocks, 0, base+500000+8192*i, 10.,
                      tuple(names[args.probe_views:])) for i in range(args.draws)]
    return probe, [base+8192*i for i in range(args.draws)], accepted


@torch.enable_grad()
def directional(before, after, group_ids, size, cameras, ref, objective, *, clean):
    """对两个真实收包结果在渲染时做掩码切换。两端梯度均值只用于筛选。"""
    cloud = torch.cat((before, after))
    device = cloud.device
    n = len(before)
    if len(group_ids) != len(cloud):
        raise ValueError('交换组与接收点数不一致')
    grad = cloud.new_zeros(len(cloud))
    for camera in cameras:
        target = photo(camera, device) if clean else ref.get(camera, device)
        for end in (0., 1.):
            gate = cloud.new_full((len(cloud),), end)
            gate[:n] = 1.-end
            image = render(cloud, camera, ref.degree, ref.white_background, existence=gate.requires_grad_())
            if clean:
                value = objective.clean_weight*(image.double()-target.double()).square().mean()
            else:
                value = objective.combine(objective.components(image, target))
            grad.add_(torch.autograd.grad(value, gate)[0].detach())
            del value, image, gate
    grad[:n].neg_()
    # 同一块内坐标按档位重新排列。直接按各自的实收块长求和，避免把两份点云按行相减。
    sums = torch.zeros(size+1, dtype=torch.float64)
    sums.scatter_add_(0, group_ids+1, grad.cpu().double())
    return sums[1:]/(2*len(cameras))


def probe(model, attr, scene, current, moves, cameras, ref, objective, draws, batch, directory):
    group_ids = torch.cat([group_index(q, moves) for q in (current, moves.proposed)])
    clean = not torch.equal(current > 0, moves.proposed > 0)
    diagnostics, values = [], []
    common = None
    for i, draw in enumerate(draws):
        need_clean = clean and i == 0
        before, sent = deliver(model, attr, scene, current, draw, batch, clean=need_clean)
        after, changed = deliver(model, attr, scene, moves.proposed, draw, batch, clean=need_clean)
        estimate = directional(before, after, group_ids, moves.size, cameras, ref, objective, clean=False)
        del before, after
        if need_clean:
            common = directional(sent, changed, group_ids, moves.size, cameras, ref, objective, clean=True)
        del sent, changed
        values.append(estimate if common is None else estimate+common)
        diagnostics.append(dict(draw=draw, proposed_improvements=int((values[-1] < 0).sum())))
        print(directory.name, 'probe', diagnostics[-1], flush=True)
    estimates = torch.stack(values)
    selected, take = combine(current, moves, estimates)
    np.savez_compressed(directory/'probe.npz', groups=moves.group.numpy(), chosen=take.numpy(),
                        delta=estimates.numpy(), whole_proposal=moves.proposed.numpy().astype(np.uint8))
    write(directory/'probe.json', dict(groups=moves.size, chosen=int(take.sum()), trials=diagnostics,
                                       all_draws_improved=int((estimates < 0).all(0).sum()),
                                       estimated_delta=float(estimates[:, take].sum(1).mean())))
    return selected


def screen(scene, layout, policy, gaps, cap):
    # 以 A 阶段最后一次初选的邻居确定固定的候选排序。
    data = policy.data
    kept = policy.own.project(gaps, cap)[0]
    quota = (policy.own.layout((kept, 0, 0)) > 0).sum(1)
    initial = scores(policy.net, replace(data, quota=quota), policy.batch)
    if len(scene.raw) != int(data.valid.sum()) or layout[~data.valid].any():
        raise ValueError('有效点不一致')
    return initial


def make_proposal(current, priority, family, seed, data, directory, scene, probe_args):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'selected.npy'
    moves = proposals(current, data.valid, priority, family, seed)
    verify(scene, current, moves.proposed, family)
    if not moves.size:
        print(family, 'no eligible groups', flush=True)
        return current
    identity = dict(family=family, seed=seed, input=tier_hash(current), proposal=tier_hash(moves.proposed))
    if (directory/'ready.json').exists():
        archived = read(directory/'ready.json')
        candidate = torch.as_tensor(np.load(path, allow_pickle=False)).long()
        if dict(**identity, selected=tier_hash(candidate)) != archived:
            raise ValueError('交换提议与断点不一致')
    else:
        model, attr, cameras, ref, objective, draws, batch = probe_args
        candidate = probe(model, attr, scene, current, moves, cameras, ref, objective, draws, batch, directory)
        np.save(path, candidate.numpy().astype(np.uint8))
        write(directory/'ready.json', dict(**identity, selected=tier_hash(candidate)))
    verify(scene, current, candidate, family)
    return candidate


def baseline(curve, scene, percent, initial, ref, specs):
    path = curve/scene.name/('b'+str(percent))
    q = original_order(scene, initial)
    if not np.array_equal(q.numpy(), np.load(path/'tiers.npy', allow_pickle=False)):
        raise ValueError('冻结策略未复现预算曲线')
    rows = [read(path/f'{i}.json') for i in range(len(specs))]
    for item, spec in zip(rows, specs):
        if (item['tier_sha256'] != tier_hash(q) or item['snr_db'] != spec.snr or item['draw'] != spec.draw
                or [v['name'] for v in item['received']['views']] != list(spec.views)):
            raise ValueError('初始布局的相机、噪声或档位表不同')
    result = point_report(rows, ref)
    if result['uses'] != checked_layout(scene, initial, ref*percent//100)[1]:
        raise ValueError('初始布局与预算曲线的实发成本不同')
    return result


def optimize(args, scene, policy, ref, percent, model, attr, config, objective, plan):
    root = args.out/scene.name/('b'+str(percent))
    device = attr.attr_mean.device
    cap = ref*percent//100
    probe_names, draws, confirmation = training(scene, args)
    lookup, reference = scene.views(selected=probe_names)
    probe_args = (model, attr, list(lookup.values()), reference, objective, draws, config.attribute_batch)
    measure = reference_views(scene, confirmation[0], device, objective=objective, only_spec=True)
    print('search', scene.name, percent, 'C_ref', ref, 'cap', cap, flush=True)

    def assess(layout):
        folder = root/'train'/tier_hash(layout)
        folder.mkdir(exist_ok=True, parents=True)
        rows = evaluate(model, attr, scene, layout, cap, confirmation, config, objective, measure, folder)
        return point_report(rows, ref)

    gaps = tuple(plan['gaps'])
    current = initial = policy.allocate(gaps, cap)
    best = assess(initial)
    stages, history = dict(frozen=initial), []
    for step in range(args.rounds):
        options = []
        for g in neighborhood(gaps, args.radius/2**step):
            candidate = current if g == gaps else policy.allocate(g, cap)
            result = best if g == gaps else assess(candidate)
            options.append((g, candidate, result))
        gaps, current, best = min(options, key=lambda x: (x[2]['distortion'], x[2]['uses']))
        history.append(dict(stage='A', round=step+1, selected=list(gaps), result=best,
                            choices=[dict(gaps=list(g), **r) for g, _, r in options]))
        write(root/'history.json', history)
        print('A', step+1, 'gaps', gaps, 'D', best['distortion'], flush=True)
    stages['A'] = current
    priority = screen(scene, current, policy, gaps, cap)
    for tag, families in [('B', POSITIVE), ('C', REENTRY)]:
        for family in families:
            folder = root/family
            print(tag, family, 'proposing', flush=True)
            candidate = make_proposal(current, priority, family, args.seed+percent, policy.data,
                                      folder, scene, probe_args)
            trial = best if torch.equal(candidate, current) else assess(candidate)
            accept = trial['distortion'] < best['distortion']
            history.append(dict(stage=tag, family=family, previous=best, trial=trial, accepted=accept,
                                changes=movement(candidate, current)))
            write(root/'history.json', history)
            print(tag, family, 'accepted', accept, 'change', trial['distortion']-best['distortion'], flush=True)
            if accept:
                current, best = candidate, trial
        stages[tag] = current
    del measure, probe_args, reference, lookup
    if not torch.equal(stages['A'] > 0, stages['B'] > 0):
        raise ValueError('B 阶段改动了 q0')
    # 锁定所有提议后才读取该预算点的验证成绩。冻结策略与复现的相同布局只验证一次。
    specs = specs_for(scene, 'validation', config, args.trials)
    measurements = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
    results = {'frozen': baseline(args.curve, scene, percent, initial, ref, specs)}
    prev = 'frozen'
    for tag in ('A', 'B', 'C'):
        folder, layout = root/tag, stages[tag]
        if torch.equal(stages[prev], layout):
            folder.mkdir(exist_ok=True)
            write(folder/'reuse.json', dict(same_as=prev, tier_sha256=results[prev]['tier_sha256']))
            results[tag] = results[prev]
        else:
            results[tag] = measure_point(folder, model, attr, scene, layout, cap, ref, specs, config,
                                         objective, measurements, policy.data)
        prev = tag
        write(root/'progress.json', results)
    write(root/'complete.json', results)
    return results


@torch.no_grad()
def run(args):
    begin = time.monotonic()
    if (min(args.draws, args.rounds, args.views, args.probe_views, *args.percent) < 1
            or not np.isfinite(args.radius) or args.radius <= 0 or len(set(args.percent)) != len(args.percent)
            or not 2 <= args.draws <= 16):
        raise ValueError('搜索配置无效')
    model, attr, net, records, config, objective, plan = bundle(args, args.scenes)
    frozen = read(args.curve/'plan.json')
    if (frozen['version'] != 'context_curve_v1' or frozen['split'] != 'validation'
            or any(plan[k] != frozen[k] for k in plan if k != 'ply_sha256')
            or any(sha != frozen['ply_sha256'][k] for k, sha in plan['ply_sha256'].items())
            or not set(args.percent).issubset(frozen['percent'])):
        raise ValueError('源曲线的协议、场景或验证分组不一致')
    plan.update(version='context_search_v1', scenes=args.scenes, percent=args.percent, seed=args.seed,
                radius=args.radius, rounds=args.rounds, probe_views=args.probe_views,
                confirmation_views=args.views, draws=args.draws, curve_plan=digest(args.curve/'plan.json'),
                selection='train cameras only, gradients propose, measured full-packet distortion confirms',
                stages=dict(A='scene gaps', B=list(POSITIVE), C=list(REENTRY)))
    start(args, plan)
    results = {}
    for percent in args.percent:
        for scene in sources(args.manifest, args.root, records):
            key = f'{scene.name}_b{percent}'
            folder = args.out/scene.name/('b'+str(percent))
            folder.mkdir(exist_ok=True, parents=True)
            probes, draws, specs = training(scene, args)
            write(folder/'train_split.json', dict(probe_views=probes, probe_draws=draws,
                                                  confirmation_views=list(specs[0].views),
                                                  confirmation_draws=[s.draw for s in specs]))
            policy, ref, _ = make_policy(scene, attr, net, config, plan)
            results[key] = optimize(args, scene, policy, ref, percent, model, attr, config, objective, plan)
            del policy
    write(args.out/'complete.json', dict(results=results, seconds=time.monotonic()-begin,
                                         peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('complete', args.out, flush=True)


def main():
    parser = arguments()
    parser.add_argument('--curve', type=Path, required=True)
    parser.add_argument('--scenes', choices=SCENES[:2], nargs='+', default=list(SCENES[:2]))
    parser.add_argument('--percent', nargs='+', type=int, default=[80, 60])
    parser.add_argument('--radius', type=float, default=.4)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=5073)
    parser.add_argument('--probe-views', type=int, default=8)
    parser.add_argument('--views', type=int, default=24)
    parser.add_argument('--draws', type=int, default=2)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
