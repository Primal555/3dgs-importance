"""跨块分配 q0 至 q3。Truck 学习两个升级门槛，Playroom 仅提供源场景和预算。"""
import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation import assess_layout, summarize
from .context_allocation_cost import AllocationUses
from .context_budget import GlobalPolicy, SceneBudget, lengths, neighborhood
from .context_joint_experiment import load_survey
from .context_keep import blocks, original_order, prepare
from .context_keep_experiment import choose
from .displacement_evaluation import presentation, reference_views, snapshot
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import sources
from .online_geometry_training import digest, visit, write
from .progressive_allocation_codec import allocation_endpoint
from .progressive_allocation_objective import CleanPhotoDistortion


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audit_reference(root, scene, specs, identity):
    archived = read(root/'plan.json')
    for key in ('endpoint', 'coordinate_sha256', 'snapshot_sha256', 'survey_sha256', 'objective'):
        if archived[key] != identity[key]:
            raise ValueError(f'参照模型或损失项不匹配 {key}')
    if archived['ply_sha256'][scene.name] != scene.record['ply_sha256']:
        raise ValueError('参照点云不匹配')
    source = root/scene.name
    q = torch.as_tensor(np.load(source/'priority.npy', allow_pickle=False)).long()
    fields = AllocationUses(scene, q, 3).fields
    reference = []
    for i, spec in enumerate(specs):
        row = read(source/f'priority_{i}.json')
        if (row['tier_sha256'] != tier_hash(q) or row['draw'] != spec.draw or row['snr_db'] != spec.snr
                or [v['name'] for v in row['received']['views']] != list(spec.views)
                or fields != row['fields'] or sum(fields.values()) != row['measured_uses']):
            raise ValueError('参照名单、实发成本、验证相机或噪声不匹配')
        reference.append(row)
    return blocks(q[scene.order]), sum(fields.values()), reference


def controls(frozen, data, reference, cap, batch):
    score, keep = choose(frozen, data, batch)
    if not torch.equal(keep, reference > 0):
        raise ValueError('冻结网络未复现上一阶段保留集合')
    sizes = lengths(reference)
    # 固定原删点名单，只交换正档。再让所有点参与同一排序。
    positive = SceneBudget(score, keep).control(sizes, cap)
    global_q = SceneBudget(score, data.valid).control(sizes, cap)
    # 将人工的各块保留名额从网络输入中移除。先按自身价值提出候选，再读候选邻居。
    policy = GlobalPolicy(frozen, data, batch)
    contextual = policy.contextual(sizes[0])
    proposed = contextual.control(sizes, cap)
    initial = contextual.initial_gaps(sizes)
    return policy, initial, dict(positive=positive, global_keep=global_q, proposed=proposed)


def movement(layout, base):
    def distribution(q):
        counts = (q > 0).sum(1)
        upgrades = (q >= 2).sum(1)
        return dict(empty=int((counts == 0).sum()), full=int((counts == q.shape[1]).sum()),
                    no_upgrade=int((upgrades == 0).sum()),
                    kept_percentiles=np.percentile(counts.numpy(), [5, 50, 95]).tolist())
    changes = []
    for t in (1, 2, 3):
        delta = (layout >= t).sum(1) - (base >= t).sum(1)
        changes.append(dict(gain=int(delta.clamp_min(0).sum()), loss=int((-delta).clamp_min(0).sum()),
                            blocks_changed=int((delta != 0).sum())))
    return dict(promoted_from_zero=int(((layout > 0) & (base == 0)).sum()),
                demoted_to_zero=int(((layout == 0) & (base > 0)).sum()),
                prefix_changes=changes, **distribution(layout))


def checked_layout(scene, layout, cap):
    if layout.flatten()[len(scene.raw):].any():
        raise ValueError('填充位置不能发送')
    q = original_order(scene, layout)
    uses = sum(AllocationUses(scene, q, 3).fields.values())
    if not 0 < uses <= cap:
        raise ValueError(f'布局超出可用预算 {uses} / {cap}')
    return q, uses


def evaluate(model, attr, scene, layout, cap, specs, config, objective, measure, directory):
    q, expected = checked_layout(scene, layout, cap)
    rows = []
    for i, spec in enumerate(specs):
        path = directory/f'{i}.json'
        if path.is_file():
            row = read(path)
        else:
            row = assess_layout(model, attr, scene, q, 3, spec, config.attribute_batch, measure,
                                objective, rows[0]['clean'] if rows else None)
            write(path, row)
        if (row['tier_sha256'] != tier_hash(q) or row['draw'] != spec.draw
                or row['measured_uses'] != expected or row['snr_db'] != spec.snr
                or [v['name'] for v in row['received']['views']] != list(spec.views)):
            raise ValueError('实发成本、布局或配对条件发生变化')
        rows.append(row)
        rx = row['received']
        print(directory.name, i, row['tiers'], 'uses', expected, 'source', round(rx['source_psnr'], 5),
              'photo', round(rx['photo_psnr'], 5), 'D', round(row['allocation_distortion'], 9), flush=True)
    return rows


def training_specs(scene, config, seed, round_id, views, draws):
    names = tuple(random.Random(seed+round_id).sample(scene.record['train_view_names'], views))
    return [replace(visit(scene, 'render', seed + round_id*draws + i, config),
                    snr=10., views=names) for i in range(draws)]


def learn(model, attr, scene, policy, initial, cap, config, objective, args):
    """整场景坐标搜索。每一轮中心和所有邻近门槛使用完全相同的相机和噪声。"""
    center = initial
    history = []
    for step in range(args.rounds):
        radius = args.radius / 2**step
        specs = training_specs(scene, config, args.seed, step, args.views, args.draws)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective)
        records = []
        for i, gaps in enumerate(neighborhood(center, radius)):
            folder = args.out/'train'/f'round_{step+1}_candidate_{i}'
            folder.mkdir(parents=True, exist_ok=True)
            print('search', step+1, i, 'gaps', gaps, flush=True)
            layout = policy.allocate(gaps, cap)
            rows = evaluate(model, attr, scene, layout, cap, specs, config, objective, measure, folder)
            records.append(dict(gaps=list(gaps), loss=mean(row['allocation_distortion'] for row in rows),
                                uses=rows[0]['measured_uses'], tiers=rows[0]['tiers']))
        del measure
        best = min(range(len(records)), key=lambda i: (records[i]['loss'], records[i]['uses']))
        center = tuple(records[best]['gaps'])
        history.append(dict(radius=radius, selected=best, candidates=records,
                            views=specs[0].views, draws=[s.draw for s in specs]))
        write(args.out/'search.json', history)
        print('selected', step+1, records[best], flush=True)
    return center


def report(rows, cap):
    result = summarize([dict(zip(rows, trial)) for trial in zip(*rows.values(), strict=True)])
    for key, values in result['layouts'].items():
        values['unspent'] = cap-values['uses']
        values['tiers'] = rows[key][0]['tiers']
    keys = list(rows)
    for left, right in [*zip(keys, keys[1:]), ('local', 'adaptive')]:
        delta = {}
        for metric in ('source_psnr', 'photo_psnr'):
            per_draw = [b['received'][metric]-a['received'][metric] for a, b in zip(rows[left], rows[right])]
            delta[metric] = dict(mean=mean(per_draw), draws=per_draw)
        result['deltas'][right+'_minus_'+left] = delta
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.175)
    start = time.monotonic()
    device = torch.device(args.device)
    model, _, records, config, _ = frozen_base(args, device)
    names = ('truck', 'playroom')
    indices = [list(records).index(k) for k in names]
    records = {k: records[k] for k in names}
    attr, info = allocation_endpoint(args.attribute, records, device)
    model.fine.dense_grid = True
    source_hash, vector_hash = digest(args.source), digest(args.snapshot)
    step, arms = snapshot(args.snapshot, source_hash, device, model)
    install(model, arms['vector'])
    frozen = load_survey(args.survey, info, source_hash, vector_hash, device)
    objective = CleanPhotoDistortion('mse_ssim', info['ssim_weight'], 1.)
    plan = dict(version='context_scene_budget_v1', seed=args.seed, endpoint=info,
                coordinate_sha256=source_hash, snapshot_sha256=vector_hash, snapshot_step=step,
                survey_sha256=digest(args.survey), reference_plan=digest(args.reference/'plan.json'),
                training_scene=names[0], transfer_scene=names[1], snr_db=10., trials=args.trials,
                ply_sha256={k: records[k]['ply_sha256'] for k in names},
                rounds=args.rounds, radius=args.radius, views=args.views, draws=args.draws,
                batch=args.batch, objective=objective.identity(),
                cost='measured JSCC complex channel uses, tier sequence and block lengths public',
                cap='measured reference priority layout per scene',
                training='two nonnegative priority gaps, paired full-image loss on Truck train views',
                validation='validation cameras, attributes by original slot, geometry by stream slot')
    args.out.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        if plan != read(args.out/'plan.json'):
            raise ValueError('恢复训练的配置或权重发生变化')
    else:
        write(args.out/'plan.json', plan)
    result = {}
    for index, scene in zip(indices, sources(args.manifest, args.root, records)):
        specs = [presentation(scene, index, config, i, 10.) for i in range(args.trials)]
        local, cap, reference = audit_reference(args.reference, scene, specs, plan)
        print('scene', scene.name, 'cap', cap, flush=True)
        data = prepare(scene, attr, (local > 0).sum(1), config.attribute_batch)
        policy, initial, layouts = controls(frozen, data, local, cap, args.batch)
        root = args.out/scene.name
        root.mkdir(exist_ok=True)
        rows = {'local': reference}
        for phase in ('controls', 'adaptive'):
            if phase == 'adaptive':
                if scene.name == names[0]:
                    gaps = learn(model, attr, scene, policy, initial, cap, config, objective, args)
                    torch.save(dict(plan=plan, policy=frozen.state_dict(), gaps=gaps), args.out/'budget.pt')
                else:
                    # 迁移只读训练场景的门槛和冻结网络，原名单仅供对照与核账。
                    ck = torch.load(args.out/'budget.pt', map_location='cpu', weights_only=True)
                    if ck['plan'] != plan:
                        raise ValueError('策略与已验证的坐标、属性模型不匹配')
                    gaps = ck['gaps']
                layouts = dict(adaptive=policy.allocate(gaps, cap))
            measure = reference_views(scene, specs[0], device, objective=objective)
            for key, layout in layouts.items():
                folder = root/key
                folder.mkdir(exist_ok=True)
                q, uses = checked_layout(scene, layout, cap)
                if key == 'positive' and not torch.equal(local > 0, layout > 0):
                    raise ValueError('正档对照更改了删点集合')
                np.save(folder/'tiers.npy', q.numpy().astype(np.uint8))
                write(folder/'layout.json', dict(uses=uses, cap=cap, tiers=torch.bincount(q, minlength=4).tolist(),
                                                **movement(layout, local)))
                print(scene.name, key, 'unspent', cap-uses, flush=True)
                rows[key] = evaluate(model, attr, scene, layout, cap, specs, config, objective, measure, folder)
            del measure
        result[scene.name] = report(rows, cap)
        write(root/'complete.json', result[scene.name])
        del data, policy
    write(args.out/'complete.json', dict(results=result, seconds=time.monotonic()-start,
                                        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('complete', args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'survey', 'reference'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=4325)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--views', type=int, default=24)
    parser.add_argument('--draws', type=int, default=2)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--radius', type=float, default=.6)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (args.device != 'cuda' or min(args.batch, args.views, args.draws, args.rounds, args.trials) < 1
            or args.trials > 3 or not np.isfinite(args.radius) or args.radius <= 0):
        parser.error('需要 CUDA、正数配置和一至三次归档配对验证')
    run(args)


if __name__ == '__main__':
    main()
