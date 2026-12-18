"""在 80% 全 q2 预算下，交叉验证块配额、保留名单和正档排序。"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import make_policy, point_report, specs_for
from .context_keep import ContextKeep, blocks, original_order
from .displacement_evaluation import reference_views
from .displacement_experiment import base_args
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .value_allocator import ValueAllocator, allocate, prepare_sender
from .value_experiment import TRAIN, VERSION, assess, codec


def assign(values, quota, eligible):
    """在每个原始块中按各档名额最大化总收益。名额固定后，通信价格项为常数。"""
    if values.shape != (*quota.shape, 3) or eligible.shape != quota.shape:
        raise ValueError('评分与配额尺寸不符')
    if (quota.min() < 0 or quota.max() > 3 or not torch.isfinite(values[eligible]).all()
            or ((quota > 0).sum(1) > eligible.sum(1)).any()):
        raise ValueError('评分异常或块内候选不足')
    scores = np.pad(values.numpy(), ((0, 0), (0, 0), (1, 0)))
    result = np.zeros(quota.shape, dtype=np.int64)
    for i, (row, mask) in enumerate(zip(quota.numpy(), eligible.numpy())):
        ids = np.flatnonzero(mask)
        slots = np.sort(row[row > 0])
        if not len(slots):
            continue
        levels = np.pad(slots, (len(ids)-len(slots), 0))
        if levels[0] == levels[-1]:
            result[i, ids] = levels[0]
            continue
        rows, cols = linear_sum_assignment(scores[i, ids][:, levels], maximize=True)
        result[i, ids[rows]] = levels[cols]
    return torch.from_numpy(result)


def old_sort(order, keep, quota):
    """沿用旧版第二遍的稳定全局排序，在每块的指定保留名单内分档。"""
    if not torch.equal(keep.sum(1), (quota > 0).sum(1)):
        raise ValueError('保留点数与块配额不符')
    ranks = torch.full_like(quota, quota.numel())
    ranks.view(-1)[order] = torch.arange(len(order))
    if (ranks[keep] == quota.numel()).any():
        raise ValueError('旧版排序遗漏候选')
    ids = ranks.masked_fill(~keep, quota.numel()).argsort(1)
    return torch.zeros_like(quota).scatter_(1, ids, quota.sort(1, descending=True).values)


def crossed(old, order, valid, values):
    """固定两次前馈各自生成的分数。旧保留集合用于 A/C，新保留集合用于 B/D。"""
    if (old[~valid] != 0).any() or not torch.equal(old_sort(order, old > 0, old), old):
        raise ValueError('旧排序未复现原始名单')
    d = assign(values, old, valid)
    b = old_sort(order, d > 0, old)
    c = assign(values, old, old > 0)
    quota = old.sort(1).values
    for q, kept in ((b, d > 0), (c, old > 0), (d, d > 0)):
        if not torch.equal(q > 0, kept) or not torch.equal(q.sort(1).values, quota) or q[~valid].any():
            raise ValueError('交叉分配改变了保留集合、档位名额或填充位置')
    return dict(A=old, B=b, C=c, D=d)


def archived_e(folder, original, fields, specs, ref):
    rows = [read(folder/f'{i}.json') for i in range(len(specs))]
    for row, spec in zip(rows, specs):
        if (row['tier_sha256'] != tier_hash(original) or row['draw'] != spec.draw
                or row['snr_db'] != spec.snr or row['fields'] != fields
                or [v['name'] for v in row['received']['views']] != list(spec.views)):
            raise ValueError('新版存档的名单、信道、账本或验证视角发生变化')
    return point_report(rows, ref)


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    fit = args.archive/'fit'
    weights = load(fit/'selected.pt')
    plan = weights['plan']
    selected = weights['done']
    if (plan['version'] != VERSION or selected != read(fit/'complete.json')['selected']
            or plan != read(fit/'plan.json') or plan['scenes'] != list(TRAIN)):
        raise ValueError('选中权重与原实验不一致')
    torch.manual_seed(plan['seed'])
    args.phase = 'fit'  # 与原训练内验证使用同一份冻结中心查找表。
    model, attr, records, config, objective, identity = codec(args, TRAIN)
    prior = read(args.center_run/'plan.json')
    ck = load(args.old_budget)
    if (identity != plan['identity'] or digest(args.old_budget) != prior['policy_sha256']
            or list(ck['gaps']) != prior['gaps']
            or plan['ply'] != {s: r['ply_sha256'] for s, r in records.items()}):
        raise ValueError('收发链路、旧评分器或点云不匹配')
    old_net = ContextKeep()
    old_net.load_state_dict(ck['policy'])
    old_net.to(args.device).eval()
    net = ValueAllocator()
    net.load_state_dict(weights['model'])
    net.to(args.device).eval()
    args.out.mkdir(exist_ok=True, parents=True)
    meta = dict(identity=identity, selected=selected, old_sha256=prior['policy_sha256'],
                new_sha256=digest(fit/'selected.pt'), ply=plan['ply'], budget=.8, split='validation',
                trials=3, archive=str(args.archive), projection='max total second-pass utility per block')
    path = args.out/'plan.json'
    if path.exists() and read(path) != meta:
        raise ValueError('输出目录的对照条件不同')
    write(path, meta)
    results = {}
    for scene in sources(args.manifest, args.root, records):
        name = scene.name
        out = args.out/name
        policy, ref, _ = make_policy(scene, attr, old_net, config, prior)
        cap = ref*80//100
        first = policy.own.project(prior['gaps'], cap)
        ranking = policy.contextual(first[0])
        old = ranking.layout(ranking.project(prior['gaps'], cap))
        prior_dir = args.archive/'test'/name/'b80'/'frozen'
        if tier_hash(original_order(scene, old)) != read(prior_dir/'summary.json')['tier_sha256']:
            raise ValueError('未复现原对照的旧版名单')
        data = prepare_sender(scene, attr, config.attribute_batch)
        _, new, _, values = allocate(net, data, ref, .8, plan['batch'])
        specs = specs_for(scene, 'validation', config, 3)
        original = original_order(scene, new)
        folder = fit/'validation'/name/f'b80_{selected:03d}'
        fields = AllocationUses(scene, original, 3).fields
        points = results[name] = dict(E=archived_e(folder, original, fields, specs, ref))
        print(name, 'A/E matched', selected, 'cap', cap, flush=True)
        layouts = crossed(old, ranking.ids, data.valid, values)
        del policy, data, ranking, values
        ledger = AllocationUses(scene, original_order(scene, old), 3).fields
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        for label, q in layouts.items():
            if AllocationUses(scene, original_order(scene, q), 3).fields != ledger:
                raise ValueError('固定配额后账本分项改变')
            point = assess(out/label, model, attr, scene, q, specs, config, objective, measure, cap, ref)
            if any(read(out/label/f'{i}.json')['fields'] != ledger for i in range(len(specs))):
                raise ValueError('实发账本不符')
            points[label] = point
            write(args.out/'progress.json', results)
        del measure
    write(args.out/'complete.json', dict(results=results))
    print('cross complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'center-run', 'gain-checkpoint', 'archive', 'old-budget'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.45)
    run(parser.parse_args())
