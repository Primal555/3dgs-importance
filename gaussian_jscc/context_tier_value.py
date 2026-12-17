"""固定 B80 的 q0，比较全 q2、保留点 q2、等预算 q2/q3 和原三档布局。"""
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_budget_experiment import evaluate
from .context_center_transfer import check_archive
from .context_curve_experiment import (SCENES, arguments, make_policy, point_report, specs_for,
                                       start, timer)
from .context_keep import ContextKeep, blocks, original_order
from .context_threshold_experiment import compare
from .displacement_evaluation import reference_views
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .progressive_allocation_codec import checked_tiers
from .progressive_attribute_channel import THREE_RATES
from .relative_impact import prepare


def rank_q3(scene, attr, config, plan, budget, frozen):
    """在原评分设备上复现 B80，再导出第二遍排序中的 q3 原 PLY 行号。"""
    net = ContextKeep()
    net.load_state_dict(load(budget)['policy'])
    net.to(attr.attr_mean.device).eval().requires_grad_(False)
    policy, ref, _ = make_policy(scene, attr, net, config, plan)
    cap = ref*80//100
    first = policy.own.project(plan['gaps'], cap)
    ranking = policy.contextual(first[0])
    sizes = ranking.project(plan['gaps'], cap)
    if not torch.equal(original_order(scene, ranking.layout(sizes)), frozen):
        raise ValueError('评分未逐点复现 B80，请在原评分设备上导出 q3 排序')
    return scene.order[ranking.ids[:sizes[2]]].astype(np.int32)


def layouts(scene, mixed, priority):
    """只从原 q3 中选升级点，各块的最高档与 B80 相同，逐项核对开销。"""
    mixed = checked_tiers(mixed, len(scene.raw), 3)
    ranked = np.asarray(priority)
    if (ranked.dtype.kind not in 'iu' or ranked.ndim != 1
            or not np.array_equal(np.sort(ranked), np.flatnonzero(mixed.numpy() == 3))):
        raise ValueError('排序必须逐一覆盖原档位表的所有 q3 行')
    ledger = AllocationUses(scene, mixed, 3)
    keep = (mixed > 0).long()*2
    step = THREE_RATES[3]-THREE_RATES[2]
    # 每个原 q3 块优先保留一个最高分点，剩余名额按全场景的同一份排序补齐。
    count = (ledger.fields['attributes']-int(keep.count_nonzero())*THREE_RATES[2])//step
    _, leads = np.unique(ledger.blocks[ranked], return_index=True)
    if count < len(leads) or not count:
        raise ValueError('保留全部 q3 块的预算不足')
    selected = np.zeros(len(ranked), dtype=bool)
    selected[leads] = True
    selected[np.flatnonzero(~selected)[:count-len(leads)]] = True
    dual = keep.clone()
    dual[torch.from_numpy(ranked[selected].astype(np.int64))] = 3
    dual_ledger = AllocationUses(scene, dual, 3)
    if not np.array_equal(ledger.donors > 0, dual_ledger.donors > 0):
        raise ValueError('两档和三档的有效块增益不同')
    if any(dual_ledger.fields[k] != v for k, v in ledger.fields.items() if k != 'attributes'):
        raise ValueError('坐标或增益成本发生变化')
    remaining = sum(ledger.fields.values())-sum(dual_ledger.fields.values())
    if not 0 <= remaining < step:
        raise ValueError('两档布局未用尽可支付的升级名额')
    choices = dict(q2=torch.full_like(keep, 2), keep_q2=keep, keep_q23=dual, b80=mixed)
    return choices, dict(q3_blocks=len(leads), coverage_swaps=int(selected[count:].sum()),
                         unspent_vs_b80=remaining, keep_sha256=tier_hash(keep > 0))


def differences(rows):
    pairs = [('keep_q2', 'q2'), ('keep_q23', 'keep_q2'), ('b80', 'keep_q23'),
             ('b80', 'keep_q2'), ('b80', 'q2')]
    results = {}
    for right, left in pairs:
        if right not in rows or left not in rows:
            continue
        trials = list(zip(rows[right], rows[left], strict=True))
        delta = {}
        for metric in ('source_psnr', 'photo_psnr', 'source_mse', 'structure_error'):
            values = [r['received'][metric]-l['received'][metric] for r, l in trials]
            delta[metric] = dict(mean=mean(values), draws=values)
        delta['uses'] = rows[right][0]['measured_uses']-rows[left][0]['measured_uses']
        results[right+'_minus_'+left] = delta
    return results


@torch.no_grad()
def run(args):
    model, attr, records, config, objective, plan = prepare(args, (args.scene,))
    scene, = sources(args.manifest, args.root, records)
    specs = specs_for(scene, 'validation', config, args.trials)
    ref = read(args.curve/'plan.json')
    compare(plan, ref, calibrated=True)
    if (ref['version'] != 'context_curve_v1' or ref['split'] != 'validation'
            or ref['trials'] != len(specs) or len({s.draw for s in specs}) != len(specs)
            or ref['views'][scene.name] != list(specs[0].views) or 80 not in ref['percent']):
        raise ValueError('需要冻结的 B80 验证集档位、相机和三次噪声')
    base = args.curve/scene.name
    mixed = checked_tiers(np.load(base/'b80/tiers.npy', allow_pickle=False), len(scene.raw), 3)
    priority = (np.load(args.rank, allow_pickle=False) if args.rank
                else rank_q3(scene, attr, config, plan, args.budget, mixed))
    choices, controls = layouts(scene, mixed, priority)
    fields = {k: AllocationUses(scene, q, 3).fields for k, q in choices.items()}
    ref_uses = sum(fields['q2'].values())
    if sum(fields['b80'].values()) > ref_uses*80//100:
        raise ValueError('原 B80 超过全 q2 的 80%')
    for key in ('b80', 'q2'):
        for i, spec in enumerate(specs):
            check_archive(read(base/key/f'{i}.json'), spec, tier_hash(choices[key]), fields[key])
    plan.update(version='context_tier_value_v1', scene=scene.name, split='validation',
                reference_plan=digest(args.curve/'plan.json'), views=list(specs[0].views),
                draws=[s.draw for s in specs], controls=controls, ref_uses=ref_uses,
                tier_sha256={k: tier_hash(q) for k, q in choices.items()},
                selection='one q3 per original q3 block then remaining q3 by frozen second-pass rank')
    start(args, plan)
    np.save(args.out/'q3_priority.npy', priority)
    print(scene.name, controls, 'views', len(specs[0].views), 'C_ref', ref_uses, flush=True)
    device = attr.attr_mean.device
    measure = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
    rows, points = {}, {}
    for key in ('keep_q23', 'b80', 'keep_q2', 'q2'):
        begin = timer(device)
        path = args.out/key
        path.mkdir(exist_ok=True)
        q = choices[key]
        np.save(path/'tiers.npy', q.numpy().astype(np.uint8))
        rows[key] = evaluate(model, attr, scene, blocks(q[scene.order]), sum(fields[key].values()),
                             specs, config, objective, measure, path)
        for spec, row in zip(specs, rows[key], strict=True):
            check_archive(row, spec, tier_hash(q), fields[key])
        points[key] = point_report(rows[key], ref_uses)
        result = dict(points=points, deltas=differences(rows), controls=controls)
        write(args.out/'progress.json', result)
        print(scene.name, key, 'seconds', round(timer(device)-begin, 1), flush=True)
    write(args.out/'complete.json', result)
    print('complete', scene.name, flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--scene', choices=SCENES[:2], required=True)
    parser.add_argument('--curve', type=Path, required=True)
    parser.add_argument('--center-run', type=Path, required=True)
    parser.add_argument('--rank', type=Path, help='原设备导出的 q3 优先级，按降序保存 PLY 行号')
    run(parser.parse_args())
