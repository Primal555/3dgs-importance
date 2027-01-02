"""原始点云 B60 → B80。固定同一份 B80 二次评分，改变新增预算的用途。"""
import time
from pathlib import Path

import numpy as np
import torch

from . import priority_exchange_experiment as exchange
from . import raw_allocation_evaluation as raw
from .budgeted_allocation_evaluation import tier_hash
from .context_budget import prefix_uses
from .context_curve_experiment import point_report, specs_for
from .context_keep import blocks
from .displacement_evaluation import reference_views
from .online_geometry_scene import BLOCK
from .online_geometry_training import digest, read, write
from .priority_large import ORDER
from .priority_reallocation import project
from .priority_reallocation_experiment import anchor_for_cap
from .progressive_attribute_channel import THREE_RATES
from .stable_raster import stable_rasterization


def configure(parser):
    raw.configure(parser)
    parser.add_argument('--raw-run', type=Path, required=True)
    parser.add_argument('--scene-name', choices=ORDER, required=True)


def reopen(keep, free, scores, allowance):
    """按保留评分重开 B80 自由组新增的点。只约束重开至 q1 的实际成本。"""
    if (keep.shape != free.shape or keep.shape != scores.shape or keep.ndim != 2
            or keep.size(1) != BLOCK or keep.dtype != torch.bool or free.dtype != torch.bool
            or not keep.any() or allowance < 0):
        raise ValueError('保留集合、评分或重开预算无效')
    candidates = np.flatnonzero((free & ~keep).numpy())
    score = scores.detach().numpy().ravel()[candidates]
    if not np.isfinite(score).all():
        raise ValueError('重开评分非有限')
    ids = candidates[np.argsort(-score, kind='stable')]
    # 块内尾组和上层树会重排。先计入固定集合，再核算每个候选前缀的增量。
    start = np.flatnonzero(keep.numpy())
    geom, gain = prefix_uses(np.concatenate((start, ids))//BLOCK)
    cost = geom[len(start):] + gain[len(start):]
    delta = cost-cost[0]+THREE_RATES[1]*np.arange(len(ids)+1)
    n = int(np.flatnonzero(delta <= allowance)[-1])
    mask = keep.flatten().clone()
    mask[torch.from_numpy(ids[:n])] = True
    return mask.reshape(keep.shape), int(delta[n])


def archived(scene, path, specs, ref, pct):
    """原 PLY 行号转回 Morton 顺序，逐次核对旧交付和测试口径。"""
    a = np.load(path/'tiers.npy', allow_pickle=False)
    if a.shape != (len(scene.raw),) or a.dtype.kind not in 'iu' or (a < 0).any() or (a > 3).any():
        raise ValueError('存档未按原始 PLY 行号保存合法档位')
    original = torch.from_numpy(a).long()
    q = blocks(original[scene.order])
    row = read(path/'summary.json')
    cap = ref*pct//100
    fields = exchange.large.ledger(scene, q, row['uses'], cap)
    signature = tier_hash(original)
    counts = torch.bincount(original, minlength=4).tolist()
    trials = []
    for i, spec in enumerate(specs):
        trial = read(path/f'{i}.json')
        if (trial['tier_sha256'] != signature or trial['tiers'] != counts or trial['fields'] != fields
                or trial['snr_db'] != spec.snr or trial['draw'] != spec.draw
                or [v['name'] for v in trial['received']['views']] != list(spec.views)):
            raise ValueError(f'{path} 第 {i} 次交付与本轮条件不符')
        trials.append(trial)
    if dict(point_report(trials, ref), cap=cap) != row:
        raise ValueError(f'{path} 存档汇总与各次交付不符')
    return q, raw.pack(row, len(original), pct)


def frozen_scores(policy, bundle, prior, net, cap, args):
    old, residual = bundle[4], bundle[6]
    base, bids = anchor_for_cap(policy, old, cap, residual, args.device)
    layouts, _, _, scores = exchange.decisions(net, prior, policy.data, base, bids, cap,
                                               old['gaps'], 80, 10., args.policy_blocks)
    return layouts['second'], scores.detach().cpu()


@torch.no_grad()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    out, name = args.out, args.scene_name
    old = read(args.raw_run/'plan.json')
    rec = read(args.digital_run/'results'/name/'input.json')
    same = read(args.allocation_run/'plan.json')['ply'][name] == rec['source_sha256']
    # 复用旧测试时沿用其 CPU 线程数，并单独检查复现的名单。
    torch.set_num_threads(3 if same else 4)
    args.out = out/'model'
    plan, records, bundle, prior, net = exchange.setup(args)
    args.out = out
    selected = raw.restore_selected(args.allocation_run, net, plan)
    if (old['version'] != 'raw_g2_exchange_inference_v1' or old['split'] != 'test'
            or old['checkpoint'] != digest(args.allocation_run/'selected.pt') or old['selected'] != selected
            or any(old[k] != plan[k] for k in ('trials', 'noise_batch', 'cost'))
            or old['snr_db'] != 10. or old['input_sha256'][name] != rec['source_sha256']):
        raise ValueError('原始点云、权重、测试设定或计费口径变化')
    scene = raw.raw_source(name, rec, records[name], args.root, plan['entries'][name])
    _, attr, config, objective = bundle[:4]
    specs = specs_for(scene, 'test', config, plan['trials'], scenes=ORDER)
    archive = args.allocation_run/'test'/name if same else args.raw_run/name
    batch = config.attribute_batch if same else read(archive/'scene.json')['prepare_blocks']
    print(name, 'points', len(scene.raw), 'prepare', batch, 'policy', args.policy_blocks,
          'blocks', args.blocks, 'detail nodes', args.detail_nodes, 'free MiB', torch.cuda.mem_get_info()[0]//2**20)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    policy, ref = raw.policy_for(scene, bundle, batch)
    valid = policy.data.valid
    low, baseline = archived(scene, archive/'b60'/('second' if same else ''), specs, ref, 60)
    control_path = archive/'b80'/('second' if same else '')
    stored, control = archived(scene, control_path, specs, ref, 80)
    cap = control['cap']
    (free, uses), scores = frozen_scores(policy, bundle, prior, net, cap, args)
    del policy
    mismatch = int((free != stored).sum())
    if not mismatch and uses != control['uses']:
        raise ValueError('B80 名单相同但实发量不一致')
    if mismatch:
        print(name, 'B80 changed rows', mismatch, 're-evaluating free layout', uses)
        control_path = out/'free'
    else:
        print(name, 'exact B80 replay', uses)
    keep = low > 0
    allowance = (cap-baseline['uses'])//10
    limited, spent = reopen(keep, free > 0, scores[..., 0], allowance)
    setting = dict(version='raw_keep80_v1', scene=name, source_sha256=rec['source_sha256'],
                   checkpoint=old['checkpoint'], selected=selected, archive=str(archive),
                   b60=baseline['tier_sha256'], archived_b80=control['tier_sha256'], cap=cap,
                   b80=tier_hash(raw.original_order(scene, free)), control_path=str(control_path),
                   different_rows=mismatch,
                   cost=plan['cost'], trials=len(specs), snr_db=10., split='test',
                   reopen_allowance=allowance, reopen_q1_uses=spent, prepare_blocks=batch,
                   candidates=int((~keep & (free > 0)).sum()), reopened=int((~keep & limited).sum()))
    if (out/'plan.json').exists() and read(out/'plan.json') != setting:
        raise ValueError('断点与本次对照设定不符')
    write(out/'plan.json', setting)
    write(out/'preparation.json', dict(seconds=time.monotonic()-start, cpu_threads=torch.get_num_threads(),
                                       peak_mib=torch.cuda.max_memory_allocated()//2**20))
    print(name, 'reopen', setting['reopened'], 'of', setting['candidates'], 'q1 cost', spent, 'of', allowance)
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
    if mismatch:
        # 只比较同一份评分产生的三组。历史自由组仍保存在原目录，不引用其画质。
        raw.record_point(args, scene, control_path, 'free', bundle, specs, measure, prior, net, None,
                         cap, ref, 80, layout=(free, uses))
        checked, control = archived(scene, control_path, specs, ref, 80)
        if not torch.equal(checked, free) or control['uses'] != uses:
            raise ValueError('重测的自由组与当前评分生成的名单不匹配')
    results = dict(b60=baseline, free=control)
    for key, mask in [('locked', keep), ('limited', limited)]:
        begin = time.monotonic()
        layout = project(scores, valid, cap, keep=mask)
        if not torch.equal(layout[0] > 0, mask):
            raise ValueError('保留名单发生变化')
        project_time = time.monotonic()-begin
        row = raw.record_point(args, scene, out/key, key, bundle, specs, measure, prior, net, None,
                               cap, ref, 80, layout=layout)
        results[key] = dict(raw.pack(row, len(scene.raw), 80), project_seconds=project_time)
        write(out/'results.json', results)
    write(out/'complete.json', results)


if __name__ == '__main__':
    options = exchange.large.arguments(configure=configure)
    with stable_rasterization():
        run(options)
