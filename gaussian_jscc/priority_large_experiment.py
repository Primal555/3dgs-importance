"""冻结坐标与属性 JSCC，每轮在最新二次分档的名单上重新采集八场景换档反馈。"""
import argparse
from copy import deepcopy
import gc
from pathlib import Path
import time

import numpy as np
import torch

from .allocation import scene_fingerprint
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import make_policy, specs_for, start
from .context_keep import ContextKeep, original_order
from .displacement_evaluation import reference_views
from .displacement_experiment import base_args
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .priority_interventions import collect
from .priority_large import HELDOUT, ORDER, PERCENTS, TRAINING, assignment, compact, update
from .priority_reallocation import AllocationDelta, supervision
from .priority_reallocation_experiment import anchor, verify_parent
from .priority_reallocation_fit import changes, compare
from .priority_second_pass import two_passes
from .value_experiment import TRAIN, assess, codec, save


def scene_records(args, original, *, inactive_ply=None):
    records = load(args.attribute)['plan']['scene_records']
    entries = {}
    for path in (args.manifest, args.mip_manifest):
        for item in read(path)['scenes']:
            name = item['name']
            if name in ORDER and entries.setdefault(name, item) != item:
                raise ValueError(f'{name} 在两份清单中的路径或用途不一致')
    result = {}
    for name in ORDER:
        info, entry = records[name], entries[name]
        held = name in HELDOUT
        if (entry['role'] != ('heldout' if held else 'train') or not info['test_view_names']
                or bool(info['train_view_names']) == held or bool(info['validation_view_names']) == held):
            raise ValueError(f'{name} 的留出划分与属性模型不一致')
        # 复核旧先验时，未参与当前实验的场景只用存档摘要重建父计划。
        sha = (inactive_ply[name] if inactive_ply and name in inactive_ply
               else digest(args.root/entry['ply']))
        row = dict(info, ply_sha256=sha)
        if name in original and any(row[k] != original[name][k] for k in
                                    ('ply_sha256', 'train_view_names', 'validation_view_names', 'test_view_names')):
            raise ValueError(f'{name} 的点云或相机与原始链路不符')
        result[name] = row
    return result, entries


def fetch(args, records, name, *, test=False):
    if (name in HELDOUT) != test:
        raise ValueError('留出场景只能用于选模后的测试')
    record = records[name]
    scene = next(sources(args.out/'manifest.json', args.root, {name: record}, evaluation=test))
    if (len(scene.raw) != record['source_gaussians'] or scene.degree != record['sh_degree']
            or (not test and scene_fingerprint(scene.raw[np.argsort(scene.order)]) != record['fingerprint'])):
        raise ValueError(f'{name} 与属性模型中的点云不匹配')
    return scene


def setup(args, *, persist=True, inactive_ply=None):
    if persist and inactive_ply:
        raise ValueError('训练完整分配器需要核对全部点云')
    args.phase = 'fit'
    model, attr, original, config, objective, identity = codec(args, TRAIN)
    old = read(args.center_run/'plan.json')
    _, residual = verify_parent(args, old, original, identity)
    budget, initial = load(args.old_budget), load(args.initial_policy)
    parent = initial['plan']
    if (parent['version'] != 'global_reentry_v3' or parent['identity'] != identity
            or parent['parent'] != digest(args.previous/'model.pt')
            or parent['ply'] != {s: r['ply_sha256'] for s, r in original.items()}
            or parent['priority'] != old['policy_sha256'] or parent['gaps'] != old['gaps']
            or list(budget['gaps']) != old['gaps'] or parent['scenes'] != list(TRAIN)
            or parent['radius'] != .24*old['gaps'][1] or parent['snr_db'] != 10.
            or parent['fraction'] != .8 or parent['split'] != 'validation'):
        raise ValueError('v3 分配器与坐标、属性链路或共享排序不一致')
    frozen = ContextKeep()
    frozen.load_state_dict(budget['policy'])
    frozen.to(args.device).eval().requires_grad_(False)
    net = AllocationDelta(initial['input_dim'], parent['radius'])
    net.load_state_dict(initial['state'])
    net.to(args.device).eval()
    records, entries = scene_records(args, original, inactive_ply=inactive_ply)
    schedule = [[assignment(s, t, parent['seed'], records[s]) for s in TRAINING]
                for t in range(1, len(PERCENTS)+1)]
    plan = dict(version='priority_two_pass_multiscene_v1', identity=identity, passes=2,
                initial=digest(args.initial_policy), parent=parent, seed=parent['seed'],
                train_batch=parent['train_batch'], radius=parent['radius'], snr_db=10.,
                scenes=list(TRAINING), heldout=list(HELDOUT), test_percent=sorted(PERCENTS),
                ply={s: r['ply_sha256'] for s, r in records.items()}, entries=entries,
                schedule=schedule, trials=3, epochs=5, lr=.0002,
                selection='mean validation B80 distortion / initial two-pass B80 distortion')
    if persist:
        start(args, plan)
        write(args.out/'manifest.json', dict(scenes=list(entries.values())))
    return plan, records, (model, attr, config, objective, old, frozen, residual), net


def ledger(scene, q, uses, cap):
    fields = AllocationUses(scene, original_order(scene, q), 3).fields
    if sum(fields.values()) != uses or not 0 < uses <= cap:
        raise ValueError('分配器预测与整场 JSCC 账本不符或超出预算')
    return fields


def gather_feedback(args, plan, bundle, scene, net, task, folder, parent):
    model, attr, config, objective, old, frozen, residual = bundle
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'samples.pt'
    check = dict(parent=parent, task=task, ply=plan['ply'][scene.name])
    if path.exists():
        saved = load(path)
        if check != saved['check']:
            raise ValueError('恢复训练时发现不同来源的换档反馈')
        return saved['sample']
    percent = task['percent']
    policy, ref, _ = make_policy(scene, attr, frozen, config, old)
    cap = ref*percent//100
    base, bids = anchor(policy, old, ref, residual, args.device, percent=percent)
    valid = policy.data.valid
    layouts, x, adjusted = two_passes(net, policy.data, base, bids, cap, old['gaps'], args.device,
                                     training=True)
    del policy
    first, first_cost, _ = layouts['first']
    q, uses, _ = layouts['second']
    ledger(scene, first, first_cost, cap)
    fields = ledger(scene, q, uses, cap)
    meta = dict(**check, first=tier_hash(first), final=tier_hash(q), cap=cap, ref=ref,
                first_uses=first_cost, uses=uses, fields=fields, movement=changes(first, q, valid),
                tiers=torch.bincount(q[valid], minlength=4).tolist())
    marker = folder/'layout.json'
    if marker.exists() and read(marker) != meta:
        raise ValueError('断点中的两遍名单、点云或预算发生变化')
    write(marker, meta)
    print(scene.name, 'B', percent, 'tiers', meta['tiers'], 'uses', uses, '/', cap,
          'changed', meta['movement']['changed'], 'reopened', meta['movement']['reopened'], flush=True)
    # 用最新分数选探针，训练时以冻结的原始报价作截距，避免重复叠加上一轮修正。
    for offload in (False, True):
        if offload:
            gc.collect()
            torch.cuda.empty_cache()
        try:
            feedback = collect(scene, attr, model, config, objective, q, valid, adjusted, fields, folder,
                               task['seed'], plan['train_batch'], args.memory_fraction,
                               schedule=(task['panels'], task['first_draw']), offload=offload)
            break
        except torch.cuda.OutOfMemoryError:
            if offload:
                raise
            print(scene.name, 'retry unfinished probes with host cache', flush=True)
    labels, stats = supervision(q, valid, bids, feedback, plan['radius'])
    sample = compact(x, valid, labels)
    write(folder/'training.json', dict(**stats, rows=len(sample['x'])))
    save(path, dict(check=check, sample=sample))
    print(scene.name, 'feedback ready', stats, flush=True)
    return sample


def evaluate_scene(args, plan, bundle, scene, net, initial, folder, *, test):
    model, attr, config, objective, old, frozen, residual = bundle
    split = 'test' if test else 'validation'
    specs = specs_for(scene, split, config, plan['trials'], scenes=ORDER)
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
    policy, ref, _ = make_policy(scene, attr, frozen, config, old)
    results = {}

    def measure_one(path, q, uses, cap):
        ledger(scene, q, uses, cap)
        point = assess(path, model, attr, scene, q, specs, config, objective, measure, cap, ref)
        if point['uses'] != uses:
            raise ValueError('分档预算与实际收发成本不一致')
        return point

    if test:
        results['q2'] = measure_one(folder/'q2', policy.data.valid.long()*2, ref, ref)
    for percent in (plan['test_percent'] if test else (80,)):
        cap, key = ref*percent//100, f'b{percent}'
        base, bids = anchor(policy, old, ref, residual, args.device, percent=percent)
        prior = args.out/'initial'/split/scene.name/key
        if (prior/'summary.json').exists():
            before = read(prior/'summary.json')
            if before['cap'] != cap or before['uses'] > cap:
                raise ValueError('起点与本轮预算不同')
        else:
            q, uses, _ = two_passes(initial, policy.data, base, bids, cap, old['gaps'], args.device)['second']
            before = measure_one(prior, q, uses, cap)
        layouts = two_passes(net, policy.data, base, bids, cap, old['gaps'], args.device)
        q, uses, _ = layouts['second']
        after = measure_one(folder/key/'second', q, uses, cap)
        entry = results[key] = dict(initial=before, second=after,
                                    relative=after['distortion']/before['distortion'],
                                    change=compare(before, after, prior, folder/key/'second'),
                                    movement=changes(layouts['first'][0], q, policy.data.valid))
        if test:
            first, cost, _ = layouts['first']
            point = measure_one(folder/key/'first', first, cost, cap)
            entry.update(first=point, second_minus_first=compare(point, after, folder/key/'first',
                                                                 folder/key/'second'))
        write(folder/'results.json', results)
    return results


def restore(path, plan, parent, net, optimizer):
    saved = load(path)
    if saved['plan'] != plan or saved['parent'] != parent:
        raise ValueError('续训权重与上一轮或当前训练计划不符')
    net.load_state_dict(saved['state'])
    optimizer.load_state_dict(saved['optimizer'])
    return saved['training']


def report(args, plan, records, bundle, net, initial, folder, *, test):
    results = {}
    for name in (HELDOUT if test else TRAINING):
        scene = fetch(args, records, name, test=test)
        results[name] = evaluate_scene(args, plan, bundle, scene, net, initial, folder/name, test=test)
        del scene
    write(folder/'results.json', results)
    return results


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    plan, records, bundle, net = setup(args)
    print('two-pass', plan['scenes'], 'held out', plan['heldout'], 'budgets', PERCENTS, flush=True)
    initial = deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=plan['lr'])
    parent = plan['initial']
    best, selected = float('inf'), 0
    history = []
    for i, tasks in enumerate(plan['schedule'], 1):
        folder = args.out/f'round_{i:02d}'
        path = folder/'model.pt'
        if path.is_file():
            info = restore(path, plan, parent, net, optimizer)
        else:
            samples = []
            for task in tasks:
                t = time.monotonic()
                name = task['name']
                print('collect', i, name, 'B', task['percent'], time.strftime('%F %T'), flush=True)
                scene = fetch(args, records, name)
                samples.append(gather_feedback(args, plan, bundle, scene, net, task, folder/name, parent))
                del scene
                write(args.out/'progress.json', dict(round=i, collected=len(samples), scene=name,
                                                     elapsed=time.monotonic()-t, history=history))
            info = update(net, optimizer, samples, plan['seed']+i, plan['epochs'])
            del samples
            save(path, dict(plan=plan, parent=parent, input_dim=len(net.center), state=net.state_dict(),
                            optimizer=optimizer.state_dict(), training=info))
        parent = digest(path)
        score_path = folder/'validation.json'
        if score_path.exists():
            row = read(score_path)
            if row['model'] != parent:
                raise ValueError('验证结果与本轮权重不符')
        else:
            results = report(args, plan, records, bundle, net, initial, folder/'validation', test=False)
            score = sum(v['b80']['relative'] for v in results.values())/len(TRAINING)
            row = dict(round=i, score=score, model=parent, training=info)
            write(score_path, row)
        history.append(row)
        if row['score'] < best:
            best, selected = row['score'], i
        write(args.out/'progress.json', dict(history=history, selected=selected))
        print('validation', i, 'relative D', row['score'], 'best round', selected, flush=True)
    state = load(args.out/f'round_{selected:02d}'/'model.pt')
    net.load_state_dict(state['state'])
    save(args.out/'selected.pt', dict(plan=plan, input_dim=len(net.center), state=net.state_dict(),
                                      selected=selected))
    results = report(args, plan, records, bundle, net, initial, args.out/'test', test=True)
    write(args.out/'complete.json', dict(selected=selected, history=history, test=results))
    print('complete', selected, flush=True)


def arguments(*, configure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'center-run', 'gain-checkpoint', 'previous', 'old-budget',
                'initial-policy'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--mip-manifest', type=Path, default=Path('configs/mipnerf360_pruned_codec.json'))
    parser.add_argument('--memory-fraction', type=float, default=.6)
    parser.add_argument('--resume', action='store_true')
    if configure is not None:
        configure(parser)
    args = parser.parse_args()
    if args.device != 'cuda' or not 0 < args.memory_fraction <= 1:
        parser.error('整场渲染需要 CUDA 和有效显存比例')
    return args


if __name__ == '__main__':
    run(arguments())
