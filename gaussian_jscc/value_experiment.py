"""冻结 10 dB 坐标及属性链路，联合学习跨场景四档分配。"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation import stress_layout
from .context_allocation_cost import AllocationUses
from .context_center import CenterTail, tables
from .context_curve_experiment import SCENES, specs_for, start, point_report
from .context_budget_experiment import evaluate
from .context_gain import configure
from .context_joint_experiment import deliver
from .context_keep import blocks, original_order
from .displacement_evaluation import reference_views, snapshot
from .displacement_experiment import base_args, frozen_base, install
from .online_geometry_scene import sources
from .online_geometry_training import digest, load, read, write
from .progressive_allocation_codec import allocation_endpoint, checked_tiers
from .progressive_allocation_objective import CleanPhotoDistortion
from .value_allocator import ValueAllocator, prepare_sender, allocate
from .value_assist import assist, collect, publish
from .value_execution import ProbeBatch
from .value_feedback import (Predictions, choose_probe, dense_labels, dense_loss, distortion,
                             examples, intervene, replay_loss)


TRAIN = SCENES[:2]
VERSION = 'value256_paired8_v3'
# 每轮四组单点，三组相邻双点，一组整包等成本的五点布局。
PROBES = ('reopen', 'reopen', 'boundary', 'error', 'pair', 'support', 'support', 'region')
REPLAY_LIMIT = 1024
REPLAY_BATCH = 24


def save(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def codec(args, names):
    device = torch.device(args.device)
    model, _, records, config, _ = frozen_base(args, device)
    if 'drjohnson' in names:
        source = next(s for s in read(args.manifest)['scenes'] if s['name'] == 'drjohnson')
        dr = load(args.attribute)['plan']['scene_records']['drjohnson']
        if dr['train_view_names'] or dr['validation_view_names'] or source['role'] != 'heldout':
            raise ValueError('留出场景分组错误')
        records['drjohnson'] = dict(dr, ply_sha256=digest(args.root/source['ply']))
    records = {s: records[s] for s in names}
    attr, info = allocation_endpoint(args.attribute, records, device)
    model.fine.dense_grid = True
    step, arms = snapshot(args.snapshot, digest(args.source), device, model)
    install(model, arms['vector'])
    center = load(args.center_run/'best.pt')
    trained = center['plan']
    objective = CleanPhotoDistortion('mse_ssim', info['ssim_weight'], 1.)
    identity = dict(endpoint=info, coordinate_sha256=digest(args.source),
                    snapshot_sha256=digest(args.snapshot), snr_db=10., objective=objective.identity(),
                    gain_sha256=digest(args.gain_checkpoint), gain_mode='learned')
    if (any(trained[k] != val for k, val in identity.items()) or info['step'] != 6966 or step != 8000
            or center['step'] != 2048 or center['step'] != read(args.center_run/'fit.json')['selected']
            or trained != read(args.center_run/'plan.json') or info['ssim_weight'] != 1/3
            or any(records[s]['ply_sha256'] != trained['ply_sha256'][s] for s in names if s in TRAIN)):
        raise ValueError('收发模型或场景与已验证的端点不匹配')
    # 增益和中心的训练来源在同一份归档计划中校验。新网络没有旧评分器的输入。
    configure(model, load(args.gain_checkpoint), 'learned', trained)
    tail = CenterTail()
    tail.load_state_dict(center['state'])
    model.center_tail = tail.to(device)
    for module in (model, attr):
        module.eval().requires_grad_(False)
    model.center_lookup = tables(model.fine, model.center_tail if args.phase in ('fit', 'check', 'assist') else None)
    identity.update(center_sha256=digest(args.center_run/'best.pt'), center_step=center['step'],
                    snapshot_step=step, cost=trained['cost'], reference=trained['reference'])
    return model, attr, records, config, objective, identity


def reference(scene):
    q = torch.full((len(scene.raw),), 2, dtype=torch.long)
    return sum(AllocationUses(scene, q, 3).fields.values())


def training_views(scene, seed, count):
    chosen = random.Random(seed).sample(scene.record['train_view_names'], count)
    if set(chosen).intersection(scene.record['validation_view_names']+scene.record['test_view_names']):
        raise ValueError('训练视角与验证或测试重叠')
    lookup, ref = scene.views(selected=chosen)
    return chosen, [lookup[n] for n in chosen], ref


def replay_windows(size, fresh, steps, rng):
    """在回放窗口内均匀打散新旧记录。本轮新增的比较至少使用一次。"""
    if not size:
        return []
    width = min(REPLAY_BATCH, size)
    total = steps*width
    if not 0 <= fresh <= min(size, total):
        raise ValueError('回放步数不足以覆盖本轮实测比较')
    if total < size:
        older = torch.randperm(size-fresh, generator=rng)[:total-fresh]
        pool = torch.cat((older, torch.arange(size-fresh, size)))
        order = pool[torch.randperm(total, generator=rng)]
    else:
        order = torch.randperm(size, generator=rng).repeat((total+size-1)//size)[:total]
    return order.view(steps, width).tolist()


def optimize(net, opt, data, layout, y, replay, batch, rng, *, fresh=0):
    device = next(net.parameters()).device
    order = torch.randperm(len(data.valid), generator=rng)
    stride = batch*4
    windows = replay_windows(len(replay), fresh, (len(order)+stride-1)//stride, rng)
    totals = []
    for i in range(0, len(order), batch):
        rows = order[i:i+batch]
        x = data.batch(layout, rows, device)
        opt.zero_grad(set_to_none=True)
        pred = net(*x)
        main = dense_loss(pred, y[rows].to(device), x[2])
        exact = main.new_zeros(())
        if windows and i % stride == 0:
            idx = windows[i//stride]
            exact = replay_loss(net, [replay[j] for j in idx], device)
        loss = main+.25*exact
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        totals.append(torch.stack((main.detach(), exact.detach(), norm)))
    samples = torch.stack(totals).cpu()
    return dict(updates=len(totals), replay_samples=sum(map(len, windows)),
                dense=float(samples[:, 0].mean()), exact=float(samples[::4, 1].mean()),
                median_grad=float(samples[:, 2].median()), max_grad=float(samples[:, 2].max()),
                clipped=int((samples[:, 2] > 5).sum()))


def smoke(args, model, attr, records, config, objective, net):
    scene = next(sources(args.manifest, args.root, {'truck': records['truck']}))
    data = prepare_sender(scene, attr, config.attribute_batch)
    budget = .8
    first, q, stats, values = allocate(net, data, reference(scene), budget, args.batch)
    print('two passes', stats, 'hist', q.flatten().bincount(), flush=True)
    names, cameras, ref = training_views(scene, args.seed, 4)
    draw, rng = 1750000000, torch.Generator().manual_seed(args.seed)
    engine = ProbeBatch(model, attr, scene, q, [draw, draw+8192], config.attribute_batch,
                        cameras, ref, decode_batch=args.decode_batch)
    received = engine.measure(q, prime=True)
    baseline = distortion(*received, cameras, ref, objective)
    torch.testing.assert_close(baseline, engine.losses[()][0][0], atol=1.e-10, rtol=1.e-9)
    if engine.losses[()][1] != stats['uses']:
        raise ValueError('实际收发成本与分配成本不一致')
    print('packet', len(received[0]), names, flush=True)
    uniform = Predictions(model, attr, scene, data.valid, draw, config.attribute_batch, args.decode_batch)
    labels = dense_labels(scene, q, received, uniform, cameras, ref, objective, rng)
    print('feedback', int(labels.any(2).sum()), 'q0', int((labels.any(2) & (q == 0)).sum()), flush=True)
    ids = choose_probe(data, q, values, labels, scene, stats['price'], 'reopen', rng, set())
    table, row = intervene(engine, ids, 'reopen')
    samples = examples(data, q, budget, ids, table)
    print('q0 action', row['current'], row['costs'], engine.stats, flush=True)
    result = optimize(net, opt, data, data.condition(first, budget, 10.), labels, samples, args.batch, rng)
    print('checked', result, 'peak MiB', torch.cuda.max_memory_allocated()/2**20, flush=True)


def schedule(index, seed):
    # 每个训练场景单独轮换四个起点，并在后两个阶段各遍历一次预算区间。
    cycle, name = divmod(index, len(TRAIN))
    if cycle < 4:
        return TRAIN[name], 'survey', (1., .8, 1.2, .6)[cycle], ()
    stage, i = divmod(cycle-4, 10)
    rng = random.Random(seed+stage)
    quota = [0.5+(.7/10)*(k+rng.random()) for k in range(10)]
    rng.shuffle(quota)
    kinds = list(PROBES)
    random.Random(seed+index*17).shuffle(kinds)
    return TRAIN[name], ('joint', 'context')[stage], quota[i], kinds


def warm_layout(scene, valid, index, seed):
    level = index//2+1
    if level <= 3:
        return valid.long()*level
    return blocks(stress_layout(scene, 3, seed)[scene.order])


def fit_round(args, index, scene, data, model, attr, config, objective, net, opt, replay, updates):
    start_time = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    _, phase, budget, kinds = schedule(index, args.seed)
    seed = args.seed+index*31
    rng = torch.Generator().manual_seed(seed)
    draws = [1650000000+index*65536+j*8192 for j in range(2)]
    ref_cost = reference(scene)
    batch = config.attribute_batch
    names, cameras, ref = training_views(scene, seed, args.views)
    net.eval()
    if phase == 'survey':
        q = warm_layout(scene, data.valid, index, seed)
        first, stats = None, {}
    else:
        first, q, stats, values = allocate(net, data, ref_cost, budget, args.batch)
    original = original_order(scene, q)
    fields = AllocationUses(scene, original, 3).fields
    if stats and sum(fields.values()) != stats['uses']:
        raise ValueError('分配与收发账本不符')
    folder = args.out/'rounds'/f'{index+1:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    row = dict(round=index+1, phase=phase, scene=scene.name, fraction=budget, draws=draws, cameras=names,
               tiers=torch.bincount(original, minlength=4).tolist(), fields=fields, ref=ref_cost,
               layout_sha256=tier_hash(original), allocation=stats, probes=[])
    print('round', index+1, phase, scene.name, 'q0..3', row['tiers'], 'uses', sum(fields.values()),
          'probes', kinds, flush=True)
    np.save(folder/'tiers.npy', original.numpy().astype(np.uint8))
    ticket = publish(folder, row, names[:args.probe_views]) if kinds and args.assist else None
    uniform = Predictions(model, attr, scene, data.valid, draws[0], batch, args.decode_batch)
    if kinds:
        selected = cameras[:args.probe_views]
        engine = ProbeBatch(model, attr, scene, q, draws, batch, selected, ref, decode_batch=args.decode_batch)
        actual = engine.measure(q, prime=True)
    elif index < 6:
        actual = (uniform[index//2], uniform.clean)
    else:
        actual = deliver(model, attr, scene, q, draws[0], batch, clean=True)
    y = dense_labels(scene, q, actual, uniform, cameras, ref, objective, rng)
    del uniform
    row['survey_nonzero'] = int(y.any(2).sum())
    row['q0_feedback'] = int((y.any(2) & (q == 0)).sum())
    print('survey', row['survey_nonzero'], 'q0 feedback', row['q0_feedback'],
          'seconds', round(time.monotonic()-start_time, 1), flush=True)
    if kinds:
        paired_at = time.monotonic()
        used, queries = set(), []
        for family in kinds:
            if family == 'region' and not ((q == 3).any(1) & ((q > 0).sum(1) >= 6+len(used))).any():
                family = 'support'
            ids = choose_probe(data, q, values, y, scene, stats['price'], family, rng, used)
            used.update(ids)
            queries.append((family, ids))
        if ticket:
            write(folder/'jobs.json', dict(ticket=ticket, queries=queries))
        for i, (family, ids) in enumerate(queries):
            result = collect(folder, ticket, i, family, ids, engine) if ticket else None
            if ticket and result is None:
                write(folder/f'local_{i}.json', dict(ticket=ticket))
            table, report_row = result or intervene(engine, ids, family)
            report_row['executor'] = 'assist' if result else 'local'
            report_row.update(family=family, requested=kinds[i], views=names[:len(selected)],
                              predicted=values.view(-1, 3)[ids].tolist())
            row['probes'].append(report_row)
            replay.extend(examples(data, q, budget, ids, table))
            print('paired', family, ids, 'measurements', len(report_row['costs'])*len(draws),
                  'seconds', round(time.monotonic()-start_time, 1), flush=True)
        row['execution'] = dict(engine.stats, probe_seconds=time.monotonic()-paired_at)
        print('execution', row['execution'], flush=True)
        del engine
    del actual, cameras, ref
    fresh = sum(item['comparisons'] for item in row['probes'])
    row.update(fresh_comparisons=fresh, probe_points=sum(len(item['ids']) for item in row['probes']))
    del replay[:-REPLAY_LIMIT]
    net.train()
    conditions = [None, q if first is None else first]
    if phase == 'context':
        conditions.append(q)
    lr = args.lr*dict(survey=1., joint=.5, context=.25)[phase]
    for group in opt.param_groups:
        group['lr'] = lr
    row.update(lr=lr, passes=[])
    for context in conditions:
        result = optimize(net, opt, data, data.condition(context, budget, 10.), y, replay, args.batch, rng,
                          fresh=fresh if not row['passes'] else 0)
        row['passes'].append(result)
        updates += result['updates']
        print('train', index+1, 'update', updates, result, flush=True)
    row.update(updates=updates, replay=len(replay), seconds=time.monotonic()-start_time,
               reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(folder/'result.json', row)
    return updates


@torch.no_grad()
def assess(out, model, attr, scene, q, specs, config, objective, measure, cap, ref, stats=None):
    out.mkdir(parents=True, exist_ok=True)
    original = original_order(scene, q)
    if (out/'tiers.npy').exists() and not np.array_equal(original.numpy(), np.load(out/'tiers.npy')):
        raise ValueError('恢复评估时档位发生变化')
    np.save(out/'tiers.npy', original.numpy().astype(np.uint8))
    rows = evaluate(model, attr, scene, q, cap, specs, config, objective, measure, out)
    point = point_report(rows, ref)
    if stats is not None and point['uses'] != stats['uses']:
        raise ValueError('求解成本与实际编码不符')
    point.update(allocation=stats, cap=cap)
    write(out/'summary.json', point)
    print('measured', scene.name, out.name, point['uses'], 'source', round(point['source_psnr'], 4),
          'photo', round(point['photo_psnr'], 4), 'D', round(point['distortion'], 7), flush=True)
    return point


@torch.no_grad()
def validate(args, index, scenes, model, attr, config, objective, net):
    net.eval()
    result = {}
    for scene, data in scenes.values():
        ref = reference(scene)
        folder = args.out/'validation'/scene.name
        specs = specs_for(scene, 'validation', config, 3)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        base = assess(folder/'q2', model, attr, scene, 2*data.valid.long(), specs, config,
                      objective, measure, ref, ref)
        if base['uses'] != ref:
            raise RuntimeError('全 q2 基准不一致')
        _, q, stats, _ = allocate(net, data, ref, .8, args.batch)
        point = assess(folder/f'b80_{index:03d}', model, attr, scene, q, specs, config, objective,
                       measure, stats['cap'], ref, stats)
        result[scene.name] = dict(relative=point['distortion']/base['distortion'], q2=base, b80=point)
        del measure
    score = sum(t['relative'] for t in result.values())/len(result)
    write(args.out/'validation'/f'{index:03d}.json', dict(score=score, results=result))
    return score


def train(args, model, attr, records, config, objective, net, identity):
    plan = dict(version=VERSION, identity=identity, phases={'survey': 8, 'joint': 20, 'context': 20},
                scenes=list(TRAIN), heldout=SCENES[2], views=args.views, probe_views=args.probe_views,
                seed=args.seed, batch=args.batch, lr=args.lr, snr_db=10., trials=3, width=256,
                decode_batch=getattr(args, 'decode_batch', 192), coupling='morton_anchor_v2',
                assist=getattr(args, 'assist', False),
                probe_draws=2, groups_per_round=len(PROBES), replay_limit=REPLAY_LIMIT,
                replay_batch=REPLAY_BATCH, replay_coefficient=.25,
                selection='mean of validation B80 D / uniform q2 D across both scenes',
                ply={s: r['ply_sha256'] for s, r in records.items()},
                schedule=[list(schedule(i, args.seed)[:3])+[list(schedule(i, args.seed)[3])] for i in range(48)])
    start(args, plan)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.0001)
    latest = args.out/'latest.pt'
    done, updates, best, selected, replay, pending = 0, 0, float('inf'), 0, [], False
    if latest.exists():
        state = load(latest)
        if state['plan'] != plan:
            raise ValueError('存档训练计划发生变化')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        done, updates = state['done'], state['updates']
        best, selected, replay = state['best'], state['selected'], state['replay']
        pending = state['pending_validation']
        del state
    scenes = {}
    for scene in sources(args.manifest, args.root, records):
        scenes[scene.name] = (scene, prepare_sender(scene, attr, config.attribute_batch))
        print('prepared', scene.name, len(scene.raw), 'ref', reference(scene), flush=True)
    while done < len(plan['schedule']) or pending:
        if not pending:
            scene, data = scenes[plan['schedule'][done][0]]
            updates = fit_round(args, done, scene, data, model, attr, config, objective, net, opt, replay, updates)
            done += 1
            pending = done in (8, 28, 48)
        state = dict(plan=plan, done=done, updates=updates, model=net.state_dict())
        if pending:
            save(args.out/f'round_{done:03d}.pt', state)
            save(latest, dict(**state, replay=replay, optimizer=opt.state_dict(), best=best,
                              selected=selected, pending_validation=True))
            score = validate(args, done, scenes, model, attr, config, objective, net)
            if score < best:
                best, selected = score, done
                save(args.out/'selected.pt', state)
            print('validation', done, 'score', score, 'selected', selected, flush=True)
            pending = False
        save(latest, dict(**state, replay=replay, optimizer=opt.state_dict(), best=best,
                          selected=selected, pending_validation=False))
        write(args.out/'progress.json', dict(done=done, updates=updates, selected=selected))
    write(args.out/'complete.json', dict(done=done, updates=updates, best=best, selected=selected))


@torch.no_grad()
def report(args, model, attr, records, config, objective, net, identity):
    check = load(args.policy)
    if (check['plan']['version'] != VERSION or check['plan']['identity'] != identity
            or check['plan']['scenes'] != list(TRAIN)
            or read(args.policy.parent/'complete.json')['selected'] != check['done']):
        raise ValueError('独立测试要求已经按验证结果选定的共享权重')
    net.load_state_dict(check['model'])
    net.eval()
    baseline = args.reference/args.phase
    old = read(baseline/'plan.json')
    if (old['split'] != 'test' or any(old[k] != identity[k] for k in
            ('endpoint', 'coordinate_sha256', 'snapshot_sha256', 'gain_sha256', 'cost', 'objective'))
            or any(r['ply_sha256'] != old['ply_sha256'][s] for s, r in records.items())):
        raise ValueError('对照的场景、端点或成本不匹配')
    start(args, dict(version=VERSION, identity=identity, policy=digest(args.policy), selected=check['done'],
                     reference=digest(baseline/'complete.json'), scenes=list(records), phase=args.phase))
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        ref, folder = reference(scene), args.out/scene.name
        data = prepare_sender(scene, attr, config.attribute_batch)
        specs = specs_for(scene, 'test', config, 3)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
        points = results[scene.name] = {}
        for k in (2, 3):
            q = data.valid.long()*k
            cost = sum(AllocationUses(scene, original_order(scene, q), 3).fields.values())
            points[f'q{k}'] = assess(folder/f'q{k}', model, attr, scene, q, specs, config,
                                     objective, measure, cost, ref)
        if points['q2']['uses'] != ref:
            raise ValueError('全 q2 的复信道使用次数错误')
        for percent in (80, 70, 90):
            key = f'b{percent}'
            cap = ref*percent//100
            prior = baseline/scene.name/key/'frozen'/'tiers.npy'
            frozen = checked_tiers(np.load(prior, allow_pickle=False), len(scene.raw), 3)
            archived = read(baseline/'complete.json')['results'][scene.name][key]['frozen']
            if tier_hash(frozen) != archived['tier_sha256']:
                raise ValueError('历史基线名单不匹配')
            base = blocks(frozen[scene.order])
            t = time.monotonic()
            first, q, stats, _ = allocate(net, data, ref, percent/100, args.batch)
            stats['seconds'] = time.monotonic()-t
            paired = points[key] = {}
            for name, layout, info in (('value', q, stats), ('first', first, stats['first']), ('frozen', base, None)):
                paired[name] = assess(folder/key/name, model, attr, scene, layout, specs, config, objective,
                                      measure, cap, ref, info)
            paired['value_minus_frozen'] = {k: paired['value'][k]-paired['frozen'][k] for k in
                                           ('source_psnr', 'photo_psnr', 'uses', 'distortion')}
            write(args.out/'progress.json', dict(results=results))
        del data, measure
    write(args.out/'complete.json', dict(results=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base_args(p)
    for key in ('attribute', 'snapshot', 'center-run', 'gain-checkpoint'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--batch', type=int, default=20)
    p.add_argument('--views', type=int, default=32)
    p.add_argument('--probe-views', type=int, default=8)
    p.add_argument('--decode-batch', type=int, default=192,
                   help='接收端与全保留渲染估计的块批量，信道噪声维持原始分批')
    p.add_argument('--assist', action='store_true', help='发布可由第二张卡并行处理的换档任务')
    p.add_argument('--reference', type=Path)
    p.add_argument('--policy', type=Path)
    p.add_argument('--memory-fraction', type=float, default=.55)
    p.add_argument('--lr', type=float, default=.00015)
    p.add_argument('--seed', type=int, default=17291)
    p.add_argument('--resume', action='store_true')
    p.add_argument('phase', choices=('check', 'fit', 'assist', 'test', 'transfer'))
    args = p.parse_args()
    if not (args.views >= 4 and 0 < args.probe_views <= args.views and args.batch > 0 and args.decode_batch > 0):
        p.error('视角或块批量无效')
    if args.phase in ('test', 'transfer') and (not args.policy or not args.reference):
        p.error('测试需要指定选中模型和基线布局')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    net = ValueAllocator().to(args.device)
    model, attr, records, config, objective, identity = codec(
        args, SCENES[2:] if args.phase == 'transfer' else TRAIN)
    print('ready', identity['endpoint']['codec_id'][:10], sum(p.numel() for p in net.parameters()), flush=True)
    if args.phase == 'check':
        smoke(args, model, attr, records, config, objective, net)
    elif args.phase == 'fit':
        train(args, model, attr, records, config, objective, net, identity)
    elif args.phase == 'assist':
        assist(args, model, attr, records, config, identity, VERSION)
    else:
        report(args, model, attr, records, config, objective, net, identity)


if __name__ == '__main__':
    main()
