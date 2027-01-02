"""冻结双分支 G2 和三档后训方向，训练跨档资源分配器。"""
import gc
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import priority_large_experiment as large
from .budgeted_allocation_evaluation import tier_hash
from .context_curve_experiment import make_policy, point_report, specs_for, start
from .context_keep import blocks as pad_blocks, original_order
from .displacement_evaluation import reference_views
from .mask_checks import check_mask_backend
from .online_geometry_training import digest, load, read, write
from .priority_cache import SenderCache, resident_limit
from .priority_exchange import ExchangePolicy, SeparatedExchange, decisions
from .priority_exchange_fit import PAIR_BATCH, compact, update
from .priority_exchange_replay import Replay, inspect_archive
from .priority_exchange_render import render_proposals
from .priority_interventions import collect
from .priority_large import HELDOUT, ORDER, PERCENTS, TRAINING
from .priority_portfolios import candidates
from .priority_protected import endpoint
from .priority_reallocation import supervision
from .priority_reallocation_experiment import anchor
from .priority_reallocation_fit import changes, compare
from .priority_second_pass import two_passes
from .stable_raster import stable_rasterization
from .value_experiment import save


def configure(parser):
    parser.add_argument('--protected-run', type=Path, required=True)
    parser.add_argument('--prior-run', type=Path, required=True)
    parser.add_argument('--four-scenes', action='store_true',
                        help='仅训练 Truck、Playroom、Bonsai，选模后额外测试 DrJohnson')
    parser.add_argument('--blocks', type=int, default=192, help='整场收发的执行分片，噪声仍按原始批次抽取')
    parser.add_argument('--policy-blocks', type=int, help='单独保持分档评分的执行批量，默认跟随收发分片')
    parser.add_argument('--detail-nodes', type=int, default=512, help='坐标接收端单批处理的位移节点数')
    parser.add_argument('--replay-archive', type=Path,
                        help='启用独立的跨档预算控制，用相同协议的历史训练干预初始化各预算')
    parser.set_defaults(memory_fraction=1.)


def scope(four_scenes):
    if four_scenes:
        return ('truck', 'playroom', 'bonsai'), ('drjohnson',)
    return TRAINING, HELDOUT


def select_schedule(schedule, train):
    """保留原场景的预算、视角与噪声编号，避免缩减场景后重新抽样。"""
    rounds = [[row for row in tasks if row['name'] in train] for tasks in schedule]
    if (not train or not set(train).issubset(TRAINING)
            or any(tuple(row['name'] for row in tasks) != tuple(train) for tasks in rounds)
            or any(sorted(tasks[i]['percent'] for tasks in rounds) != sorted(PERCENTS)
                   for i in range(len(train)))):
        raise ValueError('训练场景或预算轮换不完整')
    return rounds


def setup(args):
    if args.policy_blocks is None:
        args.policy_blocks = args.blocks
    if args.policy_blocks < 1:
        raise ValueError('分档评分批量必须为正')
    if args.detail_nodes <= 0 or args.detail_nodes % 32:
        raise ValueError('位移解码分片必须是 32 个节点的正整数倍')
    train, heldout = scope(args.four_scenes)
    active = train+heldout
    legacy, records, bundle, prior, protected = endpoint(args, active=active)
    bundle[0].detail_nodes = args.detail_nodes
    if args.blocks < bundle[2].attribute_batch or args.blocks % bundle[2].attribute_batch:
        raise ValueError('运行分片必须是原始噪声批次的正整数倍')
    plan = dict(version='priority_cross_increment_g2_v1', schedule=select_schedule(legacy['schedule'], train),
                geometry=legacy['identity'], protection=protected, ply={k: legacy['ply'][k] for k in active},
                entries={k: v for k, v in legacy['entries'].items() if k in active},
                snr_db=10., radius=legacy['radius'], passes=2,
                seed=legacy['seed'], train=list(train), heldout=list(heldout),
                budgets=sorted(PERCENTS), trials=legacy['trials'], epochs=legacy['epochs'],
                lr=legacy['lr'], noise_batch=bundle[2].attribute_batch, pair_batch=PAIR_BATCH,
                exchange='paired by original Gaussian, subtree first leaf and per-block gain',
                selection='mean validation distortion ratio over all training scenes and budgets',
                objective=legacy['identity']['objective'], cost=legacy['identity']['cost'])
    cls = ExchangePolicy
    if args.replay_archive:
        if args.replay_archive.resolve() == args.out.resolve():
            raise ValueError('训练输出不得覆盖历史记录')
        # 旧版每轮三个场景各五遍，新版每轮三个场景各五个预算一遍。
        if plan['epochs'] != len(plan['budgets']):
            raise ValueError('旧计划每轮遍数与预算数量不一致')
        replay = inspect_archive(args.replay_archive, plan)
        plan.update(version='priority_cross_increment_g2_v2', replay=replay, epochs=1,
                    exchange='independent cost-neutral keep and upgrade prices, centered local ranking',
                    refresh='replay first zero-correction round, refresh one budget per scene in rounds 2-5')
        cls = SeparatedExchange
    start(args, plan)
    write(args.out/'manifest.json', dict(scenes=list(plan['entries'].values())))
    torch.manual_seed(plan['seed'])
    net = cls(len(prior.center), plan['radius']).to(args.device)
    return plan, records, bundle, prior, net


def with_memory_retry(fn, blocks, minimum, *, host=False, trace=None, geometry=None):
    """显存不足先移出缓存，之后只降低执行分片。保留噪声批次和所有监督样本。"""
    nodes = original = geometry.detail_nodes if geometry is not None else None
    while True:
        attempt = dict(blocks=blocks, host=host)
        if geometry is not None:
            attempt['detail_nodes'] = geometry.detail_nodes = nodes
        if trace is not None:
            trace.append(attempt)
        try:
            return fn(blocks, host)
        except torch.cuda.OutOfMemoryError as exc:
            attempt['error'] = 'CUDA OOM'
            attempt['message'] = str(exc)
            print('CUDA OOM at blocks', blocks, 'host cache', host, str(exc), flush=True)
            if host and blocks == minimum:
                raise
        finally:
            if geometry is not None:
                geometry.detail_nodes = original
        gc.collect()
        torch.cuda.empty_cache()
        if host:
            blocks = max(minimum, blocks//(2*minimum)*minimum)
            if nodes is not None and nodes > 512:
                nodes = max(512, nodes//64*32)
        host = True
        print('host cache, retry blocks', blocks, 'detail nodes', nodes, flush=True)


def training_sample(args, plan, bundle, prior, net, scene, task, folder, parent):
    folder.mkdir(parents=True, exist_ok=True)
    check = dict(task=task, parent=parent, ply=plan['ply'][scene.name], protection=plan['protection'])
    if (folder/'samples.pt').is_file():
        row = load(folder/'samples.pt')
        if row['check'] != check:
            raise ValueError('已有监督与本轮父模型或训练条件不符')
        return row['sample']
    model, attr, config, objective, old, frozen, residual = bundle
    policy, ref, _ = make_policy(scene, attr, frozen, config, old)
    percent = task['percent']
    cap = ref*percent//100
    base, bids = anchor(policy, old, ref, residual, args.device, percent=percent)
    valid = policy.data.valid
    layouts, features, old_price, current = decisions(net, prior, policy.data, base, bids, cap,
                                                       old['gaps'], percent, plan['snr_db'], args.policy_blocks)
    first, first_cost = layouts['first']
    q, uses = layouts['second']
    large.ledger(scene, first, first_cost, cap)
    fields = large.ledger(scene, q, uses, cap)
    meta = dict(**check, ref=ref, cap=cap, uses=uses, fields=fields,
                first=tier_hash(first), second=tier_hash(q), movement=changes(first, q, valid),
                tiers=torch.bincount(q[valid], minlength=4).tolist(),
                mean_price_change=((current-old_price)[valid].mean(0)).tolist())
    marker = folder/'layout.json'
    if marker.is_file() and read(marker) != meta:
        raise ValueError('恢复时发现分档或开销已变化')
    write(marker, meta)
    print(scene.name, 'B', percent, 'tiers', meta['tiers'], 'uses', uses, '/', cap, flush=True)

    def same(blocks, host):
        return collect(scene, attr, model, config, objective, q, valid, current, fields, folder,
                       task['seed'], blocks, args.memory_fraction,
                       schedule=(task['panels'], task['first_draw']), offload=host)

    batch_log = dict(same=[], cross=[])
    feedback = with_memory_retry(same, args.blocks, config.attribute_batch, trace=batch_log['same'], geometry=model)
    labels, stats, groups = supervision(q, valid, old_price, feedback, plan['radius'], return_groups=True)
    options = list(candidates(q, valid, policy.data, current, feedback.pop('shadow')))
    del policy
    if len(options) != 5:
        raise ValueError(f'{scene.name} 缺少等额的正反方向或邻域组合，不能据此训练全场偏好')

    def cross(blocks, host):
        limit = 0 if host else max(0, resident_limit(args.memory_fraction)-max(0, len(scene.raw)-700000)*4608)
        return render_proposals(scene, bundle, q, fields, options, feedback, blocks, limit, folder)

    report = with_memory_retry(cross, args.blocks, config.attribute_batch, trace=batch_log['cross'], geometry=model)
    write(folder/'probes.json', report)
    sample = compact(features, valid, labels, groups, options, report, old_price, plan['radius'], scene.name)
    write(folder/'training.json', dict(**stats, rows=len(sample['x']), executed=batch_log))
    save(folder/'samples.pt', dict(check=check, sample=sample))
    return sample


def measured(scene, bundle, specs, measure, q, uses, cap, ref, folder, blocks, host):
    """全场只编码一次，试次使用原评估噪声。每次收包核对真实发包各项。"""
    model, attr, config, objective = bundle[:4]
    folder.mkdir(parents=True, exist_ok=True)
    fields = large.ledger(scene, q, uses, cap)
    original = original_order(scene, q)
    signature = tier_hash(original)
    path = folder/'tiers.npy'
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), original.numpy()):
            raise ValueError('断点档位与当前分配不同')
    else:
        np.save(path, original.numpy().astype(np.uint8))
    cache, rows = None, []
    for i, spec in enumerate(specs):
        path = folder/f'{i}.json'
        if path.is_file():
            row = read(path)
        else:
            if cache is None:
                cache = SenderCache(scene, attr, blocks, config, fields, q, 0 if host else float('inf'))
                direct = cache.append(q, clean=not rows)
                clean = rows[0]['clean'] if rows else measure(direct)
                del direct
            cache.start_draw(spec.draw)
            full = measure(cache.receive(model, 0))
            parts = objective.with_clean(full['source_mse'], full['structure_error'], clean['photo_mse'])
            row = dict(tier_sha256=signature, fields=fields, measured_uses=uses, draw=spec.draw,
                       blocks=blocks, host=host,
                       snr_db=spec.snr, clean=clean, received=full,
                       tiers=torch.bincount(original, minlength=4).tolist(), **parts)
            write(path, row)
        if (row['tier_sha256'] != signature or row['fields'] != fields or row['measured_uses'] != uses
                or row['snr_db'] != spec.snr or spec.snr != 10. or row['draw'] != spec.draw
                or [v['name'] for v in row['received']['views']] != list(spec.views)):
            raise ValueError('实测点的视角、噪声、分档或账本不一致')
        rows.append(row)
    result = dict(point_report(rows, ref), cap=cap)
    write(folder/'summary.json', result)
    return result


def evaluate(args, plan, bundle, prior, net, scene, folder, test):
    _, attr, config, objective, old, frozen, residual = bundle
    split = 'test' if test else 'validation'
    specs = specs_for(scene, split, config, plan['trials'], scenes=ORDER)
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
    policy, ref, _ = make_policy(scene, attr, frozen, config, old)
    result = {}

    def assess(path, layout, cap):
        return with_memory_retry(lambda size, host: measured(scene, bundle, specs, measure, *layout, cap,
                                                           ref, path, size, host),
                                 args.blocks, config.attribute_batch, geometry=bundle[0])

    if test:
        result['q2'] = assess(folder/'q2', (policy.data.valid.long()*2, ref), ref)
    for percent in plan['budgets']:
        key, cap = f'b{percent}', ref*percent//100
        base, bids = anchor(policy, old, ref, residual, args.device, percent=percent)
        path = args.out/'prior'/split/scene.name/key
        # 只复用对应 split 的不变先验。下方逐次核对原名单、相机、噪声和开销。
        if 'replay' in plan and not path.exists():
            old_path = args.replay_archive/'prior'/split/scene.name/key
            if (old_path/'summary.json').is_file():
                shutil.copytree(old_path, path)
        if not (path/'summary.json').is_file():
            q_prior, cost_prior, _ = two_passes(prior, policy.data, base, bids, cap,
                                                old['gaps'], args.device)['second']
            baseline = q_prior, cost_prior
        else:
            prev = read(path/'summary.json')
            tier = torch.from_numpy(np.load(path/'tiers.npy', allow_pickle=False)).long()
            if tier_hash(tier) != prev['tier_sha256'] or prev['cap'] != cap:
                raise ValueError('已存先验名单或预算不匹配')
            baseline = pad_blocks(tier[scene.order]), prev['uses']
        initial = assess(path, baseline, cap)
        layouts = decisions(net, prior, policy.data, base, bids, cap, old['gaps'],
                            percent, plan['snr_db'], args.policy_blocks)[0]
        q, _ = layouts['second']
        after = assess(folder/key/'second', layouts['second'], cap)
        entry = result[key] = dict(prior=initial, second=after, relative=after['distortion']/initial['distortion'],
                                  change=compare(initial, after, path, folder/key/'second'),
                                  movement=changes(baseline[0], q, policy.data.valid),
                                  refreshed=changes(layouts['first'][0], q, policy.data.valid))
        if test:
            first = assess(folder/key/'first', layouts['first'], cap)
            entry.update(first=first, second_minus_first=compare(first, after, folder/key/'first',
                                                                folder/key/'second'))
        write(folder/'results.json', result)
        print(split, scene.name, key, 'uses', after['uses'], 'relative', entry['relative'], flush=True)
    return result


def validation_score(results, train=TRAINING):
    if not train or not set(train).issubset(TRAINING):
        raise ValueError('选模只能使用训练场景的验证视角')
    ratios = [results[name][f'b{percent}']['relative'] for name in train for percent in PERCENTS]
    if not np.isfinite(ratios).all() or min(ratios) <= 0:
        raise ValueError('验证集失真比无效')
    return sum(ratios)/len(ratios)


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    print('GPU', torch.cuda.get_device_name(), 'free MiB', free//2**20, 'blocks', args.blocks,
          'detail nodes', args.detail_nodes, flush=True)
    # 共享卡为已有进程与渲染扩展留出余量。独占卡按本机实际空闲量使用。
    args.memory_fraction = min(args.memory_fraction, (free-1024**3)/total)
    if args.memory_fraction <= 0:
        raise RuntimeError('空闲显存不足以加载收发模型')
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    backend = check_mask_backend(args.device)
    print('mask renderer', backend['architecture'], 'forward error', backend['ordinary_vs_masked_max_abs'],
          'zero-mask gradient', backend['zero_mask_gradient_norm'], 'memory limit MiB',
          int(total*args.memory_fraction)//2**20, flush=True)
    plan, records, bundle, prior, net = setup(args)
    write(args.out/'renderer_check.json', dict(**backend, free_mib=free//2**20, total_mib=total//2**20,
                                               limit_mib=int(total*args.memory_fraction)//2**20,
                                               blocks=args.blocks, policy_blocks=args.policy_blocks,
                                               detail_nodes=args.detail_nodes,
                                               noise_batch=plan['noise_batch']))
    opt = torch.optim.AdamW(net.parameters(), lr=plan['lr'])
    bank = (Replay(args.replay_archive, args.out, plan, len(prior.center), net.radius.device)
            if 'replay' in plan else None)
    parent = plan['protection']['prior']
    best, selected, history = float('inf'), None, []

    def report(folder, test):
        result = {}
        names = [name for name in ORDER if name in records] if test else plan['train']
        for name in names:
            scene = large.fetch(args, records, name, test=name in HELDOUT)
            result[name] = evaluate(args, plan, bundle, prior, net, scene, folder/name, test)
            del scene
        return result

    for i, tasks in enumerate(plan['schedule'], 1):
        folder = args.out/f'round_{i:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'model.pt'
        if path.is_file():
            large.restore(path, plan, parent, net, opt)
        else:
            samples = []
            for task in ([] if bank and i == 1 else tasks):
                start_time = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                scene = large.fetch(args, records, task['name'])
                samples.append(training_sample(args, plan, bundle, prior, net, scene, task,
                                               folder/task['name'], parent))
                stats = dict(scene=scene.name, round=i, requested_blocks=args.blocks, count=len(samples),
                             seconds=time.monotonic()-start_time, peak_mib=torch.cuda.max_memory_allocated()//2**20)
                write(folder/scene.name/'execution.json', stats)
                write(args.out/'progress.json', stats)
                del scene
            if bank:
                samples.clear()
                samples = bank.refresh(i)
                write(folder/'feedback.json', {s['name']: s['feedback'] for s in samples})
                print('replay', i, 'cells', len(samples), 'pairs', sum(len(s['pairs']) for s in samples),
                      'historical', sum(s['feedback']['archived'] for s in samples), flush=True)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            info = update(net, opt, samples, plan['seed']+i, plan['epochs'])
            info.update(seconds=time.monotonic()-started, peak_mib=torch.cuda.max_memory_allocated()//2**20)
            print('fit', i, 'steps', info['steps'], 'seconds', round(info['seconds'], 2),
                  'peak MiB', info['peak_mib'], 'gradients', info['gradients'][-1]['branch'], flush=True)
            del samples
            write(folder/'gradients.json', info)
            save(path, dict(plan=plan, parent=parent, state=net.state_dict(),
                            optimizer=opt.state_dict(), training=info))
        parent = digest(path)
        marker = folder/'validation.json'
        if marker.is_file():
            row = read(marker)
            if row['model'] != parent:
                raise ValueError('验证记录与模型不匹配')
        else:
            results = report(folder/'validation', False)
            row = dict(round=i, score=validation_score(results, plan['train']), model=parent)
            write(marker, row)
        history.append(row)
        if row['score'] < best:
            best, selected = row['score'], i
        write(args.out/'progress.json', dict(selected=selected, history=history))
    state = load(args.out/f'round_{selected:02d}'/'model.pt')
    net.load_state_dict(state['state'])
    save(args.out/'selected.pt', dict(plan=plan, state=state['state'], selected=selected,
                                    input_dim=len(prior.center)))
    results = report(args.out/'test', True)
    write(args.out/'complete.json', dict(selected=selected, history=history, test=results))


if __name__ == '__main__':
    with stable_rasterization():
        run(large.arguments(configure=configure))
