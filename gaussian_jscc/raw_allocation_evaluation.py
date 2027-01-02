"""在未经剪枝的 PLY 上评估选定的分配器，分开记录删点与完整交付的失真。"""
import gc
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import priority_exchange_experiment as exchange
from .allocation import scene_fingerprint
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_budget import GlobalPolicy
from .context_curve_experiment import specs_for
from .context_keep import blocks, original_order, prepare
from .data import Geometry, morton_order, read_ply
from .displacement_evaluation import reference_views
from .online_geometry_scene import Source, BLOCK
from .online_geometry_training import digest, load, read, write
from .priority_large import ORDER
from .priority_reallocation_experiment import anchor_for_cap
from .stable_raster import stable_rasterization


def configure(parser):
    exchange.configure(parser)
    parser.add_argument('--allocation-run', type=Path, required=True)
    parser.add_argument('--digital-run', type=Path, required=True)
    parser.set_defaults(four_scenes=True)


def budgets(archived, ref):
    """相同实发上限优先，其次重放训练覆盖的五档和全 q2。"""
    for pct in (80, 60, 100):
        cap = archived[f'b{pct}']['second']['uses']
        if not 0 < cap <= ref:
            raise ValueError('剪枝后实发量超出原始点云可测范围')
        yield f'matched_{pct}', cap, 100*cap/ref
    for pct in (60, 70, 80, 90, 100):
        yield f'b{pct}', ref*pct//100, pct
    yield 'q2', ref, None


def restore_selected(folder, net, plan):
    ck = load(folder/'selected.pt')
    completed = read(folder/'complete.json')
    selected = min(completed['history'], key=lambda x: x['score'])
    match = load(folder/f"round_{selected['round']:02d}"/'model.pt')
    if (ck['plan'] != plan or match['plan'] != plan or read(folder/'plan.json') != plan
            or ck['selected'] != completed['selected'] or ck['selected'] != selected['round']
            or digest(folder/f"round_{selected['round']:02d}"/'model.pt') != selected['model']
            or match['state'].keys() != ck['state'].keys()
            or any(not torch.equal(val, ck['state'][key]) for key, val in match['state'].items())):
        raise ValueError('分配器计划、选模轮次或状态不一致')
    net.load_state_dict(ck['state'])
    net.eval().requires_grad_(False)
    return ck['selected']


def raw_source(name, rec, record, root, entry):
    """从原始点云重新计算坐标量程和排序。沿用配对实验的测试视角。"""
    ply = Path(rec['ply'])
    if digest(ply) != rec['source_sha256'] or rec['camera_names'] != record['test_view_names']:
        raise ValueError(f'{name} 原始文件或相机不符')
    raw, degree = read_ply(ply)
    if len(raw) != rec['source_gaussians'] or degree != record['sh_degree'] or degree != 3:
        raise ValueError(f'{name} 原始点数或球谐阶数不符')
    geo = Geometry.fit(raw[:, :3], 16)
    grid = geo.quantize(raw[:, :3]).numpy()
    order = morton_order(grid)
    info = dict(record, source_gaussians=len(raw), ply_sha256=rec['source_sha256'],
                fingerprint=scene_fingerprint(raw))
    return Source(name, raw[order], grid[order], geo, degree, info, root/entry['source'], order)


def benchmark(scene, attr, chunk, full):
    """同一批原始块测试发送端特征提取，保留原始半精度特征和近邻索引。"""
    n = min(full, scene.blocks-1)
    sub = replace(scene, raw=scene.raw[:n*BLOCK], grid=scene.grid[:n*BLOCK], order=scene.order[:n*BLOCK])
    quota = torch.full((n,), BLOCK, dtype=torch.long)
    stats, ref = [], None
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        prepare(replace(sub, raw=sub.raw[:BLOCK]), attr, quota[:1], 1)
        for size in dict.fromkeys((chunk, max(chunk, n//4), n)):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            now = time.monotonic()
            try:
                data = prepare(sub, attr, quota, size)
            except torch.cuda.OutOfMemoryError:
                if ref is None:
                    raise
                stats.append(dict(batch=size, error='CUDA OOM'))
                continue
            torch.cuda.synchronize()
            elapsed = time.monotonic()-now
            if ref is None:
                ref = data
            same = all(torch.equal(getattr(ref, field), getattr(data, field))
                       for field in ('points', 'ids', 'edges', 'valid'))
            stats.append(dict(batch=size, blocks=n, seconds=elapsed, equal=same,
                              peak_mib=torch.cuda.max_memory_allocated()//2**20))
            del data
    return min((v for v in stats if v.get('equal')), key=lambda v: v['seconds'])['batch'], stats


def policy_for(scene, bundle, batch):
    _, attr, _, _, old, frozen, _ = bundle
    valid = blocks(torch.ones(len(scene.raw), dtype=torch.bool))
    data = prepare(scene, attr, valid.sum(1), batch)
    policy = GlobalPolicy(frozen, data, old['batch'])
    ref = sum(AllocationUses(scene, original_order(scene, 2*valid.long()), 3).fields.values())
    return policy, ref


def allocate(policy, bundle, prior, net, cap, percent, args):
    if percent is None:
        return policy.data.valid.long()*2, cap
    old, residual = bundle[4], bundle[6]
    base, bids = anchor_for_cap(policy, old, cap, residual, args.device)
    layouts = exchange.decisions(net, prior, policy.data, base, bids, cap, old['gaps'],
                                 percent, 10., args.policy_blocks)[0]
    return layouts['second']


def record_point(args, scene, folder, key, bundle, specs, measure, prior, net, policy, cap, ref, pct,
                 *, layout=None):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    q, uses = allocate(policy, bundle, prior, net, cap, pct, args) if layout is None else layout
    rank_time = time.monotonic()-started
    folder.mkdir(parents=True, exist_ok=True)
    mask = q.flatten()[:len(scene.raw)] > 0
    kept = int(mask.sum())
    print(scene.name, key, 'keep', kept, 'of', len(scene.raw), 'uses', uses, 'cap', cap,
          'allocation sec', round(rank_time, 2), flush=True)
    if pct is not None:
        keep_path = folder/'kept.json'
        if keep_path.is_file():
            kept_row = read(keep_path)
            if kept_row['tier_sha256'] != tier_hash(original_order(scene, q)):
                raise ValueError('删点名单与上次不符')
        else:
            kept_row = dict(tier_sha256=tier_hash(original_order(scene, q)),
                            metrics=measure(scene.raw[mask].to(args.device)))
            write(keep_path, kept_row)
        print(scene.name, key, 'retained photo', kept_row['metrics']['photo_psnr'], flush=True)
    trace = []
    row = exchange.with_memory_retry(
        lambda size, host: exchange.measured(scene, bundle, specs, measure, q, uses, cap, ref,
                                              folder, size, host),
        args.blocks, bundle[2].attribute_batch, trace=trace, geometry=bundle[0])
    if pct is not None:
        row.update(kept_source_psnr=kept_row['metrics']['source_psnr'],
                   kept_photo_psnr=kept_row['metrics']['photo_psnr'])
    execution = dict(steps=trace, policy_blocks=args.policy_blocks, rank_seconds=rank_time,
                     peak_mib=torch.cuda.max_memory_allocated()//2**20, seconds=time.monotonic()-started)
    write(folder/'execution.json', execution)
    print(scene.name, key, 'source', round(row['source_psnr'], 4), 'photo', round(row['photo_psnr'], 4),
          'seconds', round(execution['seconds'], 2), 'peak MiB', execution['peak_mib'], flush=True)
    return row

def pack(row, n, percent):
    if (sum(row['tiers']) != n or not 0 < row['uses'] <= row['cap']
            or row['uses'] != sum(row[k] for k in ('geometry', 'gain', 'attributes'))):
        raise ValueError('点数、预算或分项开销不匹配')
    return dict(row, original_gaussians=n, kept=n-row['tiers'][0],
                cbr_accounted=row['uses']/(59*n), requested_cap_cbr=row['cap']/(59*n),
                policy_percent=percent, below_training_range=percent is not None and percent < 60)


def evaluate_scene(args, name, record, plan, bundle, prior, net, archive, raw):
    folder = args.out/name
    folder.mkdir(parents=True, exist_ok=True)
    table = folder/'results.json'
    result = read(table) if table.exists() else {}
    n = raw['source_gaussians']
    # DrJohnson 在两个入口中使用同一份未剪枝 PLY。仅复用相同权重、视角及噪声下的完整结果。
    if raw['source_sha256'] == plan['ply'][name]:
        for key in ['q2']+[f'b{x}' for x in plan['budgets']]:
            path = args.allocation_run/'test'/name/key
            if key != 'q2':
                path = path/'second'
            row = read(path/'summary.json')
            for i in range(plan['trials']):
                trial = read(path/f'{i}.json')
                if (trial['tier_sha256'] != row['tier_sha256'] or trial['snr_db'] != 10.
                        or trial['draw'] != 1200000000+ORDER.index(name)*1000000+8192*i
                        or [v['name'] for v in trial['received']['views']] != raw['camera_names']):
                    raise ValueError('复用评估的相机、档位或试次不一致')
            result[key] = dict(pack(row, n, None if key == 'q2' else int(key[1:])), reused=str(path))
        write(table, result)
        print(name, 'reused identical input and draws', flush=True)
        return result

    scene = raw_source(name, raw, record, args.root, plan['entries'][name])
    print(name, 'raw', n, 'fingerprint', scene.record['fingerprint'], flush=True)
    model, attr, config, objective = bundle[:4]
    specs = specs_for(scene, 'test', config, plan['trials'], scenes=ORDER)
    batch, profiles = benchmark(scene, attr, config.attribute_batch, args.blocks)
    print(name, 'profile', profiles, 'selected', batch, flush=True)
    policy, ref = policy_for(scene, bundle, batch)
    write(folder/'scene.json', dict(count=n, source=raw['ply'], fingerprint=scene.record['fingerprint'],
                                    source_sha256=raw['source_sha256'], views=list(specs[0].views),
                                    profiles=profiles, prepare_blocks=batch, q2_uses=ref))
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
    for key, cap, pct in budgets(archive, ref):
        if key in result:
            if result[key]['cap'] != cap:
                raise ValueError('断点预算变化')
            continue
        row = record_point(args, scene, folder/key, key, bundle, specs, measure, prior, net, policy, cap, ref, pct)
        result[key] = pack(row, n, pct)
        write(table, result)
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    print('GPU', torch.cuda.get_device_name(), 'free/total MiB', free//2**20, total//2**20,
          'blocks', args.blocks, 'policy', args.policy_blocks, 'detail nodes', args.detail_nodes, flush=True)
    out = args.out
    args.out = out/'model'
    plan, records, bundle, prior, net = exchange.setup(args)
    args.out = out
    selected = restore_selected(args.allocation_run, net, plan)
    names = plan['train']+plan['heldout']
    raw = {name: read(args.digital_run/'results'/name/'input.json') for name in names}
    manifest = dict(version='raw_g2_exchange_inference_v1', allocation_run=str(args.allocation_run),
                    selected=selected, checkpoint=digest(args.allocation_run/'selected.pt'),
                    input_sha256={k: v['source_sha256'] for k, v in raw.items()},
                    original_gaussians={k: v['source_gaussians'] for k, v in raw.items()},
                    snr_db=10., trials=plan['trials'], noise_batch=plan['noise_batch'],
                    cost=plan['cost'], cbr_accounted='uses / (59 * original_gaussians)',
                    matched='actual accounted uses of pruned second pass', split='test')
    if (out/'plan.json').exists() and read(out/'plan.json') != manifest:
        raise ValueError('检查点、计费或输入点云变化')
    write(out/'plan.json', manifest)
    print('verified frozen allocator round', selected, 'model', manifest['checkpoint'], flush=True)
    report = {}
    for name in names:
        archive = read(args.allocation_run/'test'/name/'results.json')
        report[name] = evaluate_scene(args, name, records[name], plan, bundle, prior, net, archive, raw[name])
        gc.collect()
        torch.cuda.empty_cache()
    write(out/'complete.json', report)


if __name__ == '__main__':
    options = exchange.large.arguments(configure=configure)
    with stable_rasterization():
        run(options)
