"""在同一份坐标 JSCC 收包上追踪单点噪声传播，逐层重排属性试次并配对渲染。"""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .allocation import scene_fingerprint
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for, start
from .context_keep_experiment import photo
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive
from .data import Geometry
from .displacement_evaluation import restore_context
from .displacement_experiment import base_args
from .online_geometry_scene import receiver_batches, sources
from .online_geometry_training import digest, load, read, render, write
from .spatial_error_correlation import NAMES, METRICS, measure, regroup, validation_layout
from .spatial_exchange_attribution import attribute_batch, contribution
from .spatial_noise_paths import HOPS, Receiver, hop_masks, pack, perturbation_stats, raw, select_queries, trial_order
from .value_experiment import codec


def trace_batch(attr, geom, power, q, xyz, scales, live, observed, clean, dc, random, mixed,
                orders, rows, samples, masks, stats):
    n = len(q)
    trials = len(observed)
    z = torch.cat([pack(z[rows], live) for z in observed])
    r = Receiver(attr, q, xyz, scales, power, trials)
    ref = r.trace(z)
    if rows.start == 0:
        native, _ = attr.receive(z, r.scales, r.q, r.xyz, 10., noise_variance=power*.5)
        torch.testing.assert_close(ref['context'], native)
        identity = torch.arange(trials, device=z.device).repeat_interleave(n)[:, None].expand_as(r.q)
        for cut in r.cuts():
            torch.testing.assert_close(r.replay(ref, cut, identity), ref['semantic'])

    def save(key, f, count):
        if key not in samples:
            samples[key] = torch.empty(count, len(clean), f.size(-1), device='cpu', dtype=f.dtype)
        samples[key][:, rows].copy_(raw(attr, geom, f, live, count))

    save('natural', ref['semantic'], trials)
    for i, order in enumerate(orders):
        perm = trial_order(live, order[:, rows])
        for cut in r.cuts():
            save((cut, i), r.replay(ref, cut, perm), trials)

    single = Receiver(attr, q, xyz, scales, power, 1)
    mass = single.attention_mass(pack(clean[rows], live))
    picks = select_queries(q, single.graph, mass, pack(dc[rows], live),
                           pack(random[rows], live).squeeze(-1), mixed=mixed)
    # 两对独立试次，样本 0 只借用 2 中被选点的噪声，1 同理借用 3。保持批量相同。
    pair = Receiver(attr, q, xyz, scales, power, 2)
    base = pair.trace(z[:2*n])
    save('base', base['semantic'], 2)
    for name, pick in picks.items():
        if name not in masks:
            masks[name] = torch.empty(len(clean), dtype=torch.bool, device='cpu')
            stats[name] = {}
        masks[name][rows].copy_(pick[live])
        selected = pick.repeat(2, 1)
        alt = pair.trace(torch.where(selected[..., None], z[2*n:], base['observed']))
        hops = hop_masks(pair.graph, pair.q > 0, selected)
        for key, value in perturbation_stats(base, alt, pair, hops, geom).items():
            stats[name][key] = value + stats[name].get(key, 0)
        save(name, alt['semantic'], 2)
    return r.cuts()


def collect(model, attr, scene, q, config, args, specs, meta):
    tx = Transmission(attr, scene, q, config.attribute_batch, args.batch)
    first, rx = receive(model, attr, scene, tx, specs[0].draw, meta['fields'])
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    observed = [first.received] + [tx.draw(attr, s.draw).received for s in specs[1:]]
    labels = torch.arange(4)[:, None, None].expand(-1, len(tx.ids), 1)
    seed = specs[0].draw
    orders = [regroup(labels, first.counts, 'point', seed + 2*i + 1).squeeze(-1).to(args.device)
              for i in range(2)]
    random = torch.rand(len(tx.ids), 1, generator=torch.Generator().manual_seed(seed)).to(args.device)
    dc = scene.raw[tx.ids.cpu(), 11:14].to(args.device)
    samples, masks, stats = {}, {}, {}
    for rows, _, live, z, scales, qb, xyz in receiver_batches(first, rx, args.chunk, rx.unit):
        if z.size(-1) != first.received.size(-1):
            raise ValueError('同批受检块缺少最高档位')
        if args.attribution:
            cuts = attribute_batch(attr, geom, float(rx.power), qb, xyz, scales, live, observed,
                                   orders, rows, samples)
        else:
            cuts = trace_batch(attr, geom, float(rx.power), qb, xyz, scales, live, observed,
                               tx.clean.received, dc, random, meta['layout'] == 'q2_mixed',
                               orders, rows, samples, masks, stats)
    if any(not torch.equal(v[..., :3], samples['natural'][:1, :, :3].expand_as(v[..., :3]))
           for v in samples.values()):
        raise ValueError('高斯坐标或行顺序改变')
    return cuts, samples, masks, stats, float(rx.power)


def summarize_paths(stats):
    paths = {}
    for name, values in stats.items():
        paths[name] = {}
        for key, value in values.items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(f'{name} {key} 传播量异常')
            groups = (*HOPS, 'to_q1', 'to_q2')[:value.size(1)]
            totals = value.sum(0).tolist()
            total = sum(v[0] for v in totals[:4])
            if key == 'observed' and any(v[0] for v in totals[1:]):
                raise ValueError('输入噪声扰动超出指定点')
            paths[name][key] = {g: dict(energy=e, share=e/total if total else None,
                                        eligible=int(n), changed=int(k))
                                for g, (e, n, k) in zip(groups, totals)}
    return paths


def image_response(samples, masks, views, scene, device):
    """分别替换被扰动点和其余点的最终属性。三个 MSE 各自相对原收包渲染，保留合成干涉。"""
    result = {}
    base = samples['base'].to(device)
    for name, mask in masks.items():
        pick = mask.to(device)[None, :, None]
        alt = samples[name].to(device)
        changed = (alt, torch.where(pick, alt, base), torch.where(pick, base, alt))
        rows = []
        for cam, _, _ in views:
            def draw(data):
                return render(data, cam, scene.degree, scene.record['white_background'])
            values = []
            for t, raw_base in enumerate(base):
                ref = draw(raw_base)
                values.append(torch.stack([(draw(x[t])-ref).square().mean() for x in changed]))
            rows.append(torch.stack(values))
        scores = torch.stack(rows)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('单点扰动渲染数值异常')
        result[name] = dict(points=int(mask.sum()), mse=dict(zip(('all', 'self', 'peers'),
                            scores.mean((0, 1)).tolist())), per_view=scores.tolist())
        del changed, alt
    return result


def render_cuts(samples, cuts, views, scene, device, archive):
    scores, averages, change = {}, {}, {}
    for key in ('natural', *cuts):
        keys = [key] if key == 'natural' else [(key, i) for i in range(2)]
        scores[key] = [measure(samples.pop(k).to(device), views, scene) for k in keys]
        averages[key] = {m: mean(v[m] for rep in scores[key] for v in rep) for m in METRICS}
        if key != 'natural':
            delta = {m: averages[key][m]-averages['natural'][m] for m in METRICS}
            delta['improved_source_views'] = sum(mean(rep[i]['source_mse'] for rep in scores[key])
                                                 < v['source_mse'] for i, v in enumerate(scores['natural'][0]))
            change[key] = delta
            print(scene.name, key, round(delta['source_psnr'], 5), round(delta['photo_psnr'], 5), flush=True)
    pairs = [('natural', 'natural'), ('semantic', 'point')] if 'semantic' in cuts else [
        ('natural', 'natural'), ('path_000', 'wire'), ('path_111', 'q1_exchange1')]
    comparison = {k: {m: averages[k][m]-archive['means'][arm][m] for m in METRICS} for k, arm in pairs}
    result = dict(scores=scores, means=averages, change=change, replay_minus_archive=comparison)
    if 'path_000' in cuts:
        result['contributions'] = {m: contribution({k: averages[k][m] for k in cuts}) for m in METRICS}
    return result


@torch.no_grad()
def run(args):
    if not (0 < args.memory_fraction <= 1 and args.chunk > 0 and args.batch > 0):
        raise ValueError('显存比例和批量必须有效')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.phase = 'check'
    model, _, records, config, _, geometry = codec(args, SCENES[:2])
    base = load(args.spatial/'layer_01.pt')['plan']
    record = base['scene_records'][args.scene]
    entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == args.scene)
    if args.scene == 'bonsai':
        records[args.scene] = dict(record, ply_sha256=digest(args.root/entry['ply']))
    records = {args.scene: records[args.scene]}
    scene, = sources(args.manifest, args.root, records)
    if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != record['fingerprint']:
        raise ValueError('点云与信道训练存档不一致')
    specs = specs_for(scene, 'validation', config, 4, scenes=(*SCENES, 'bonsai'))
    old = read(args.archive/'plan.json')
    if args.attribution:
        old['checkpoints'] = {'spatial': old['spatial']}
        if old['version'] != 'spatial_noise_paths_v1':
            raise ValueError('归因检查需要上一轮逐层重排记录')
    shared = dict(scene=args.scene, geometry=geometry, batch=args.batch, snr_db=10., split='validation',
                  views=list(specs[0].views), geometry_draw=specs[0].draw,
                  attribute_draws=[s.draw for s in specs], repeats=2, layout_seed=base['settings']['seed']+700001)
    hashes = [digest(args.spatial/f'layer_{t:02d}.pt') for t in (1, 2)]
    if any(old[k] != v for k, v in shared.items()) or hashes != old['checkpoints']['spatial']:
        raise ValueError('与上次重排实验的模型、收包或视角设置不同')
    plan = dict(**shared, version='spatial_noise_paths_v1', spatial=hashes, chunk=args.chunk,
                cost=old['cost'], scope=old['scope'], pairs=[[0, 2], [1, 3]],
                paths='sum of per-point mean squared changes, disjoint first four hops, two paired trials',
                image_response='view x pair x (all, self, peers), MSE relative to the unmodified observation',
                change='one receiver cut per replay, minus natural')
    if args.attribution:
        plan.update(version='spatial_exchange_attribution_v1', spatial=hashes,
                    paths='q1 exchange 1, matched donor trials for skip, feature and modulation, in that order',
                    change='000 matches wire, 111 matches q1_exchange1, keys and values switch independently',
                    split='mean marginal change over all switch orders within each decomposition')
        del plan['pairs'], plan['image_response']
    start(args, plan)
    lookup, ref = scene.views(selected=specs[0].views)
    views = [(lookup[k], ref.get(lookup[k], args.device), photo(lookup[k], args.device)) for k in specs[0].views]
    results = {}
    for tier in (1, 2):
        attr = restore_context(load(args.spatial/f'layer_{tier:02d}.pt'), records, args.device, through=tier)
        for mixed in (False, True):
            layout = f'q{tier}' + ('_mixed' if mixed else '')
            q = validation_layout(scene, tier, mixed, base['settings']['seed'],
                                  blocks_per_batch=record['blocks_per_batch'])
            fields = AllocationUses(scene, q, 3).fields
            meta = dict(layout=layout, tier_sha256=tier_hash(q), counts=torch.bincount(q, minlength=4).tolist(),
                        fields=fields, uses=sum(fields.values()))
            archive = read(args.archive/(f'{layout}.json' if args.attribution else f'{layout}_spatial.json'))
            if any(archive[k] != v for k, v in meta.items()):
                raise ValueError('受检布局或交付成本与历史记录不一致')
            path = args.out/f'{layout}.json'
            if not path.exists():
                print(scene.name, layout, meta['counts'], flush=True)
                cuts, samples, masks, stats, power = collect(model, attr, scene, q, config, args, specs, meta)
                row = dict(meta, noise_power=power)
                if not args.attribution:
                    paths = summarize_paths(stats)
                    print(scene.name, layout, 'paths', {k: round(v['semantic']['self']['share'], 5)
                                                        for k, v in paths.items()}, flush=True)
                    write(args.out/f'{layout}_paths.json', paths)
                    images = image_response(samples, masks, views, scene, args.device)
                    write(args.out/f'{layout}_images.json', images)
                    row.update(paths=paths, images=images)
                row.update(render_cuts(samples, cuts, views, scene, args.device, archive))
                write(path, row)
                del samples, masks, stats
            else:
                row = read(path)
                if any(row[k] != v for k, v in meta.items()):
                    raise ValueError('续测布局或通信成本不同')
            results[layout] = {k: row[k] for k in ('uses', 'means', 'change', 'replay_minus_archive')}
            if args.attribution:
                results[layout]['contributions'] = row['contributions']
                print(scene.name, layout, row['contributions']['source_psnr'], flush=True)
            write(args.out/'progress.json', results)
        del attr
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'spatial', 'archive'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--chunk', type=int, default=16)
    parser.add_argument('--memory-fraction', type=float, default=.5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--attribution', action='store_true')
    run(parser.parse_args())
