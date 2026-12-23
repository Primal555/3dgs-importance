"""在双分支 q1、q2 上配对检查噪声传播与等功率保护，不更新模型。"""
import argparse
from pathlib import Path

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
from .online_geometry_training import digest, load, read, write
from .progressive_attribute_experiment import _same_q1_inputs
from .spatial_error_correlation import NAMES, validation_layout
from .spatial_noise_path_experiment import image_response, summarize_paths
from .spatial_noise_paths import Receiver, hop_masks, pack, perturbation_stats, raw
from .value_experiment import codec


def attention(attr, tx, first, rx, chunk):
    """复用原传播检查的干净 q1 首轮注意力列和，按实际接收行号返回。"""
    mass = first.received.new_empty(len(first.tiers))
    for rows, _, live, _, scales, qb, xyz in receiver_batches(first, rx, chunk, rx.unit):
        r = Receiver(attr, qb, xyz, scales, float(rx.power), 1)
        mass[rows] = r.attention_mass(pack(tx.clean.received[rows], live))[live]
    return mass


def propagation(attr, tx, first, rx, scene, specs, views, chunk, fixed):
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    device = first.tiers.device
    mass = attention(attr, tx, first, rx, chunk)
    random = torch.rand(len(tx.ids), generator=torch.Generator().manual_seed(specs[0].draw)).to(device)
    scores = dict(random=random, popular=mass, fixed=fixed)
    draws = [first.received] + [tx.draw(attr, s.draw).received for s in specs[1:]]
    samples = {k: torch.empty(2, len(mass), scene.raw.size(-1), device='cpu') for k in ('base', *scores)}
    masks = {k: torch.empty(len(mass), dtype=torch.bool) for k in scores}
    stats = {k: {} for k in scores}
    for rows, _, live, _, scales, q, xyz in receiver_batches(first, rx, chunk, rx.unit):
        r = Receiver(attr, q, xyz, scales, float(rx.power), 2)
        z, donor = torch.cat([pack(v[rows], live) for v in draws]).chunk(2)
        base = r.trace(z)
        if rows.start == 0:
            actual = attr.receive(z, r.scales, r.q, r.xyz, 10., noise_variance=rx.power*.5)[0]
            torch.testing.assert_close(base['context'], actual)
        samples['base'][:, rows].copy_(raw(attr, geom, base['semantic'], live, 2))
        for key, v in scores.items():
            score = pack(v[rows, None], live).squeeze(-1)
            valid = live if key == 'random' else live & (score > 0)
            idx = score.masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
            pick = torch.zeros_like(live).scatter_(1, idx, True) & valid
            masks[key][rows].copy_(pick[live])
            selected = pick.repeat(2, 1)
            alt = r.trace(torch.where(selected[..., None], donor, z))
            samples[key][:, rows].copy_(raw(attr, geom, alt['semantic'], live, 2))
            hops = hop_masks(r.graph, r.q > 0, selected)
            for name, value in perturbation_stats(base, alt, r, hops, geom).items():
                stats[key][name] = stats[key].get(name, 0) + value
    if any(not torch.equal(v[..., :3], samples['base'][..., :3]) for v in samples.values()):
        raise ValueError('替换噪声改变了接收坐标')
    return dict(paths=summarize_paths(stats), images=image_response(samples, masks, views, scene, device),
                common_points=int((masks['fixed'] & masks['popular']).sum()))


@torch.no_grad()
def run(args):
    if not (0 < args.memory_fraction <= 1 and args.chunk > 0 and args.batch > 0):
        raise ValueError('显存比例或批次无效')
    if getattr(args, 'prepare_directions', False) and args.task != 'directional':
        raise ValueError('仅逐点方向功率检查支持单独缓存方向')
    q1_only = args.task in ('spectrum', 'directional')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.phase = 'check'
    model, _, records, config, _, geometry = codec(args, SCENES[:2])
    base = load(args.spatial/'layer_01.pt')['plan']
    record = base['scene_records'][args.scene]
    if args.scene == 'bonsai':
        entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == args.scene)
        records[args.scene] = dict(record, ply_sha256=digest(args.root/entry['ply']))
    records = {args.scene: records[args.scene]}
    scene, = sources(args.manifest, args.root, records)
    if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != record['fingerprint']:
        raise ValueError('源场景与存档不一致')
    specs = specs_for(scene, 'validation', config, 4, scenes=(*SCENES, 'bonsai'))
    old = read(args.archive/'plan.json')
    shared = dict(scene=args.scene, geometry=geometry, batch=args.batch, snr_db=10., split='validation',
                  views=list(specs[0].views), geometry_draw=specs[0].draw,
                  attribute_draws=[s.draw for s in specs], layout_seed=base['settings']['seed']+700001,
                  pairs=[[0, 2], [1, 3]])
    hashes = {k: [digest(folder/f'layer_{t:02d}.pt') for t in (1, 2)]
              for k, folder in [('original', args.original), ('split', args.spatial)]}
    if (old['version'] != 'spatial_noise_paths_v1' or old['spatial'] != hashes['original']
            or any(old[k] != v for k, v in shared.items())):
        raise ValueError('原版传播归档与本次回放不匹配')
    plan = dict(**shared, version='split_protection_v1', checkpoints=hashes, chunk=args.chunk,
                cost=old['cost'], scope=old['scope'], task=args.task, archive=digest(args.archive/'plan.json'))
    names = list(specs[0].views)
    if args.task != 'propagation':
        from .spatial_protection import SCAN_PERCENT, calibration, power_check
        plan.update(calibration(scene, specs))
        names += plan['pilot_views']
        if args.task != 'power':
            if args.power_reference is None or read(args.power_reference/'plan.json') != dict(plan, task='power'):
                raise ValueError('需要同一版收发器、布局、校准与验证配置的功率检查存档')
        if q1_only:
            from .codeword_sensitivity import check, protocol
            for key in ('ranking', 'protection', 'matched', 'direct'):
                plan.pop(key)
            plan.update(protocol(plan, digest(args.power_reference/'q1.json')))
            if args.task == 'directional':
                from .directional_power import power_protocol
                plan.update(power_protocol(plan, args.spectrum_reference))
        if args.task == 'scan':
            plan.update(version='split_power_scan_v1', target_percent=list(SCAN_PERCENT),
                        ranking='source MSE noise derivative per energy, same top eighth for all targets',
                        protection='matched scaling, no recipient cap, donors retain >=75% per block',
                        reference={name: digest(args.power_reference/f'{name}.json')
                                   for name in ('q1', 'q1_mixed', 'q2', 'q2_mixed')})
    start(args, plan)
    lookup, ref = scene.views(selected=names)
    views = [(lookup[k], ref.get(lookup[k], args.device), photo(lookup[k], args.device)) for k in specs[0].views]
    results = {}
    for tier in ((1,) if q1_only else (1, 2)):
        old_state, state = [load(p/f'layer_{tier:02d}.pt') for p in (args.original, args.spatial)]
        a, b = old_state['plan'], state['plan']
        if (b['channel'] != dict(a['channel'], spatial_variant='split') or not _same_q1_inputs(a, b)
                or not _same_q1_inputs(b, base) or a['schedule'] != b['schedule']):
            raise ValueError('双分支与原版的阶段或配置不匹配')
        attr = restore_context(state, records, args.device, through=tier)
        if args.task == 'propagation':
            original = restore_context(old_state, records, args.device, through=tier)
        for mixed in ((False,) if q1_only else (False, True)):
            layout = f'q{tier}' + ('_mixed' if mixed else '')
            q = validation_layout(scene, tier, mixed, base['settings']['seed'],
                                  blocks_per_batch=record['blocks_per_batch'])
            fields = AllocationUses(scene, q, 3).fields
            meta = dict(layout=layout, tier_sha256=tier_hash(q), counts=torch.bincount(q, minlength=4).tolist(),
                        fields=fields, uses=sum(fields.values()))
            archive = read(args.archive/f'{layout}.json')
            if any(archive[k] != v for k, v in meta.items()):
                raise ValueError('实际档位或交付成本与旧记录不一致')
            path = args.out/f'{layout}.json'
            if not path.exists():
                print(scene.name, layout, args.task, meta['counts'], flush=True)
                def link(endpoint):
                    tx = Transmission(endpoint, scene, q, config.attribute_batch, args.batch)
                    return tx, *receive(model, endpoint, scene, tx, specs[0].draw, fields)
                if args.task == 'propagation':
                    tx, first, rx = link(original)
                    original.set_scene_geometry(Geometry(rx.frame[:3], rx.frame[3:], 16))
                    fixed = attention(original, tx, first, rx, args.chunk)
                    del tx, first, rx
                tx, first, rx = link(attr)
                if args.task == 'propagation':
                    row = propagation(attr, tx, first, rx, scene, specs, views, args.chunk, fixed)
                    row['original_images'] = {k: archive['images'][k] for k in ('random', 'popular')}
                    row['original_paths'] = {k: archive['paths'][k] for k in ('random', 'popular')}
                    for label, key in [('random', 'random'), ('fixed', 'popular')]:
                        if row['images'][label]['points'] != archive['images'][key]['points']:
                            raise ValueError('两版选点数不同')
                else:
                    reference = None
                    if args.task != 'power':
                        reference = read(args.power_reference/f'{layout}.json')
                        if (any(reference[k] != v for k, v in meta.items())
                                or reference['references'] != ['source', 'photo']
                                or reference['noise_power'] != float(rx.power)):
                            raise ValueError('扫描的档位、传输成本、渲染参照或噪声功率与历史结果不同')
                    if args.task == 'directional':
                        from .directional_power import cached_directions, evaluate
                        spectrum = read(args.spectrum_reference/'q1.json')
                        if any(spectrum[k] != reference[k] for k in (*meta, 'references', 'noise_power')):
                            raise ValueError('方向检查和功率回放使用了不同的交付配置')
                        frames = cached_directions(attr, tx, rx, scene, args.chunk, plan,
                                                   [lookup[k] for k in plan['pilot_views']], args.out)
                        if args.prepare_directions:
                            return
                        row = evaluate(attr, tx, rx, scene, views, args.chunk, plan, frames, spectrum)
                    elif args.task == 'spectrum':
                        row = check(attr, tx, rx, scene, views, args.chunk, plan,
                                    [lookup[k] for k in plan['pilot_views']], reference, args.out)
                    else:
                        pilots = [(lookup[k], ref.get(lookup[k], args.device)) for k in plan['pilot_views']]
                        row = power_check(attr, tx, first, rx, scene, specs, views, args.chunk, plan, pilots,
                                          reference=reference)
                write(path, dict(**meta, **row, noise_power=float(rx.power)))
                del tx, first, rx
            else:
                row = read(path)
                if any(row[k] != v for k, v in meta.items()):
                    raise ValueError('续测布局不匹配')
            if args.task == 'propagation':
                results[layout] = {k: v['mse'] for k, v in row['images'].items()}
            else:
                results[layout] = row['delta']
            print(layout, results[layout], flush=True)
            write(args.out/'progress.json', results)
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'spatial', 'original', 'archive'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--task', choices=('propagation', 'power', 'scan', 'spectrum', 'directional'), required=True)
    parser.add_argument('--power-reference', type=Path, help='同场景原 3%% 功率验证的目录')
    parser.add_argument('--spectrum-reference', type=Path, help='上一轮同场景 q1 敏感方向验证目录')
    parser.add_argument('--prepare-directions', action='store_true', help='仅准备功率回放使用的训练视角方向缓存')
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--chunk', type=int, default=24)
    parser.add_argument('--memory-fraction', type=float, default=.65)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
