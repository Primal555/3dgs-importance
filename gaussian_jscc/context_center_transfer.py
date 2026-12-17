"""固定整套收发权重，在测试视角比较每轴六个中心精修复符号和两种交叉渲染。"""
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_center import CenterTail, ledger, receive_batched, tables, transmit
from .context_center_diagnostics import ARMS, center_errors, graph_changes, summarize
from .context_curve_experiment import SCENES, arguments, bundle, specs_for, start, timer
from .context_threshold_experiment import compare
from .displacement_evaluation import real_cost, reference_views
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, load, read, write
from .pair_frame import source_order
from .progressive_allocation_codec import allocated_packet, checked_tiers
from .progressive_attribute_supervision import assess_attributes
from .sibling_position_channel import tree_sizes


LAYOUTS = ('q3', 'b80', 'q2', 'q1')


def locked_inputs(args, plan, device):
    saved = load(args.center_run/'best.pt')
    trained = saved['plan']
    compare(plan, trained, calibrated=True)
    if (trained != read(args.center_run/'plan.json') or trained['version'] != 'context_center_tail_v1'
            or set(trained['ply_sha256']) != set(SCENES[:2])
            or saved['step'] != read(args.center_run/'fit.json')['selected']
            or plan['endpoint']['step'] != 6966 or saved['step'] != 2048):
        raise ValueError('检查已选定的中心权重、属性权重和训练场景')
    net = CenterTail()
    net.load_state_dict(saved['state'])
    references = {}
    for split, names in (('test', SCENES[:2]), ('transfer', SCENES[2:])):
        path = args.reference/split/'plan.json'
        ref = read(path)
        compare(ref, plan, calibrated=True)
        if (ref['version'] != 'context_threshold_v1_eval' or ref['split'] != 'test'
                or ref['ply_sha256'] != {n: plan['ply_sha256'][n] for n in names}
                or ref['trials'] != args.trials or 80 not in ref['percent']):
            raise ValueError('需要已校准增益的独立测试名单和试次')
        references[split] = digest(path)
    plan.update(version='context_center_transfer_v1', split='test', layouts=list(LAYOUTS),
                arms=list(ARMS), per_axis=6, center_step=saved['step'],
                center_sha256=digest(args.center_run/'best.pt'), reference_plans=references,
                center_error='absolute axis error in XYZ16 cells, outlier if any axis exceeds one cell',
                cross_render='swap position and decoded attributes between original and learned6')
    return net.to(device).eval().requires_grad_(False)


def check_archive(row, spec, identity, fields, scores=None):
    if (row['draw'] != spec.draw or row['snr_db'] != spec.snr or row['tier_sha256'] != identity
            or fields != row['fields'] or sum(fields.values()) != row['measured_uses']
            or [v['name'] for v in row['received']['views']] != list(spec.views)):
        raise ValueError('原始档位、实发账本、相机或噪声试次不一致')
    if scores is not None and any(abs(scores[k]-row['received'][k]) > .002
                                  for k in ('photo_psnr', 'source_psnr')):
        raise ValueError('原始链路与冻结测试记录的 PSNR 不一致')


def layouts(scene, reference, specs):
    folder = reference/('transfer' if scene.name == 'drjohnson' else 'test')/scene.name
    uniform = torch.full((len(scene.raw),), 2, dtype=torch.long)
    ref = sum(AllocationUses(scene, uniform, 3).fields.values())
    for key in LAYOUTS:
        archived = None
        if key == 'b80':
            q = checked_tiers(np.load(folder/'b80/frozen/tiers.npy', allow_pickle=False), len(uniform), 3)
        else:
            q = torch.full_like(uniform, int(key[1:]))
        fields = AllocationUses(scene, q, 3).fields
        if key == 'b80' and sum(fields.values()) > ref*80//100:
            raise ValueError('混档实发成本超出全 q2 的 80%')
        if key in ('q2', 'b80'):
            root = folder/('b80/frozen' if key == 'b80' else 'q2')
            archived = [read(root/f'{i}.json') for i in range(len(specs))]
            for item, spec in zip(archived, specs):
                check_archive(item, spec, tier_hash(q), fields)
        yield key, q, fields, archived


def center_variants(model, net, lookup, scene, packet, rx, offsets, spec, fields):
    device = rx.unit.device
    x, span, coarse, _ = model.coarse_centers(packet.points, packet.counts, scene.geom, rx.frame,
                                              rx.power, spec.snr, spec.draw)
    table, dense = lookup
    original = transmit(model.fine, table, None, x, span, spec.snr, spec.draw, 6)
    learned = transmit(model.fine, table, net, x, span, spec.snr, spec.draw, 6)
    if not torch.equal(original[..., :6], learned[..., :6]):
        raise ValueError('精修前缀没有复用同一份收包')
    sizes, _ = tree_sizes(packet.counts)
    owner = torch.as_tensor(np.repeat(np.arange(len(sizes))//32, sizes), device=device)
    units, stats = {}, {}
    for name in ARMS:
        wave = learned if name == 'learned6' else original
        if ledger(fields, len(x), 6, wave.numel()//2) != fields:
            raise ValueError('中心精修改变了分项成本')
        begin = timer(device)
        if name == 'original':
            center = model.fine.decode(wave, table, coarse).center
        else:
            tail = net if name == 'learned6' else None
            center = receive_batched(model.fine, dense, tail, wave, coarse)
        elapsed = timer(device)-begin
        stats[name] = dict(center_error=center_errors(center, x), center_decode_seconds=elapsed)
        units[name] = center[owner]+offsets
        if name == 'original' and not torch.equal(units[name], rx.unit):
            raise ValueError('未能逐点复现原始坐标')
    return units, stats


@torch.no_grad()
def paired(scene, q, spec, model, attr, net, lookup, batch, measure, cameras, target, fields, archived=None):
    device = attr.attr_mean.device
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    begin = timer(device)
    packet, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, batch)
    rx, offsets = model(packet.points, packet.counts, scene.geom, packet.gains, spec.snr, spec.draw,
                        gain_counts=packet.gain_counts(), return_offsets=True)
    if real_cost(packet, rx) != fields or len(packet.points) != len(target):
        raise ValueError('实发符号数、分项成本或保留点数不匹配')
    units, stats = center_variants(model, net, lookup, scene, packet, rx, offsets, spec, fields)
    del offsets
    identity = tier_hash(q)
    scores = {}
    for name, unit in units.items():
        t0 = timer(device)
        raw = decoded_scene(attr, packet, replace(rx, unit=unit), batch)
        stats[name]['attribute_decode_seconds'] = timer(device)-t0
        scores[name] = measure(raw)
        stats[name]['attributes'] = assess_attributes(raw, target, cameras, device)
        if name == 'original':
            if archived is not None:
                check_archive(archived, spec, identity, fields, scores[name])
            original = raw
        elif name == 'learned6':
            # 每次只保留一份交叉场景，避免大场景同时持有四份渲染输入。
            scores['position_only'] = measure(torch.cat((raw[:, :3], original[:, 3:]), 1))
            scores['context_only'] = measure(torch.cat((original[:, :3], raw[:, 3:]), 1))
        del raw
    del original
    for score in scores.values():
        score['source_ssim'] = 1.-score['structure_error']
        if [v['name'] for v in score['views']] != list(spec.views):
            raise ValueError('渲染视角次序变化')
    neighbors = graph_changes(attr.neighbor, scene.geom, packet, rx, units)
    elapsed = timer(device)-begin
    return dict(draw=spec.draw, snr_db=spec.snr, tier_sha256=identity,
                tiers=torch.bincount(q, minlength=4).tolist(), fields=fields, uses=sum(fields.values()),
                scores=scores, diagnostics=stats, neighbors=neighbors, seconds=elapsed,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == 'cuda' else 0.)

def evaluate_scene(args, model, attr, net, lookup, scene, config, objective):
    specs = specs_for(scene, 'test', config, args.trials)
    measure = reference_views(scene, specs[0], attr.attr_mean.device, objective=objective, only_spec=True)
    lookup_cameras, _ = scene.views(selected=specs[0].views)
    cameras = [lookup_cameras[name] for name in specs[0].views]
    results = {}
    for key, q, fields, archived in layouts(scene, args.reference, specs):
        path = args.out/scene.name/key
        path.mkdir(exist_ok=True, parents=True)
        ids, _, _ = source_order(q[scene.order].numpy())
        target = scene.raw[ids]
        rows = []
        print('layout', scene.name, key, 'points', len(ids), 'uses', sum(fields.values()), flush=True)
        for i, spec in enumerate(specs):
            file = path/f'{i}.json'
            if not file.exists():
                item = paired(scene, q, spec, model, attr, net, lookup, config.attribute_batch,
                              measure, cameras, target, fields, archived[i] if archived else None)
                write(file, item)
            row = read(file)
            if (row['tier_sha256'] != tier_hash(q) or row['fields'] != fields or row['draw'] != spec.draw
                    or row['snr_db'] != spec.snr or any([v['name'] for v in s['views']] != list(spec.views)
                                                         for s in row['scores'].values())):
                raise ValueError('续跑数据与测试计划不一致')
            rows.append(row)
            results[key] = summarize(rows)
            write(path.parent/'progress.json', results)
            e = results[key]['effects']
            print(scene.name, key, i, 'delta source/photo', round(e['source_psnr']['total'], 5),
                  round(e['photo_psnr']['total'], 5), 'MiB', round(row['peak_allocated_mib']),
                  'sec', round(row['seconds'], 2), flush=True)
        del target
    write(args.out/scene.name/'complete.json', results)
    return results


@torch.no_grad()
def run(args):
    t0 = time.monotonic()
    if args.gain_checkpoint is None or args.trials != 3:
        raise ValueError('配对测试需要增益权重和三次独立噪声')
    model, attr, _, records, config, objective, plan = bundle(args, SCENES)
    net = locked_inputs(args, plan, attr.attr_mean.device)
    plan['test_views'] = {k: r['test_view_names'] for k, r in records.items()}
    start(args, plan)
    lookup = tables(model.fine)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        results[scene.name] = evaluate_scene(args, model, attr, net, lookup, scene, config, objective)
        write(args.out/'progress.json', results)
    if set(results) != set(SCENES):
        raise ValueError('测试场景不完整')
    write(args.out/'complete.json', dict(results=results, seconds=time.monotonic()-t0))
    print('complete', args.out, flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--center-run', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path)
    run(parser.parse_args())
