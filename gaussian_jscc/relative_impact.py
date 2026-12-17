"""固定新中心、三轮信号和属性，在验证视角分别纠正第 4～8 层位移。"""
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_center import CenterTail, tables
from .context_center_transfer import check_archive
from .context_curve_experiment import SCENES, arguments, bundle, specs_for, start
from .context_threshold_experiment import compare
from .displacement_evaluation import real_cost, reference_views
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, load, read, write
from .progressive_allocation_codec import allocated_packet, checked_tiers


@torch.no_grad()
def prepare(args, names=SCENES[:2]):
    if not args.gain_checkpoint or args.trials != 3:
        raise ValueError('需要校准增益和三次配对噪声')
    model, attr, _, records, config, objective, plan = bundle(args, names)
    ck = load(args.center_run/'best.pt')
    trained = ck['plan']
    compare(plan, trained, calibrated=True)
    if (trained != read(args.center_run/'plan.json') or trained['version'] != 'context_center_tail_v1'
            or set(trained['ply_sha256']) != set(SCENES[:2])
            or ck['step'] != read(args.center_run/'fit.json')['selected'] or ck['step'] != 2048
            or load(args.snapshot)['step'] != 8000 or plan['endpoint']['step'] != 6966):
        raise ValueError('中心、位移或属性模型的起点不符')
    tail = CenterTail()
    tail.load_state_dict(ck['state'])
    model.center_tail = tail.to(attr.attr_mean.device).eval().requires_grad_(False)
    model.center_lookup = tables(model.fine)
    plan.update(center_step=ck['step'], center_sha256=digest(args.center_run/'best.pt'),
                center_symbols_per_axis=6)
    return model, attr, records, config, objective, plan


def positions(trace):
    """只在反归一化时交换量程或归一化值，保持接收端上下文和其余输出不变。"""
    n = sum(trace.lengths[:3])
    fine, high = trace.recovered[:n], trace.recovered[n:]
    truth, ratio = trace.target[n:], trace.log_ratio[n:].exp2()
    for name, value in [('range', high/ratio), ('normalized', truth*ratio), ('both', truth)]:
        yield name, trace.origin+trace.project(torch.cat((fine, value)))
    i = n
    for level, width in enumerate(trace.lengths[3:], 4):
        values = trace.recovered.clone()
        values[i:i+width] = trace.target[i:i+width]
        yield f'level_{level}', trace.origin+trace.project(values)
        i += width


def errors(trace, span):
    report = {}
    for index, (v, t, log) in enumerate(zip(*(v.split(trace.lengths)
                                              for v in (trace.recovered, trace.target, trace.log_ratio))), 1):
        if index < 4 or not len(t):
            continue
        err = (v-t).abs()*65535.
        report[str(index)] = dict(nodes=len(t), log_range_mae=log.abs().mean().item(),
                                  axis_mae=err.mean().item(), p99=err.quantile(.99).item(),
                                  world_mse=((v-t)*span).square().sum(1).mean().item())
    return report


@torch.no_grad()
def evaluate(model, attr, scene, q, spec, batch, measure, archive):
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    p, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, batch)
    rx, trace = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw,
                      gain_counts=p.gain_counts(), return_tree=True)
    fields = real_cost(p, rx)
    check_archive(archive, spec, tier_hash(q), fields)
    if not torch.equal(trace.origin+trace.project(trace.recovered), rx.unit):
        raise ValueError('逐层合成未复现接收坐标')
    raw = decoded_scene(attr, p, rx, batch)
    scores = dict(received=measure(raw))
    for key, unit in positions(trace):
        scores[key] = measure(torch.cat((rx.xyz(unit), raw[:, 3:]), 1))
    if any([v['name'] for v in s['views']] != list(spec.views) for s in scores.values()):
        raise ValueError('视角不匹配')
    return dict(draw=spec.draw, snr_db=spec.snr, tier_sha256=tier_hash(q), fields=fields,
                uses=sum(fields.values()), scores=scores, nodes=errors(trace, scene.geom.span.to(rx.unit)),
                seconds=time.monotonic()-t0, peak_mib=torch.cuda.max_memory_allocated()/2**20)


def summary(rows):
    if len({r['draw'] for r in rows}) != len(rows):
        raise ValueError('重复的噪声试次')
    keys = rows[0]['scores'].keys()
    measures = ('source_psnr', 'photo_psnr')
    scores = {k: {m: mean(r['scores'][k][m] for r in rows) for m in measures} for k in keys}
    return dict(trials=len(rows), uses=rows[0]['uses'], scores=scores,
                delta={k: {m: scores[k][m]-scores['received'][m] for m in measures}
                       for k in keys if k != 'received'})


def run(args):
    model, attr, records, config, _, plan = prepare(args)
    ref = read(args.curve/'plan.json')
    compare(plan, ref, calibrated=True)
    if (ref['split'] != 'validation' or ref['trials'] != args.trials or
            ref['version'] != 'context_curve_v1'):
        raise ValueError('必须使用冻结的验证集布局')
    plan.update(version='relative_impact_v1', split='validation', layouts=['q3', 'b80'],
                reference_plan=digest(args.curve/'plan.json'),
                intervention='fixed attributes, substitute only final position factors of levels 4..8')
    start(args, plan)
    results = {}
    for scene in sources(args.manifest, args.root, records):
        specs = specs_for(scene, 'validation', config, args.trials)
        measure = reference_views(scene, specs[0], attr.attr_mean.device, only_spec=True)
        results[scene.name] = {}
        for key in plan['layouts']:
            base = args.curve/scene.name/key
            out = args.out/scene.name/key
            out.mkdir(exist_ok=True, parents=True)
            q = checked_tiers(np.load(base/'tiers.npy', allow_pickle=False), len(scene.raw), 3)
            fields = AllocationUses(scene, q, 3).fields
            rows = []
            for i, spec in enumerate(specs):
                file = out/f'{i}.json'
                archive = read(base/file.name)
                check_archive(archive, spec, tier_hash(q), fields)
                if not file.exists():
                    write(file, evaluate(model, attr, scene, q, spec, config.attribute_batch, measure, archive))
                r = read(file)
                if (r['fields'] != fields or r['draw'] != spec.draw or r['snr_db'] != spec.snr
                        or r['tier_sha256'] != tier_hash(q) or r['uses'] != sum(fields.values())):
                    raise ValueError('试次、噪声或账本发生变化')
                rows.append(r)
                result = results[scene.name][key] = summary(rows)
                write(args.out/'progress.json', results)
                print(scene.name, key, len(rows), 'deltas',
                      {k: round(v['source_psnr'], 5) for k, v in result['delta'].items()},
                      'sec', round(r['seconds'], 2), 'MiB', round(r['peak_mib']), flush=True)
        del measure
    write(args.out/'complete.json', results)
    print('complete', args.out, flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--center-run', required=True, type=Path)
    parser.add_argument('--curve', required=True, type=Path)
    run(parser.parse_args())
