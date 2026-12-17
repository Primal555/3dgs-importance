"""冻结同一份位移检查点，在一次传输中配对比较原网格和区间内搜索。"""
from dataclasses import replace
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_center_transfer import check_archive
from .context_curve_experiment import SCENES, arguments, specs_for, start
from .context_threshold_experiment import compare
from .displacement_evaluation import reference_views
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, load, read, visit, write
from .progressive_allocation_codec import allocated_packet, checked_tiers
from .relative_channel import CANDIDATES, RANGE_COUNT, RelativeChannel
from .relative_experiment import DB, LAYOUTS, ledger, offset_loss, sample
from .relative_impact import prepare
from .relative_intervals import IntervalReceiver, SITES


@torch.no_grad()
def pair(model, receiver, attr, scene, q, spec, batch, measure=None):
    started = time.monotonic()
    packet, _ = allocated_packet(scene, attr, q, 3, spec.snr, spec.draw, batch)
    rx, trace = model(packet.points, packet.counts, scene.geom, packet.gains, spec.snr, spec.draw,
                      gain_counts=packet.gain_counts(), return_tree=True, relative_probe=receiver)
    high, counts = receiver.finish(trace.lengths)
    report = ledger(packet, rx, AllocationUses(scene, q, 3).fields)
    low = trace.recovered[:sum(trace.lengths[:3])]
    interval = replace(trace, recovered=torch.cat((low, high)))
    if not torch.equal(trace.origin+trace.project(trace.recovered), rx.unit):
        raise ValueError('原网格坐标无法重现')
    span = scene.geom.span.to(rx.unit)
    metrics, scores = {}, {}
    for name, t in [('grid', trace), ('interval', interval)]:
        metrics[name] = offset_loss(t, span)[1]
        if measure is not None:
            unit = rx.unit if name == 'grid' else t.origin+t.project(t.recovered)
            # 同一份属性收包按各自恢复的坐标重新解码，保留真实邻域变化。
            scores[name] = measure(decoded_scene(attr, packet, replace(rx, unit=unit), batch))
            if [v['name'] for v in scores[name]['views']] != list(spec.views):
                raise ValueError('验证相机顺序不一致')
    return dict(**report, scene=scene.name, start=spec.start, snr=spec.snr, draw=spec.draw,
                tier_sha256=tier_hash(q), metrics=metrics, scores=scores, site_counts=counts,
                seconds=time.monotonic()-started)


def windows(args, scene, config, evaluate, step):
    ref = read(args.checkpoint.parent/'windows'/f'{step:06d}.json')['rows']
    frozen = {(x['layout'], x['snr']): x for x in ref if x['scene'] == scene.name}
    folder = args.out/'windows'
    folder.mkdir(exist_ok=True)
    rows = []
    for j, key in enumerate(LAYOUTS):
        for db in DB:
            spec = visit(scene, 'codec', 0, config, (SCENES.index(scene.name)*16+4*j, db))
            part, q = sample(scene, spec, key)
            path = folder/f'{key}_{db:g}.json'
            if not path.exists():
                write(path, dict(layout=key, **evaluate(part, q, spec)))
            row = read(path)
            old = frozen[key, db]
            if (row['tier_sha256'] != tier_hash(q) or row['draw'] != spec.draw or
                    any(row[k] != old[k] for k in ('scene','layout','snr','draw','start','tier_sha256','uses'))):
                raise ValueError('固定窗口、布局、噪声或成本不一致')
            rows.append(row)
    result = {str(db): {k: mean(x['metrics']['interval'][k]/x['metrics']['grid'][k]
                                for x in rows if x['snr'] == db)
                        for k in ('high_rmse', 'relative_rmse', 'tail_mse')} for db in DB}
    write(folder/'complete.json', result)
    print('windows interval/grid', scene.name, result, flush=True)
    return result


@torch.no_grad()
def run(args):
    model, attr, records, config, _, plan = prepare(args)
    ck = load(args.checkpoint)
    parent = ck['plan']
    curve = read(args.curve/'plan.json')
    for ref in (parent, curve):
        compare(plan, ref, calibrated=True)
    if (parent != read(args.checkpoint.parent/'plan.json') or parent['version'] != 'relative_joint_v1'
            or parent['center_sha256'] != plan['center_sha256'] or parent['candidates'] != CANDIDATES
            or parent['range_bins'] != RANGE_COUNT or parent['seed'] != config.seed
            or parent['batch_blocks'] != config.blocks or parent['trials'] != args.trials
            or curve['split'] != 'validation' or curve['trials'] != args.trials):
        raise ValueError('需要同源位移检查点、相机和验证布局')
    tail = RelativeChannel(parent.get('local_grid'))
    tail.load_state_dict(ck['state'])
    model.relative_tail = tail.to(attr.attr_mean.device).requires_grad_(False).eval()
    receiver = IntervalReceiver(model)
    plan.update(version='relative_intervals_v1', checkpoint=digest(args.checkpoint), step=ck['step'],
                scene=args.scene, split='validation', reference_plan=digest(args.curve/'plan.json'),
                max_sites=SITES, candidates=CANDIDATES, range_bins=RANGE_COUNT, window_snr=list(DB),
                training=False, paired_observation=True)
    start(args, plan)
    scene = next(sources(args.manifest, args.root, {args.scene: records[args.scene]}))

    def evaluate(part, q, spec, measure=None):
        return pair(model, receiver, attr, part, q, spec, config.attribute_batch, measure)

    results = dict(windows=windows(args, scene, config, evaluate, ck['step']))
    specs = specs_for(scene, 'validation', config, args.trials)
    measure = reference_views(scene, specs[0], attr.attr_mean.device, only_spec=True)
    for key in ('q3', 'b80'):
        base = args.curve/scene.name/key
        folder = args.out/key
        folder.mkdir(exist_ok=True)
        q = checked_tiers(np.load(base/'tiers.npy', allow_pickle=False), len(scene.raw), 3)
        fields = AllocationUses(scene, q, 3).fields
        rows = []
        for i, spec in enumerate(specs):
            check_archive(read(base/f'{i}.json'), spec, tier_hash(q), fields)
            path = folder/f'{i}.json'
            if not path.exists():
                write(path, evaluate(scene, q, spec, measure))
            row = read(path)
            if (row['tier_sha256'] != tier_hash(q) or row['fields'] != fields or row['snr'] != spec.snr
                    or row['draw'] != spec.draw or row['uses'] != sum(fields.values())):
                raise ValueError('验证试次、布局或实发成本不匹配')
            rows.append(row)
            scores = {name: {k: mean(x['scores'][name][k] for x in rows)
                             for k in ('source_psnr', 'photo_psnr')}
                      for name in ('grid','interval')}
            delta = {k: scores['interval'][k]-scores['grid'][k] for k in scores['grid']}
            results[key] = dict(trials=len(rows), uses=sum(fields.values()), scores=scores, delta=delta)
            write(args.out/'progress.json', results)
            print(scene.name, key, len(rows), 'delta dB', delta, flush=True)
    write(args.out/'complete.json', results)
    print('complete', scene.name, flush=True)


if __name__ == '__main__':
    parser = arguments()
    for key in ('checkpoint', 'curve', 'center-run'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--scene', choices=SCENES[:2], required=True)
    run(parser.parse_args())
