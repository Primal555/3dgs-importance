"""用同一批相邻 A、B 点检查从 q2 起训练协同的收益，保留历史数字侧信息对照。"""
import argparse
from pathlib import Path
from statistics import fmean

import torch

from .attribute_sharing_evaluation import PRIMARY, evaluate, read
from .attribute_sharing_experiment import load_models
from .attribute_sharing_trials import METRICS, aggregate
from .cooperative_link_evaluation import endpoint_pair, open_run
from .online_geometry_training import write
from .progressive_attribute_snr_check import endpoint_scene
from .stable_raster import stable_rasterization


def comparisons(row, previous):
    if (any(row[k] != previous[k] for k in ('scope', 'seed', 'tier_sha256', 'pairs', 'tiers'))
            or row['arms']['hold']['codec_id'] != previous['arms']['hold']['codec_id']):
        raise ValueError('历史配对场景、噪声或保留组不一致')
    candidate = row['arms']['cooperative']
    refs = dict(native=row['arms']['native'], hold=row['arms']['hold'], joint=previous['arms']['joint'])
    result = {}
    for name, parent in refs.items():
        if (parent['accounting']['total_channel_uses'] != candidate['accounting']['total_channel_uses']
                or [v['view'] for v in parent['metrics']['views']] !=
                   [v['view'] for v in candidate['metrics']['views']]):
            raise ValueError('参照视角或成本不同')
        keys = ['metrics'] if name == 'hold' else ['metrics', 'A_only', 'B_only']
        result[name] = {k: {metric: candidate[k][metric]-parent[k][metric] for metric in METRICS}
                        for k in keys}
    return result


def report(root, previous, names, trials):
    result = {}
    for path in ('awgn', 'finite_noiseless'):
        records = {}
        for scene in names:
            values = []
            for t in range(trials if path == 'awgn' else 1):
                f = Path('evaluation')/scene/PRIMARY/f'{path}_{t}.json'
                values.append(comparisons(read(root/f), read(previous/f)))
            records[scene] = values
        means = {ref: {part: {m: fmean(fmean(v[ref][part][m] for v in rows)
                                             for rows in records.values()) for m in METRICS}
                       for part in items} for ref, items in records[names[0]][0].items()}
        result[path] = dict(means=means, by_scene=records)
    return result


def run(args):
    models, parent = endpoint_pair(args.base, args.run, {}, 'cpu')
    controls, _, settings, _, _ = load_models(args.base)
    models = dict(hold=controls['hold'], **models)
    names = [item['name'] for item in parent['selected_scenes']]
    plan = dict(version='cooperative_pair_v1', trials=settings.trials, scenes=names, snr=settings.snr,
                previous=str(args.previous.resolve()), models={k: v.identity() for k, v in models.items()},
                primary=PRIMARY, scope='test, original digital reference, actual delivery on A1B2 only',
                selection='fixed q2 render boundary, no test-set selection')
    open_run(args.out, plan)
    for model in models.values():
        model.cuda()
    with stable_rasterization(parent['render_stability']['bin_budget_bytes']):
        for item in parent['selected_scenes']:
            scene = endpoint_scene(item, parent, models['hold'], args.out, stream_images=True)
            evaluate(models, scene, settings, args.out/'evaluation', reuse_hold=args.previous)
            del scene
    result = aggregate(args.out/'evaluation', names, settings.trials, ['native', 'cooperative'], validation=False)
    result['paired'] = report(args.out, args.previous, names, settings.trials)
    write(args.out/'summary.json', result)
    write(args.out/'complete.json', dict(status='complete', plan=plan))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('base', 'run', 'out', 'previous'):
        parser.add_argument('--'+flag, type=Path, required=True)
    run(parser.parse_args())
