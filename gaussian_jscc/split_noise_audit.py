"""Compare the locked JSCC receivers on natural noise, without mining evaluation examples."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from .center_screen_experiment import read
from .point_value_audit import paired_samples
from .point_value_experiment import identity
from .range_experiment import write
from .receiver_risk_experiment import CONTEXT, LOWER, PARENT, TREE, frozen_models
from .receiver_world_risk import correction_metrics
from .shared_displacement import footprint, residual_fractions, split_features
from .shared_split_experiment import POINT, load_split, split_costs
from .split_noise_experiment import ARMS, check_plan, read_rows, unpack


PREVIOUS = Path('output/receiver_shared_split_truck_playroom_20261212/balanced')


def verify_regions(data, jobs):
    """A held-out region contains none of the original source blocks used in training."""
    used = defaultdict(dict)
    for job in jobs:
        for group in read_rows(data, job):
            r, _ = group[0]
            table = used[r['scene']]
            for index in range(r['start'], r['start']+32):
                if table.setdefault(index, r['split']) != r['split']:
                    raise ValueError('a Morton block crosses data partitions')
    return {scene: {key: list(mapping.values()).count(key) for key in set(mapping.values())}
            for scene, mapping in used.items()}


def natural(data, jobs):
    for job in jobs:
        if job['split'] == 'test':
            for group in read_rows(data, job):
                if len(group) != 1:
                    raise ValueError('expected one unfiltered draw per new test window')
                info, path = group[0]
                yield info, *unpack(path)


def historical(root, cache):
    if cache is None:
        receivers = frozen_models(root, PARENT, LOWER, CONTEXT, TREE)
        yield from paired_samples(root, receivers, POINT, shared=True)
        return
    plan = read(cache/'plan.json')
    records = read(POINT/'audit.json')['rows']
    if plan['frozen'] != identity(TREE, CONTEXT) or plan['seeds'] != [r['seed'] for r in records]:
        raise ValueError('wrong historical draws')
    for i, r in enumerate(records):
        yield r, *unpack(cache/f'{i}.pt')


def tail(gate, a, b, shift):
    """Isolated component error, normalized by local total squared error of the window."""
    large = shift.abs() >= .1
    cost = a+b
    after = gate*(gate*a+b)
    harm, gain = large & (cost > 0), large & (cost < 0)
    return dict(large=int(large.sum()), harmful=int(harm.sum()), useful=int(gain.sum()),
                accepted_harmful=int((gate[harm] > .9).sum()), accepted_useful=int((gate[gain] > .9).sum()),
                harm=float(after[large].relu().double().sum()),
                benefit=float((-after[large]).relu().double().sum()),
                all_harm=float(after.relu().double().sum()))


@torch.no_grad()
def measure(data, models, ranker, point, reference=None):
    rows = []
    for info, x, c, world in data:
        proposal = ranker(x[:, :28].contiguous(), c)[0]
        support = footprint(world.rows, world.weights, len(world.scale))
        features = split_features(x, c, proposal, support, world.scale)
        shift = proposal-c[:, 0]
        ref = world.reference
        change = shift.reshape(-1, 3)*world.scale
        a, b = split_costs(change, ref, world.rows, world.weights)
        denom = ref.square().sum().clamp_min(1.e-20)
        a, b = a/denom, b/denom
        case = None
        if reference is not None:
            old = reference[info['seed']]
            if any(old[k] != info[k] for k in ('scene', 'snr', 'start', 'power', 'layout', 'geometry_fields')):
                raise ValueError('historical signal changed')
            case = old['trace']
        results = {}
        for name, net in models.items():
            gate = net(features)
            screened = c[:, 0]+gate*shift
            fraction, move = residual_fractions(point, x, c, screened, world.rows,
                                                world.weights, world.scale)
            error = ref+move
            point_error = ref+fraction[:, None]*move
            result = dict(split=correction_metrics(ref.numpy(), error.numpy()),
                          split_point=correction_metrics(ref.numpy(), point_error.numpy()),
                          tail=tail(gate, a, b, shift))
            if case:
                i = case['point']
                result['trace'] = dict(all_worse=case['all_worse'], point_full=case['original_fraction'] == 1.,
                                       gate=float(gate[3*case['node']+case['axis']]),
                                       distance=float(error[i].norm()), local=float(ref[i].norm()))
            if reference is not None and name == 'previous':
                for mode in ('split', 'split_point'):
                    for key in ('rmse', 'maximum', 'harm_ratio'):
                        if not math.isclose(result[mode][key], old['results'][mode][key],
                                            rel_tol=1.e-5, abs_tol=1.e-7):
                            raise ValueError('archived split result changed')
            results[name] = result
        meta = {k: v for k, v in info.items() if k not in ('results', 'decision')}
        rows.append(dict(**meta, models=results))
    return rows


def summarize(rows):
    summary = {}
    for name in rows[0]['models']:
        tail_rows = [r['models'][name]['tail'] for r in rows]
        values = dict(tail={key: sum(t[key] for t in tail_rows) for key in tail_rows[0]})
        for mode in ('split', 'split_point'):
            metrics = [r['models'][name][mode] for r in rows]
            mse = [m['rmse']**2/m['baseline_rmse']**2 for m in metrics]
            values[mode] = dict(normalized_mse=mean(mse), harm=mean(m['harm_ratio'] for m in metrics),
                                gain=mean(m['improvement_sum']/m['baseline_sum'] for m in metrics),
                                better={key: sum(m['rmse'] < r['models'][key][mode]['rmse']
                                                 for m, r in zip(metrics, rows))
                                        for key in rows[0]['models'] if key != name})
        summary[name] = values
    return dict(windows=len(rows), results=summary)


def audit(root, data, runs, previous, cache, subset):
    path = runs/(subset+'.json')
    if path.exists():
        raise FileExistsError(path)
    plan = read(runs/'selection.json')
    ranker, point, prior = load_split(previous, TREE, CONTEXT, POINT)
    models = dict(previous=prior)
    for arm in ARMS:
        if read(runs/arm/'selection.json')['sha256'] != plan['checkpoints'][arm]:
            raise ValueError('model changed after validation')
        models[arm] = load_split(runs/arm, TREE, CONTEXT, POINT)[2]
    if subset == 'natural':
        jobs = check_plan(data)
        regions = verify_regions(data, jobs)
        rows = measure(natural(data, jobs), models, ranker, point)
    else:
        reference = read(previous/'audit.json')
        if reference['model'] != read(previous/'selection.json')['sha256']:
            raise ValueError('different archival reference')
        regions = None
        rows = measure(historical(root, cache), models, ranker, point,
                       {r['seed']: r for r in reference['rows']})
    results = dict(selection=plan, previous=read(previous/'selection.json')['sha256'],
                   regions=regions, all=summarize(rows), rows=rows)
    for key in ('snr', 'scene'):
        results[key] = {v: summarize([r for r in rows if r[key] == v])
                        for v in sorted({r[key] for r in rows})}
    write(path, results)
    print(subset, len(rows), {k: v['split']['normalized_mse']
                              for k, v in results['all']['results'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('subset', choices=('natural', 'historical'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.root, args.data, args.runs, args.previous, args.cache, args.subset)
