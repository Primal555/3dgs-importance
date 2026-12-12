"""Replay held-out coordinates and trace the same shared errors as the point audit."""
import argparse
import math
from pathlib import Path

import torch

from .center_screen_experiment import read
from .point_value_audit import paired_samples
from .range_experiment import write
from .receiver_risk_experiment import CONTEXT, LOWER, PARENT, TREE, frozen_models
from .receiver_world_risk import correction_metrics
from .shared_displacement import decide, footprint, residual_fractions
from .shared_split_experiment import POINT, load_split, split_costs


def by_size(support, gate, a, b):
    """One component at a time, holding all other displacements at the local estimate."""
    n = support[:, 0].exp2().round().repeat_interleave(3)
    full = a+b
    screened = (a*gate+b)*gate
    result = {}
    for lo, hi in ((2, 2), (3, 8), (9, 32), (33, 256)):
        mask = (n >= lo) & (n <= hi)
        row = dict(axes=int(mask.sum()), accepted=float(gate[mask].double().sum()))
        for name, delta in [('full', full), ('screened', screened)]:
            row[name+'_harm'] = float(delta[mask].relu().double().sum())
            row[name+'_gain'] = float((-delta[mask]).relu().double().sum())
        result[f'{lo}-{hi}'] = row
    return result


def trace_group(original, world, errors, gate, fraction):
    """Follow a fixed branch from the original experiment, even if its rank has changed."""
    case = original['decision']['largest_error_group']
    if case is None:
        return None
    j, node, axis = case['point'], case['node'], case['axis']
    group = ((world.rows == node) & (world.weights != 0)).any(1)
    if not group[j] or int(group.sum()) != case['points']:
        raise ValueError('shared paths changed')
    branch = float(gate[3*node+axis])
    stats = dict(node=node, axis=axis, point=j, size=case['points'], all_worse=case['all_worse'],
                 original_fraction=case['point_fraction'], branch=branch, leaf=float(fraction[j]),
                 combined=branch*float(fraction[j]))
    before = errors['context'][group].square().sum(1)
    for name, err in errors.items():
        stats[name] = dict(distance=float(err[j].norm()),
                           harm=float((err[group].square().sum(1)-before).relu().double().sum()))
    return stats


@torch.no_grad()
def compare(record, x, c, world, receiver, first=None):
    ranker, point, split = receiver
    rows, weights, scale = world.rows, world.weights, world.scale
    support = footprint(rows, weights, len(scale))
    proposal, screened, gate = decide(x, c, support, scale, ranker, split)
    t, move = residual_fractions(point, x, c, screened, rows, weights, scale)
    t0, full = residual_fractions(point, x, c, proposal, rows, weights, scale)
    # Only evaluation uses the target coordinates and the previous worst-point IDs.
    ref = world.reference
    errors = dict(context=ref, ranking=ref+full, value=ref+t0[:, None]*full,
                  split=ref+move, split_point=ref+t[:, None]*move)
    if first is not None:
        initial = decide(x, c, support, scale, ranker, first)[1]
        errors['joint_only'] = world.errors(initial-c[:, 0])
    results = {k: correction_metrics(ref.numpy(), err.numpy()) for k, err in errors.items()}
    for name in ('context', 'ranking', 'value'):
        for key in ('rmse', 'maximum', 'harm_ratio'):
            old = record['results'][name][key]
            if not math.isclose(results[name][key], old, rel_tol=1.e-5, abs_tol=1.e-7):
                raise ValueError(f'changed {name} {key} for draw {record["seed"]}')
    change = (proposal-c[:, 0]).reshape(-1, 3)*scale
    a, b = split_costs(change, ref, rows, weights)
    info = {k: v for k, v in record.items() if k not in ('results', 'decision')}
    return dict(**info, results=results, branches=by_size(support, gate, a, b),
                trace=trace_group(record, world, errors, gate, t),
                mean_gate=float(gate.mean()), mean_point=float(t.mean()))


def audit(out, tree, context, point, data, pilot=None):
    path = out/'audit.json'
    if path.exists():
        raise FileExistsError(path)
    receiver = load_split(out, tree, context, point)
    plan = read(out/'selection.json')
    original = read(point/'audit.json')
    if original['model'] != plan['point'] or original['frozen'] != plan['frozen']:
        raise ValueError('point audit used different receivers')
    first, first_hash = None, None
    if pilot is not None:
        check = read(pilot/'selection.json')
        if check['rows'] != plan['rows'] or check.get('marginal'):
            raise ValueError('unmatched joint-only training')
        first = load_split(pilot, tree, context, point)[2]
        first_hash = check['sha256']
    seeds = {r['seed'] for r in plan['rows']}
    layouts = {r['layout'] for r in plan['rows']}
    rows = []
    for expected, (record, x, c, world) in zip(original['rows'], data, strict=True):
        if record != expected or record['seed'] in seeds or record['layout'] in layouts:
            raise ValueError('unmatched or reused evaluation window')
        seeds.add(record['seed'])
        rows.append(compare(record, x, c, world, receiver, first))
    write(path, dict(scope='Fixed-layout paired world-space coordinates after upper-center recovery.',
                     groups='Same dominant split of the worst full correction per point audit window.',
                     branches='Marginal squared distance changes for each isolated split component.',
                     frozen=plan['frozen'], point=plan['point'], model=plan['sha256'],
                     joint_only=first_hash, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--lower', type=Path, default=LOWER)
    parser.add_argument('--tree-dir', type=Path, default=TREE)
    parser.add_argument('--context-dir', type=Path, default=CONTEXT)
    parser.add_argument('--point-dir', type=Path, default=POINT)
    parser.add_argument('--joint-only-dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    frozen = frozen_models(args.root, args.parent, args.lower, args.context_dir, args.tree_dir)
    audit(args.out, args.tree_dir, args.context_dir, args.point_dir,
          paired_samples(args.root, frozen, args.point_dir, shared=True), args.joint_only_dir)
