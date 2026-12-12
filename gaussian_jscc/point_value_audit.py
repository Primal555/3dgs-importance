"""Paired receiver-only replay against the archived observations and gain estimates."""
import argparse
import math
from itertools import groupby
from pathlib import Path

import torch

from .center_screen_experiment import read
from .point_correction_value import motion_features, outcomes, same_motion_fraction
from .point_value_experiment import RISK, load_receiver
from .range_experiment import write
from .receiver_risk_experiment import (CONTEXT, LOWER, PARENT, TREE, frozen_models,
                                       prepare_window, windows)
from .receiver_world_risk import correction_metrics


def paired_samples(root, receivers, archive, *, shared=False):
    rows = read(archive/'audit.json')['rows']
    if len({r['seed'] for r in rows}) != 288 or len(rows) != 288:
        raise ValueError('incomplete coordinate reference')
    for (scene, layout), group in groupby(rows, lambda r: (r['scene'], r['layout'])):
        by_start = {}
        for record in group:
            by_start.setdefault(record['start'], []).append(record)
        for pts, counts, geom, start in windows(root, scene, layout, len(by_start)):
            for record in by_start.pop(start):
                x, c, _, _, world, fields = prepare_window(
                    root, receivers, pts, counts, geom, record['snr'], record['seed'], record['power'],
                    shared=shared)
                if fields != record['geometry_fields']:
                    raise ValueError('mismatched signal lengths')
                yield record, x, c, world
        if by_start:
            raise ValueError('missing layout window')
        print('replayed', scene, layout, flush=True)


def largest_error_group(world, shift, move, t, ratios, targets):
    """Inspect points sharing the most influential split of the worst full correction.

    Select the split by its absolute projection onto the proposed motion. The
    group's total harm includes every split on its paths. Targets are audit-only.
    """
    harm = targets[:, 1]
    j = int(harm.argmax())
    if harm[j] == 0:
        return None
    rows = world.rows[j]
    changes = shift.reshape(-1, 3)[rows]*world.scale[rows]*world.weights[j, :, None]
    level, axis = divmod(int((changes*move[j]).abs().argmax()), 3)
    node = rows[level]
    group = ((world.rows == node) & (world.weights != 0)).any(1)
    actual = targets[group, 0] - harm[group]
    q = move[j].square().sum()
    return dict(point=j, node=int(node), level=level, axis=axis, points=int(group.sum()),
                all_worse=bool((actual < 0).all()), harm_share=float(harm[group].sum()/harm.sum()),
                min_fraction=float(t[group].min()), max_fraction=float(t[group].max()),
                point_fraction=float(t[j]), local_distance=float(world.reference[j].norm()),
                full_distance=float((world.reference[j]+move[j]).norm()),
                predicted_net=float((ratios[j, 0]-ratios[j, 1])*q), actual_net=-float(harm[j]))


@torch.no_grad()
def compare(record, x, c, world, receiver):
    ranker, model = receiver
    proposal = ranker(x, c)[0]
    features, move = motion_features(x, c, proposal, world.rows, world.weights, world.scale)
    t, ratios = model(features)
    uniform = same_motion_fraction(move, t)
    # All receiver decisions have been made. Use the labels only for evaluation below.
    error = world.reference
    q, targets = outcomes(error, move)
    if not torch.allclose((q*t.square()).sum(), uniform.square()*q.sum(), rtol=1.e-5):
        raise ValueError('unequal squared movement')
    results = {}
    for name, fraction in [('context', 0.), ('ranking', 1.), ('value', t[:, None]), ('uniform', uniform)]:
        after = error + fraction*move
        metrics = correction_metrics(error.numpy(), after.numpy())
        if name in ('context', 'ranking'):
            archived = record['results'][name]
            for k in ('rmse', 'maximum', 'harm_ratio'):
                if not math.isclose(metrics[k], archived[k], rel_tol=1.e-5, abs_tol=1.e-7):
                    raise ValueError(f'changed {name} {k} on draw {record["seed"]}')
        results[name] = metrics

    def bucket(mask):
        actual = targets[mask].double().sum(0)
        predicted = (q[mask, None]*ratios[mask]).double().sum(0)
        return dict(points=int(mask.sum()), full_gain=float(actual[0]), full_harm=float(actual[1]),
                    predicted_gain=float(predicted[0]), predicted_harm=float(predicted[1]))

    decision = dict(mean=float(t.mean()), zero=int((t == 0).sum()), full=int((t == 1).sum()),
                    uniform=float(uniform), low=bucket(t <= .25), middle=bucket((t > .25) & (t < .75)),
                    high=bucket(t >= .75))
    decision['largest_error_group'] = largest_error_group(world, proposal-c[:, 0], move, t, ratios, targets)
    info = {k: v for k, v in record.items() if k not in ('results', 'previous_outlier')}
    return dict(**info, results=results, decision=decision)


def audit(out, tree, context, data):
    path = out/'audit.json'
    if path.exists():
        raise FileExistsError(path)
    receiver = load_receiver(out, tree, context)
    plan = read(out/'selection.json')
    used = {r['seed'] for r in plan['rows']}
    layouts = {r['layout'] for r in plan['rows']}
    rows = []
    for record, x, c, world in data:
        if record['layout'] in layouts or record['seed'] in used:
            raise ValueError('reused layout or observation')
        used.add(record['seed'])
        rows.append(compare(record, x, c, world, receiver))
    if len(rows) != 288:
        raise ValueError('incomplete point audit')
    write(path, dict(model=plan['sha256'], frozen=plan['frozen'], rows=rows,
                     scope='World XYZ16 after received frame and upper centers, shared layout and lengths.',
                     calibration='Paired gain-copy power estimates from the coordinate audit.',
                     uniform='One fraction per window matching the squared movement of the learned receiver.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--lower', type=Path, default=LOWER)
    parser.add_argument('--tree-dir', type=Path, default=TREE)
    parser.add_argument('--context-dir', type=Path, default=CONTEXT)
    parser.add_argument('--archive', type=Path, default=RISK)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    frozen = frozen_models(args.root, args.parent, args.lower, args.context_dir, args.tree_dir)
    audit(args.out, args.tree_dir, args.context_dir, paired_samples(args.root, frozen, args.archive))
