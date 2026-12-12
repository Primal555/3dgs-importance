"""Matched sampling experiment for the shared displacement receiver."""
import argparse
import copy
import time
from collections import Counter
from pathlib import Path

import torch

from .center_full_render import digest
from .center_screen_experiment import load, read
from .point_value_experiment import identity, load_receiver
from .range_experiment import write
from .receiver_risk_experiment import CONTEXT, TREE
from .receiver_world_risk import WorldCorrection
from .shared_displacement import SplitTrust
from .shared_split_experiment import (POINT, combine, leaf_cost, split_costs, split_example,
                                      subtrees, validate)


ARMS = ('fixed', 'refresh', 'paired')


def check_plan(data):
    plan = read(data/'plan.json')
    if plan['frozen'] != identity(TREE, CONTEXT):
        raise ValueError('receiver inputs changed')
    seeds, layouts = set(), set()
    for job in plan['jobs']:
        if job['layout'] in layouts:
            raise ValueError('layout reused')
        layouts.add(job['layout'])
        for j in range(len(job['snrs'])):
            for k in range(job['repeats']):
                draw = job['seed']+(32*j+k)*64
                for s in (draw, draw+100000000):
                    if s % 64 or s in seeds:
                        raise ValueError('overlapping channel noise')
                    seeds.add(s)
    return plan['jobs']


def read_rows(data, job, follow=False):
    directory = data/job['split']/str(job['layout'])
    path = directory/'rows.json'
    while follow and not path.exists():
        time.sleep(3)
    rows = read(path)
    if len(rows) != job['repeats']*len(job['snrs']):
        raise ValueError('incomplete noise group')
    groups = [[] for _ in job['snrs']]
    for i, r in enumerate(rows):
        j, k = divmod(i, job['repeats'])
        if (any(r[key] != job[key] for key in ('layout', 'scene', 'split'))
                or (r['window'], r['repeat']) != (j, k) or r['snr'] != job['snrs'][j]
                or r['seed'] != job['seed']+(32*j+k)*64):
            raise ValueError('unmatched channel draw')
        if k and any(r[key] != groups[j][0][0][key] for key in
                     ('points', 'start', 'gain_uses', 'geometry_fields')):
            raise ValueError('noise changed the source or symbol count')
        groups[j].append((r, directory/f'{i}.pt'))
    return groups


def unpack(path):
    x, c, state = load(path)
    return x, c, WorldCorrection(**state)


def pair_candidates(a, b, shifts):
    """Find beneficial and harmful realizations of exactly the same source axis.

    Each cell is one draw's isolated squared error change at full acceptance.
    Rank pairs by candidate disagreement and impact, with logarithms to avoid
    a single gross outlier monopolizing the supplementary samples.
    """
    if a.ndim != 2 or len(a) < 2 or a.shape != b.shape or shifts.shape != a.shape:
        raise ValueError('need corresponding axes under multiple noise draws')
    cost = a+b
    best, ib = cost.min(0)
    worst, iw = cost.max(0)
    axis = torch.where((best < 0) & (worst > 0))[0]
    ids = torch.stack((ib[axis], iw[axis]), 1)*cost.size(1)+axis[:, None]
    conflict = shifts.flatten()[ids].amax(1)
    priority = (128.*conflict).log1p()*(worst[axis]-best[axis]).log1p()
    return ids, priority


def schedule(a, b, first, pairs, priority, steps, generator):
    """Use the historical marginal sampling rule, replacing one quarter with pairs."""
    magnitude = a+b.abs()
    weights = (magnitude/(1.+a).sqrt()).double()
    coeff = torch.stack((a, b), 1)/magnitude[:, None].clamp_min(1.e-30)

    def draw(prob, n):
        return torch.multinomial(prob, steps*n, replacement=True, generator=generator).view(steps, n)

    fixed = first[draw(weights[first], 1024)]
    refresh = draw(weights, 1024)
    if not len(pairs) or priority.sum() <= 0:
        raise ValueError('no opposite outcomes in the paired batch')
    selected = pairs[draw(priority.double(), 128)].flatten(1)
    paired = torch.cat((refresh[:, :768], selected), 1)
    return dict(fixed=fixed, refresh=refresh, paired=paired), coeff


def collect(groups, ranker):
    chunks, trees, initial, pairs, priority = [], [], [], [], []
    counter = Counter()
    offset = 0
    for group in groups:
        features, costs, changes, versions = [], [], [], []
        paths = None
        for info, path in group:
            x, c, world = unpack(path)
            batch, shift = split_example(ranker, x, c, world)
            f, change, error, rows, weights = batch
            if paths is None:
                paths = rows, weights
                # The complete subtree indices are shared across noise realizations.
                pieces = [(ids, sub.rows, sub.weights) for ids, sub in subtrees(world)]
            if not torch.equal(rows, paths[0]) or not torch.equal(weights, paths[1]):
                raise ValueError('unmatched source tree')
            pos, forest = 0, []
            for ids, idx, w in pieces:
                forest.append((f.view(-1, 3, SplitTrust.width)[ids].flatten(0, 1),
                               change[ids], error[pos:pos+len(idx)], idx, w))
                pos += len(idx)
            if weights[pos:].any():
                raise ValueError('incomplete training tree')
            versions.append(forest)
            features.append(f)
            costs.append(split_costs(change, error, rows, weights))
            changes.append(shift)
        trees.append(versions)
        a, b = (torch.stack(v) for v in zip(*costs))
        shifts = torch.stack(changes)
        ids, prob = pair_candidates(a, b, shifts)
        for label, sl in (('fixed', slice(1)), ('refresh', slice(None))):
            large = shifts[sl] >= .1
            harm = (a[sl]+b[sl]) > 0
            counter.update({label+'_axes': large.numel(), label+'_large': int(large.sum()),
                            label+'_large_harmful': int((large & harm).sum()),
                            label+'_very_large': int((shifts[sl] >= .25).sum())})
        sides = shifts.flatten()[ids]
        large_pairs = sides.amax(1) >= .1
        weak_side = sides.amin(1)
        large = shifts >= .1
        both = (large & (a+b > 0)).any(0) & (large & (a+b < 0)).any(0)
        counter.update(pairs=len(ids), large_pairs=int(large_pairs.sum()),
                       both_large=int((weak_side >= .1).sum()), any_both_large=int(both.sum()),
                       weak_counterpart=int((large_pairs & (weak_side < .001)).sum()))
        pairs.append(ids+offset)
        priority.append(prob)
        initial.append(torch.arange(a.shape[1])+offset)
        offset += a.numel()
        chunks.extend(zip(features, a, b, shifts))
    x, a, b, shift = map(torch.cat, zip(*chunks))
    return (x, a, b, shift, trees, torch.cat(initial), torch.cat(pairs),
            torch.cat(priority), counter)


def update(net, optimizer, batch, features, coeff):
    a, b = coeff.unbind(1)
    t = net(features)
    loss = leaf_cost(net, batch).mean().log1p()+(t*(a*t+b)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


def train_group(groups, ranker, models, optimizers, steps, rng):
    x, a, b, shift, forests, first, pairs, priority, counts = collect(groups, ranker)
    draws, coeff = schedule(a, b, first, pairs, priority, steps, rng)
    for name, idx in draws.items():
        mask = shift[idx] >= .1
        counts[name+'_large_draws'] = int(mask.sum())
        counts[name+'_unique_large_draws'] = int(idx[mask].unique().numel())
        counts[name+'_large_harmful_draws'] = int((mask & (a[idx]+b[idx] > 0)).sum())
    # Match the clean source subtrees across arms and the AWGN between the two refresh arms.
    choices = [(i, j) for i, variants in enumerate(forests) for j in range(len(variants[0]))]
    selected = torch.randint(len(choices), (steps, 4), generator=rng)
    noise = torch.randint(len(groups[0]), (steps, 4), generator=rng)
    for step, (trees, variants) in enumerate(zip(selected.tolist(), noise.tolist())):
        sources = [choices[k] for k in trees]
        fixed = combine([forests[i][0][j] for i, j in sources])
        fresh = combine([forests[i][v][j] for (i, j), v in zip(sources, variants)])
        for name, net in models.items():
            idx = draws[name][step]
            update(net, optimizers[name], fixed if name == 'fixed' else fresh, x[idx], coeff[idx])
    return counts


def groups_for(data, jobs, follow):
    result = []
    for job in jobs:
        result.extend(read_rows(data, job, follow))
    return result


def calibrate(groups, ranker):
    # All arms see the same first realizations when standardizing receiver features.
    features = [split_example(ranker, *unpack(group[0][1]))[0][0] for group in groups]
    x = torch.cat(features)
    torch.manual_seed(942)
    net = SplitTrust()
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0).clamp_min(.01))
    return net


def fit(data, out, steps, follow):
    jobs = check_plan(data)
    out.mkdir(parents=True, exist_ok=False)
    train = [j for j in jobs if j['split'] == 'train']
    valid = groups_for(data, [j for j in jobs if j['split'] == 'valid'], follow)
    ranker = load_receiver(POINT, TREE, CONTEXT)[0]
    validation = [split_example(ranker, *unpack(g[0][1]))[0] for g in valid]
    val_rows = [g[0][0] for g in valid]
    first = groups_for(data, [j for j in train if j['wave'] == 0], follow)
    base = calibrate(first, ranker)
    models = {name: copy.deepcopy(base) for name in ARMS}
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=.002)
                  for name, net in models.items()}
    records = {}
    for name in ARMS:
        (out/name).mkdir()
        records[name] = dict(frozen=identity(TREE, CONTEXT), point=digest(POINT/'value.pt'),
                             arm=name, seed=942, steps=0, trees_per_batch=4, batch=1024,
                             selection='Mean normalized XYZ MSE of unfiltered validation windows',
                             paired_draws=256 if name == 'paired' else 0,
                             best=None, trace=[], rows=list(val_rows))
    rng = torch.Generator().manual_seed(942)
    coverage = []
    for wave in sorted({j['wave'] for j in train}):
        layout = [j for j in train if j['wave'] == wave]
        groups = first if not wave else groups_for(data, layout, follow)
        counts = Counter()
        # Interleave conditions and scenes throughout each pass through the new data.
        ordered = sorted(groups, key=lambda g: (g[0][0]['snr'], g[0][0]['scene']))
        for k in range(4):
            subset = ordered[k::4]
            counts.update(train_group(subset, ranker, models, optimizers, steps, rng))
        coverage.append(dict(wave=wave, **counts))
        write(out/'coverage.json', coverage)
        for name, model in models.items():
            entry = records[name]
            entry['steps'] += 4*steps
            entry['rows'].extend(r for group in groups for r, _ in
                                 (group[:1] if name == 'fixed' else group))
            row = dict(step=entry['steps'], **validate(model, validation))
            entry['trace'].append(row)
            if entry['best'] is None or row['mse'] < entry['best']['mse']:
                entry['best'] = row
                torch.save(model.state_dict(), out/name/'split.pt')
                entry['sha256'] = digest(out/name/'split.pt')
            write(out/name/'selection.json', entry)
            print(name, row, flush=True)
    # Select a receiver before any held-out measurements are opened.
    scores = {name: r['best'] for name, r in records.items()}
    best = min(scores, key=lambda k: scores[k]['mse'])
    write(out/'selection.json', dict(scores=scores, selected=best,
                                     checkpoints={k: r['sha256'] for k, r in records.items()}))
    print('selected', best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256, help='Updates per eight source windows')
    parser.add_argument('--follow', action='store_true', help='Consume completed layouts during generation')
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.data, args.out, args.steps, args.follow)
