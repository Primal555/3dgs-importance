"""Fit fixed-cost JSCC detail curves against the projected motion of their descendants."""
import argparse
import copy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .center_detail import lengths_for, normalize, detail_network
from .center_link import noise, pilot
from .center_screen import point_metrics
from .center_screen_experiment import load, read
from .lower_jscc import network
from .pair_frame import source_order
from .range_experiment import ENDPOINT, TRAIN, scene_data, tier_vector, write
from .sibling_geometry_audit import cameras
from .sibling_position_channel import RATES, analyze, tree_sizes


def scene(root, name, tier, seed):
    raw, _, geom, grid, order = scene_data(root, name)
    del raw
    q = tier_vector(root, grid, geom, order, tier, seed)
    ids, _, counts = source_order(q)
    return analyze(grid[ids]/65535., counts)[:8], counts, geom


def band_weights(diagonal, counts):
    """Diagonal of the camera quadratic form for an isolated unit displacement per band."""
    groups, pages = tree_sizes(counts)
    weights = diagonal.numpy()
    result = []
    for sizes, capacity in ((groups, 8), (pages, 128)):
        data = np.zeros((len(sizes), capacity, 3))
        data[np.arange(capacity) < sizes[:, None]] = weights
        for depth in range(capacity.bit_length()-1):
            step = 1 << depth
            mass = np.clip(sizes[:, None]-np.arange(0, capacity, step), 0, step)
            left, right = mass[:, ::2], mass[:, 1::2]
            active = right > 0
            part = (right[active]/(left+right)[active])[:, None]
            a, b = data[:, ::2], data[:, 1::2]
            # The left subtree translates by right / total, the right by -left / total.
            mat = a[active]*part**2 + b[active]*(1.-part)**2
            result.append(torch.from_numpy(mat).float())
            if len(result) == 8:
                return result
            data = a+b
        weights = data[:, 0]


def samples(root, upper):
    paths = read(Path(__file__).resolve().parents[1]/'configs/attribute_context_three_scenes.json')
    meta = read(upper/'metrics/views.json')
    rec = load(root/'output'/ENDPOINT/'checkpoints/final.pt')['plan']['scene_records']
    data = {}
    for i, name in enumerate(TRAIN):
        raw, _, geom, grid, order = scene_data(root, name)
        src = next(s['source'] for s in paths['scenes'] if s['name'] == name)
        for split, t in (('train', 3), ('validation', 4)):
            selected = meta[name+'_'+split]
            if not set(selected).issubset(rec[name][split+'_view_names']):
                raise ValueError('camera split changed')
            views = cameras(root/src, dict(rec[name], test_view_names=selected))
            q = tier_vector(root, grid, geom, order, 3, 42+100*i+t)
            if hashlib.sha256(q.tobytes()).hexdigest() != meta[f'{name}_{t}']:
                raise ValueError('incorrect layout')
            ids, _, counts = source_order(q)
            values = analyze(grid[ids]/65535., counts)
            mat = point_metrics(raw[order[ids], :11], views)
            diag = mat[:, 0].diagonal(dim1=1, dim2=2)
            weights = band_weights(diag, counts)
            for j, v in enumerate(values[:8]):
                sizes = lengths_for(counts, j, len(v))
                unit, logs = normalize(v, sizes)
                scale = torch.repeat_interleave(logs.exp2()/65535., sizes, dim=0)
                # Derivative of signed world offset w.r.t. normalized network input.
                pixel2 = weights[j]*(2*scale*geom.span).square()/(2 << j)
                data[split,i,j] = (unit.flatten(), pixel2.flatten())
            print('prepared', name, split, flush=True)
    return data


def evaluate(curve, samples_, snr, seed, baseline=False):
    x, weight = samples_
    table = curve.dictionary()
    iq = curve.encode(x, table)
    y = iq + noise(iq, seed, snr)
    power = pilot(x, seed, snr)
    pred = curve.decode(y, table, power)[..., 0] if baseline else curve.estimate(y, table, power)
    err = (pred-x).square()
    return torch.log1p(weight*err).mean(), err.mean(), (weight*err).mean()


@torch.no_grad()
def validate(curve, cases, baseline=False):
    return torch.stack([torch.stack(evaluate(curve, *v, baseline=baseline)) for v in cases])


def fit(root, upper, archive, out, steps=800, *, balanced=False):
    run = out/('balanced' if balanced else 'learned')
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(64)
    net = network()
    if balanced:
        parent = load(out/'learned/final.pt')
        net.load_state_dict({k: v for k, v in parent.items() if int(k.split('.')[0]) >= 2}, strict=False)
    old = detail_network()
    old.load_state_dict(load(archive/'details/final.pt'))
    data = samples(root, upper)
    write(run/'plan.json', dict(seed=64, scenes=TRAIN, views=read(upper/'metrics/views.json'),
          rates=RATES[:8], batch=512, steps_per_band=steps, snr='continuous 5 to 15 dB',
          levels=[0, 1] if balanced else list(range(8)),
          objective=('log projected loss + log normalized displacement MSE' if balanced else
                     'log1p isolated projected shift squared + normalized displacement MSE'),
          validation='paired validation layouts, geometric mean of both ratios' if balanced else
                     'two unseen layouts, paired pilot and AWGN, mean relative projected loss',
          columns=['log1p_pixel2', 'unit_mse', 'pixel2']))
    start = time.monotonic()
    report = []
    for j in range(2 if balanced else len(net)):
        curve = net[j]
        rng = torch.Generator().manual_seed(741+j)
        curve.initialize(torch.cat([data['train', i, j][0] for i in range(len(TRAIN))]))
        opt = torch.optim.AdamW(curve.parameters(), lr=.003, weight_decay=0.)
        cases = []
        for i in range(len(TRAIN)):
            samples_ = data['validation', i, j]
            idx = torch.randint(len(samples_[0]), (2048,), generator=rng)
            for snr in (5., 8.37, 10., 15.):
                cases.append((tuple(x[idx] for x in samples_), snr, 5240000+1000*j+64*len(cases)))
        reference = validate(old[j], cases, True)
        best = float('inf')
        trace = []
        for step in range(1, steps+1):
            pool = data['train', (step-1)%len(TRAIN), j]
            idx = torch.randint(len(pool[0]), (512,), generator=rng)
            db = 5.+10.*torch.rand((), generator=rng).item()
            opt.zero_grad(set_to_none=True)
            projected, unit, _ = evaluate(curve, tuple(x[idx] for x in pool), db, 6300000+50000*j+32*step)
            loss = (projected.clamp_min(1.e-12).log() + unit.clamp_min(1.e-12).log()
                    if balanced else projected + unit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(curve.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step % 200 and step != steps:
                continue
            val = validate(curve, cases)
            ratios = (val/reference.clamp_min(1.e-14)).mean(0).tolist()
            trace.append(dict(step=step, ratios=ratios, metrics=val.tolist()))
            score = (ratios[0]*ratios[1])**.5 if balanced else ratios[0]
            if score < best:
                best, chosen = score, copy.deepcopy(curve.state_dict())
                selected = trace[-1]
        curve.load_state_dict(chosen)
        report.append(dict(level=j, selected=selected['step'], ratios=selected['ratios']))
        write(run/f'level_{j}.json', dict(reference=reference.tolist(), trace=trace))
        print(report[-1], round(time.monotonic()-start, 1), flush=True)
    torch.save(net.state_dict(), run/'final.pt')
    write(run/'complete.json', report)
    if balanced:
        select_bands(out)


def select_bands(out):
    """Start from the fixed-budget model and retain a refit only if its validation score improves."""
    reference = read(out/'learned/complete.json')
    refit = read(out/'balanced/complete.json')
    net, alternative = network(), network()
    net.load_state_dict(load(out/'learned/final.pt'))
    alternative.load_state_dict(load(out/'balanced/final.pt'))
    selected = []
    for row in refit:
        j = row['level']
        a, b = row['ratios'][:2]
        c, d = reference[j]['ratios'][:2]
        if a*b < c*d:
            net[j] = alternative[j]
            selected.append(j)
    torch.save(net.state_dict(), out/'balanced/selected.pt')
    write(out/'balanced/selection.json', dict(replaced=selected,
          criterion='geometric mean of projected and unit validation loss ratios'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    p.add_argument('--upper', type=Path, default=Path('output/center_screen_stages_20261212'))
    p.add_argument('--balanced', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(3)
    fit(args.root, args.upper, args.archive, args.out, balanced=args.balanced)
