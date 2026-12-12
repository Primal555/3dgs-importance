"""Check isolated detail displacements with held-out mixed layouts and paired AWGN."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .center_detail import detail_network, receive_details, reconstruct, transmit_details
from .center_link import pilot
from .center_screen_experiment import load, original
from .lower_jscc import decode, network, supplement
from .lower_precision import ScalePrecision
from .pair_frame import source_order
from .range_experiment import scene_data, tier_vector, write
from .sibling_position_channel import analyze, tree_sizes


def errors(bands, target, counts, span):
    groups, _ = tree_sizes(counts)
    diff = [x-y for x, y in zip(bands, target)]
    delta = reconstruct(np.zeros(((len(groups)+31)//32, 3)), diff, counts)
    metric = np.linalg.norm(delta*span, axis=1)
    peak = [float(np.max(np.abs(d*span), initial=0.)) for d in diff]
    return dict(rmse=float(np.mean(metric**2)**.5), median=float(np.median(metric)),
                p99=float(np.quantile(metric, .99)), maximum=float(metric.max()),
                peak_axis_per_level=peak,
                off_grid=int(np.count_nonzero((np.abs(delta)*65535. > .5).any(1))))


@torch.no_grad()
def audit(root, archive, out, *, balanced=False):
    _, ranges, _, _ = original(root)
    old = detail_network()
    old.load_state_dict(load(archive/'details/final.pt'))
    learned = network()
    learned.load_state_dict(load(out/'learned/final.pt'))
    if balanced:
        alt = network()
        alt.load_state_dict(load(out/'balanced/selected.pt'))
    else:
        prec = ScalePrecision()
        prec.load_state_dict(load(out/'precision/best.pt'))
    layout_seed = 945084 if balanced else 838473
    records = []
    for name in ('truck', 'playroom', 'drjohnson'):
        raw, _, geom, grid, order = scene_data(root, name)
        del raw
        layout = tier_vector(root, grid, geom, order, 3, layout_seed)
        ids, _, sizes = source_order(layout)
        points = grid[ids]/65535.
        for j in range(4):
            i = (2*j+int(balanced))*len(sizes)//8
            counts = sizes[i:i+32]
            start = sizes[:i].sum()
            truth = analyze(points[start:start+counts.sum()], counts)[:8]
            for db in (None, 5., 8.37, 10., 15.):
                for _ in range(1 if db is None else 3):
                    seed = (45000000 if balanced else 43000000)+64*len(records)
                    p = pilot(geom.span, seed, db)
                    ref = transmit_details(old, ranges, truth, counts, db, seed+16)
                    wave = transmit_details(learned, ranges, truth, counts, db, seed+16)
                    if len(ref) != len(wave):
                        raise ValueError('unexpected cost change')
                    results = dict(baseline=receive_details(old, ranges, ref, counts, p),
                                   learned=decode(learned, ranges, wave, counts, p))
                    row = dict(scene=name, block=i, points=int(counts.sum()), seed=seed,
                               snr=db, lower=len(wave))
                    if balanced:
                        balanced_wire = transmit_details(alt, ranges, truth, counts, db, seed+16)
                        if len(balanced_wire) != len(wave):
                            raise ValueError('unequal budgets')
                        results['balanced'] = decode(alt, ranges, balanced_wire, counts, p)
                    else:
                        for k in (1, 2, 3):
                            extra = supplement(prec, truth, counts, k, db, seed+40)
                            row[f'additional_{k}'] = len(extra)
                            results[f'precision_{k}'] = decode(learned, ranges, wave, counts, p,
                                                              precision=prec, extra=extra, k=k)
                    for key, values in results.items():
                        row[key] = errors(values, truth, counts, geom.span.numpy())
                    records.append(row)
        print(name, len(records), flush=True)
    write(out/('balanced_holdout.json' if balanced else 'lower_holdout.json'), dict(
        scope='Only levels 0 to 7. Four windows of 32 blocks per scene, three draws per noisy condition.',
        layout_seed=layout_seed, rows=records))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    p.add_argument('--balanced', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    audit(args.root, args.archive, args.out, balanced=args.balanced)
