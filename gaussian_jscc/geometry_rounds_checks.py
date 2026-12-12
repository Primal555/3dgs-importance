"""Paired geometry ablations on new layouts. No attribute delivery or image score here."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .center_detail import lengths_for, normalize, transmit_details
from .center_link import pilot
from .center_screen_experiment import original, read
from .geometry_rounds import (detail_rounds, modes, range_round,
                              receive_scales, recover, repeated_ranges)
from .geometry_rounds_render import load_lower, receivers
from .lower_checks import errors
from .lower_jscc import decode, supplement
from .pair_frame import source_order
from .range_experiment import scene_data, tier_vector, write
from .sibling_position_channel import analyze


@torch.no_grad()
def evaluate(net, scale, ranges, heads, third, truth, counts, span, db, seed):
    power = pilot(span, seed, db)
    wave = transmit_details(net, ranges, truth, counts, db, seed+16)
    fine = supplement(scale, truth, counts, 3, db, seed+40)
    baseline = decode(net, ranges, wave, counts, power, precision=scale, extra=fine, k=3)
    target = torch.cat([normalize(v, lengths_for(counts, j, len(v)))[1]
                        for j,v in enumerate(truth)])
    results = {}
    def record(name, values, extra, logs=None):
        entry = errors(values, truth, counts, span.numpy())
        entry['uses'] = len(wave)+len(fine)+extra
        if logs is not None:
            ratio = (torch.cat(logs)-target).exp2()
            entry['scale'] = dict(n=ratio.numel(), above_ten_percent=int(((ratio-1.).abs()>.1).sum()),
                                  worst_factor=float(torch.maximum(ratio, ratio.reciprocal()).max()),
                                  relative_mse=float((ratio-1.).square().mean()))
        results[name] = entry
    record('base', baseline, 0)
    again = repeated_ranges(ranges, truth, counts, db, seed+48)
    other = range_round(third, truth, counts, db, seed+48)
    if len(again) != len(other):
        raise ValueError('unequal scale budgets')
    for name, msg, head in [('global', None, None), ('repeat_scale', again, None),
                            ('scale', other, third)]:
        logs = receive_scales(ranges, scale, wave, counts, power, fine, msg, head)
        record(name, recover(net, wave, counts, power, logs), 0 if msg is None else len(msg), logs)
    for name, (widths, n, repeat) in modes().items():
        messages = detail_rounds(net, heads, truth, counts, db, seed+100000000, widths, rounds=n, repeat=repeat)
        bands = recover(net, wave, counts, power, logs, heads=heads, messages=messages,
                        profile=widths, repeat=repeat)
        record(name, bands, len(other)+sum(map(len,messages)))
    for a,b in (('repeat','complementary'), ('repeat_all','complementary_all')):
        if results[a]['uses'] != results[b]['uses']:
            raise ValueError('unequal displacement budgets')
    return results


def audit(root, lower, out):
    _, ranges, _, info = original(root)
    if read(out/'scale/plan.json')['ranges'] != info['range_model']:
        raise ValueError('different scale encoder')
    net, scale = load_lower(lower)
    third, heads = receivers(net, out, lower)
    rows = []
    layout_seed = 747562
    path = out/'holdout.json'
    if path.exists():
        raise FileExistsError(path)
    for name in ('truck', 'playroom', 'drjohnson'):
        raw, _, geom, grid, order = scene_data(root, name)
        del raw
        q = tier_vector(root, grid, geom, order, 3, layout_seed)
        ids, _, lengths = source_order(q)
        points = grid[ids]/65535.
        for j in range(4):
            i = (2*j+1)*len(lengths)//8
            counts = lengths[i:i+32]
            start = lengths[:i].sum()
            truth = analyze(points[start:start+counts.sum()], counts)[:8]
            for db in (None, 5., 8.37, 10., 15.):
                for _ in range(1 if db is None else 3):
                    seed = 88000000+128*len(rows)
                    result = evaluate(net, scale, ranges, heads, third, truth, counts,
                                      geom.span, db, seed)
                    rows.append(dict(scene=name, block=i, points=int(counts.sum()), snr=db,
                                     seed=seed, results=result))
            print(name, j, len(rows), flush=True)
    write(path, dict(scope='Isolated lower levels 0..7, known block sizes, common pilot excluded',
                     layout_seed=layout_seed, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--lower', type=Path, default=Path('output/lower_jscc_truck_playroom_20261212'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.root, args.lower, args.out)
