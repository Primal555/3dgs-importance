"""Paired lower-tree diagnostics under the frozen six-symbol upper refinement."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .center_detail import (decode_logs, detail_network, normalize, receive_details,
                            transmit_details, unpack_details)
from .center_full_render import digest
from .center_link import pilot
from .center_refinement_experiment import render_prediction
from .center_screen_experiment import load, original, read
from .center_screen_render import setup
from .lower_jscc import decode, network, supplement
from .lower_experiment import scene
from .lower_precision import ScalePrecision
from .range_experiment import write


@torch.no_grad()
def interventions(values, counts, ranges, wire, received, power):
    """Evaluator-only replacement of one factor at a time in the received displacement."""
    exact_scale, exact_offset = [], []
    for j, sizes, r, _ in unpack_details(wire, counts):
        _, logs = normalize(values[j], sizes)
        rx_logs = decode_logs(ranges, j, sizes, r, power)
        ratio = torch.repeat_interleave((rx_logs-logs).exp2(), sizes, dim=0).numpy()
        exact_scale.append(received[j]/ratio)
        exact_offset.append(values[j]*ratio)
    return dict(ideal_ranges=exact_scale, ideal_displacements=exact_offset)


@torch.no_grad()
def run(root, archive, upper, out, stages, seed, views):
    dest = out/f'render_{seed}_{views}'
    dest.mkdir(parents=True, exist_ok=True)
    batch, span, fixed, render, _ = setup(root, archive, seed, views)
    draw = seed*64
    centers, fields, parent = render_prediction(root, upper, 'budget_6', batch, span, draw)
    baseline = read(upper/f'render_{seed}_{views}'/'budget_6.json')
    ledger = dict(fixed, **fields)
    if ledger != baseline['fields'] or parent != baseline['model']:
        raise ValueError('upper control or fixed payload changed')
    values, counts, geom = scene(root, 'truck', 'teacher', 0)
    _, ranges, _, info = original(root)
    lower = detail_network()
    lower.load_state_dict(load(archive/'details/final.pt'))
    power = pilot(batch[0], draw, 10.)
    diagnostic = {}
    if any(name in ('ideal_ranges', 'ideal_displacements') for name in stages):
        wire = transmit_details(lower, ranges, values, counts, 10., draw+16)
        old = receive_details(lower, ranges, wire, counts, power)
        diagnostic = interventions(values, counts, ranges, wire, old, power)
    for name in stages:
        path = dest/(name+'.json')
        if path.exists():
            raise FileExistsError(path)
        print('rendering', name, flush=True)
        record = dict(name=name, seed=seed, snr=10., parent=parent, uses=None,
                      scope='Truck upper budget_6, evaluator-only intervention')
        if name == 'ideal_world':
            quality = render(centers, world=np.r_[geom.lower.numpy(), geom.span.numpy()])
        elif name in diagnostic:
            quality = render(centers, bands=diagnostic[name])
        elif name in ('learned', 'balanced', 'precision_1', 'precision_2', 'precision_3'):
            tx, rx = network(), network()
            path_model = out/('balanced/selected.pt' if name == 'balanced' else 'learned/final.pt')
            for net in (tx, rx):
                net.load_state_dict(load(path_model))
            alternative = transmit_details(tx, ranges, values, counts, 10., draw+16)
            if len(alternative) != fixed['lower']:
                raise ValueError('fixed-rate comparison changed cost')
            costs = ledger.copy()
            options = {}
            if name.startswith('precision_'):
                k = int(name[-1])
                a, b = ScalePrecision(), ScalePrecision()
                check = out/'precision/best.pt'
                if read(out/'precision/plan.json')['range_model'] != info['range_model']:
                    raise ValueError('range encoder mismatch')
                for m in (a,b):
                    m.load_state_dict(load(check))
                extra = supplement(a, values, counts, k, 10., draw+40)
                options = dict(precision=b, extra=extra, k=k)
                costs['range_refinement'] = len(extra)
                record['precision'] = digest(check)
            bands = decode(rx, ranges, alternative, counts, power, **options)
            quality = render(centers, bands=bands)
            record.update(scope='Truck shared layout, known block sizes', model=digest(path_model),
                          fields=costs, uses=sum(costs.values()))
        else:
            raise ValueError('unknown lower-tree experiment')
        write(path, dict(record, **quality))
        print(name, quality['source_psnr'], quality['photo_psnr'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    parser.add_argument('--upper', type=Path, default=Path('output/center_screen_stages_20261212'))
    parser.add_argument('--seed', type=int, default=2211)
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('stages', nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.root, args.archive, args.upper, args.out, args.stages, args.seed, args.views)
