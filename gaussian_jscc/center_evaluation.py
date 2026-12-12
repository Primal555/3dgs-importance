"""Independent upper-geometry evaluation. No other scene sections are transmitted."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .center_experiment import load_ranges, source
from .center_jscc import CenterJSCC
from .center_link import Section, pack, pilot, receive, send, transmit
from .range_experiment import write


def models(run, base):
    plan = json.loads((run/'plan.json').read_text(encoding='utf8'))
    done = json.loads((run/'complete.json').read_text(encoding='utf8'))
    checkpoint = torch.load(run/'best.pt', weights_only=True, map_location='cpu')
    ranges, identity = load_ranges(base)
    if plan['ranges'] != identity or checkpoint['step'] != done['best_step']:
        raise ValueError('mismatched shared model')
    net = CenterJSCC()
    net.load_state_dict(checkpoint['model'], strict=True)
    return net.eval(), ranges


def metrics(pred, target, span, weight):
    if pred.shape != target.shape or not torch.isfinite(pred).all():
        raise ValueError('invalid decoded subcenters')
    e = ((pred-target)*span).double().norm(dim=1)
    count = int(weight.sum())
    order = torch.argsort(e, descending=True)
    tail = torch.cumsum(weight[order], 0).clamp_max((count+99)//100)
    w = torch.diff(tail, prepend=tail.new_zeros(1))
    worst = int(order[0])
    return dict(rmse=float((e.square()@weight.double()/count).sqrt()),
                tail_rms=float((e[order].square()@w.double()/w.sum()).sqrt()),
                maximum=float(e[worst]), worst_page=worst//4, worst_points=int(weight[worst]),
                worst_axis_error=float(((pred-target)*span).abs().max()))


def variants():
    yield 'base', 0, False
    yield 'range', 0, True
    for k in (3, 6, 9):
        yield 'repeat', k, True
        yield 'absolute', k, True


@torch.no_grad()
def validate_budget(page, streams, mode, k, again):
    kind = 'base' if mode == 'range' else mode
    sections = pack(page, streams, kind, k, again)
    ledger = dict(pilot=32, root=len(sections[0]), details=len(sections[1]), ranges=len(sections[2]),
                  range_copy=len(sections[2]) if again else 0, extra=sum(map(len, sections[3+int(again):])))
    if ledger['extra'] != int(page.valid.sum())*3*k:
        raise ValueError('unexpected prefix occupancy')
    for z in sections:
        if z.numel() and abs(float(z.double().square().sum()/len(z))-1.) > 2.e-5:
            raise ValueError('unexpected complex symbol energy')
    return ledger


@torch.no_grad()
def evaluate(root, run, base, name, draws):
    # Two separate instances, no state from the source is available at the receiver.
    tx, tx_ranges = models(run, base)
    rx, rx_ranges = models(run, base)
    tables = tx.tables()
    references = rx.tables()
    data = source(root, 'truck' if name == 'teacher' else name, 'teacher' if name == 'teacher' else 3, 838473)
    centers, sizes, weight, span, fingerprint = data
    layout = Section(sizes)
    target = centers[layout.valid]
    if name != 'teacher':
        old = json.loads((base/f'geometry_{name}.json').read_text(encoding='utf8'))
        if old['layout_sha256'] != fingerprint or old['points'] != int(weight.sum()):
            raise ValueError('source layout differs from the saved geometry experiment')
    report = dict(scope='upper geometry only, public page sizes and prefix mode, normalized source frame',
                  model_sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),
                  scene=name, layout_sha256=fingerprint, pages=len(sizes), points=int(weight.sum()),
                  subcenters=len(target), ledger={}, rows=[])
    start = time.monotonic()
    for snr in (None, 5., 7.5, 10., 15.):
        streams = transmit(tx, tx_ranges, layout, centers, tables, snr)
        for key, k, again in variants():
            report['ledger'][key+str(k)] = validate_budget(layout, streams, key, k, again)
        if name == 'teacher':
            # Only the cost depends on this layout. Do not count it as an independent test.
            write(run/'budget_truck.json', report)
            return
        for i in range(1 if snr is None else draws):
            seed = 878114 if snr is None else 878115+i
            # Disjoint RNG streams per trial, common standard noise across protection budgets.
            draw = seed*32
            power = pilot(centers, draw, snr)
            row = dict(seed=seed, snr=snr, pilot_power=power)
            shared = None
            for key, k, again in variants():
                tag = key+str(k)
                mode = 'base' if key == 'range' else key
                wave = send(layout, streams, mode, k, again, draw, snr)
                if shared is None:
                    shared = wave
                if not torch.equal(shared, wave[:len(shared)]):
                    raise ValueError('primary observations are not paired')
                if len(wave)+32 != sum(report['ledger'][tag].values()):
                    raise ValueError('waveform cost mismatch')
                pred = receive(rx, rx_ranges, Section(sizes), references, wave, power, mode, k, again)
                row[tag] = metrics(pred, target, span, weight)
                if name == 'playroom' and seed == 878121:
                    e = (pred-target)*span
                    row[tag]['page_228_max_error'] = float(e[228*4:229*4].abs().max())
            report['rows'].append(row)
            print(name, snr, seed, 'base/repeat9/absolute9',
                  [round(row[k]['rmse'], 7) for k in ('base0','repeat9','absolute9')],
                  'sec',round(time.monotonic()-start,1),flush=True)
    write(run/f'centers_{name}.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+', default=('teacher','truck','playroom','drjohnson'))
    parser.add_argument('--draws', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for scene in args.scenes:
        evaluate(args.root, args.run, args.ranges, scene, args.draws)
