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


def variants(joint=False):
    yield 'base', 0, False
    if not joint:
        yield 'range', 0, True
    for k in ((9,) if joint else (3, 6, 9)):
        yield 'repeat', k, True
        yield 'absolute', k, True
    if joint:
        yield 'joint', 6, True
        yield 'joint', 9, True


@torch.no_grad()
def validate_budget(page, streams, mode, k, again):
    kind = 'base' if mode == 'range' else mode
    sections = pack(page, streams, kind, k, again)
    ledger = dict(pilot=32, root=len(sections[0]), details=len(sections[1]), ranges=len(sections[2]),
                  range_copy=len(sections[2]) if again else 0, extra=sum(map(len, sections[3+int(again):])))
    if mode == 'joint':
        if len(sections[4]) != int(page.valid.sum())*9:
            raise ValueError('unexpected repeated root occupancy')
        k += 3
    if ledger['extra'] != int(page.valid.sum())*3*k:
        raise ValueError('unexpected prefix occupancy')
    for z in sections:
        if z.numel() and abs(float(z.double().square().sum()/len(z))-1.) > 2.e-5:
            raise ValueError('unexpected complex symbol energy')
    return ledger


@torch.no_grad()
def evaluate(root, run, base, name, draws, reference=None):
    # Two separate instances, no state from the source is available at the receiver.
    tx, tx_ranges = models(run, base)
    rx, rx_ranges = models(run, base)
    tables = tx.tables()
    references = rx.tables()
    plan = json.loads((run/'plan.json').read_text(encoding='utf8'))
    joint = plan['version'] == 'center_joint_v2'
    if reference is not None:
        old_plan = json.loads((reference/'plan.json').read_text(encoding='utf8'))
        if (not joint or old_plan['version'] != 'center_jscc_v1'
                or plan['layout_sha256'] != old_plan['layout_sha256']):
            raise ValueError('expected a v1 reference trained with the same layouts')
        ref_tx, ref_tx_ranges = models(reference, base)
        ref_rx, ref_rx_ranges = models(reference, base)
        old_tables, old_refs = ref_tx.tables(), ref_rx.tables()
    data = source(root, 'truck' if name == 'teacher' else name, 'teacher' if name == 'teacher' else 3, 838473)
    centers, sizes, weight, span, fingerprint = data
    layout = Section(sizes)
    target = centers[layout.valid]
    if name != 'teacher':
        old = json.loads((base/f'geometry_{name}.json').read_text(encoding='utf8'))
        if old['layout_sha256'] != fingerprint or old['points'] != int(weight.sum()):
            raise ValueError('source layout differs from the saved geometry experiment')
    report = dict(scope='upper geometry only, public page sizes and prefix mode, normalized source frame',
                  version=plan['version'], pilot='physical for mapper, effective after combining for likelihood',
                  model_sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),
                  scene=name, layout_sha256=fingerprint, pages=len(sizes), points=int(weight.sum()),
                  subcenters=len(target), ledger={}, rows=[])
    if reference is not None:
        report['reference_sha256'] = hashlib.sha256((reference/'best.pt').read_bytes()).hexdigest()
    if joint:
        report['joint_budget'] = dict(parent_per_axis=3*len(target),
                                       direct_per_axis={'joint6': 6*len(target), 'joint9': 9*len(target)})
    start = time.monotonic()
    channels = (None, 5., 6.25, 7.5, 8.37, 10., 12.5, 15.) if joint else (None, 5., 7.5, 10., 15.)
    for snr in channels:
        streams = transmit(tx, tx_ranges, layout, centers, tables, snr)
        for key, k, again in variants(joint):
            report['ledger'][key+str(k)] = validate_budget(layout, streams, key, k, again)
        costs = {tag: sum(parts.values()) for tag, parts in report['ledger'].items()}
        if joint and not (costs['joint6'] == costs['absolute9'] == costs['repeat9']
                          == costs['joint9']-9*len(target)):
            raise ValueError('unequal joint and control budgets')
        if reference is not None:
            old_streams = transmit(ref_tx, ref_tx_ranges, layout, centers, old_tables, snr)
            for mode in ('repeat', 'absolute'):
                key = mode+'9'
                report['ledger']['v1_'+key] = validate_budget(layout, old_streams, mode, 9, True)
                if report['ledger'][key] != report['ledger']['v1_'+key]:
                    raise ValueError('reference budget mismatch')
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
            low = None
            for key, k, again in variants(joint):
                tag = key+str(k)
                mode = 'base' if key == 'range' else key
                wave = send(layout, streams, mode, k, again, draw, snr)
                if shared is None:
                    shared = wave
                if not torch.equal(shared, wave[:len(shared)]):
                    raise ValueError('primary observations are not paired')
                if len(wave)+32 != sum(report['ledger'][tag].values()):
                    raise ValueError('waveform cost mismatch')
                if tag == 'joint6':
                    low = wave
                elif tag == 'joint9' and not torch.equal(low, wave[:len(low)]):
                    raise ValueError('joint prefixes differ')
                pred = receive(rx, rx_ranges, Section(sizes), references, wave, power, mode, k, again)
                row[tag] = metrics(pred, target, span, weight)
                if reference is not None and mode in ('repeat', 'absolute'):
                    old_wave = send(layout, old_streams, mode, k, again, draw, snr)
                    if len(old_wave) != len(wave):
                        raise ValueError('reference waveform length mismatch')
                    old_pred = receive(ref_rx, ref_rx_ranges, Section(sizes), old_refs,
                                       old_wave, power, mode, k, again)
                    row['v1_'+tag] = metrics(old_pred, target, span, weight)
                if name == 'playroom' and seed == 878121:
                    e = (pred-target)*span
                    row[tag]['page_228_max_error'] = float(e[228*4:229*4].abs().max())
            report['rows'].append(row)
            modes = ('base0','repeat9','absolute9') + (('joint6','joint9') if joint else ())
            print(name, snr, seed, '/'.join(modes),
                  [round(row[k]['rmse'], 7) for k in modes],
                  'sec',round(time.monotonic()-start,1),flush=True)
    write(run/f'centers_{name}.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='re-evaluate both v1 controls with the same pilot handling')
    parser.add_argument('--scenes', nargs='+', default=('teacher','truck','playroom','drjohnson'))
    parser.add_argument('--draws', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for scene in args.scenes:
        evaluate(args.root, args.run, args.ranges, scene, args.draws, args.reference)
