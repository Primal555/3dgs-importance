"""Paired comparison of two receivers and two round counts on the same waveforms."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .center_evaluation import metrics, models, validate_budget
from .center_experiment import source
from .center_link import Section, pack, pilot, send, transmit
from .center_reliability import Reliability, evidence, third_round
from .center_reliability_experiment import identity
from .range_experiment import write


def ledger(page, streams, length):
    first = validate_budget(page, streams, 'joint', length, True)
    extra = pack(page, streams, 'joint', length, True)[3:]
    return dict(first, third_range=len(extra[0]), third_parent=len(extra[1]),
                third_child=sum(map(len, extra[2:])))


def agreement(obs, logits, target, span, weight):
    """Highest-disagreement 1% by point count. Score the most disputed axis per child."""
    gap, axis = ((obs.tree-obs.direct)*span).abs().max(-1)
    order = gap.argsort(descending=True)
    chosen = weight[order].cumsum(0).clamp_max((int(weight.sum())+99)//100)
    w = torch.diff(chosen, prepend=chosen.new_zeros(1))
    i = torch.arange(len(axis))
    better = (obs.direct-target).abs()[i,axis] < (obs.tree-target).abs()[i,axis]
    correct = (logits[i,axis] > 0) == better
    return float((w*correct[order]).sum()/w.sum())


def summary(obs, model, target, span, weight, track=None):
    outputs = [obs.fuse(), obs.fuse(model)]
    result = {}
    for tag, (pred, logits) in zip(('original', 'checked'), outputs):
        m = metrics(pred, target, span, weight)
        if obs.features is not None:
            m['agreement'] = agreement(obs, logits, target, span, weight)
        result[tag] = m
    if track is None:
        track = int(((outputs[0][0]-target)*span).norm(dim=1).argmax())
    result['two_round_worst'] = dict(
        child=track, page=track//4, points=int(weight[track]),
        errors={k: ((v[track]-target[track])*span).tolist()
                for k,v in [('tree',obs.tree),('direct',obs.direct),
                            ('original',outputs[0][0]),('checked',outputs[1][0])]},
        direct_weights=[logits[track].sigmoid().tolist() for _, logits in outputs]
                       if obs.features is not None else None)
    return result, track


@torch.no_grad()
def evaluate(root, base, parent, run, scene):
    frozen = identity(parent)
    plan = json.loads((run/'plan.json').read_text(encoding='utf8'))
    checkpoint = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
    done = json.loads((run/'complete.json').read_text(encoding='utf8'))
    if plan['frozen'] != frozen or checkpoint['step'] != done['best_step']:
        raise ValueError('incompatible frozen network or reliability checkpoint')
    head = Reliability().eval()
    head.load_state_dict(checkpoint['model'])
    tx, tx_ranges = models(parent, base)
    rx, rx_ranges = models(parent, base)
    tx_tables, rx_tables = tx.tables(), rx.tables()
    teacher = scene == 'teacher'
    old_path = parent/('budget_truck.json' if teacher else f'centers_{scene}.json')
    old = json.loads(old_path.read_text(encoding='utf8'))
    x, sizes, weight, span, fingerprint = source(root, 'truck' if teacher else scene,
                                                'teacher' if teacher else 3, 838473)
    if (old['layout_sha256'] != fingerprint or old['model_sha256'] != frozen['checkpoint']
            or old['points'] != int(weight.sum())):
        raise ValueError('not paired with previous joint run')
    layout, remote = Section(sizes), Section(sizes.clone())
    target = x[layout.valid]
    report = dict(scene=scene, scope=old['scope'], layout_sha256=fingerprint, points=old['points'],
                  model_sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),
                  parent_sha256=frozen['checkpoint'], ledger={}, rows=[])
    # Reproduce the previous trial order, including its noiseless sample.
    streams, previous = None, None
    for record in ([dict(snr=None)] if teacher else old['rows']):
        snr = record['snr']
        if streams is None or snr != previous:
            streams = transmit(tx, tx_ranges, layout, x, tx_tables, snr)
            previous = snr
            for k in (6, 9):
                report['ledger'][str(k)] = ledger(layout, streams, k)
        if teacher:
            break
        seed = record['seed']*32
        power = pilot(x, seed, snr)
        if power != record['pilot_power']:
            raise ValueError('pilot mismatch')
        row = dict(snr=snr, seed=record['seed'], pilot_power=power)
        for k in (6, 9):
            wave = send(layout, streams, 'joint', k, True, seed, snr)
            third = third_round(layout, streams, k, seed, snr)
            if (len(wave)+32 != sum(old['ledger'][f'joint{k}'].values())
                    or len(wave)+len(third)+32 != sum(report['ledger'][str(k)].values())):
                raise ValueError('message budget mismatch')
            pair, track = {}, None
            for tag, extra in (('two', None), ('three', third)):
                obs = evidence(rx, rx_ranges, remote, rx_tables, wave, power, k, extra)
                pair[tag], track = summary(obs, head, target, span, weight, track)
            for key in ('rmse','tail_rms','maximum'):
                if abs(record[f'joint{k}'][key] - pair['two']['original'][key]) > 1.e-7:
                    raise ValueError(f'joint control mismatch in {key}')
            row[str(k)] = pair
        report['rows'].append(row)
        if len(report['rows']) % 8 == 1:
            print(scene, snr, 'two and three rounds, original and checked',
                  [round(row['9'][tag][mode]['rmse'], 7) for tag in ('two','three')
                   for mode in ('original','checked')], flush=True)
    write(run/old_path.name, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name in ('teacher','truck','playroom','drjohnson'):
        evaluate(args.root, args.ranges, args.parent, args.run, name)
