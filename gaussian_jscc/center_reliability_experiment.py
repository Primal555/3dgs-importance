"""Fit a shared reliability head to a frozen joint center checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .center_evaluation import models
from .center_experiment import batches, error, make_schedule, objective, source
from .center_link import pilot, send, transmit
from .center_reliability import Reliability, evidence, third_round
from .range_experiment import TRAIN, CONDITIONS, scene_data, write


def identity(parent):
    plan = json.loads((parent/'plan.json').read_text(encoding='utf8'))
    if plan['version'] != 'center_joint_v2':
        raise ValueError('expected the continuous SNR joint model')
    return dict(checkpoint=hashlib.sha256((parent/'best.pt').read_bytes()).hexdigest(),
                ranges=plan['ranges'], layout_sha256=plan['layout_sha256'])


@torch.no_grad()
def paired_batch(net, ranges, tables, batch, snr, draw, length):
    x, page, weight, span = batch
    streams = transmit(net, ranges, page, x, tables, snr)
    wave = send(page, streams, 'joint', length, True, draw, snr)
    third = third_round(page, streams, length, draw, snr)
    power = pilot(x, draw, snr)
    return [(evidence(net, ranges, page, tables, wave, power, length, extra),
             x[page.valid], span, weight) for extra in (None, third)]


def loss_for(model, obs, truth, span, weight):
    pred, logits = obs.fuse(model)
    score = objective(error(pred, truth, span, weight))
    # The best convex weight along the two estimates is used only in training.
    # Downweight almost identical hypotheses with ambiguous preferences.
    diff = obs.direct-obs.tree
    valid = diff.abs() > 1.e-8
    target = ((truth-obs.tree) / torch.where(valid, diff, 1.)).clamp(0., 1.)
    importance = diff.abs().sqrt()*valid
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    calibration = (importance*ce).sum()/importance.sum().clamp_min(1.e-8)
    return score.clamp_min(1.e-10).log() + .25*calibration


@torch.no_grad()
def validate(model, cases):
    rows = []
    for name, snr, length, rounds, batch in cases:
        obs, truth, span, weight = batch
        old, _ = obs.fuse()
        new, _ = obs.fuse(model)
        if snr is None and not torch.equal(old, new):
            raise ValueError('calibration changed the noiseless path')
        before, after = [float(objective(error(x, truth, span, weight))) for x in (old, new)]
        rows.append(dict(scene=name, snr=snr, length=length, rounds=rounds, old=before, new=after))
    ratios = [r['new']/max(r['old'], 1.e-10) for r in rows if r['snr'] is not None]
    return dict(score=sum(ratios)/len(ratios), rows=rows)


def run(root, base, parent, out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    frozen = identity(parent)
    net, ranges = models(parent, base)
    tables = net.requires_grad_(False).tables()
    torch.manual_seed(42)
    model = Reliability()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0.)
    train, valid = {}, []
    for i, name in enumerate(TRAIN):
        loaded = scene_data(root, name)
        for tier in range(5):
            data = source(root, name, min(tier, 3), 42+100*i+tier, loaded)
            if frozen['layout_sha256'][f'{name}_{tier}'] != data[-1]:
                raise ValueError('source layout changed')
            blocks = list(batches(data))
            if tier < 4:
                train[name, tier] = blocks
                continue
            for snr in CONDITIONS:
                for j in range(3):
                    draw = 8100000+20*len(valid)
                    for length in (6, 9):
                        pair = paired_batch(net, ranges, tables, blocks[j*len(blocks)//3], snr, draw, length)
                        for rounds, batch in enumerate(pair, 2):
                            valid.append((name, snr, length, rounds, batch))
        del loaded
    # The exact clean path bypasses the gate, and is checked at every validation.
    schedule = [(s,t,db,idx,k,seed+5000000) for s,t,db,idx,k,_,seed in make_schedule(train, 43, True)
                if db is not None]
    out.mkdir(parents=True, exist_ok=True)
    write(out/'plan.json', dict(version='center_reliability_v1', frozen=frozen, seed=42,
          schedule=schedule, optimizer='AdamW', lr=.003,
          loss='log(RMS + .05 worst 1 percent RMS) + .25 gap-weighted soft BCE',
          selection='mean paired validation objective ratio to frozen fusion, all noisy conditions',
          source_hashes={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                         for f in ('center_jscc.py','center_link.py','center_reliability.py',
                                   'center_reliability_experiment.py')}))
    best, best_step = 1., 0
    torch.save(dict(step=0, model=model.state_dict()), out/'best.pt')
    with (out/'train.jsonl').open('w', encoding='utf8') as log:
        for step, (scene, tier, db, idx, length, draw) in enumerate(schedule, 1):
            pair = paired_batch(net, ranges, tables, train[scene,tier][idx], db, draw, length)
            opt.zero_grad(set_to_none=True)
            loss = sum(loss_for(model, *item) for item in pair)*.5
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            log.write(json.dumps(dict(step=step, scene=scene, snr=db, length=length,
                                      loss=loss.item(), grad=grad.item()), allow_nan=False)+'\n')
            if step % 200 == 0:
                log.flush()
                result = validate(model, valid)
                write(out/f'validation_{step:05d}.json', result)
                print('validation', step, result['score'], flush=True)
                if result['score'] < best:
                    best, best_step = result['score'], step
                    torch.save(dict(step=step, model=model.state_dict()), out/'best.pt')
    write(out/'complete.json', dict(updates=len(schedule), best_step=best_step, best_score=best))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.root, args.ranges, args.parent, args.out)
