"""Matched upper-center ablations. Validation uses disjoint layouts and cameras."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from .center_evaluation import models
from .center_experiment import make_schedule
from .center_full_render import digest
from .center_link import pilot, send, transmit
from .center_reliability import Reliability, differentiable_evidence
from .center_reliability_experiment import identity
from .center_screen import distortions, prepare, windows
from .range_experiment import TRAIN, write


SUPERVISION = ('world', 'projection', 'footprint')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def original(root):
    parent = root/'output/center_joint_continuous_truck_playroom_20261212'
    base = root/'output/range_jscc_curve_b1_truck_playroom_20261212'
    rel = root/'output/center_reliability_two_three_truck_playroom_20261212'
    info = identity(parent)
    if read(rel/'plan.json')['frozen'] != info:
        raise ValueError('wrong reliability parent')
    net, ranges = models(parent, base)
    head = Reliability()
    head.load_state_dict(load(rel/'best.pt')['model'])
    return net, ranges, head, dict(info, head=digest(rel/'best.pt'), range_model=digest(base/'best.pt'))


def data(root, out, info):
    path = out/'metrics'
    if not path.exists():
        prepare(root, path)
    meta = read(path/'views.json')
    train, validation = {}, []
    for name in TRAIN:
        for t in range(5):
            key = f'{name}_{t}'
            if info['layout_sha256'][key] != meta[key]:
                raise ValueError('wrong camera layout')
            items = list(windows(load(path/(key+'.pt'))))
            if t < 4:
                train[name,t] = items
            else:
                for j in range(3):
                    for db in (5., 8.37, 10., 15.):
                        validation.append((name, db, 14000000 + 64*len(validation), items[j*len(items)//3]))
    return train, validation


def link(net, ranges, head, batch, db, seed, *, return_wave=False):
    x, section = batch[:2]
    tables = net.tables()
    clean = transmit(net, ranges, section, x, tables, db)
    wave = send(section, clean, 'joint', 9, True, seed, db)
    obs = differentiable_evidence(net, ranges, section, tables, wave, pilot(x, seed, db), 9)
    pred = obs.fuse(head)[0]
    return (pred, obs, wave) if return_wave else (pred, obs)


def measures(pred, batch):
    x, section, span, _, counts, mat = batch
    delta = (pred-x[section.valid])*span
    err = distortions(delta, counts, mat)
    rms = (err.mean(0)+1.e-14).sqrt()
    tail = (err.topk(math.ceil(len(err)*.01), dim=0).values.mean(0)+1.e-14).sqrt()
    return rms, rms + .05*tail


def objective(pred, batch, n):
    # Log makes a unit of relative improvement comparable across pixels, radii and world units.
    return measures(pred, batch)[1][:n].log().mean()


@torch.no_grad()
def validate(predict, validation):
    rows = []
    for scene, db, seed, batch in validation:
        rms, robust = measures(predict(batch, db, seed), batch)
        rows.append(dict(scene=scene, snr=db, rms=rms.tolist(), robust=robust.tolist()))
    return rows


def ratio(rows, reference):
    values = torch.tensor([r['robust'] for r in rows])/torch.tensor([r['robust'] for r in reference])
    return values.mean(0).tolist()


def schedule(train, steps):
    stream = [(sc,t,db,i,18000000+j*64) for j,(sc,t,db,i,*_) in enumerate(make_schedule(train, 47, True))
              if db is not None]
    if not 0 < steps <= len(stream):
        raise ValueError('invalid step count')
    return stream[:steps]


def train_center(root, out, name, steps):
    n = SUPERVISION.index(name)+1
    torch.manual_seed(47)
    net, ranges, head, info = original(root)
    train, validation = data(root, out, info)
    schedule_ = schedule(train, steps)
    run = out/name
    run.mkdir(exist_ok=False)
    params = list(net.parameters())+list(head.parameters())
    opt = torch.optim.AdamW(params, lr=.00025, weight_decay=0.)
    write(run/'plan.json', dict(start=info, schedule=schedule_, terms=SUPERVISION[:n], lr=.00025,
          link='joint9 two rounds', seed=47, loss='mean log robust RMS, fused + .25 tree + .25 direct',
          select='minimum validation projection RMS with .05 worst 1% term relative to start'))
    def predict(batch, db, seed):
        return link(net, ranges, head, batch, db, seed)[0]
    reference = validate(predict, validation)
    write(run/'reference.json', reference)
    best, start = float('inf'), time.monotonic()
    with (run/'train.jsonl').open('w', encoding='utf8') as log:
        for step,(scene,t,db,i,seed) in enumerate(schedule_, 1):
            batch = train[scene,t][i]
            opt.zero_grad(set_to_none=True)
            pred, obs = link(net, ranges, head, batch, db, seed)
            loss = objective(pred, batch, n) + .25*(objective(obs.tree, batch, n)
                                                    +objective(obs.direct, batch, n))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            log.write(json.dumps(dict(step=step, loss=loss.item(), norm=grad.item()))+'\n')
            if step % 160 and step != steps:
                continue
            log.flush()
            rows = validate(predict, validation)
            scores = ratio(rows, reference)
            print(name, step, scores, round(time.monotonic()-start, 1), flush=True)
            write(run/f'validation_{step}.json', dict(ratios=scores, rows=rows))
            if scores[1] < best:
                best = scores[1]
                torch.save(dict(net=net.state_dict(), head=head.state_dict(), step=step,
                                ratios=scores), run/'best.pt')
    chosen = load(run/'best.pt')
    write(run/'complete.json', dict(step=chosen['step'], ratios=chosen['ratios'], steps=steps))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--steps', type=int, default=640)
    p.add_argument('stages', nargs='+', choices=SUPERVISION)
    args = p.parse_args()
    torch.set_num_threads(3)
    for name in args.stages:
        train_center(args.root, args.out, name, args.steps)
