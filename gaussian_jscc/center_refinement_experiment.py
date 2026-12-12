"""Evaluate the cost of a progressive learned center refinement and coupled axis power."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch

from .center_full_link import world_decode, world_signal
from .center_full_render import digest
from .center_link import pilot
from .center_refinement import PREFIXES, Neighborhood, Reception, Refinement, channel
from .center_screen_experiment import (SUPERVISION, data, link, load, measures, objective, original,
                                       ratio, read, schedule)
from .range_experiment import write


def parent(root, out):
    net, ranges, head, info = original(root)
    name = min(SUPERVISION, key=lambda k: read(out/k/'complete.json')['ratios'][1])
    if info != read(out/name/'plan.json')['start']:
        raise ValueError('different starting model')
    base = net.root
    net = copy.deepcopy(net)
    saved = load(out/name/'best.pt')
    net.load_state_dict(saved['net'])
    head.load_state_dict(saved['head'])
    return (net, ranges, head, base, base.dictionary().detach()), info, name


@torch.no_grad()
def receive_base(frozen, batch, db, seed, received_span=None):
    net, ranges, head, base, table = frozen
    x, _, span, lower = batch[:4]
    pred, obs, wave = link(net, ranges, head, batch, db, seed, return_wave=True)
    power = pilot(x, seed, db)
    if received_span is None:
        frame = torch.cat((lower, span))
        signal = world_signal(frame, base, table, seed+36, db)
        received_span = torch.from_numpy(world_decode(signal, base, table, power)[3:])
    return Reception(pred, obs.tree, obs.direct, received_span, power), len(wave)


def estimate(tx, rx, rec, batch, db, seed, k, tables):
    x, section, span = batch[:3]
    wave = channel(tx, x[section.valid], span, db, seed, k, tables[0])
    result = rx.decode(wave.view(len(rec.coarse), 3, 2*k), tables[1], rec)
    return result, len(wave)


@torch.no_grad()
def validate(model, samples, reference):
    rows, table = {}, model.curve.dictionary()
    for k in PREFIXES:
        rows[k] = []
        for scene, db, seed, batch, rec in samples:
            result, cost = estimate(model, model, rec, batch, db, seed, k, (table, table))
            rms, robust = measures(result.center, batch)
            rows[k].append(dict(scene=scene, snr=db, rms=rms.tolist(), robust=robust.tolist(),
                                additional=cost))
    return dict(ratios={k: ratio(v, reference) for k,v in rows.items()}, rows=rows)


def train(root, out, name, steps):
    frozen, info, anchor = parent(root, out)
    train_set, validation = data(root, out, info)
    visits = schedule(train_set, steps)
    run = out/name
    run.mkdir(exist_ok=False)
    torch.manual_seed(71)
    model = Refinement(joint=name=='axes')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=0.)
    write(run/'plan.json', dict(parent=anchor, sha256=digest(out/anchor/'best.pt'), seed=71,
          visits=visits, prefixes=PREFIXES, lr=.002, joint=model.joint,
          selection='mean ratio of robust projection RMS to received centers across three lengths'))
    samples = [(*row, receive_base(frozen, row[3], row[1], row[2])[0]) for row in validation]
    reference = [dict(robust=measures(rec.coarse, batch)[1].tolist()) for _,_,_,batch,rec in samples]
    write(run/'reference.json', reference)
    best, start = float('inf'), time.monotonic()
    with (run/'train.jsonl').open('w', encoding='utf8') as log:
        for step,(scene,t,db,i,seed) in enumerate(visits, 1):
            batch = train_set[scene,t][i]
            rec = receive_base(frozen, batch, db, seed)[0]
            optimizer.zero_grad(set_to_none=True)
            k = PREFIXES[(step-1)%len(PREFIXES)]
            table = model.curve.dictionary()
            result, _ = estimate(model, model, rec, batch, db, seed, k, (table, table))
            loss = objective(result.center, batch, 2)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps(dict(step=step, loss=loss.item(), norm=grad.item(), k=k))+'\n')
            if step % 192 and step != steps:
                continue
            log.flush()
            report = validate(model, samples, reference)
            scores = [v[1] for v in report['ratios'].values()]
            print(name, step, scores, round(time.monotonic()-start, 1), flush=True)
            write(run/f'validation_{step}.json', report)
            if sum(scores) < best:
                best = sum(scores)
                torch.save(dict(model=model.state_dict(), step=step, ratios=report['ratios']), run/'best.pt')
    chosen = load(run/'best.pt')
    write(run/'complete.json', dict(step=chosen['step'], ratios=chosen['ratios'], steps=steps))


def restored(out, name, anchor):
    plan = read(out/name/'plan.json')
    if plan['parent'] != anchor or plan['sha256'] != digest(out/anchor/'best.pt'):
        raise ValueError('incompatible frozen receiver')
    model = Refinement(joint=plan['joint'])
    model.load_state_dict(load(out/name/'best.pt')['model'])
    return model.eval()


def train_neighbors(root, out, steps):
    frozen, info, anchor = parent(root, out)
    train_set, validation = data(root, out, info)
    visits = schedule(train_set, steps)
    run = out/'neighbors'
    run.mkdir(exist_ok=False)
    tx = restored(out, 'axes', anchor).requires_grad_(False)
    table = tx.curve.dictionary()
    torch.manual_seed(99)
    model = Neighborhood()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=0.)
    write(run/'plan.json', dict(parent='axes', sha256=digest(out/'axes/best.pt'), seed=99,
          visits=visits, prefixes=PREFIXES, lr=.002, neighbors='3 page + up to 4 external',
          selection='robust projection RMS ratio to frozen axes averaged over lengths'))

    @torch.no_grad()
    def observation(batch, db, seed, k):
        rec = receive_base(frozen, batch, db, seed)[0]
        result, _ = estimate(tx, tx, rec, batch, db, seed, k, (table, table))
        return result, rec

    samples = [(batch, k, *observation(batch, db, seed, k))
               for _, db, seed, batch in validation for k in PREFIXES]
    reference = [dict(robust=measures(est.center, batch)[1].tolist()) for batch,_,est,_ in samples]
    best, start = float('inf'), time.monotonic()
    with (run/'train.jsonl').open('w', encoding='utf8') as log:
        for step,(scene,t,db,i,seed) in enumerate(visits, 1):
            batch = train_set[scene,t][i]
            k = PREFIXES[(step-1)%3]
            result, rec = observation(batch, db, seed, k)
            opt.zero_grad(set_to_none=True)
            loss = objective(model(result, rec, k), batch, 2)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            log.write(json.dumps(dict(step=step, loss=loss.item(), norm=grad.item(), k=k))+'\n')
            if step % 192 and step != steps:
                continue
            log.flush()
            masks = {}
            with torch.no_grad():
                for mode in ('full', 'tree', 'cross'):
                    rows = [dict(robust=measures(model(est,rec,k,mode), batch)[1].tolist())
                            for batch,k,est,rec in samples]
                    masks[mode] = ratio(rows, reference)
            print('neighbors', step, masks, round(time.monotonic()-start, 1), flush=True)
            write(run/f'validation_{step}.json', masks)
            if masks['full'][1] < best:
                best = masks['full'][1]
                torch.save(dict(model=model.state_dict(), step=step, ratios=masks), run/'best.pt')
    chosen = load(run/'best.pt')
    write(run/'complete.json', dict(step=chosen['step'], ratios=chosen['ratios'], steps=steps))


def neighborhood(out):
    if read(out/'neighbors/plan.json')['sha256'] != digest(out/'axes/best.pt'):
        raise ValueError('neighborhood checkpoint requires matching frozen axis model')
    model = Neighborhood()
    model.load_state_dict(load(out/'neighbors/best.pt')['model'])
    return model.eval()


@torch.no_grad()
def render_prediction(root, out, name, batch, span, seed):
    frozen, _, anchor = parent(root, out)
    rec, base = receive_base(frozen, batch, 10., seed, span)
    kind, length = name.split('_')
    k = int(length)
    tx = restored(out, 'axes' if kind == 'neighbors' else kind, anchor)
    rx = copy.deepcopy(tx)
    result, extra = estimate(tx, rx, rec, batch, 10., seed, k,
                             (tx.curve.dictionary(), rx.curve.dictionary()))
    centers = neighborhood(out)(result, rec, k) if kind == 'neighbors' else result.center
    return centers, dict(upper_two=base, refinement=extra), digest(out/kind/'best.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=768)
    p.add_argument('stages', nargs='+', choices=('budget','axes','neighbors'))
    args = p.parse_args()
    torch.set_num_threads(3)
    for stage in args.stages:
        if stage == 'neighbors':
            train_neighbors(args.root, args.out, args.steps)
        else:
            train(args.root, args.out, stage, args.steps)
