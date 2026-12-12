"""Train two descriptions of the upper tree on Truck and Playroom."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .center_jscc import CenterJSCC
from .center_link import Section, noise, pilot, received_scales, subcenters, transmit
from .range_curve import CurveRangeJSCC
from .range_evaluation import trained
from .range_experiment import CONDITIONS, TRAIN, scene_data, tier_vector, write


def load_ranges(run):
    net, tag = trained(run)
    if not isinstance(net, CurveRangeJSCC):
        raise ValueError('expected the trained shared range curve')
    return net.requires_grad_(False), tag


def source(root, scene, tier, seed, loaded=None):
    if loaded is None:
        loaded = scene_data(root, scene)
    _, _, geom, grid, order = loaded
    q = tier_vector(root, grid, geom, order, tier, seed)
    x, pages, weight = subcenters(grid, q)
    return x, pages, weight, geom.span, hashlib.sha256(q.tobytes()).hexdigest()


def error(pred, target, span, weights):
    return ((pred-target)*span).square().sum(1)*weights/weights.mean()


def objective(err):
    # Keep both typical and rare large group shifts in the gradient.
    return err.mean().add(1.e-12).sqrt() + .05*err.topk(max(1, math.ceil(len(err)*.01))).values.mean().add(1.e-12).sqrt()


def visit(net, ranges, pack, snr, draw, length, again):
    x, page, weight, span = pack
    tables = net.tables()
    root, delta, r, extra = transmit(net, ranges, page, x, tables, snr)
    power = pilot(x, draw, snr)
    obs = root+noise(root, draw, snr), delta+noise(delta, draw+1, snr)
    scales = received_scales(ranges, page, r+noise(r, draw+2, snr), power,
                             r+noise(r, draw+3, snr) if again else None)
    first = net.primary(page, obs, scales, tables, power)
    y = (extra+noise(extra, draw+4, snr))[..., :2*length]
    both, second = net.combine(first, y, tables[2], power)
    errors = [error(v, x[page.valid], span, weight) for v in (first[0], second, both)]
    main, direct, joint = map(objective, errors)
    return main + .25*direct + joint, [float(e.detach().mean().sqrt()) for e in errors]


def batches(data):
    x, pages, weight, span, _ = data
    for start in range(0, len(x), 32):
        section = Section(pages[start:start+32])
        yield x[start:start+32], section, weight[4*start:4*(start+32)].float(), span / span.norm()


def run(root, base, out, seed=42):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    ranges, tag = load_ranges(base)
    net = CenterJSCC()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=0.)
    rng = random.Random(seed)
    train, valid, hashes = {}, {}, {}
    for i, name in enumerate(TRAIN):
        loaded = scene_data(root, name)
        for tier in range(5):
            data = source(root, name, min(tier, 3), seed + i*100 + tier, loaded)
            hashes[f'{name}_{tier}'] = data[-1]
            blocks = list(batches(data))
            if tier == 4:
                valid[name] = blocks
            else:
                train[name, tier] = blocks
        del loaded
    schedule = []
    pools = {}
    for cycle in range(50):
        visits = [(scene, t, db) for scene, t in train for db in CONDITIONS]
        rng.shuffle(visits)
        for name, t, db in visits:
            pool = pools.setdefault((name, t, db), [])
            if not pool:
                pool.extend(range(len(train[name, t])))
                rng.shuffle(pool)
            k = (3, 6, 9)[(cycle+t) % 3]
            schedule.append((name, t, db, pool.pop(), k, bool((cycle+t)%2), seed+1000000+20*len(schedule)))
    write(out/'plan.json', dict(version='center_jscc_v1', seed=seed, ranges=tag, schedule=schedule,
          layout_sha256=hashes, train_scenes=TRAIN, steps=len(schedule), optimizer='AdamW', lr=.002,
          objective='A + 0.25 B + AB, each RMS + 0.05 worst 1 percent RMS',
          selection='minimum mean primary and joint validation RMS over two scenes and five channels',
          source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in Path(__file__).parent.glob('center_*.py')}))
    best = math.inf
    with (out/'train.jsonl').open('w', encoding='utf8') as log:
        for step, (scene, tier, snr, idx, k, twice, draw) in enumerate(schedule, 1):
            net.train()
            opt.zero_grad(set_to_none=True)
            loss, metrics = visit(net, ranges, train[scene, tier][idx], snr, draw, k, twice)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True))
            opt.step()
            record = dict(step=step, scene=scene, snr=snr, prefix=k, twice=twice, grad=grad,
                          rmse=metrics, seconds=time.monotonic()-started)
            log.write(json.dumps(record, allow_nan=False)+'\n')
            log.flush()
            if step % 100 == 0 or step == 1:
                print(step, scene, snr, np.round(metrics, 7), 'sec', round(record['seconds'],1),flush=True)
            if step % 200:
                continue
            net.eval()
            rows = []
            with torch.no_grad():
                for name, blocks in valid.items():
                    for j, db in enumerate(CONDITIONS):
                        # Fixed windows, lengths and independent noise, never the test layouts.
                        for i in range(3):
                            pack = blocks[(i*len(blocks))//3]
                            _, met = visit(net, ranges, pack, db, seed+3000000+20*len(rows),
                                           (3, 6, 9)[(i+j)%3], True)
                            rows.append(dict(scene=name, snr=db, rmse=met))
            score = float(np.mean([r['rmse'][::2] for r in rows]))
            write(out/f'validation_{step:05d}.json', dict(score=score, rows=rows))
            print('validation',step,score,flush=True)
            snap = dict(step=step, model=net.state_dict(), validation=score)
            torch.save(snap, out/'latest.pt')
            if score < best:
                best = score
                torch.save(snap, out/'best.pt')
    write(out/'complete.json',dict(updates=len(schedule), seconds=time.monotonic()-started,
          best_step=torch.load(out/'best.pt',map_location='cpu',weights_only=True)['step']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.ranges, args.out)
