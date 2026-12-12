"""Resample three-description JSCC observations on spatially separate Morton windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .center_detail import detail_network, unpack_details
from .center_full_link import gain_signal
from .center_link import noise
from .center_screen_experiment import load, read
from .detail_reliability_experiment import transmit
from .geometry_reliability import variance_from_copies
from .geometry_rounds_render import upper_models
from .point_value_experiment import TRAIN_DB, VALID_DB, identity
from .range_experiment import ENDPOINT, TEACHER, TRAIN, write
from .receiver_risk_experiment import (CONTEXT, LOWER, PARENT, TREE, decode_window,
                                       frozen_models, windows)
from .sibling_geometry_audit import endpoint
from .sibling_position_channel import analyze


def positions(split, layout, blocks, number):
    """Reserve two 40-block strips in every stratum for unseen 32-block windows."""
    width = blocks // number
    if width < 112:
        raise ValueError('insufficient blocks for spatial isolation')
    limits = {'valid': (0, 8), 'test': (40, 48), 'train': (80, width-32)}
    lo, hi = limits[split]
    rng = np.random.default_rng(layout)
    return [i*width+int(rng.integers(lo, hi+1)) for i in range(number)]


def resample(clean, counts, heads, db, seed):
    """Replay the exact physical I/Q slots and RNG streams of transmit(), including trimmed prefixes."""
    wire, fine, third, extra = clean
    fields, refinements, ranges = [], [], []
    messages = [[], []]
    offset = 0
    for j, sizes, r, z in unpack_details(wire, counts):
        n = len(sizes)*3
        fields.extend((r+noise(r, seed+16+2*j, db), z+noise(z, seed+17+2*j, db)))
        for obs, k, group, delta in ((fine, 3, refinements, 40), (third, 5, ranges, 48)):
            part = obs[offset*k:(offset+n)*k]
            group.append(part+noise(part, seed+delta+j, db))
        offset += n
        # The sender generates the full refinement and takes one symbol per axis.
        shape = z.new_empty((len(z), 3, 2*heads[j].width))
        for rnd in range(2):
            eps = noise(shape, seed+100000000+8*rnd+j, db)
            messages[rnd].append(eps[..., :2].reshape(-1, 2))
    if offset*3 != len(fine) or offset*5 != len(third):
        raise ValueError('mismatched range descriptions')
    parts = tuple(y+torch.cat(e) for y, e in zip(extra, messages, strict=True))
    return torch.cat([x.reshape(-1, 2) for x in fields]), torch.cat(refinements), torch.cat(ranges), parts


def jobs(waves, repeats, validation, testing):
    if min(waves, validation, testing) < 1 or repeats < 2:
        raise ValueError('need all folds and at least two independent observations')
    if max(waves, validation, testing) > 100 or repeats > 32:
        raise ValueError('seed space exhausted')
    for split, folds, scenes, dbs, times, base in (
            ('valid', validation, TRAIN, VALID_DB*2, 1, 0),
            ('train', waves, TRAIN, TRAIN_DB, repeats, 1000),
            ('test', testing, (*TRAIN, 'drjohnson'), (5., 7.25, 10., 15.)*4, 1, 2000)):
        for wave in range(folds):
            for i, scene in enumerate(scenes):
                slot = base+wave*3+i
                yield dict(split=split, wave=wave, scene=scene, layout=1140000+slot,
                           seed=340000000+slot*32768, repeats=times,
                           snrs=[dbs[(j+3*i+5*wave) % len(dbs)] for j in range(len(dbs))])


def initialize(root):
    global MODELS
    torch.set_num_threads(1)
    receivers = frozen_models(root, PARENT, LOWER, CONTEXT, TREE)
    attr = endpoint(root/'output'/ENDPOINT, root/'output'/TEACHER)[0]
    mapped = detail_network()
    mapped.load_state_dict(load(root/'output/center_full_render_truck_20261212/details/final.pt'))
    curve = mapped[0]
    upper = upper_models(root, root/'output/center_screen_stages_20261212')
    MODELS = receivers, attr, curve, curve.dictionary().detach(), upper


@torch.no_grad()
def observations(root, job):
    receivers, attr, curve, table, upper = MODELS
    scene, layout, split = job['scene'], job['layout'], job['split']
    def starts(n, k):
        return positions(split, layout, n, k)
    data = windows(root, scene, layout, len(job['snrs']), attribute=attr, starts=starts)
    for j, (points, counts, geom, start, gains) in enumerate(data):
        db = job['snrs'][j]
        truth = analyze(points, counts)[:8]
        clean = transmit(receivers[0], truth, counts, db, 0, clean=True)
        gain = gain_signal(gains, curve, table, 0, None)
        for k in range(job['repeats']):
            draw = job['seed'] + (32*j+k)*64
            copies = torch.stack([gain+noise(gain, draw+d, db) for d in (37, 33, 34)])
            power = variance_from_copies(copies)
            signal = resample(clean, counts, receivers[0][2], db, draw)
            if j == k == 0:
                # Enforce fidelity against the uncached transmitter on each layout.
                direct = transmit(receivers[0], truth, counts, db, draw)
                torch.testing.assert_close(signal, direct, rtol=0., atol=0.)
            x, c, _, _, world, fields = decode_window(
                root, receivers, points, counts, geom, db, draw, power, truth, signal,
                shared=True, upper=upper)
            info = dict(scene=scene, layout=layout, split=split, start=start, window=j, repeat=k,
                        snr=db, seed=draw, points=len(points), power=power,
                        gain_uses=copies.numel()//2, geometry_fields=fields)
            yield info, x, c, world


def generate(root, out, job):
    directory = out/job['split']/str(job['layout'])
    directory.mkdir(exist_ok=True, parents=True)
    path = directory/'rows.json'
    if path.exists():
        return str(path)
    rows = []
    for i, (info, x, c, world) in enumerate(observations(root, job)):
        torch.save((x, c, vars(world)), directory/f'{i}.pt')
        rows.append(info)
    write(path, rows)
    return str(path)


def produce(root, out, plan, workers):
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(frozen=identity(TREE, CONTEXT), jobs=plan)
    if (out/'plan.json').exists() and read(out/'plan.json') != manifest:
        raise ValueError('different frozen models or sampling plan')
    write(out/'plan.json', manifest)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(root,)) as pool:
        futures = [pool.submit(generate, root, out, j) for j in plan]
        for i, task in enumerate(futures, 1):
            print(i, '/', len(plan), task.result(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--waves', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--validation', type=int, default=3)
    parser.add_argument('--testing', type=int, default=6)
    args = parser.parse_args()
    tasks = list(jobs(args.waves, args.repeats, args.validation, args.testing))
    produce(args.root, args.out, tasks, args.workers)
