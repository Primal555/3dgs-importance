"""Train a per-Gaussian receiver on disjoint layouts with frozen candidate decoders."""
import argparse
from pathlib import Path

import torch

from .center_detail import detail_network
from .center_full_link import gain_signal
from .center_full_render import digest
from .center_screen_experiment import load, read
from .geometry_reliability import variance_from_copies
from .observation_trust_experiment import load_trust
from .point_correction_value import PointValue, motion_features, outcomes, value_loss
from .range_experiment import ENDPOINT, TEACHER, TRAIN, write
from .receiver_risk_experiment import (CONTEXT, LOWER, PARENT, TREE, fingerprints, frozen_models,
                                       prepare_window, windows)
from .sibling_geometry_audit import endpoint


RISK = Path('output/receiver_world_risk_truck_playroom_20261212')
TRAIN_DB = (5., 7., 5.5, 10., 6., 5., 12., 8., 5., 6.5, 9., 15., 5., 7.5, 10., 5.5)
VALID_DB = (5., 6.25, 8.5, 10., 5., 7., 12., 15.)


def identity(tree, context):
    return dict(**fingerprints(tree, context), ranking=digest(tree/'ranking/best.pt'))


def samples(root, receivers, *, shared=False):
    attribute = endpoint(root/'output'/ENDPOINT, root/'output'/TEACHER)[0]
    mapped = detail_network()
    mapped.load_state_dict(load(root/'output/center_full_render_truck_20261212/details/final.pt'))
    curve = mapped[0]
    table = curve.dictionary().detach()
    for fold, snrs in enumerate((TRAIN_DB, TRAIN_DB, VALID_DB)):
        split = 'valid' if fold == 2 else 'train'
        for i, name in enumerate(TRAIN):
            layout = 988400 + 10*fold + i
            for j, (points, counts, geom, start, gains) in enumerate(
                    windows(root, name, layout, len(snrs), attribute=attribute)):
                db = snrs[(j + 3*i + 5*fold) % len(snrs)]
                seed = 138000000 + 64*(100*fold + 32*i + j)
                with torch.no_grad():
                    copies = torch.stack([gain_signal(gains, curve, table, seed+k, db)
                                          for k in (37, 33, 34)])
                    power = variance_from_copies(copies)
                    x, c, _, _, world, fields = prepare_window(
                        root, receivers, points, counts, geom, db, seed, power, shared=shared)
                info = dict(scene=name, layout=layout, start=start, points=len(points),
                            seed=seed, snr=db, power=power, split=split,
                            gain_uses=copies.numel()//2, geometry_fields=fields)
                yield info, x, c, world
            print('prepared', split, name, layout, flush=True)


@torch.no_grad()
def example(ranker, x, c, world):
    proposal = ranker(x, c)[0]
    features, move = motion_features(x, c, proposal, world.rows, world.weights, world.scale)
    q, labels = outcomes(world.reference, move)
    return features, q, labels, world.normalizer.expand_as(q)


@torch.no_grad()
def validate(model, valid):
    scores = []
    for x, q, labels, normalizer in valid:
        t, _ = model(x)
        change = (t*(labels[:, 0]-labels[:, 1])+t*(1.-t)*q)/normalizer
        row = torch.stack((1.-change.mean(), change.relu().mean(), (-change).relu().mean(),
                           t.mean(), 1.-((labels[:, 0]-labels[:, 1])/normalizer).mean()))
        scores.append(row)
    metrics = torch.stack(scores).mean(0).tolist()
    return dict(zip(('mse', 'improvement', 'harm', 'mean_fraction', 'ranking_mse'), metrics))


def fit(data, tree, context, out):
    ranker = load_trust(tree, 'ranking')
    training, valid, plan = [], [], []
    for info, x, c, world in data:
        batch = example(ranker, x, c, world)
        (training if info['split'] == 'train' else valid).append(batch)
        plan.append(info)
    if len(training) != 64 or len(valid) != 16 or len({r['seed'] for r in plan}) != len(plan):
        raise ValueError('incomplete or repeated training draws')
    if {r['layout'] for r in plan if r['split']=='train'} & {r['layout'] for r in plan if r['split']=='valid'}:
        raise ValueError('training layouts overlap validation')
    x, q, labels, normalizer = map(torch.cat, zip(*training))
    if any(not t.isfinite().all() for t in (x, q, labels, normalizer)):
        raise ValueError('nonfinite training example')
    torch.manual_seed(942)
    net = PointValue()
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0).clamp_min(.01))
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    best, history = None, []
    print('training points', len(x), 'validation points', sum(len(v[0]) for v in valid), flush=True)
    for step in range(1, 1601):
        idx = torch.randint(len(x), (1024,))
        _, ratios = net(x[idx])
        loss = value_loss(ratios, q[idx], labels[idx], normalizer[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 200 == 0:
            record = dict(step=step, **validate(net, valid))
            history.append(record)
            if best is None or record['mse'] < best['mse']:
                best = record
                torch.save(net.state_dict(), out/'value.pt')
            print(record, flush=True)
    write(out/'selection.json', dict(
        frozen=identity(tree, context), sha256=digest(out/'value.pt'),
        seed=942, steps=1600, batch=1024, train_points=len(x),
        validation_points=sum(len(v[0]) for v in valid), scenes=TRAIN,
        selection='Mean ratio of world XYZ MSE to local MSE on validation windows',
        calibration='Three transmitted block gain observations', best=best, trace=history, rows=plan))


def load_receiver(out, tree, context):
    plan = read(out/'selection.json')
    if plan['frozen'] != identity(tree, context) or digest(out/'value.pt') != plan['sha256']:
        raise ValueError('different point receiver or candidates')
    model = PointValue()
    model.load_state_dict(load(out/'value.pt'))
    return load_trust(tree, 'ranking'), model.eval()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--lower', type=Path, default=LOWER)
    parser.add_argument('--tree-dir', type=Path, default=TREE)
    parser.add_argument('--context-dir', type=Path, default=CONTEXT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=False, parents=True)
    frozen = frozen_models(args.root, args.parent, args.lower, args.context_dir, args.tree_dir)
    fit(samples(args.root, frozen), args.tree_dir, args.context_dir, args.out)
