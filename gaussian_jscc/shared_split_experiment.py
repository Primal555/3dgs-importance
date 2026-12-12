"""Train shared split trust with the frozen displacement and point receivers."""
import argparse
from pathlib import Path

import torch

from .center_full_render import digest
from .center_screen_experiment import load, read
from .point_value_experiment import identity, load_receiver, samples
from .range_experiment import write
from .receiver_risk_experiment import CONTEXT, LOWER, PARENT, TREE, frozen_models
from .shared_displacement import SplitTrust, footprint, reconstructed_error, split_features


POINT = Path('output/receiver_point_value_truck_playroom_20261212')


def subtrees(world):
    # At level seven a complete subtree has one common split. Only the final
    # short subtree can lack this split. A zero-weight row is a padding slot.
    roots = torch.where(world.weights[:, 7] != 0, world.rows[:, 7], -1)
    start = 0
    for n in torch.unique_consecutive(roots, return_counts=True)[1].tolist():
        if world.weights[start:start+n].any():
            yield world.subset(start, start+n)
        start += n


@torch.no_grad()
def split_example(ranker, x, c, world):
    proposal = ranker(x[:, :28].contiguous(), c)[0]
    support = footprint(world.rows, world.weights, len(world.scale))
    features = split_features(x, c, proposal, support, world.scale)
    if not features.isfinite().all():
        raise ValueError('nonfinite split observation')
    unit = world.normalizer.sqrt()
    delta = proposal-c[:, 0]
    change = delta.view(-1, 3)*world.scale/unit
    return (features, change, world.reference/unit, world.rows, world.weights), delta.abs()


@torch.no_grad()
def prepare(data, ranker):
    training, valid, plan = [], [], []
    for info, x, c, world in data:
        batch, _ = split_example(ranker, x, c, world)
        features, change = batch[:2]
        if info['split'] == 'train':
            unit = world.normalizer.sqrt()
            for ids, sub in subtrees(world):
                f = features.view(-1, 3, SplitTrust.width)[ids].flatten(0, 1)
                training.append((f, change[ids], sub.reference/unit, sub.rows, sub.weights))
        else:
            valid.append(batch)
        plan.append(info)
    return training, valid, plan


def combine(trees):
    features, change, error, rows, weights = zip(*trees)
    offset, indices = 0, []
    for index, delta in zip(rows, change):
        indices.append(index+offset)
        offset += len(delta)
    return tuple(torch.cat(parts) for parts in (features, change, error, indices, weights))


def leaf_cost(model, batch):
    x, change, error, rows, weights = batch
    accepted = model(x)
    after = reconstructed_error(error, change, rows, weights, accepted)
    return after.square().sum(1)


def split_costs(change, error, rows, weights):
    """Exact marginal XYZ cost a*t^2 + b*t of one split axis on all its leaves."""
    index = rows.flatten()
    mass = weights.new_zeros(len(change)).index_add_(0, index, weights.flatten().square())
    residual = (error[:, None]*weights[:, :, None]).reshape(-1, 3)
    dot = torch.zeros_like(change).index_add_(0, index, residual)
    return (mass[:, None]*change.square()).flatten(), (2.*change*dot).flatten()


def marginal_schedule(trees, steps, batch):
    a, b = map(torch.cat, zip(*(split_costs(*tree[1:]) for tree in trees)))
    magnitude = a+b.abs()
    # Sample by a bound on the cost. Dividing each sampled cost by the same
    # bound keeps it in [-1,1]. The expected objective is cost / sqrt(1+a).
    prob = magnitude/(1.+a).sqrt()
    ids = torch.multinomial(prob.double(), steps*batch, replacement=True).view(steps, batch)
    coeff = torch.stack((a, b), 1)/magnitude[:, None].clamp_min(1.e-30)
    harm = (a+b).relu()
    stats = dict(components=len(a), max_harm_share=float(harm.max()/harm.sum().clamp_min(1.e-20)),
                 max_sample_probability=float(prob.max()/prob.sum()))
    return ids, coeff, stats


@torch.no_grad()
def validate(model, valid):
    result = []
    for batch in valid:
        after = leaf_cost(model, batch)
        delta = after-batch[2].square().sum(1)
        result.append(torch.stack((after.mean(), (-delta).relu().mean(), delta.relu().mean())))
    return dict(zip(('mse', 'improvement', 'harm'), torch.stack(result).mean(0).tolist()))


def fit(data, tree, context, point, out, *, joint_only=False):
    ranker, _ = load_receiver(point, tree, context)
    training, valid, plan = prepare(data, ranker)
    if plan != read(point/'selection.json')['rows']:
        raise ValueError('changed training or validation observations')
    torch.manual_seed(942)
    net = SplitTrust()
    features = torch.cat([v[0] for v in training])
    net.mean.copy_(features.mean(0))
    net.std.copy_(features.std(0).clamp_min(.01))
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.randint(len(training), (1600, 4))
    stats = {}
    if not joint_only:
        draws, coeff, stats = marginal_schedule(training, len(schedule), 1024)
        print(stats, flush=True)
    best, history = None, []
    print('training subtrees', len(training), 'validation windows', len(valid), flush=True)
    for step, ids in enumerate(schedule.tolist(), 1):
        batch = combine([training[i] for i in ids])
        loss = leaf_cost(net, batch).mean()
        if not joint_only:
            idx = draws[step-1]
            a, b = coeff[idx].unbind(1)
            t = net(features[idx])
            loss = loss.log1p() + (t*(a*t+b)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 200 == 0:
            score = dict(step=step, **validate(net, valid))
            history.append(score)
            if best is None or score['mse'] < best['mse']:
                best = score
                torch.save(net.state_dict(), out/'split.pt')
            print(score, flush=True)
    write(out/'selection.json', dict(frozen=identity(tree, context), point=digest(point/'value.pt'),
          sha256=digest(out/'split.pt'), seed=942, steps=1600, trees_per_batch=4,
          subtrees=len(training), best=best, trace=history, rows=plan, marginal=stats,
          selection='Mean window XYZ MSE relative to local, split receiver only',
          target='Sum signed moves along each leaf path. Use all affected leaves, with received spans.'))


def load_split(out, tree, context, point):
    saved = read(out/'selection.json')
    if (saved['frozen'] != identity(tree, context) or saved['point'] != digest(point/'value.pt')
            or saved['sha256'] != digest(out/'split.pt')):
        raise ValueError('split receiver checkpoints differ')
    model = SplitTrust()
    model.load_state_dict(load(out/'split.pt'))
    return *load_receiver(point, tree, context), model.eval()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--lower', type=Path, default=LOWER)
    parser.add_argument('--tree-dir', type=Path, default=TREE)
    parser.add_argument('--context-dir', type=Path, default=CONTEXT)
    parser.add_argument('--point-dir', type=Path, default=POINT)
    parser.add_argument('--joint-only', action='store_true', help='Use unmodified joint leaf MSE alone')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=False, parents=True)
    receivers = frozen_models(args.root, args.parent, args.lower, args.context_dir, args.tree_dir)
    fit(samples(args.root, receivers, shared=True), args.tree_dir, args.context_dir, args.point_dir,
        args.out, joint_only=args.joint_only)
