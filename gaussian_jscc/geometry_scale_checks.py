"""Evaluate the range prior and outliers on fresh full-tree samples."""
import argparse
from pathlib import Path

import torch

from .center_link import noise, pilot
from .center_screen_experiment import original
from .geometry_rounds import range_refs
from .geometry_rounds_render import load_lower, receivers
from .lower_precision import scales
from .range_experiment import TRAIN, write


def moments(root):
    pools = [scales(root, scene, 45+100*i) for i,scene in enumerate(TRAIN)]
    data = [torch.cat([pool[j][0] for pool in pools]) for j in range(8)]
    return dict(mean=torch.stack([logs.mean(0) for logs in data]),
                std=torch.stack([logs.std(0) for logs in data]))


def metrics(pred, target):
    err = (pred-target).abs()
    return dict(n=len(err), over_twice=int((err>1.).sum()),
                over_ten=int((err.exp2()>1.1).sum()), max_factor=float(err.max().exp2()),
                log_rmse=float(err.square().mean().sqrt()))


@torch.no_grad()
def audit(root, lower, out):
    dest = out/'scale/calibration.json'
    if dest.exists():
        raise FileExistsError(dest)
    prior = moments(root)
    torch.save(prior, out/'scale/prior.pt')
    _, ranges, _, _ = original(root)
    net, scale = load_lower(lower)
    third, _ = receivers(net, out, lower)
    results = []
    for i,name in enumerate((*TRAIN, 'drjohnson')):
        pool = scales(root, name, 747581+i)
        for db in (5., 10.):
            for rep in range(8):
                seed = 93000000 + 128*len(results)
                gen = torch.Generator().manual_seed(seed)
                # Propagate actual group sizes and ids through the sender.
                levels, logs, lengths = [], [], []
                for level,(values, counts) in enumerate(pool):
                    index = torch.randperm(len(values), generator=gen)[:256]
                    levels.append(torch.full_like(index, level))
                    logs.append(values[index])
                    lengths.append(counts[index])
                j, x, sizes = map(torch.cat, (levels, logs, lengths))
                a = ranges.sender(x, j, sizes.float(), db).view(-1,10)
                b = scale.curve.encode(x/16., scale.curve.dictionary()).view(-1,6)
                c = third.encode(x, third.curve.dictionary()).view(-1,10)
                p = pilot(x, seed, db)
                grid, ab = range_refs(ranges, scale, p)
                ref = third.encode(grid, third.curve.dictionary())
                obs = torch.cat((a+noise(a,seed+1,db), b+noise(b,seed+2,db)),1)
                eps = noise(c, seed+3, db)
                bias = -.5*((grid-prior['mean'][...,None])/prior['std'][...,None]).square()
                keys = (j[:,None]*3+torch.arange(3)).flatten()
                preds = {key: [] for key in ('repeat','learned','repeat_prior','learned_prior')}
                for start in range(0,len(obs),384):
                    sl = slice(start, start+384)
                    first = (obs[sl] @ ab.T)*(2./p)
                    layer = bias.flatten(0,1)[keys[sl]]
                    for tag, values, code in (('repeat',a,ab[:,:10]),('learned',c,ref)):
                        scores = first + ((values[sl]+eps[sl]) @ code.T)*(2./p)
                        preds[tag].append(scores.softmax(-1) @ grid)
                        preds[tag+'_prior'].append((scores+layer).softmax(-1) @ grid)
                results.append(dict(scene=name, snr=db, seed=seed,
                               **{k:metrics(torch.cat(v),x.flatten()) for k,v in preds.items()}))
        print(name, len(results), flush=True)
    write(dest, dict(layout_seeds=[747581,747582,747583], rows=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--lower', type=Path, default=Path('output/lower_jscc_truck_playroom_20261212'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.root, args.lower, args.out)
