"""Progressive neural descriptions of shared detail scales, on top of the received log range."""
import argparse
from pathlib import Path

import torch
from torch import nn

from .center_detail import decode_logs, lengths_for, normalize
from .center_jscc import IqCurve
from .center_link import noise, pilot
from .center_screen_experiment import original
from .lower_experiment import scene
from .range_experiment import TRAIN, write


class ScalePrecision(nn.Module):
    def __init__(self):
        super().__init__()
        self.curve = IqCurve((1, 1, 1), 2048)
        self.precision = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 1))

    def send(self, logs, table, k, db, seed):
        if k not in (1, 2, 3):
            raise ValueError('invalid precision prefix')
        clean = self.curve.encode(logs/16., table)
        return (clean+noise(clean, seed, db))[..., :2*k].contiguous().view(-1, 2)

    def candidates(self, table):
        x = torch.linspace(0., 1., 8193, device=table.device)
        return self.curve.encode(x, table)

    def receive(self, received, coarse, refs, power, k):
        if received.shape != (coarse.numel()*k, 2) or k not in (1, 2, 3):
            raise ValueError('incorrect precision length')
        if power == 0.:
            return coarse
        # Search around the received first description, with a learned SNR-conditioned prior.
        iq = received.view(*coarse.shape, 2*k)
        grid = (coarse*512).round().long()[..., None] + torch.arange(-96, 97, device=iq.device)
        clipped = grid.clamp(0, 8192)
        support = clipped.float()/512.
        signal = refs[:, :2*k][clipped]
        score = (iq[..., None, :]*signal).sum(-1)*(2./power)
        features = torch.stack((coarse/16., torch.full_like(coarse, power),
                                torch.full_like(coarse, k/3.)), -1)
        precision = self.precision(features).squeeze(-1).clamp(-8., 8.).exp()
        score = score - .5*precision[..., None]*((support-coarse[..., None])*32.).square()
        probability = score.masked_fill(clipped != grid, -torch.inf).softmax(-1)
        return (probability*support).sum(-1)


def scales(root, name, seed):
    values, counts, _ = scene(root, name, 3, seed)
    rows = []
    for j, v in enumerate(values):
        sizes = lengths_for(counts, j, len(v))
        _, logs = normalize(v, sizes)
        rows.append((logs, sizes))
    return rows


@torch.no_grad()
def examples(ranges, pool, level, db, draw, n):
    logs, sizes = pool[level]
    index = torch.randint(len(logs), (n,), generator=torch.Generator().manual_seed(draw))
    logs, sizes = logs[index], sizes[index]
    encoded = ranges.sender(logs, torch.full_like(sizes, level), sizes.float(), db)
    r = encoded + noise(encoded, draw+1, db)
    power = pilot(logs, draw, db)
    return logs, decode_logs(ranges, level, sizes, r, power), power, db, draw+2


def error(model, samples, k, table, refs):
    logs, coarse, power, db, seed = samples
    y = model.send(logs, table, k, db, seed)
    pred = model.receive(y, coarse, refs, power, k)
    # Relative range error directly multiplies all descendants' signed displacements.
    def distortion(z):
        return ((z-logs).exp2()-1.).square().mean().clamp_min(1.e-14)
    return distortion(pred)/distortion(coarse)


@torch.no_grad()
def validate(model, cases):
    table = model.curve.dictionary()
    refs = model.candidates(table)
    return [torch.stack([error(model, batch, k, table, refs).sqrt() for batch in cases]).mean().item()
            for k in (1, 2, 3)]


def fit(root, out, steps=960):
    run = out/'precision'
    run.mkdir(exist_ok=False, parents=True)
    _, ranges, _, info = original(root)
    train, cases = [], []
    for i, name in enumerate(TRAIN):
        train.append(scales(root, name, 45+100*i))
        valid = scales(root, name, 46+100*i)
        for level in range(8):
            for db in (5., 8.37, 10., 15.):
                cases.append(examples(ranges, valid, level, db, 9240000+32*len(cases), 32))
    torch.manual_seed(484)
    model = ScalePrecision()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=0.)
    write(run/'plan.json', dict(range_model=info['range_model'], seed=484, steps=steps,
          scenes=TRAIN, levels=list(range(8)), batch=128, prefixes=[1,2,3], snr='uniform 5..15 dB',
          loss='log mean squared relative range error',
          selection='validation mean relative RMSE ratio across rates, scenes, levels and SNRs'))
    best = float('inf')
    results = []
    for step in range(steps):
        db = 5.+10.*torch.rand(()).item()
        samples = examples(ranges, train[(step//8)%2], step%8, db, 8700000+32*step, 128)
        opt.zero_grad(set_to_none=True)
        table = model.curve.dictionary()
        loss = error(model, samples, step%3+1, table, model.candidates(table)).log()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if (step+1)%240 and step+1 != steps:
            continue
        scores = validate(model, cases)
        results.append(dict(step=step+1, ratios=scores))
        print(results[-1], flush=True)
        if sum(scores) < best:
            best, selected = sum(scores), step+1
            torch.save(model.state_dict(), run/'best.pt')
    write(run/'complete.json', dict(selected=selected, results=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    fit(args.root, args.out)
