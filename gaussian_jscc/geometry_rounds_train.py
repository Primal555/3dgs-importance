"""Fit additional geometry descriptions on training layouts with fixed first-round weights."""
import argparse
import copy
from pathlib import Path

import torch

from .center_full_render import digest
from .center_link import noise, pilot
from .center_screen_experiment import load, original
from .geometry_rounds import RangeEvidence, detail_heads, joint_mean, range_refs, supplement_refs
from .lower_experiment import samples
from .lower_jscc import network
from .lower_precision import ScalePrecision, scales
from .range_experiment import TRAIN, write


def scale_batch(pool, ranges, scale, db, seed, size):
    rng = torch.Generator().manual_seed(seed)
    values = pool[torch.randint(len(pool), (size,), generator=rng)]
    rows = torch.ones(len(values), dtype=torch.long)
    raw = ranges.sender(values, rows, rows.float(), db)
    fine = scale.curve.encode(values/16., scale.curve.dictionary())
    p = pilot(raw, seed, db)
    ref, code = range_refs(ranges, scale, p)
    y = torch.cat(((raw+noise(raw, seed+1, db)).view(-1,10),
                   (fine+noise(fine, seed+2, db)).view(-1,6)), 1)
    return values.flatten(), y, ref, code, p, db, seed+3


def scale_loss(net, samples):
    target, y, grid, code, p, db, seed = samples
    table = net.curve.dictionary()
    clean = net.encode(target, table)
    extra = clean + noise(clean, seed, db)
    refs = net.encode(grid, table)
    est = joint_mean(torch.cat((y,extra),1), torch.cat((code,refs),1), grid, p)
    # Independent localization provides gradient even if the first two messages agree.
    independent = joint_mean(extra, refs, grid, p)
    d = est-target
    return torch.stack((torch.log1p((d*128.).square()).mean(), d.square().mean(),
                        (independent-target).square().mean()))


def fit_scale(root, lower, out, steps=800):
    run = out/'scale'
    run.mkdir(exist_ok=False, parents=True)
    _, ranges, _, info = original(root)
    scale = ScalePrecision().requires_grad_(False)
    scale.load_state_dict(load(lower/'precision/best.pt'))
    torch.manual_seed(512)
    model = RangeEvidence()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0.)
    pools, cases = [], []
    for i, name in enumerate(TRAIN):
        for split in (0, 1):
            pool = torch.cat([v for v, _ in scales(root, name, 45+100*i+split)])
            if not split:
                pools.append(pool)
            else:
                for db in (5., 8.37, 10., 15.):
                    cases.append(scale_batch(pool, ranges, scale, db, 81000000+32*len(cases), 96))
    write(run/'plan.json', dict(scenes=TRAIN, training_layout=[45,145], validation_layout=[46,146],
          steps=steps, seed=512, complex_per_axis=5, batch=64, snr='continuous 5..15 dB',
          validation='mean robust joint log-range error plus joint log-range RMSE',
          ranges=info['range_model'], scale=digest(lower/'precision/best.pt')))
    best, trace = float('inf'), []
    for step in range(1, steps+1):
        db = 5.+10.*torch.rand(()).item()
        batch = scale_batch(pools[step%len(TRAIN)], ranges, scale, db, 80000000+32*step, 64)
        opt.zero_grad(set_to_none=True)
        robust, mse, alone = scale_loss(model, batch)
        loss = robust + .1*(mse+1.e-7).log() + .1*(alone+1.e-7).log()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 200 and step != steps:
            continue
        with torch.no_grad():
            val = torch.stack([scale_loss(model, batch) for batch in cases]).mean(0)
        row = dict(step=step, metrics=val.tolist())
        print(row, flush=True)
        trace.append(row)
        score = float(val[0]+val[1].sqrt())
        if score < best:
            best, chosen = score, step
            torch.save(model.state_dict(), run/'best.pt')
    write(run/'complete.json', dict(selected=chosen, trace=trace))


def detail_batch(curve, pool, size, db, seed):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(len(pool[0]), (size,), generator=gen)
    x, w = [v[ids] for v in pool]
    z = curve.encode(x, curve.dictionary())
    return x, w, z+noise(z, seed+1, db), pilot(x, seed, db), db, seed+2


def detail_loss(curve, head, batch, rounds, width):
    x, w, y, power, db, seed = batch
    table = curve.dictionary()
    refs = curve.references(table)
    if rounds:
        t = curve.to_uniform(x, curve.knots())
        iq = head.encode(t, rounds, head.width)
        extra = [(part+noise(part, seed+j, db))[:, :2*width]
                 for j, part in enumerate(iq.split(2*head.width, -1))]
        y = torch.cat([y]+extra, 1)
        refs = supplement_refs(curve, head, rounds, width, False)
    estimate = curve.estimate(y, table, power, refs)
    err = (estimate-x).square()
    return torch.stack((torch.log1p(w*err).mean(), err.mean()))


def fit_details(root, lower, out, upper, steps=600):
    run = out/'details'
    run.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(521)
    frozen = network().requires_grad_(False)
    frozen.load_state_dict(load(lower/'learned/final.pt'))
    heads = detail_heads(frozen)
    data = samples(root, upper)
    write(run/'plan.json', dict(seed=521, scenes=TRAIN, training_layout=[45,145],
          validation_layout=[46,146], base=digest(lower/'learned/final.pt'),
          steps_per_level=steps, batch=256, snr='continuous 5..15 dB',
          selection='mean log validation ratios, robust projected and unit MSE, four prefixes',
          rounds=[1,2], width_per_round=[1,'first chunk']))
    selected = []
    for j, (curve, head) in enumerate(zip(frozen, heads)):
        options = [(1,1), (2,1), (1,head.width), (2,head.width)]
        cases = [detail_batch(curve, data['validation',i,j], 768, db,
                              83000000+1024*j+128*i+16*k)
                 for i in range(len(TRAIN)) for k,db in enumerate((5., 8.37, 10., 15.))]
        ref = torch.stack([detail_loss(curve, head, b, 0, 0) for b in cases]).clamp_min(1.e-12)
        rng = torch.Generator().manual_seed(991+j)
        opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=0.)
        best, trace = float('inf'), []
        for step in range(steps):
            db = 5.+10.*torch.rand((), generator=rng).item()
            batch = detail_batch(curve, data['train', (step//4)%2, j], 256, db,
                                 82000000+j*50000+step*16)
            opt.zero_grad(set_to_none=True)
            loss = detail_loss(curve, head, batch, *options[step%4])
            loss.clamp_min(1.e-12).log().sum().backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if (step+1)%200 and step+1 != steps:
                continue
            with torch.no_grad():
                ratios = torch.stack([torch.stack([detail_loss(curve, head, b, *args)
                                                   for b in cases])/ref for args in options])
            score = float(ratios.clamp_min(1.e-12).log().mean())
            trace.append(dict(step=step+1, score=score, ratios=ratios.tolist()))
            if score < best:
                best, chosen, entry = score, copy.deepcopy(head.state_dict()), trace[-1]
        head.load_state_dict(chosen)
        selected.append(dict(level=j, step=entry['step'], score=best))
        print(selected[-1], flush=True)
        write(run/f'level_{j}.json', dict(options=options, trace=trace))
    torch.save(heads.state_dict(), run/'best.pt')
    write(run/'complete.json', selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--lower', type=Path, default=Path('output/lower_jscc_truck_playroom_20261212'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--upper', type=Path, default=Path('output/center_screen_stages_20261212'))
    parser.add_argument('stage', choices=('scale','details'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == 'scale':
        fit_scale(args.root, args.lower, args.out)
    else:
        fit_details(args.root, args.lower, args.out, args.upper)
