"""Independent geometry checks for the screen-space center training stages."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .center_detail import detail_network, receive_details, reconstruct, transmit_details
from .center_evaluation import metrics
from .center_link import Section, subcenters
from .center_refinement import PREFIXES
from .center_refinement_experiment import estimate, neighborhood, parent, receive_base, restored
from .center_screen_experiment import SUPERVISION, link, load, original
from .pair_frame import source_order
from .range_experiment import scene_data, tier_vector, write
from .sibling_position_channel import analyze


@torch.no_grad()
def finite(root, archive, out):
    _, _, geom, grid, order = scene_data(root, 'truck')
    q = tier_vector(root, grid, geom, order, 'teacher', 0)
    x, sizes, counts = subcenters(grid, q)
    ids, _, blocks = source_order(q)
    batch = x, Section(sizes), geom.span, geom.lower, counts.float(), None
    net, ranges, head, _ = original(root)
    lower = detail_network()
    lower.load_state_dict(load(archive/'details/final.pt'))
    wire = transmit_details(lower, ranges, analyze(grid[ids]/65535., blocks)[:8], blocks, None, 0)
    details = receive_details(lower, ranges, wire, blocks, 0.)
    rows = {}
    for name in SUPERVISION:
        state = load(out/name/'best.pt')
        net.load_state_dict(state['net'])
        head.load_state_dict(state['head'])
        centers, _ = link(net, ranges, head, batch, None, 42)
        unit = reconstruct(centers.numpy(), details, blocks)
        rows[name] = dict(mismatch=int((np.rint(unit*65535.) != grid[ids]).any(1).sum()),
                          max=float(np.max(abs(unit-grid[ids]/65535.))))
    frozen, _, anchor = parent(root, out)
    rec, _ = receive_base(frozen, batch, None, 42)
    graph = neighborhood(out)
    for name in ('budget', 'axes'):
        model = restored(out, name, anchor)
        table = model.curve.dictionary()
        for k in PREFIXES:
            est, _ = estimate(model, model, rec, batch, None, 42, k, (table, table))
            if not torch.equal(rec.coarse, est.center) or not torch.equal(rec.coarse, graph(est, rec, k)):
                raise ValueError('finite bypass changed coordinates')
    write(out/'finite.json', dict(kept=len(ids), exact_refinement_bypass=True, upper_and_lower=rows))


@torch.no_grad()
def audit(root, out):
    frozen, _, anchor = parent(root, out)
    graph = neighborhood(out)
    models = {k: restored(out, k, anchor) for k in ('budget', 'axes')}
    tables = {k: v.curve.dictionary() for k, v in models.items()}
    records = []
    for scene in ('truck', 'playroom', 'drjohnson'):
        raw, _, geom, grid, order = scene_data(root, scene)
        del raw
        q = tier_vector(root, grid, geom, order, 3, 838473)
        x, sizes, weights = subcenters(grid, q)
        for j in range(4):
            i = j*len(sizes)//4
            section = Section(sizes[i:i+32])
            count = weights[i*4:(i+32)*4]
            batch = x[i:i+32], section, geom.span, geom.lower, count.float(), None
            target = batch[0][section.valid]
            for db in (5., 8.37, 10., 15.):
                for _ in range(4):
                    seed = 34000000+64*len(records)
                    rec, base = receive_base(frozen, batch, db, seed)
                    row = dict(scene=scene, snr=db, first_page=i, seed=seed, upper=base,
                               projection=metrics(rec.coarse, target, geom.span, count))
                    for name, model in models.items():
                        table = tables[name]
                        for k in PREFIXES:
                            est, cost = estimate(model, model, rec, batch, db, seed, k, (table, table))
                            row[f'additional_{k}'] = cost
                            row[f'{name}_{k}'] = metrics(est.center, target, geom.span, count)
                            if name == 'axes':
                                pred = graph(est, rec, k)
                                row[f'neighbors_{k}'] = metrics(pred, target, geom.span, count)
                    records.append(row)
        print(scene, len(records), flush=True)
    write(out/'upper_holdout.json', dict(
        role='Upper centers only. Four 32-page windows per scene, four draws per channel and window.',
        cost='Upper payload and optional refinement only. Pilot and world frame excluded.',
        layout_seed=838473, anchor=anchor, rows=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    finite(args.root, args.archive, args.out)
    audit(args.root, args.out)
