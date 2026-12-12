"""Paired CPU render of neural geometry and attributes for the fixed Truck tier layout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .center_detail import detail_network
from .center_evaluation import models
from .center_full_link import attribute_observations, gain_decode, gain_signal, geometry, received_scene
from .center_reliability import Reliability
from .center_reliability_experiment import identity
from .pair_frame import source_order
from .range_experiment import ENDPOINT, TEACHER, scene_data, tier_vector, write
from .sibling_geometry_audit import cameras, endpoint, projection, source_symbols
from .sibling_render_probe import PairedRender, decode_gaussians


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_link(parent, base, details):
    net, ranges = models(parent, base)
    lower = detail_network()
    lower.load_state_dict(torch.load(details/'final.pt', weights_only=True, map_location='cpu'))
    return net.eval(), ranges.eval(), lower.eval()


def truck(root):
    model, plan, code = endpoint(root/'output'/ENDPOINT, root/'output'/TEACHER)
    raw, degree, geom, grid, order = scene_data(root, 'truck')
    q = tier_vector(root, grid, geom, order, 'teacher', 0)
    return raw[torch.from_numpy(order)], degree, geom, grid, q, model, plan['scene_records']['truck'], code


def renderer(root, raw, degree, rec, n):
    views = cameras(root/'data/tandt_db/tandt/truck', rec)
    return PairedRender(raw, views, degree, rec['white_background'], n, None)


def projected_errors(views, unit, bounds, reference, frame):
    """Mean per-view fraction displaced by over one pixel or lost behind the camera."""
    source = (reference.astype(np.float32)*frame[3:]+frame[:3]).astype(np.float64)
    estimate = unit*bounds[3:]+bounds[:3]
    rows = projection(source, estimate, views)['views']
    return float(np.mean([(v['over_one_pixel']+v['behind'])/v['in_frustum'] for v in rows
                          if v['in_frustum']]))


def score(paired, decoded, unit, bounds, reference, frame):
    if len(decoded) != len(unit) or not torch.isfinite(decoded).all():
        raise ValueError('invalid decoded attribute scene')
    xyz = unit.astype(np.float32)*bounds[3:]+bounds[:3]
    np.testing.assert_allclose(decoded[:,:3].numpy(), xyz, atol=2.e-6, rtol=0.)
    e = np.linalg.norm(unit*bounds[3:]+bounds[:3]-(reference*frame[3:]+frame[:3]), axis=1)
    views = {name: camera for name, camera, _, _ in paired.targets}
    return dict(over_one_pixel=projected_errors(views,unit,bounds,reference,frame),
                world_rmse=float(np.mean(e**2)**.5), world_p99=float(np.quantile(e,.99)),
                world_max=float(e.max()), **paired.measure_raw(decoded))


def costs(fields, mode):
    if mode in ('xyz16', 'ideal_upper'):
        return None  # Diagnostic interventions use ground truth, never RD operating points.
    return sum(fields.values()) - (fields['third'] if mode.startswith('two_') else 0)


def check_finite(positions, target_grid, reference_gains, received_gains, slots):
    """Round only during the audit. Rendering always sees the actual recovered positions."""
    rows = {}
    exact, frame = positions['xyz16']
    for name, (unit, bounds) in positions.items():
        err = np.linalg.norm(unit*bounds[3:]+bounds[:3]-(exact*frame[3:]+frame[:3]), axis=1)
        changed = np.any(np.rint(unit*65535.) != target_grid, axis=1).sum()
        rows[name] = dict(rmse=float(np.mean(err**2)**.5), max=float(err.max()), grid_mismatch=int(changed))
    return dict(rows=rows, attribute_slots=slots,
                maximum_gain_error=float(np.abs(received_gains-reference_gains).max()))


@torch.no_grad()
def run(root, parent, base, details, reliability, out, n, seed, snr):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    raw, degree, geom, grid, q, model, rec, code = truck(root)
    ids, blocks, counts = source_order(q)
    tiers = q[ids]
    selected = json.loads((reliability/'plan.json').read_text(encoding='utf8'))
    if selected['frozen'] != identity(parent):
        raise ValueError('wrong parent of reliability head')
    checkpoint = torch.load(reliability/'best.pt', weights_only=True, map_location='cpu')
    if checkpoint['step'] != json.loads((reliability/'complete.json').read_text())['best_step']:
        raise ValueError('unselected reliability checkpoint')
    head = Reliability().eval()
    head.load_state_dict(checkpoint['model'])
    tx, rx = (load_link(parent, base, details) for _ in range(2))
    frame = np.r_[geom.lower.numpy(),geom.span.numpy()]
    positions, fields, power = geometry(grid, q, frame, tx, rx, head, snr, seed)
    z, gains = source_symbols(raw, model, geom, q, rec['blocks_per_batch'], retained_only=True)
    clean = z[ids]
    del z
    attributes, fields['attributes'] = attribute_observations(clean, ids, len(q), tiers, seed, snr)
    # Every active block in this teacher layout contains a third-tier point.
    if not np.all(np.maximum.reduceat(tiers, np.r_[0,np.cumsum(counts)[:-1]]) == 3):
        raise ValueError('expected three gains in each Truck block')
    signal = gain_signal(gains[blocks], tx[2][0], tx[2][0].dictionary(), seed*64+37, snr)
    received_gains = gain_decode(signal, rx[2][0], rx[2][0].dictionary(), power)
    fields['gain'] = signal.numel()//2
    check = json.loads((base/'physical_truck/plan.json').read_text(encoding='utf8'))
    if (check['attribute_model'] != code or check['active_sha256'] != hashlib.sha256(q.tobytes()).hexdigest()
            or check['attributes_sha256'] != hashlib.sha256(clean.tobytes()).hexdigest()):
        raise ValueError('historical frozen attribute control mismatch')
    paired = renderer(root, raw, degree, rec, n)
    write(out/'plan.json', dict(scope='Truck fixed tier sequence and block counts known to both endpoints',
          retained=len(ids), snr=snr, attribute_condition=10., seed=seed, pilot=power, fields=fields,
          source_photo_psnr=paired.source_photo_psnr, views=[t[0] for t in paired.targets],
          tier_sha256=check['active_sha256'], attributes_sha256=check['attributes_sha256'],
          attribute_model=code, upper=digest(parent/'best.pt'), ranges=digest(base/'best.pt'),
          details=digest(details/'final.pt'), head=digest(reliability/'best.pt')))
    exact = positions['xyz16'][0]
    if snr is None:
        check = check_finite(positions, grid[ids], gains[blocks], received_gains, fields['attributes'])
        write(out/'finite_checks.json', check)
        # The gate is bypassed without noise. Only render the full endpoint once.
        positions = {'three_checked': positions['three_checked']}
    for mode,(unit,bounds) in positions.items():
        received = received_scene(unit, bounds, received_gains, counts, tiers, attributes)
        decoded = decode_gaussians(received, model, power*.5)
        quality = score(paired, decoded, unit, bounds, exact, frame)
        write(out/f'{mode}.json', dict(mode=mode, uses=costs(fields,mode), **quality))
        print(mode, quality['source_psnr'], quality['photo_psnr'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    for name in ('parent','ranges','details','reliability','out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--finite', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed = (1211 if args.finite else 2211) if args.seed is None else args.seed
    run(args.root, args.parent, args.ranges, args.details, args.reliability, args.out,
        args.views, seed, None if args.finite else 10.)
