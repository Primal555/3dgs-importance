"""Paired B1 geometry evaluation and physical mixed-Truck waveforms with frozen attributes."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import pair_analog as analog, pair_burst as burst
from .pair_frame import arrange
from .range_experiment import (ENDPOINT, PROFILE, TEACHER, build_layout, profile_from, scene_data, tier_vector, write)
from .range_curve import MODELS, RangeJSCC, CurveRangeJSCC
from .sibling_geometry_audit import cameras, endpoint, source_symbols
from .sibling_position_channel import analyze, complex_noise
from .sibling_render_probe import PairedRender


def trained(run):
    complete = json.loads((run/'complete.json').read_text(encoding='utf8'))
    checkpoint = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['step'] != complete['best_step']:
        raise ValueError('validation selection mismatch')
    version = checkpoint.get('version', RangeJSCC.version)
    if json.loads((run/'plan.json').read_text(encoding='utf8'))['version'] != version:
        raise ValueError('range model does not match the training plan')
    model = MODELS[version]()
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval(), dict(version=version, step=checkpoint['step'],
                              sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest())


@torch.no_grad()
def clean_range_errors(sample, model):
    """Measure the encoder/decoder alone, without any error in the other geometry fields."""
    z = model.sender(sample.logs, sample.levels, sample.lengths, 10.)
    decoded, _, _ = model.receiver(z, sample.levels, sample.lengths, 0.)
    delta = decoded - sample.logs
    stats = {}
    for label, mask in [('all', sample.logs >= 0), ('high', (sample.levels >= 6)[:, None].expand_as(delta)),
                        ('low', sample.logs < 6), ('large', sample.logs >= 12),
                        ('mid', (sample.logs >= 6) & (sample.logs < 12))]:
        e = delta[mask]
        if not e.numel():
            continue
        relative = (torch.exp2(e) - 1).abs()
        stats[label] = dict(items=e.numel(), bias=float(e.mean()), log_rmse=float(e.square().mean().sqrt()),
                            abs_rel_p50_p90_p99=torch.quantile(relative, e.new_tensor([.5,.9,.99])).tolist(),
                            gt10pct=float((relative > .1).float().mean()))
    # Step one log at a time, backwards at the upper boundary. A reversed response
    # exposes a fold even when the absolute error at a particular input is small.
    changes = []
    for axis in range(3):
        source = sample.logs.clone()
        sign = torch.where(source[:, axis] <= 15.99, 1., -1.)
        source[:, axis] += sign * .01
        wire = model.sender(source, sample.levels, sample.lengths, 10.)
        result, _, _ = model.receiver(wire, sample.levels, sample.lengths, 0.)
        changes.append(sign * (result[:, axis] - decoded[:, axis]))
    diff = torch.cat(changes)
    stats['increment'] = dict(count=diff.numel(), reverse=int((diff < 0).sum()), flat=int((diff == 0).sum()),
                              max_error=float((diff - .01).abs().max()) if diff.numel() else None)
    stats['max_abs_log_error'] = float(delta.abs().max()) if delta.numel() else None
    return stats


def geometry(root, run, scenes, seeds, snrs=(10.,)):
    """Use untouched layout and noise seeds. These diagnostics exclude delivery status and costs."""
    model, identity = trained(run)
    initial = CurveRangeJSCC().eval() if isinstance(model, CurveRangeJSCC) else None
    profile = profile_from(root/'output'/PROFILE)
    # Reuse the same standardized Gaussian draws across SNRs. Keep the original
    # 10 dB files comparable with the archived first iteration.
    dest = run if tuple(snrs) == (10.,) else run/'snr_sweep'
    dest.mkdir(exist_ok=True)
    clean_errors = {}
    for scene in scenes:
        _, _, geom, grid, order = scene_data(root, scene)
        q = tier_vector(root, grid, geom, order, 3, 838473)
        layout = build_layout(profile, grid, geom, q)
        del grid, order
        rows = []
        for snr, seed in [(None, 878114)] + [(db, 878115+i) for db in snrs for i in range(seeds)]:
            sample = layout.observe(snr,seed,'cpu',baseline=True)
            if snr is None:
                clean_errors[scene] = clean_range_errors(sample, model)
            scores = sample.compare(model)
            if initial is not None:
                # Same estimator before any updates isolates the net effect of training.
                with torch.no_grad():
                    pred = sample.forward(initial, auxiliary=False)[1]
                    scores['initial'] = sample.metrics(pred)
            rows.append(dict(seed=seed,snr=snr,**scores))
            print(scene,snr,seed,[round(scores[k]['world_rmse'],5) for k in ('P','N','raw')],flush=True)
            write(dest/f'geometry_{scene}.json',dict(model=identity,layout_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                  points=len(layout.unit),rows=rows, scope='complete geometry only, independent noise, no attribute wave'))
            del sample
        del layout
    write(dest/'clean_ranges_analysis.json', clean_errors)


def truck(root, run, seeds, views, include_finite):
    store = root/'output'
    prior = json.loads((store/'pair_burst_repeat_truck_20261211/plan.json').read_text(encoding='utf8'))
    codec = analog.GainCodec(np.array(prior['gain_center']), np.array(prior['gain_spread']))
    profile = profile_from(store/PROFILE)
    model, plan, identity = endpoint(store/ENDPOINT, store/TEACHER)
    if identity != prior['model'] or profile.fingerprint().hex() != prior['public_geometry_profile']:
        raise ValueError('wrong frozen endpoint or position profile')
    rec = plan['scene_records']['truck']
    raw, degree, geom, grid, order = scene_data(root,'truck')
    q = tier_vector(root, grid, geom, order, 'teacher', 0)
    ids, blocks, counts, schedules = arrange(q)
    unit = grid[ids]/65535.
    tiers = q[ids]
    bounds = np.r_[geom.lower.numpy(),geom.span.numpy()]
    bands = analyze(unit,counts)
    net, tag = trained(run)
    print('Encoding retained-only Truck symbols', flush=True)
    start = time.monotonic()
    symbols, source_gains = source_symbols(raw[torch.from_numpy(order)],model,geom,q,
                                           rec['blocks_per_batch'],retained_only=True)
    clean, gains = symbols[ids], source_gains[blocks]
    del symbols
    if not set(views).issubset(rec['test_view_names']):
        raise ValueError('requested view outside Truck test set')
    cameras_by_name = cameras(root/'data/tandt_db/tandt/truck', {**rec,'test_view_names':views})
    renderer = PairedRender(raw[torch.from_numpy(order)], cameras_by_name, degree, rec['white_background'], len(views), None)
    print('CPU source vs photos',renderer.source_photo_psnr, 'seconds',time.monotonic()-start,flush=True)
    dest = run/'physical_truck'
    dest.mkdir(exist_ok=True)
    write(dest/'plan.json',dict(model=tag,attribute_model=identity,views=views,
          source_photo_psnr=renderer.source_photo_psnr, active_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
          attributes_sha256=hashlib.sha256(clean.tobytes()).hexdigest(), retained_only=True,
          gain='separate',gain_calibration='playroom',snr_condition=10, seeds=seeds,finite=include_finite,
          scope='CPU rendering, in-band control, real received gains, retained-point encoding'))
    for snr,seed in [(10.,s) for s in seeds] + ([(None,1211)] if include_finite else []):
        attr = clean if snr is None else clean+complex_noise((len(q),48),seed+31,snr)[ids]
        world = analog.send_world(bounds, seed+29873, snr)
        gain_obs = burst.gain_observations(codec, gains, seed+96103,snr)
        expected_cost = None
        for name in ('P','N','raw'):
            encoder = None if name=='P' else partial(net.encode_group,tx_snr=10.)
            decoder = None if name=='P' else partial(net.decode_group,repair=name=='N')
            if name!='raw':
                geo, cost = analog.send_geometry(profile,bands,counts,seed+19,snr,None,paired_ids=ids,
                                                  range_encoder=encoder)
                wire, ledger = burst.transmit(counts,schedules,tiers,attr,gain_obs,world,geo,cost,4,2,
                                                neural_ranges=encoder is not None, range_slot=net.slot)
                n = ledger['framing']
                wire[:n] = analog.observed(wire[:n],seed+7,snr)
                if expected_cost is not None and ledger != expected_cost:
                    raise ValueError('unmatched channel budget')
                expected_cost = ledger
            path = dest/f'{seed}_{name}.json'
            row = dict(snr=snr,seed=seed,arm=name,uses=ledger,charged=len(wire),
                       reused_observation=name=='raw',waveform_sha256=hashlib.sha256(wire).hexdigest())
            try:
                reception = burst.receive(wire, profile, codec, range_decoder=decoder, separate_gains=True,
                                          range_slot=net.slot)
            except ValueError as error:
                write(path,dict(row,delivered=False,error=str(error)))
                continue
            delivered = reception.scene
            if not np.array_equal(delivered.counts, counts) or reception.copies != 2:
                raise ValueError('undetected control mismatch')
            err = delivered.unit*delivered.bounds[3:]+delivered.bounds[:3]-(unit*bounds[3:]+bounds[:3])
            err = np.linalg.norm(err,axis=1)
            mismatches = int(np.sum(delivered.tiers != tiers))
            for k,(lo,hi) in enumerate(((0,8),(8,24),(24,48)),1):
                active = delivered.tiers>=k
                if not np.array_equal(delivered.attributes[active,lo:hi],attr[active,lo:hi]):
                    raise ValueError('wrong attribute assignments')
            row.update(delivered=True, fallback_tiles=delivered.erased_control_pages, wrong_tiers=mismatches,
                       pilot=reception.power, world_rmse=float(np.sqrt(np.mean(err**2))),
                       world_p99=float(np.quantile(err,.99)))
            if name=='raw' and snr is None:
                if not np.array_equal(saved_unit,delivered.unit):
                    raise ValueError('finite repair must be an exact identity')
                row.update(saved_quality)
            else:
                quality = renderer.measure(delivered, model, reception.power*.5)
                row.update(quality)
                if name=='N' and snr is None:
                    saved_unit,saved_quality=delivered.unit,quality
            write(path,row)
            print(seed,name,'RMSE',row['world_rmse'],'PSNR',row['source_psnr'],row['photo_psnr'],
                  'elapsed',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--truck-render',action='store_true')
    parser.add_argument('--scenes',nargs='+',default=('truck','playroom','drjohnson'))
    parser.add_argument('--draws',type=int,default=8)
    parser.add_argument('--geometry-snrs', type=float, nargs='+', choices=(5., 7.5, 10., 15.), default=(10.,))
    parser.add_argument('--seeds',type=int,nargs='+',default=[2211])
    parser.add_argument('--views',nargs='+',default=['000065','000193'])
    parser.add_argument('--finite',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.truck_render:
        if tuple(args.geometry_snrs) != (10.,):
            parser.error('The frozen Truck attribute link uses 10 dB only')
        truck(args.root,args.run,args.seeds,args.views,args.finite)
    else:
        geometry(args.root,args.run,args.scenes,args.draws,args.geometry_snrs)
