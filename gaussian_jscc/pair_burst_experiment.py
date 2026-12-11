"""Truck pair-lane delivery and independent one/two-observation RMS-gain comparison."""
import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import pair_analog as analog, pair_burst as burst, pair_frame as frame
from .data import Geometry, morton_order, read_ply
from .sibling_geometry import encode_layout
from .sibling_geometry_audit import cameras, endpoint, source_symbols, teacher_tiers
from .sibling_position_channel import analyze, complex_noise
from .sibling_render_experiment import profile_from, write
from .sibling_render_sensitivity import TestRenders
from .stable_raster import stable_rasterization


SNRS = {5.: 16, 7.5: 8, 10.: 4, 15.: 4}


def source(store, name):
    ply = store/'output/maskgaussian_three_20261010_190401'/name/'point_cloud/iteration_35000/point_cloud.ply'
    raw, degree = read_ply(ply)
    geom = Geometry.fit(raw[:, :3], 16)
    grid = geom.quantize(raw[:, :3]).numpy()
    order = morton_order(grid)
    return raw[torch.from_numpy(order)], degree, geom, grid[order], order


def calibration(store, model, batch):
    raw, _, geom, _, _ = source(store, 'playroom')
    rng = np.random.default_rng(210731)
    q = rng.choice(np.arange(4, dtype=np.uint8), len(raw), p=[.15,.38,.22,.25])
    # Include uniform as well as mixed neighborhoods without reading the Truck allocation.
    block = np.arange(len(q)) // frame.BLOCK
    for k in (1, 2, 3):
        q[block % 12 == k] = k
    _, gains = source_symbols(raw, model, geom, q, batch)
    levels = np.maximum.reduceat(q, np.arange(0, len(q), frame.BLOCK))
    return analog.GainCodec.fit(gains, levels)


def scores(renders, rec, model, power, names):
    views = renders.measure(rec, model, power*.5, names)
    return dict(views=views, **{k:float(np.mean([v[k] for v in views])) for k in ('source_psnr','photo_psnr')})


def association(counts, truth, got, attributes, rec):
    starts = np.r_[0, np.cumsum(counts)]
    if not np.array_equal(rec.scene.attributes[:, :8], attributes[:, :8]):
        raise ValueError('received a base attribute belonging to another point')
    assigned, wrong, skipped = 0, 0, 0
    for tile, valid in enumerate(rec.valid):
        a = starts[tile*frame.TILE]
        b = starts[min((tile+1)*frame.TILE, len(counts))]
        for k,(lo,hi) in enumerate(((8,24),(24,48)), 2):
            sent = a+np.flatnonzero(truth[a:b] >= k)
            if not valid:
                skipped += len(sent)
                continue
            received = a+np.flatnonzero(got[a:b] >= k)
            if len(sent) != len(received):
                wrong += max(len(sent),len(received))
            else:
                wrong += int(np.count_nonzero((sent != received) | np.any(
                    attributes[sent,lo:hi] != rec.scene.attributes[received,lo:hi], axis=1)))
            assigned += len(received)
    return dict(enhancement_assignments=assigned, silent_wrong=wrong, skipped_enhancements=skipped,
                fallback_tiles=rec.valid.count(False), tier_mismatches=int(np.count_nonzero(truth != got)))


def gain_metrics(codec, rec, truth):
    levels = burst.maxima(rec.scene.counts, rec.scene.tiers)
    simple = np.ones_like(truth)
    errors, averaged, disagreement = [], [], []
    for k in range(3):
        active = levels > k
        logs = np.log2(truth[active,k].astype(float))
        errors.extend(np.log2(rec.scene.gains[active,k].astype(float))-logs)
        if rec.copies == 2:
            obs = rec.samples[active,k]
            separate = (codec.estimate(obs[:, :1], k, rec.power) + codec.estimate(obs[:, 1:], k, rec.power))*.5
            simple[active,k] = np.exp2(separate)
            averaged.extend(separate-logs)
            disagreement.extend(abs(obs[:,0]-obs[:,1])**2)
    result = dict(log2_gain_rmse=float(np.sqrt(np.mean(np.square(errors)))),
                  log2_gain_p99=float(np.quantile(abs(np.asarray(errors)),.99)))
    if rec.copies == 2:
        result.update(separate_log2_rmse=float(np.sqrt(np.mean(np.square(averaged)))),
                      two_observation_noise_power=float(np.mean(disagreement)*.5))
    return result, simple


def report(trials, expected):
    rows = [json.loads(path.read_text(encoding='utf8')) for path in sorted(trials.glob('*.json'))]
    by_condition = {}
    for condition in sorted({row['condition'] for row in rows}):
        group = [r for r in rows if r['condition']==condition]
        stats = {}
        for copies in (1,2):
            part = [r for r in group if r['copies']==copies]
            ok = [r for r in part if r['delivered']]
            stats[str(copies)] = dict(attempts=len(part), delivered=len(ok), uses=part[0]['uses'] if part else {},
                charged_total=sum(r['charged'] for r in part), strict=sum(r['fallback_tiles']==0 for r in ok))
            if ok:
                for key in ('source_psnr','photo_psnr','log2_gain_rmse','world_rmse','log2_gain_p99'):
                    stats[str(copies)][key] = float(np.mean([r[key] for r in ok]))
                for key in ('enhancement_assignments','silent_wrong','skipped_enhancements','tier_mismatches'):
                    stats[str(copies)][key] = sum(r[key] for r in ok)
        a = {r['seed']:r for r in group if r['copies']==1 and r['delivered']}
        b = [r for r in group if r['copies']==2 and r['delivered'] and r['seed'] in a]
        for r in b:
            if r['world_rmse'] != a[r['seed']]['world_rmse'] or r['base_attribute_hash'] != a[r['seed']]['base_attribute_hash']:
                raise ValueError('unpaired position or base-attribute noise')
        for key in ('source_psnr','photo_psnr','log2_gain_rmse'):
            stats['two_minus_one_'+key] = [r[key]-a[r['seed']][key] for r in b]
        if b:
            stats['exact_gain_photo_diagnostic'] = float(np.mean([a[r['seed']]['exact_gain']['photo_psnr'] for r in b]))
            stats['separately_decoded_average_photo'] = float(np.mean([r['separate_average']['photo_psnr'] for r in b]))
            comparable = [a[r['seed']] for r in b if 'original_order' in a[r['seed']]]
            if comparable:
                stats['pair_order_minus_original_photo'] = [r['photo_psnr']-r['original_order']['photo_psnr'] for r in comparable]
                stats['pair_order_minus_original_source'] = [r['source_psnr']-r['original_order']['source_psnr'] for r in comparable]
        by_condition[condition] = stats
    return dict(complete=len(rows)==expected, finished=len(rows), expected=expected, conditions=by_condition)


def run(store, out, check_gains=False):
    frozen = store/'output/alternating_clean_photo_gpu0_20261130_104900'
    teacher = store/'output/private128_truck_teacher_cleanphoto_gpu0_20261203_004215'
    history = store/'output/sibling_render_sensitive_truck_20261211'
    old = json.loads((history/'plan.json').read_text(encoding='utf8'))
    model, trained, identity = endpoint(frozen, teacher)
    recd = trained['scene_records']['truck']
    out.mkdir(exist_ok=True, parents=True)
    print('Calibrating gain prior on Playroom', flush=True)
    codec = calibration(store, model, trained['scene_records']['playroom']['blocks_per_batch'])
    profile = profile_from(store/'output/sibling_center_protection_truck_20261211/position_profile.npz')
    raw, degree, geom, grid, order = source(store, 'truck')
    original, hashes = teacher_tiers(teacher,len(raw),identity,recd)
    q = original[order]
    ids, blocks, counts, schedules = frame.arrange(q)
    tiers = q[ids]
    decoded = np.concatenate([frame.read_schedule(s,counts[i*frame.TILE:(i+1)*frame.TILE]) for i,s in enumerate(schedules)])
    if identity != old['model'] or not np.array_equal(tiers,decoded) or hashes['tier_sha256'] != old['tier_sha256']:
        raise ValueError('Truck source or finite pair association differs')
    print('Encoding frozen Truck attributes',flush=True)
    symbols, source_gains = source_symbols(raw, model, geom, q, recd['blocks_per_batch'])
    gains = source_gains[blocks]
    clean_attr = symbols[ids]
    del symbols
    bounds = np.r_[geom.lower.numpy(),geom.span.numpy()]
    unit = grid[ids]/65535.
    bands = analyze(unit,counts)
    _, old_ids = encode_layout(q)
    old_bands = analyze(grid[old_ids]/65535.,counts)
    slots = np.empty(len(q),np.int64)
    slots[ids] = np.arange(len(ids))
    old_rows = slots[old_ids]
    names = old['common_test_views']
    views = cameras(store/'data/tandt_db/tandt/truck', {**recd,'test_view_names':names})
    renders = TestRenders(raw, views, degree, recd['white_background'],'cuda')
    model.to('cuda')
    plan = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],
                                                 text=True).strip(),scene='truck',model=identity,**hashes,
                calibration_scene='playroom', calibration_seed=210731, gain_prior='Student t4 in log2 gain',
                gain_center=codec.center.tolist(),gain_spread=codec.spread.tolist(),
                attribute_and_layout_condition_db=10, snr_db=list(SNRS), seeds=old['seeds'],
                test_views=names,source_photo_psnr=renders.source_photo_psnr,live=len(tiers),blocks=len(counts),
                public_geometry_profile=profile.fingerprint().hex(),pair_chunk=frame.CHUNK,tile_blocks=frame.TILE,
                framing='clocked burst; occupancy, enhancement spans, local lane lengths and checksums',
                continuous_fields=['scene bounds','local coordinate scales','XYZ tree coefficients','attribute RMS gains'],
                gain_noise_estimate='pilot and equal-waveform differences' if check_gains else 'pilot',
                cost='complex channel uses actually emitted; equal energy per observation; no feedback or ARQ')
    planfile = out/'plan.json'
    if planfile.is_file() and json.loads(planfile.read_text(encoding='utf8')) != plan:
        raise ValueError('output already belongs to another plan')
    write(planfile,plan)
    trials = out/'trials'
    trials.mkdir(exist_ok=True)
    conditions = [(None,1211), *((s,seed) for seed in old['seeds'] for s in SNRS)]
    copy_counts = (2,) if check_gains else (1, 2)
    expected = len(copy_counts)*len(conditions)
    for snr,seed in conditions:
        key = 'finite' if snr is None else f'{snr:g}dB'
        width = SNRS.get(snr,4)
        if all((trials/f'{key}_{seed}_{n}.json').is_file() for n in copy_counts):
            continue
        attr = clean_attr
        if snr is not None:
            noise = complex_noise((len(q),48), seed+31, snr)
            attr = clean_attr+noise[ids]
            del noise
        world = analog.send_world(bounds, seed+29873, snr)
        geo, geometry_ledger = analog.send_geometry(profile,bands,counts,seed+19,snr,burst.repeat_level(width),paired_ids=ids)
        gain_obs = burst.gain_observations(codec,gains,seed+96103,snr)
        for copies in copy_counts:
            path = trials/f'{key}_{seed}_{copies}.json'
            if path.exists():
                continue
            wire, ledger = burst.transmit(counts,schedules,tiers,attr,gain_obs,world,geo,geometry_ledger,width,copies)
            n = ledger['framing']
            wire[:n] = analog.observed(wire[:n], seed+7, snr)
            row = dict(condition=key,seed=seed,copies=copies,charged=len(wire),uses=ledger)
            try:
                reception = burst.receive(wire,profile,codec)
            except ValueError as exc:
                if snr is None:
                    raise
                row.update(delivered=False,error=str(exc))
            else:
                if check_gains:
                    row['gain_noise_estimate'] = burst.gain_noise_from_repeats(reception)
                    levels = burst.maxima(reception.scene.counts,reception.scene.tiers)
                    checked = burst.estimate_gains(codec,reception.samples,levels,row['gain_noise_estimate'])
                    reception = replace(reception,scene=replace(reception.scene,gains=checked))
                rec = reception.scene
                if not np.array_equal(rec.counts,counts) or reception.copies != copies:
                    raise ValueError('undetected framing corruption')
                world_error = rec.unit*rec.bounds[3:]+rec.bounds[:3]-(unit*bounds[3:]+bounds[:3])
                err = np.linalg.norm(world_error,axis=1)
                row.update(delivered=True,pilot_noise=reception.power,world_rmse=float(np.sqrt(np.mean(err**2))),
                           world_p99=float(np.quantile(err,.99)),bounds_max_error=float(max(abs(rec.bounds-bounds))),
                           base_attribute_hash=hashlib.sha256(rec.attributes[:,:8].tobytes()).hexdigest(),
                           **association(counts,tiers,rec.tiers,attr,reception))
                numerical,simple = gain_metrics(codec,reception,gains)
                row.update(numerical,**scores(renders,rec,model,reception.power,names))
                if copies==1:
                    row['exact_gain'] = scores(renders,replace(rec,gains=gains),model,reception.power,names)
                    if all(reception.valid):
                        # Offline order-only diagnostic. The old per-point layout is evaluator knowledge.
                        wave, _ = analog.send_geometry(profile,old_bands,counts,seed+19,snr,burst.repeat_level(width),
                                                       paired_ids=old_ids)
                        old_unit, end = analog.read_geometry(wave,0,profile,counts,burst.repeat_level(width))
                        if end != len(wave):
                            raise ValueError('original-order geometry diagnostic is incomplete')
                        diag = replace(rec,unit=old_unit,tiers=rec.tiers[old_rows],attributes=rec.attributes[old_rows])
                        row['original_order'] = scores(renders,diag,model,reception.power,names)
                        del wave,diag
                elif not check_gains:
                    row['separate_average'] = scores(renders,replace(rec,gains=simple),model,reception.power,names)
                if snr is None and (row['world_rmse']>.001 or row['silent_wrong'] or row['fallback_tiles']
                                    or row['tier_mismatches'] or row['log2_gain_rmse']>1e-4):
                    raise ValueError(f'finite round trip mismatch: {row["world_rmse"]}, {row["log2_gain_rmse"]}')
                del rec,reception
            write(path,row)
            del wire
            print(key,seed,copies,row.get('photo_psnr',row.get('error')),row.get('silent_wrong'),flush=True)
            write(out/'summary.json', report(trials,expected))
    write(out/'summary.json', report(trials,expected))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--check-gains',action='store_true',help='Receiver-only replay of the identical two-copy burst')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads), stable_rasterization(256 << 20):
        run(args.store.resolve(),args.out.resolve(),args.check_gains)
