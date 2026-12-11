"""Paired whole-burst evaluation of render-sensitive coordinate protection on Truck."""
import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData
from threadpoolctl import threadpool_limits

from . import sibling_render_allocation as allocation
from .data import Geometry, morton_order, read_ply
from .sibling_blind_phase import BlindPhase, fit_blind, fixed_rewards
from .sibling_center_positions import CenterProfile, CenterRanges, center_schedule, pack_directory
from .sibling_control import LayoutWaveform, control_uses
from .sibling_delivery import make_directory, noisy_control, pack_attributes, receive_sections
from .sibling_geometry import BLOCK, decode_layout, encode_layout
from .sibling_geometry_audit import cameras, endpoint, projection, source_symbols, teacher_tiers
from .sibling_local_positions import LocalProfile, LocalRanges
from .sibling_position_channel import PositionProfile, analyze, complex_noise
from .sibling_render_sensitivity import TestRenders, displacement_check, estimate, spaced
from .stable_raster import stable_rasterization


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def profile_from(path):
    with np.load(path, allow_pickle=False) as data:
        base = PositionProfile(data['scales'], data['ratios'])
        fine = LocalProfile(base, data['local_alpha'], data['local_ratios'])
        return CenterProfile(fine, data['center_alpha'], data['center_ratios'])


def calibration(ply, local, seed):
    vertex = PlyData.read(str(ply))['vertex'].data
    xyz = torch.from_numpy(np.stack([vertex[a] for a in ('x','y','z')], axis=1).astype(np.float32))
    geom = Geometry.fit(xyz, 16)
    grid = geom.quantize(xyz).numpy()
    unit = grid[morton_order(grid)] / 65535.
    counts = np.minimum(BLOCK, len(unit)-np.arange(0,len(unit),BLOCK))
    bands = analyze(unit, counts)
    return fit_blind(local, bands, counts, LocalRanges.from_source(bands, counts, split=True), seed)


@dataclass
class Arm:
    name: str
    blind: object
    keep: tuple
    directory: bytes
    control: np.ndarray
    ledger: tuple


def prepare_arms(layout, bounds, gains, identity, profile, unit, counts, bands, ranges, attributes,
                 cap, old_ledger, sensitivity, policy, fixed, control, out):
    base = make_directory(layout, bounds, gains, identity, profile.local.base, unit)
    directory, fine_size = pack_directory(base, ranges, profile, cap)
    nc = control_uses(len(directory))
    low, high, ng = center_schedule(ranges, counts, cap, len(base), fine_size, nc, attributes)
    ledger = (nc, ng, attributes)
    if sum(ledger) != cap or ledger != tuple(old_ledger[k] for k in ('control','xyz','attributes')):
        raise ValueError('could not reproduce historical protected-center ledger')
    bank = allocation.TemplateBank(counts, ranges, bounds[3:])
    old = Arm('protected_centers', None, (low, high), directory, control.transmit(directory), ledger)
    arms = {old.name: old}
    reports = {old.name: dict(directory_bytes=len(directory), ledger=list(ledger))}
    for name, blind in (('render10',None), ('blind',policy)):
        total_bytes = len(directory)+(len(counts)+3)//4
        available, upper, n_geo = allocation.budget(counts, ranges, cap, len(base), fine_size, total_bytes, attributes)
        rewards = bank.rewards(bands, sensitivity, profile.local, fixed, blind)
        choices = bank.select(rewards, available)
        low_new = bank.mask(choices, available)
        kp = low_new, upper
        for a,b in zip(upper, high):
            np.testing.assert_array_equal(a,b)
        payload = allocation.directory(base,ranges,profile,cap,choices,blind)
        ctl = control.transmit(payload)
        ledger = (len(ctl),n_geo,attributes)
        if sum(ledger) != cap or len(payload) != total_bytes:
            raise ValueError('new waveform exceeds agreed fixed budget')
        old_mask = np.concatenate([low[k][idx] for k,idx in enumerate(bank.indices,1)])
        new_mask = np.concatenate([low_new[k][idx] for k,idx in enumerate(bank.indices,1)])
        if int(new_mask.sum()) != available:
            raise ValueError('receiver reconstructible quota differs from sender choice')
        arms[name] = Arm(name,blind,kp,payload,ctl,ledger)
        reports[name] = dict(directory_bytes=len(payload), ledger=list(ledger), selector_bytes=total_bytes-len(directory),
                             eligible_axes=len(rewards), old_thirds=int(old_mask.sum()), new_thirds=available,
                             switches_in=int((~old_mask & new_mask).sum()), switches_out=int((old_mask & ~new_mask).sum()),
                             blocks_per_template=np.bincount(choices,minlength=4).tolist(),
                             predicted_retained_gain_old=float(rewards[old_mask].sum()),
                             predicted_retained_gain_new=float(rewards[new_mask].sum()))
    for arm in arms.values():
        payload,start,erased = control.receive(arm.control)
        if payload != arm.directory or start != len(arm.control) or erased:
            raise ValueError('noiseless directory verification failed')
        (out/(arm.name+'.directory')).write_bytes(payload)
        reports[arm.name]['directory_sha256'] = digest(payload)
    return arms, reports


def paired_summary(rows, common):
    metrics = ('source_psnr','photo_psnr')
    def row_mean(r):
        sample = [v for v in r['views'] if v['view'] in common]
        if len(sample) != len(common):
            raise ValueError('paired render cameras differ')
        return {key:float(np.mean([v[key] for v in sample])) for key in metrics}
    summary = {}
    for snr in sorted({r['snr'] for r in rows if r['mode']=='awgn'}):
        group = [r for r in rows if r['mode']=='awgn' and r['snr']==snr]
        report = {}
        for arm in sorted({r['arm'] for r in group}):
            part = [r for r in group if r['arm']==arm]
            ok = [r for r in part if r['delivered']]
            report[arm] = dict(attempts=len(part), delivered=len(ok), total_sent=sum(r['charged'] for r in part))
            if ok:
                for key in metrics:
                    report[arm][key] = float(np.mean([row_mean(r)[key] for r in ok]))
        for base, target in (('protected_centers','render10'), ('render10','blind')):
            matched = []
            for seed in sorted({r['seed'] for r in group}):
                pair = {r['arm']:r for r in group if r['seed']==seed}
                if base in pair and target in pair:
                    a,b = pair[base],pair[target]
                    matched.append((a,b))
            if not matched:
                continue
            results = {}
            for name,pairs in (('delivered', [(a,b) for a,b in matched if a['delivered'] and b['delivered']]),
                               ('verified_directory_diagnostic_all',matched)):
                if not pairs:
                    continue
                diffs = [{k:row_mean(b)[k]-row_mean(a)[k] for k in metrics} for a,b in pairs]
                results[name] = dict(n=len(diffs), seeds=[a['seed'] for a,b in pairs],
                                     **{k:[d[k] for d in diffs] for k in metrics})
                for k in metrics:
                    results[name][k+'_mean'] = float(np.mean(results[name][k]))
            report[target+'_minus_'+base] = results
        summary[str(snr)] = report
    return summary


def run(args):
    store, out = args.store.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    reference = store/'output/sibling_center_protection_truck_20261211'
    ref = json.loads((reference/'audit.json').read_text(encoding='utf8'))
    run_path = store/'output/alternating_clean_photo_gpu0_20261130_104900'
    teacher = store/'output/private128_truck_teacher_cleanphoto_gpu0_20261203_004215'
    scene_root = store/'output/maskgaussian_three_20261010_190401'
    ply = Path('point_cloud/iteration_35000/point_cloud.ply')
    source = store/'data/tandt_db/tandt/truck'
    profile = profile_from(reference/'position_profile.npz')
    model,model_plan,identity = endpoint(run_path,teacher)
    raw,degree = read_ply(scene_root/'truck'/ply)
    geom = Geometry.fit(raw[:,:3],16)
    record = model_plan['scene_records']['truck']
    if geom.to_dict()!=record['geometry'] or identity!=ref['codec_id'] or len(raw)!=ref['source_points']:
        raise ValueError('unexpected frozen endpoint or source PLY')
    grid = geom.quantize(raw[:,:3]).numpy()
    order = morton_order(grid)
    raw = raw[torch.from_numpy(order)]
    original, hashes = teacher_tiers(teacher,len(raw),identity,record)
    q = original[order]
    if any(ref[k]!=v for k,v in hashes.items()) or np.count_nonzero(q)!=ref['live_points']:
        raise ValueError('historical teacher mismatch')
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    unit = grid[order][ids]/65535.
    np.testing.assert_array_equal(q[ids],tiers)
    bounds = np.r_[geom.lower.numpy(),geom.span.numpy()]
    bands = analyze(unit,counts)
    ranges = CenterRanges.from_source(bands,counts)
    train_names = spaced(record['train_view_names'],args.train_views)
    extra_names = spaced([n for n in record['train_view_names'] if n not in train_names],4)
    if set(train_names+extra_names) & set(record['test_view_names']+record['validation_view_names']):
        raise ValueError('training cameras overlap evaluation split')
    test_views = cameras(source,record)
    def training_views(names):
        return cameras(source,{**record,'test_view_names':names})
    common = spaced(test_views,8)
    rev = subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[1]),'rev-parse','HEAD'],text=True).strip()
    plan = dict(revision=rev,scene='truck',model=identity,**hashes,source_points=len(raw),retained=len(ids),
                xyz_sha256=digest(np.rint(unit*65535).astype('<u2').tobytes()),calibration_scene='playroom',
                center_profile_sha256=digest((reference/'position_profile.npz').read_bytes()),
                source_train_views=train_names,independent_displacement_views=extra_names,rademacher_probes=args.probes,
                sensitivity_seed=142031,calibration_seed=490813,test_views=list(test_views),common_test_views=common,
                seeds=[2211+1000*i for i in range(args.trials)],physical_snr_db=[10.,5.,7.5,12.5,15.],
                cap=ref['total_use_cap'],ledger_order=['directory_pilots','xyz','attributes'],
                attribute_condition_db=10,receiver_noise='complex power measured on 32 existing pilot uses',
                geometry_acceptance='verified in-band directory and finite XYZ; independent global XYZ16 exact flag',
                missing_directory='charged unsuccessful delivery; separate geometry result with verified clean directory')
    plan_path = out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf8')) != plan:
        raise ValueError('existing output belongs to another experiment')
    write(plan_path,plan)
    cache = out/'sensitivity.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            sensitivity = [data['level1'],data['level2']]
    else:
        print('Computing render sensitivity', flush=True)
        sensitivity = estimate(raw,ids,counts,bounds[3:],training_views(train_names),degree,
                               record['white_background'],args.device,args.probes,plan['sensitivity_seed'])
        np.savez(out/'sensitivity.tmp.npz',level1=sensitivity[0],level2=sensitivity[1])
        (out/'sensitivity.tmp.npz').replace(cache)
    print('Calibrating on Playroom',flush=True)
    calibration_file = out/'blind_phase.npz'
    if calibration_file.exists() and (out/'calibration.json').exists():
        with np.load(calibration_file, allow_pickle=False) as data:
            policy = BlindPhase(*(data[k] for k in ('thresholds','priors','repeat','rewards')))
    else:
        policy,info = calibration(scene_root/'playroom'/ply,profile.local,plan['calibration_seed'])
        np.savez(out/'blind_phase.tmp.npz',**vars(policy))
        (out/'blind_phase.tmp.npz').replace(calibration_file)
        write(out/'calibration.json',info)
    print('Encoding frozen attributes',flush=True)
    symbols,gains = source_symbols(raw,model,geom,q,record['blocks_per_batch'])
    clean_attr = pack_attributes(symbols[ids],tiers)
    del symbols
    model.to(args.device)
    control = LayoutWaveform()
    arms,ledgers = prepare_arms(layout,bounds,gains,identity,profile,unit,counts,bands,ranges,len(clean_attr),
                                plan['cap'],ref['paths']['protected_centers']['uses'],sensitivity,policy,
                                fixed_rewards(profile.local,142621),control,out)
    white = record['white_background']
    probe = TestRenders(raw,test_views,degree,white,args.device)
    write(out/'allocation.json',dict(arms=ledgers,source_photo_psnr=probe.source_photo_psnr,
                                     historical_source_photo_psnr=ref['render_probe']['source_photo_psnr']))
    trial_dir = out/'trials'
    trial_dir.mkdir(exist_ok=True)
    modes = [('finite',10.,1211)]
    modes += [('awgn',snr,seed) for seed in plan['seeds'] for snr in plan['physical_snr_db']]
    for mode,snr,seed in modes:
        finite = mode=='finite'
        selected = list(arms) if finite or snr==10. else ['render10','blind']
        todo = [(arms[name],trial_dir/f'{mode}_{snr:g}_{seed}_{name}.json') for name in selected]
        if all(p.exists() for arm,p in todo):
            continue
        attr = clean_attr
        if not finite:
            noise = complex_noise((len(q),48),seed+31,snr)
            attr = clean_attr + pack_attributes(noise[ids],tiers)
            del noise
        for arm,path in todo:
            if path.exists():
                continue
            print('Receiving',arm.name,mode,snr,seed,flush=True)
            options = dict(snr=snr,seed=seed+19,noiseless=finite,paired_ids=ids,blind=arm.blind)
            geo = profile.transmit(bands,counts,ranges,arm.keep,**options)
            ctl = noisy_control(arm.control,seed+7,snr,finite)
            wire = np.concatenate((ctl,geo,attr))
            if (len(ctl),len(geo),len(attr)) != arm.ledger or len(wire)!=plan['cap']:
                raise RuntimeError('whole waveform length differs from charged uses')
            measured = allocation.pilot_noise(wire)
            row = dict(arm=arm.name,mode=mode,snr=snr,seed=seed,charged=len(wire),pilot_noise=measured)
            if finite:
                row['clean_wire_sha256'] = digest(memoryview(wire))
            try:
                payload,start,erased = control.receive(wire)
            except ValueError as exc:
                if finite:
                    raise
                row.update(delivered=False,reason=str(exc),directory_sha256_verified=False,
                           quality_scope='offline verified-directory diagnostic')
                payload,start,erased = arm.directory,len(arm.control),0
            else:
                if payload!=arm.directory:
                    raise ValueError('undetected in-band directory corruption')
                row.update(delivered=True,directory_sha256_verified=True,erased_control_pages=erased,
                           quality_scope='end-to-end delivery')
            rec = receive_sections(payload,start,erased,wire,profile,identity,blind=arm.blind,allow_lossy_xyz=not finite)
            np.testing.assert_array_equal(rec.counts,counts)
            np.testing.assert_array_equal(rec.tiers,tiers)
            if rec.uses!=arm.ledger or (finite and not rec.exact_xyz16):
                raise ValueError('received payload lengths or finite XYZ16 mismatch')
            row.update(xyz16_exact=rec.exact_xyz16,tier_mismatches=0)
            delta = (rec.unit-unit)*bounds[3:]
            norm = np.linalg.norm(delta,axis=1)
            row.update(world_rmse=float(np.sqrt(np.mean(norm**2))),world_p99=float(np.quantile(norm,.99)))
            full = not finite and snr==10. and seed==plan['seeds'][0]
            names = list(test_views) if full else common
            screen = projection(unit*bounds[3:]+bounds[:3],rec.unit*bounds[3:]+bounds[:3],
                                {k:test_views[k] for k in names})
            row['fraction_over_pixel_or_behind'] = screen['fraction_over_one_pixel_or_behind']
            row['worst_view_p99_pixels'] = screen['worst_view_p99_pixels']
            row['views'] = probe.measure(rec,model,measured*.5,names)
            if full:
                row['independent_train_forward_mse'] = displacement_check(raw,ids,delta,training_views(extra_names),
                                                                          degree,white,args.device)
                if arm.name=='protected_centers':
                    history = ref['render_probe']['arms'][arm.name]
                    for key in ('source_psnr','photo_psnr'):
                        row['historical_delta_'+key] = float(np.mean([v[key] for v in row['views']])-history[key])
                    expected = next(t for t in ref['paths'][arm.name]['trials'] if t['seed']==seed)
                    if not np.isclose(row['world_rmse'],expected['world_rmse'],rtol=1e-7,atol=1e-10):
                        raise ValueError('historical paired source/noise geometry mismatch')
            write(path,row)
            print(arm.name,mode,snr,seed,'delivered',row['delivered'],'photo',
                  np.mean([v['photo_psnr'] for v in row['views']]),flush=True)
            del rec,wire,geo
        rows = [json.loads(p.read_text(encoding='utf8')) for p in sorted(trial_dir.glob('*.json'))]
        write(out/'summary.json',dict(status='running',finished=len(rows),paired=paired_summary(rows,common)))
    rows = [json.loads(p.read_text(encoding='utf8')) for p in sorted(trial_dir.glob('*.json'))]
    if len(rows)!=3+11*args.trials:
        raise RuntimeError('incomplete evaluation matrix')
    write(out/'summary.json',dict(status='complete',finished=len(rows),paired=paired_summary(rows,common)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--trials',type=int,default=4)
    p.add_argument('--train-views',type=int,default=16)
    p.add_argument('--probes',type=int,default=4)
    p.add_argument('--device',choices=['cuda'],default='cuda')
    args = p.parse_args()
    if min(args.threads,args.trials,args.probes)<1:
        p.error('threads, trials and probes must be positive')
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads), stable_rasterization(256 << 20):
        run(args)
