"""Paired low-SNR Truck delivery with a rate-selectable directory and extra center observations."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import sibling_adaptive_control as control, sibling_render_allocation as allocation
from .data import Geometry, morton_order, read_ply
from .sibling_center_positions import CenterRanges
from .sibling_delivery import grid_digest, make_directory, noisy_control, pack_attributes, receive_sections
from .sibling_geometry import decode_layout, encode_layout
from .sibling_geometry_audit import cameras, endpoint, source_symbols, teacher_tiers
from .sibling_position_channel import analyze, complex_noise
from .sibling_render_experiment import digest, profile_from, write
from .sibling_render_sensitivity import TestRenders
from .stable_raster import stable_rasterization


# These are the measured test conditions. Each control mode is read out of the bootstrap at reception.
CASES = {5.: (b'M104', b'R104'), 7.5: (b'M102', b'H102', b'L102')}


def paired_report(rows):
    report = {}
    for snr, tags in CASES.items():
        arms = {}
        for tag in tags:
            name = tag.decode()
            part = [r for r in rows if r['snr'] == snr and r['arm'] == name]
            ok = [r for r in part if r['delivered']]
            arm = dict(attempts=len(part), successes=len(ok), sent=sum(r['charged'] for r in part))
            if part:
                arm['uses_per_delivery'] = part[0]['uses']
            for metric in ('source_psnr', 'photo_psnr'):
                if ok:
                    arm[metric] = float(np.mean([r[metric] for r in ok]))
                if tag != tags[0]:
                    paired = {r['seed']: r for r in rows if r['snr'] == snr and r['arm'] == tags[0].decode()
                              and r['delivered']}
                    deltas = [r[metric] - paired[r['seed']][metric] for r in ok if r['seed'] in paired]
                    arm['paired_' + metric] = deltas
            arms[name] = arm
        report[str(snr)] = arms
    return report


def run(store, out):
    history = store/'output/sibling_render_sensitive_truck_20261211'
    trained = store/'output/alternating_clean_photo_gpu0_20261130_104900'
    teacher = store/'output/private128_truck_teacher_cleanphoto_gpu0_20261203_004215'
    old = json.loads((history/'plan.json').read_text(encoding='utf8'))
    directory = (history/'render10.directory').read_bytes()
    compact = control.compact_directory(directory)
    if control.expand_directory(compact) != directory:
        raise ValueError('canonical directory fields did not round-trip')
    profile = profile_from(store/'output/sibling_center_protection_truck_20261211/position_profile.npz')
    model, model_plan, identity = endpoint(trained, teacher)
    raw, degree = read_ply(store/'output/maskgaussian_three_20261010_190401/truck/point_cloud/iteration_35000/point_cloud.ply')
    record = model_plan['scene_records']['truck']
    tiers_original, hashes = teacher_tiers(teacher, len(raw), identity, record)
    geometry = Geometry.fit(raw[:, :3], 16)
    grid = geometry.quantize(raw[:, :3]).numpy()
    order = morton_order(grid)
    raw, q = raw[torch.from_numpy(order)], tiers_original[order]
    layout, ids = encode_layout(q)
    counts, tiers = decode_layout(layout)
    unit = grid[order][ids] / 65535.
    base, fine, tail, old_cap = allocation.read_directory(directory, profile, None)
    bounds = np.r_[geometry.lower.numpy(), geometry.span.numpy()]
    bands = analyze(unit, counts)
    center, choices = allocation.split_selectors(tail, len(counts))
    ranges = CenterRanges.parse(fine, center, counts)
    print('Encoding frozen Truck attributes', flush=True)
    symbols, gains = source_symbols(raw, model, geometry, q, record['blocks_per_batch'])
    attr = pack_attributes(symbols[ids], tiers)
    del symbols
    if (base != make_directory(layout, bounds, gains, identity, profile.local.base, unit)
            or grid_digest(unit).hex() != old['xyz_sha256'] or hashes['tier_sha256'] != old['tier_sha256']
            or identity != old['model'] or record['test_view_names'] != old['test_views']):
        raise ValueError('source, model, tier map or camera split differs from reference')
    quota, upper, geo_size = allocation.budget(counts, ranges, old_cap, len(base), len(fine), len(directory), len(attr))
    keep = allocation.TemplateBank(counts, ranges, bounds[3:]).mask(choices, quota), upper
    names = old['common_test_views']
    views = cameras(store/'data/tandt_db/tandt/truck', {**record, 'test_view_names': names})
    renders = TestRenders(raw, views, degree, record['white_background'], 'cuda')
    model.to('cuda')
    out.mkdir(exist_ok=True, parents=True)
    plan = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=Path(__file__).resolve().parents[1],
                                                 text=True).strip(), scene='truck', model=identity, **hashes,
                common_test_views=names, source_photo_psnr=renders.source_photo_psnr,
                canonical_sha256=digest(directory), compact_sha256=digest(compact), compact_bytes=len(compact),
                attribute_condition_db=10, layout_condition_db=10, profile_levels={
                    p.tag.decode(): p.repeat_level for p in control.PROFILES.values()},
                seeds=old['seeds'], cases={str(s): [t.decode() for t in ts] for s, ts in CASES.items()},
                cost_unit='complex channel uses per attempted delivery', ledger_order=['directory', 'xyz', 'attribute'])
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text(encoding='utf8')) != plan:
        raise ValueError('output already contains a different experiment')
    write(out/'plan.json', plan)
    heads = {tag: control.transmit(compact, control.PROFILES[tag]) for tags in CASES.values() for tag in tags}
    trials = out/'trials'
    trials.mkdir(exist_ok=True)
    for seed in old['seeds']:
        for snr, tags in CASES.items():
            noise = complex_noise((len(q), 48), seed + 31, snr)
            attribute_wave = attr + pack_attributes(noise[ids], tiers)
            del noise
            for tag in tags:
                name = tag.decode()
                path = trials/f'{snr:g}_{seed}_{name}.json'
                if path.exists():
                    continue
                mode = control.PROFILES[tag]
                head = noisy_control(heads[tag], seed + 7, snr, False)
                xyz = profile.transmit(bands, counts, ranges, keep, snr=snr, seed=seed+19, noiseless=False,
                                       paired_ids=ids, repeat_level=mode.repeat_level)
                extra = 0 if mode.repeat_level is None else bands[mode.repeat_level].size
                uses = [len(head), len(xyz), len(attribute_wave)]
                if uses != [mode.uses(len(compact)), geo_size + extra, len(attr)]:
                    raise ValueError('actual symbol sections differ from the budget')
                wire = np.concatenate((head, xyz, attribute_wave))
                del xyz, head
                row = dict(snr=snr, seed=seed, arm=name, uses=uses, charged=len(wire))
                try:
                    payload, start, erased, received_mode = control.receive(wire)
                except ValueError as exc:
                    row.update(delivered=False, error=str(exc))
                else:
                    if payload != directory or received_mode != mode:
                        raise ValueError('undetected incorrect directory or protection mode')
                    rec = receive_sections(payload, start, erased, wire, profile, identity, allow_lossy_xyz=True,
                                           repeat_level=received_mode.repeat_level)
                    if list(rec.uses) != uses or not np.array_equal(rec.tiers, tiers) or not np.array_equal(rec.counts, counts):
                        raise ValueError('receiver geometry length or tier association differs')
                    row.update(delivered=True, erased_control_pages=erased, directory_sha256=digest(payload),
                               xyz16_exact=rec.exact_xyz16, tier_mismatches=0,
                               world_rmse=float(np.sqrt(np.mean(np.sum(((rec.unit - unit) * bounds[3:])**2, axis=1)))))
                    row['views'] = renders.measure(rec, model, allocation.pilot_noise(wire) * .5, names)
                    for metric in ('source_psnr', 'photo_psnr'):
                        row[metric] = float(np.mean([v[metric] for v in row['views']]))
                    if mode.repeat_level is None:
                        oldrow = json.loads((history/'trials'/f'awgn_{snr:g}_{seed}_render10.json').read_text(encoding='utf8'))
                        if not np.isclose(oldrow['world_rmse'], row['world_rmse'], rtol=1e-7):
                            raise ValueError('geometry drift against paired historical noise')
                    del rec
                del wire
                write(path, row)
                print(snr, seed, name, row.get('photo_psnr', row.get('error')), flush=True)
                rows = [json.loads(p.read_text()) for p in sorted(trials.glob('*.json'))]
                expected = len(old['seeds']) * sum(map(len, CASES.values()))
                write(out/'summary.json', dict(complete=len(rows) == expected, finished=len(rows), expected=expected,
                                               paired=paired_report(rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads), stable_rasterization(256 << 20):
        run(args.store.resolve(), args.out.resolve())
