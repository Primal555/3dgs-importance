"""Pair predicted q1 noise variance with the photo impact of removing that noise."""
import argparse
import gc
import math
from pathlib import Path
from statistics import fmean

import torch

from .data import to_raw
from .modular_experiment import json_write
from .position_delivery import delivered_positions
from .progressive_attribute_joint import cache_frozen_inputs
from .progressive_attribute_snr_check import endpoint_scene
from .progressive_photo_transfer import read, stage
from .render_objective import spaced_indices
from .semantic_attribute_codec import PRIVATE_ONLY, SPLIT128_LAYOUTS


GROUPS = SPLIT128_LAYOUTS[PRIVATE_ONLY]


def stratified_blocks(full_blocks, count, seed):
    count = min(full_blocks, count)
    if count < 1:
        raise ValueError('at least one complete Morton block is needed')
    generator = torch.Generator().manual_seed(seed)
    return [int(torch.randint(i*full_blocks//count, (i+1)*full_blocks//count, (), generator=generator))
            for i in range(count)]


def selection_masks(model, features, latent, snr, draws, seed):
    """All selected blocks are complete. Random and top-variance arms replace equal counts per block."""
    device = latent.device
    q = torch.ones(latent.shape[:2], dtype=torch.long, device=device)
    xyz = delivered_positions(features[..., :3], q, model.cfg)
    tx, gains = model.encode(latent, q, snr)
    clean, _ = model.receive(tx, gains, q, xyz, snr)
    generator = torch.Generator(device=device).manual_seed(seed)
    mean, m2 = torch.zeros_like(clean), torch.zeros_like(clean)
    for draw in range(1, draws+1):
        rx = model.transmit(tx, snr, generator=generator)
        estimate, _ = model.receive(rx, gains, q, xyz, snr)
        diff = estimate-mean
        mean.add_(diff/draw)
        m2.add_(diff*(estimate-mean))
    count = max(1, q.shape[1]//4)
    random = torch.Generator(device=device).manual_seed(seed+1)
    random_order = torch.rand(q.shape, device=device, generator=random)
    random_points = random_order.topk(count, dim=1).indices
    masks = {}
    for name, (start, end) in GROUPS.items():
        variance = m2[..., start:end].mean(-1)/(draws-1)
        top = variance.topk(count, dim=1).indices
        masks[name] = dict(high=torch.zeros_like(q, dtype=torch.bool).scatter_(1, top, True),
                           random=torch.zeros_like(q, dtype=torch.bool).scatter_(1, random_points, True))
    return xyz, clean, masks


def sampled_receivers(model, features, latent, snr, draws, seed):
    results = [selection_masks(model, features[i:i+8], latent[i:i+8], snr, draws, seed+257*i)
               for i in range(0, len(features), 8)]
    xyz, clean, selections = zip(*results)
    masks = {group: {arm: torch.cat([v[group][arm] for v in selections]) for arm in ('high', 'random')}
             for group in GROUPS}
    return torch.cat(xyz), torch.cat(clean), masks


def receive_scene(model, scene, cached, block_size, chosen, snr, seed):
    """Run the archived receiver with its original batch shapes and retain sampled latents."""
    device = next(model.parameters()).device
    receiver = torch.Generator(device=device).manual_seed(seed)
    raw, noisy, first = [], [], 0
    for features, ids, (latent, _) in zip(scene.groups, scene.group_ids, cached):
        features, active = features.to(device), (ids >= 0).to(device)
        pred, yh, _ = model.forward_cached(features, latent.to(device), active.long(), snr,
                                          generator=receiver, first_block=first)
        raw.append(to_raw(pred[active], scene.geometry, model).cpu())
        indices = [i-first for i in chosen if first <= i < first+len(ids)]
        if indices:
            noisy.append(yh[indices, :block_size])
        first += len(ids)
    return torch.cat(raw), torch.cat(noisy)


def restore_group(noisy, clean, group, mask):
    start, end = GROUPS[group]
    restored = noisy.clone()
    restored[..., start:end] = torch.where(mask[..., None], clean[..., start:end], noisy[..., start:end])
    return restored


def photo_rows(raw, model, scene, cameras, archived, noisy, clean, xyz, masks, point_ids):
    from .rendering import render
    device = noisy.device
    full = raw.to(device)
    reference = []
    for camera in cameras:
        view = str(camera.image_name)
        image = render(full, camera, scene.degree, scene.white_background)
        target = camera.original_image[:3].to(device)
        mse = float((image-target).square().mean())
        psnr = -10*math.log10(max(mse, 1e-12))
        if abs(archived[view]['photo_psnr']-psnr) > 0.002:
            raise ValueError(f'{scene.name} {view}: archived q1 {archived[view]["photo_psnr"]} vs {psnr}')
        reference.append((view, image.cpu(), mse, psnr))
    result = {}
    active = torch.ones_like(noisy[..., 0], dtype=torch.bool)
    for group, selections in masks.items():
        result[group] = {}
        for label, selection in selections.items():
            restored = restore_group(noisy, clean, group, selection)
            predicted = torch.cat([model.semantic.decode(restored[i:i+8], active[i:i+8], xyz[i:i+8])
                                   for i in range(0, len(restored), 8)])
            # The semantic decoder can mix neighboring points. Replace each sampled block in full.
            full.index_copy_(0, point_ids, to_raw(predicted.flatten(0, 1), scene.geometry, model))
            views = []
            for camera, (view, original, mse, psnr) in zip(cameras, reference):
                image = render(full, camera, scene.degree, scene.white_background)
                base = original.to(device)
                photo = camera.original_image[:3].to(device)
                # Difference of squares avoids subtracting two nearly equal full-image MSEs.
                recovered_mse = float(((base-image)*(base+image-2*photo)).double().mean())
                gain = -10*math.log1p(-recovered_mse/mse)/math.log(10)
                views.append(dict(view=view, base_photo_psnr=psnr, photo_mse_reduction=recovered_mse,
                                  photo_psnr_gain_db=gain))
            result[group][label] = views
    return result


@torch.no_grad()
def probe_scene(model, scene, plan, run, out, config, scene_index):
    device = next(model.parameters()).device
    block_size = model.cfg.block_size
    seed = config['selection_seed']+10*scene_index
    chosen = stratified_blocks(len(scene.raw)//block_size, config['blocks'], seed)
    sample_points = (torch.tensor(chosen)[:, None]*block_size+torch.arange(block_size)).flatten().to(device)
    cached = cache_frozen_inputs(model, scene, None)
    batch_size = scene.record['blocks_per_batch']
    latent = torch.stack([cached[i//batch_size][0][i%batch_size] for i in chosen]).to(device)
    features = torch.stack([scene.blocks[i] for i in chosen]).to(device)
    snr = config['physical_snr_db']
    xyz, clean, masks = sampled_receivers(model, features, latent, snr, config['variance_draws'], seed+1)
    cameras = [scene.test_cameras[i] for i in spaced_indices(len(scene.test_cameras), config['test_views'])]
    archive = read(run/'evaluation/final'/scene.name/'summary.json')
    rows = sorted((r for r in archive['rows'] if r['layer'] == 1 and r['path'] == 'awgn'), key=lambda r: r['trial'])
    if [r['trial'] for r in rows] != list(range(plan['evaluation']['trials'])):
        raise ValueError('missing archived q1 trials')
    trials = []
    for row in rows:
        trial = row['trial']
        if (row['scene'] != scene.name or row['scope'] != 'test' or row['codec_id'] != config['codec_id']
                or row['snr_db'] != snr or row['seed'] != plan['evaluation']['seed']+1000+trial):
            raise ValueError('archived endpoint mismatch')
        dest = out/scene.name/f'trial_{trial}.json'
        if dest.exists():
            result = read(dest)
        else:
            raw, noisy = receive_scene(model, scene, cached, block_size, chosen, snr, row['seed'])
            result = photo_rows(raw, model, scene, cameras, {v['view']:v for v in row['views']},
                                noisy, clean, xyz, masks, sample_points)
            json_write(dest, result)
            del raw, noisy
        trials.append(result)
        print(f'{scene.name} q1 noise trial {trial+1}/{len(rows)}', flush=True)
    summary = {}
    for group in GROUPS:
        gains = {label:[fmean(v['photo_psnr_gain_db'] for v in r[group][label]) for r in trials]
                 for label in ('high', 'random')}
        delta = [h-r for h, r in zip(gains['high'], gains['random'])]
        summary[group] = dict(high_gain_db=fmean(gains['high']), random_gain_db=fmean(gains['random']),
                              high_minus_random_db=fmean(delta), paired_trial_deltas_db=delta)
    json_write(out/scene.name/'summary.json', dict(block_ids=chosen, points_per_arm=len(chosen)*max(1,block_size//4),
               scene_points=len(scene.raw), views=[str(c.image_name) for c in cameras],
               receiver_seeds=[row['seed'] for row in rows], groups=summary))


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('probe output must be separate from the source run')
    if min(args.views, args.blocks) < 1 or args.draws < 2:
        raise ValueError('positive view/block counts and at least two variance draws are required')
    model, plan, step = stage(run, 'mixed')
    identity = model.identity()
    complete = read(run/'complete.json')
    if (complete['codec_id'] != identity or complete['step'] != step or model.semantic.arm != PRIVATE_ONLY
            or model.layer_config.rates[1] != 8 or plan['evaluation']['snr'] != 10
            or not plan.get('clean_photo_supervision')):
        raise ValueError('expected completed private128 clean-photo 10 dB q1 endpoint')
    specs = plan['selected_scenes']
    if args.scenes and set(args.scenes)-{s['name'] for s in specs}:
        raise ValueError('scene absent from archived endpoint')
    config = dict(probe='q1_variance_photo_oracle_v1', source_run=str(run), step=step, codec_id=identity,
                  blocks=args.blocks, test_views=args.views, variance_draws=args.draws, selection_seed=73047,
                  physical_snr_db=10, patched_fraction_per_complete_block=0.25, side_files='reliable',
                  groups={k: list(v) for k, v in GROUPS.items()}, probe_batch_blocks=8, baseline_view_tolerance_db=0.002)
    if (out/'plan.json').exists() and read(out/'plan.json') != config:
        raise ValueError('existing probe uses another configuration')
    json_write(out/'plan.json', config)
    torch.set_num_threads(2)
    if args.gpu_memory_gib:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.gpu_memory_gib*2**30/total))
    model.cuda()
    for i, spec in enumerate(specs):
        name = spec['name']
        if (args.scenes and name not in args.scenes) or (out/name/'summary.json').exists():
            continue
        print(f'{name} loading q1 scene', flush=True)
        scene = endpoint_scene(spec, plan, model, out)
        probe_scene(model, scene, plan, run, out, config, i)
        del scene
        gc.collect()
        torch.cuda.empty_cache()
    if all((out/s['name']/'summary.json').exists() for s in specs):
        json_write(out/'complete.json', dict(status='complete', scenes=[s['name'] for s in specs]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--blocks', type=int, default=96)
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('--draws', type=int, default=24)
    parser.add_argument('--gpu-memory-gib', type=float)
    main(parser.parse_args())
