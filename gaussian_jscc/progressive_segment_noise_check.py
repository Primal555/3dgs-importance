"""Replay q3 reception with the injected AWGN removed from one segment at a time."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from .data import to_raw
from .modular_experiment import json_write
from .position_delivery import delivered_positions
from .progressive_attribute_evaluation import decode_cached, layout_for
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .render_objective import spaced_indices
from .rendering import RenderReference, render


@torch.no_grad()
def encode_batches(model, scene, cached, layouts, snr):
    device = next(model.parameters()).device
    batches = []
    for data, q in zip(cached, layouts, strict=True):
        data, q = data.to(device), q.to(device)
        signal, scales = model.encode(data[..., 59:], q, snr)
        xyz = delivered_positions(data[..., :3], q, model.cfg)
        batches.append((signal.cpu(), scales.cpu(), q.cpu(), xyz.cpu()))
    return batches


def received_variants(signal, noise, widths):
    full = signal + noise
    yield 'full_awgn', full
    for segment, (start, end) in enumerate(zip(widths, widths[1:]), 1):
        received = full.clone()
        received[..., start:end] = signal[..., start:end]
        yield f'restore_segment_{segment}', received


@torch.no_grad()
def decode_variants(model, scene, encoded, snr, seed):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    raws = {}
    for batch in encoded:
        signal, scales, q, xyz = (x.to(device) for x in batch)
        active = q > 0
        noise = model.transmit(torch.zeros_like(signal), snr, generator=generator)
        for key, received in received_variants(signal, noise, model.prefix_widths):
            latent, _ = model.receive(received, scales, q, xyz, snr)
            pred = model.semantic.decode(latent, active, xyz)
            raws.setdefault(key, []).append(to_raw(pred[active], scene.geometry, model).cpu())
    return {key: torch.cat(chunks) for key, chunks in raws.items()}


@torch.no_grad()
def measurements(raw, scene, cameras, device, references):
    raw = raw.to(device)
    rows = []
    for camera in cameras:
        image = render(raw, camera, scene.degree, scene.white_background)
        scores = dict(view=str(camera.image_name))
        targets = {name: ref.get(camera, device) for name, ref in references.items()}
        targets['photo'] = camera.original_image[:3].to(device)
        for name, target in targets.items():
            mse = (image-target).square().mean()
            scores[name+'_mse'] = float(mse)
            if name in ('source', 'photo'):
                scores[name+'_psnr'] = float(-10*mse.clamp_min(1e-12).log10())
        rows.append(scores)
    return dict(views=rows, **{key: fmean(r[key] for r in rows) for key in rows[0] if key != 'view'})


def compare(trials):
    summary = {}
    for name in trials[0]['paths']:
        measurements = [t['paths'][name] for t in trials]
        baseline = [t['paths']['full_awgn'] for t in trials]
        keys = [k for k in measurements[0] if k != 'views']
        summary[name] = dict(
            means={key: fmean(r[key] for r in measurements) for key in keys},
            delta_from_full_awgn={key: fmean(b[key]-a[key] for a, b in zip(baseline, measurements))
                                  for key in keys},
            trial_photo_psnr_gain=[b['photo_psnr']-a['photo_psnr']
                                   for a, b in zip(baseline, measurements)])
    return summary


def check_archive(archive, name, cameras, finite, trials):
    record = archive['scenes'][name]
    if record['views'] != [str(c.image_name) for c in cameras]:
        raise ValueError(f'{name}: historical validation views differ')
    historical = record['results']
    pairs = [(finite, historical['finite_noiseless']['progressive48']['trials'][0])]
    pairs.extend((actual['paths']['full_awgn'], expected)
                 for actual, expected in zip(trials, historical['awgn']['progressive48']['trials'], strict=True))
    for a, b in pairs:
        for key in ('photo_psnr', 'source_psnr', 'versus_clean_mse', 'versus_finite_mse'):
            if key in b and abs(a[key]-b[key]) > (1e-6 if key.endswith('_mse') else 1e-3):
                raise ValueError(f'{name}: unchanged receive condition differs from archive in {key}')


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use a separate diagnostic directory')
    model, plan, settings, identity = load_endpoint(run)
    if not model.layer_config.neighbor_mixed_only or model.layer_config.q2_proxy_samples:
        raise ValueError('expected the original progressive endpoint')
    scenes = [s for s in plan['selected_scenes'] if s['role'] == 'train']
    archive = json.loads(args.reference.read_bytes())
    rate_bounds = model.layer_config.rates
    torch.set_num_threads(settings.cpu_threads)
    device = torch.device(args.device)
    model.to(device).eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(source_run=str(run), codec_id=identity, snr_db=settings.snr, scope='validation',
                symbol_ranges=[[a+1, b] for a, b in zip(rate_bounds, rate_bounds[1:])],
                trials=settings.trials, interpretation='counterfactual channel noise only; no optimizer updates')
    json_write(out/'plan.json', meta)
    all_summaries = {}
    for spec in scenes:
        scene = endpoint_scene(spec, plan, model, out, stream_images=True)
        for camera in scene.cameras:
            del camera.original_image
        names = archive['scenes'][scene.name]['views']
        cameras = [scene.val_cameras[i] for i in spaced_indices(len(scene.val_cameras), len(names))]
        cache = cache_scene(model, scene)['batches']
        q = layout_for(scene, 3, settings.seed, layers=3)
        clean, _ = decode_cached(model, scene, cache, q, settings.snr, settings.seed+1000, clean=True)
        finite, _ = decode_cached(model, scene, cache, q, settings.snr, settings.seed+1000, noiseless=True)
        encoded = encode_batches(model, scene, cache, q, settings.snr)
        del cache, q
        sources = dict(source=scene.reference, versus_clean=RenderReference(
            clean, scene.degree, scene.white_background))
        finite_metrics = measurements(finite, scene, cameras, device, sources)
        sources['versus_finite'] = RenderReference(finite, scene.degree, scene.white_background)
        trials = []
        for i in range(settings.trials):
            seed = settings.seed+1000+i
            variants = decode_variants(model, scene, encoded, settings.snr, seed)
            paths = {}
            for name, raw in variants.items():
                paths[name] = measurements(raw, scene, cameras, device, sources)
                print(f'{scene.name} trial={i} {name}: photo PSNR={paths[name]["photo_psnr"]:.4f}', flush=True)
            trials.append(dict(trial=i, seed=seed, paths=paths))
            del variants, raw
        check_archive(archive, scene.name, cameras, finite_metrics, trials)
        report = dict(finite_noiseless=finite_metrics, trials=trials, summary=compare(trials))
        json_write(out/f'{scene.name}.json', report)
        all_summaries[scene.name] = report['summary']
        print(f'{scene.name}: reproduced archived full AWGN and finite-noiseless', flush=True)
        del scene, clean, finite, encoded, sources
    json_write(out/'summary.json', dict(**meta, scenes=all_summaries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='paired validation of the unchanged q3 endpoint')
    parser.add_argument('--device', default='cuda')
    main(parser.parse_args())
