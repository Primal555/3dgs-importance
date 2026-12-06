"""Measure conditional q3 render bias and variance at fixed transmitted symbols."""
import argparse
import gc
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from .data import to_raw
from .modular_experiment import json_write
from .progressive_attribute_evaluation import decode_cached, layout_for
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_segment_noise_check import encode_batches
from .rendering import render


def mse(a, b):
    return float((a - b).square().mean())


def psnr(mse_value):
    return -10 * math.log10(max(1e-12, mse_value))


class ViewMoments:
    """Keep running pixel means and a scalar Welford sum over all RGB pixels."""
    def __init__(self, photo, finite, clean):
        self.targets = {name: image.detach().cpu().double() for name, image in
                        [('photo', photo), ('finite', finite), ('clean', clean)]}
        if any(image.shape != photo.shape for image in self.targets.values()):
            raise ValueError('photo and both clean rendering references must share one camera')
        self.mean = torch.zeros_like(self.targets['photo'])
        self.m2 = 0.
        self.trials = []

    def add(self, image):
        image = image.detach().cpu().double()
        if image.shape != self.mean.shape:
            raise ValueError('noisy render shape changed')
        n = len(self.trials) + 1
        delta = image - self.mean
        self.m2 += float(delta.square().mean()) * (n - 1) / n
        self.mean.add_(delta, alpha=1/n)
        row = {f'awgn_to_{key}_mse': mse(image, target) for key, target in self.targets.items()}
        row['awgn_photo_psnr'] = psnr(row['awgn_to_photo_mse'])
        self.trials.append(row)

    def summarize(self):
        n = len(self.trials)
        if n < 2:
            raise ValueError('at least two independent AWGN draws are needed')
        variance = self.m2 / (n - 1)
        result = {key: fmean(r[key] for r in self.trials) for key in self.trials[0]}
        result['conditional_variance'] = variance
        for key, target in self.targets.items():
            # Subtract Var(sample mean) to estimate squared bias to each reference.
            bias = mse(self.mean, target) - variance/n
            result[f'mean_to_{key}_mse_corrected'] = bias
            if not math.isclose(result[f'awgn_to_{key}_mse'], bias + variance, rel_tol=1e-8, abs_tol=1e-12):
                raise RuntimeError('pixel bias/variance decomposition failed')
        photo, finite, clean = (self.targets[k] for k in ('photo', 'finite', 'clean'))
        result.update(finite_photo_mse=mse(finite, photo), clean_photo_mse=mse(clean, photo),
                      finite_to_clean_mse=mse(finite, clean))
        result['finite_photo_psnr'] = psnr(result['finite_photo_mse'])
        result['clean_photo_psnr'] = psnr(result['clean_photo_mse'])
        # 2 <E[noisy]-finite, finite-photo>, using the unbiased sample mean.
        result['photo_cross_term'] = float(2*((self.mean-finite)*(finite-photo)).mean())
        return result


@torch.no_grad()
def decode_codeword(model, scene, encoded, snr, seed):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    raws = []
    for batch in encoded:
        signal, scales, q, xyz = (v.to(device) for v in batch)
        received = model.transmit(signal, snr, noiseless=seed is None, generator=generator)
        decoded, _ = model.receive(received, scales, q, xyz, snr)
        pred = model.semantic.decode(decoded, q > 0, xyz)
        raws.append(to_raw(pred[q > 0], scene.geometry, model).cpu())
    return torch.cat(raws)


@torch.no_grad()
def scene_report(model, scene, settings, seeds):
    device = next(model.parameters()).device
    cached = cache_scene(model, scene)['batches']
    layouts = layout_for(scene, 3, settings.seed+700001, layers=3)
    clean, _ = decode_cached(model, scene, cached, layouts, settings.snr, settings.seed, clean=True)
    encoded = encode_batches(model, scene, cached, layouts, settings.snr)
    del cached, layouts
    finite = decode_codeword(model, scene, encoded, settings.snr, None)
    clean, finite = clean.to(device), finite.to(device)
    cameras = scene.test_cameras
    views = {}
    for camera in cameras:
        args = (camera, scene.degree, scene.white_background)
        views[str(camera.image_name)] = ViewMoments(camera.original_image[:3], render(finite, *args),
                                                   render(clean, *args))
    del clean, finite
    for seed in seeds:
        raw = decode_codeword(model, scene, encoded, settings.snr, seed).to(device)
        for camera in cameras:
            image = render(raw, camera, scene.degree, scene.white_background)
            views[str(camera.image_name)].add(image)
        del raw
        print(f'{scene.name} q3 AWGN seed {seed} completed', flush=True)
    rows = {k: v.summarize() for k, v in views.items()}
    return dict(view_means={k: fmean(row[k] for row in rows.values()) for k in next(iter(rows.values()))},
                views={name: dict(summary=rows[name], noise_trials=[
                    dict(seed=seed, **r) for seed, r in zip(seeds, v.trials, strict=True)])
                       for name, v in views.items()})


def verify_archive(report, archive):
    views = report['views']
    if list(views) != [v['view'] for v in archive['clean']['views']]:
        raise ValueError('camera order differs from the original test evaluation')
    for v in archive['clean']['views']:
        if abs(views[v['view']]['summary']['clean_photo_psnr'] - v['photo_psnr']) > .002:
            raise ValueError('pure semantic photo PSNR differs from the original test evaluation')
    checked = []
    for row in archive['rows']:
        if row['layer'] != 3:
            continue
        if [v['view'] for v in row['views']] != list(views):
            raise ValueError('q3 test camera mismatch')
        for v in row['views']:
            data = views[v['view']]
            if row['path'] == 'finite_noiseless':
                actual = data['summary']['finite_photo_psnr']
            elif row['path'] == 'awgn':
                draw = next((t for t in data['noise_trials'] if t['seed'] == row['seed']), None)
                if draw is None:
                    break
                actual = draw['awgn_photo_psnr']
            else:
                raise ValueError('unexpected q3 path in archived evaluation')
            if abs(actual - v['photo_psnr']) > .002:
                raise ValueError(f"{v['view']}: {row['path']} q3 PSNR differs from archive")
        else:
            checked.append((row['path'], row['seed']))
    expected_seeds = {t['seed'] for t in next(iter(views.values()))['noise_trials']}
    if (sum(path == 'finite_noiseless' for path, _ in checked) != 1
            or not any(path == 'awgn' and seed in expected_seeds for path, seed in checked)):
        raise ValueError('finite reception and overlapping AWGN seeds required for archive check')
    return checked


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if args.trials < 2 or run.is_relative_to(out) or out.is_relative_to(run):
        raise ValueError('use a separate diagnostic directory and at least two trials')
    model, plan, settings, identity = load_endpoint(run)
    if model.layer_config.q2_proxy_samples:
        raise ValueError('expected deterministic sender')
    device = torch.device(args.device)
    model.to(device).eval().requires_grad_(False)
    torch.set_num_threads(settings.cpu_threads)
    seeds = [settings.seed+1000+i for i in range(args.trials)]
    archive = run/'evaluation'/('final' if (run/'evaluation/final').is_dir() else 'test')
    meta = dict(source_run=str(run), codec_id=identity, tier=3, symbols=48, snr_db=settings.snr,
                seeds=seeds, scope='all archived test cameras; reliable side files; no training',
                scene_weighting='each camera equal; AWGN PSNR averaged per camera and noise draw',
                estimator='conditional variance uses N-1; corrected squared mean errors subtract variance/N '
                          'and may be negative for a finite sample')
    out.mkdir(parents=True, exist_ok=True)
    if (out/'plan.json').exists():
        if json.loads((out/'plan.json').read_text()) != meta:
            raise ValueError('diagnostic directory belongs to a different plan')
    elif any(out.iterdir()):
        raise ValueError('diagnostic directory must be empty or contain its matching plan')
    json_write(out/'plan.json', meta)
    summary = {}
    for spec in plan['selected_scenes']:
        name = spec['name']
        path = out/f'{name}.json'
        if path.exists():
            report = json.loads(path.read_text())
        else:
            scene = endpoint_scene(spec, plan, model, out, stream_images=True)
            for camera in scene.cameras:
                del camera.original_image
            report = scene_report(model, scene, settings, seeds)
            del scene
            gc.collect()
        reference = json.loads((archive/name/'summary.json').read_text())
        if any(r['codec_id'] != identity for r in reference['rows']):
            raise ValueError('archived rows belong to a different endpoint')
        checked = verify_archive(report, reference)
        report['archived_paths_reproduced'] = checked
        report['role'] = spec['role']
        json_write(path, report)
        summary[name] = report['view_means']
    json_write(out/'summary.json', dict(**meta, scenes=summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    main(parser.parse_args())
